"""SI room compiler and solver. No USD path or kitchen dimension in this module."""

import ctypes as C
from functools import lru_cache

import numpy as np
from scipy.ndimage import label

from robokitchen.solvers.native import library

D, I, V = C.c_double, C.c_int, C.c_void_p


@lru_cache
def native():
    lib = C.CDLL(str(library("volume")))
    for name, args, ret in [
        ("air_smoke", [V, V, I], I),
        ("air_aerosol", [V, V, V], None),
        ("air_new", [D, D, D, I, D, V, V, V], V),
        ("air_free", [V], None),
        ("air_error", [], C.c_char_p),
        ("air_step", [V, D, D, V, I], I),
        ("air_read", [V, V], None),
        ("air_probe", [V, I, I, I, V], None),
        ("air_state", [V, V], None),
    ]:
        f = getattr(lib, name)
        f.argtypes = args
        f.restype = ret
    return lib


COLS = (
    "s vapor_g_s mean_C mean_RH mean_g_kg peak_C peak_RH glass_C glass_g film_g gross_condensed_g mist_g vapor_gain_g exhaust_net_g vapor_in_g water_residual_g energy_in_kJ exhaust_net_kJ external_kJ surface_kJ air_kJ energy_residual_J div_inf_s max_div_inf_s max_CFL volume_m3 cells steps sensible_W flow_m3_h out_speed_m_s"
).split()
FACES = ["-x", "+x", "-y", "+y", "-z", "+z"]


def compile_grid(cfg, boxes, hood=None):
    dx = cfg["dx_m"]
    lo = np.array(cfg["origin_m"], float)
    size = np.array(cfg["extent_m"], float)
    n = np.rint(size / dx).astype(np.int32)
    if not (
        0.04 <= dx <= 0.4
        and lo.shape == size.shape == (3,)
        and np.isfinite(lo).all()
        and np.all(n >= 4)
        and np.all(n <= 400)
        and np.prod(n) < 500000
        and np.allclose(n * dx, size)
    ):
        raise ValueError("Grid must cover the room exactly within the demo size limit")
    coords = [lo[i] + dx * (np.arange(n[i]) + 0.5) for i in range(3)]
    z, y, x = np.meshgrid(*coords[::-1], indexing="ij")
    pos = np.stack([x, y, z], axis=-1)
    solid = np.zeros(x.shape, dtype=bool)
    for box in boxes:
        b = np.asarray(box)
        if b.shape != (6,) or not np.all(b[:3] < b[3:]):
            raise ValueError("Malformed box")
        solid |= np.all((pos >= b[:3]) & (pos < b[3:]), axis=-1)
    components, num = label(~solid)
    if num < 1:
        raise ValueError("No air in room")
    largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
    sealed = int(np.sum((components != largest) & ~solid))
    solid |= components != largest
    tags = np.zeros(solid.shape + (6,), np.uint8)
    counts = {}
    for code, name in enumerate(["inlet", "exhaust", "window"], 1):
        if name == "exhaust" and hood is not None:
            spec = {
                "face": "+z",
                "rect": [hood[0], hood[1], hood[3], hood[4]],
                "plane": hood[2],
            }
        else:
            spec = cfg.get(name)
        if not spec:
            continue
        face = FACES.index(spec["face"])
        axis = face // 2
        u, v = [pos[..., a] for a in range(3) if a != axis]
        x0, y0, x1, y1 = spec["rect"]
        plane = spec.get("plane", lo[axis] + (face % 2) * size[axis])
        k = round((plane - lo[axis]) / dx) - (face % 2)
        select = (
            (~solid)
            & (np.abs(pos[..., axis] - (lo[axis] + (k + 0.5) * dx)) < dx / 3)
            & (u >= x0)
            & (u < x1)
            & (v >= y0)
            & (v < y1)
        )
        if not select.any() or tags[..., face][select].any():
            raise ValueError("Blocked or duplicate " + name)
        tags[..., face][select] = code
        counts[name] = int(select.sum())
    return dict(
        n=n,
        solid=solid,
        tags=tags,
        origin=lo,
        dx=dx,
        ports=counts,
        sealed=sealed,
        initial_rh=cfg["initial_rh"],
        outside_C=cfg["outside_C"],
    )


class Volume:
    ptr = None

    def __init__(self, grid):
        self.g = grid
        rh, ext = grid["initial_rh"], grid["outside_C"]
        if not (0 < rh < 1 and 0 <= ext <= 40):
            raise ValueError("Unsupported air initial condition")
        self.lib = native()
        self.ptr = self.lib.air_new(
            grid["dx"],
            rh,
            ext,
            26,
            0.05,
            grid["n"].ctypes.data,
            grid["solid"].ctypes.data,
            grid["tags"].ctypes.data,
        )
        if not self.ptr:
            raise RuntimeError(self.lib.air_error().decode())

    def close(self):
        if self.ptr:
            self.lib.air_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def _ptr(self):
        if not self.ptr:
            raise RuntimeError("Closed")
        return self.ptr

    def read(self):
        out = np.empty(len(COLS), dtype="d")
        self.lib.air_state(self._ptr(), out.ctypes.data)
        return dict(zip(COLS, out.tolist()))

    def fields(self):
        a = np.empty(self.g["solid"].shape + (7,), dtype="f")
        self.lib.air_read(self._ptr(), a.ctypes.data)
        return a

    def sample(self, p):
        a = (np.asarray(p) - self.g["origin"]) / self.g["dx"]
        if a.shape != (3,) or not np.all((a >= 0) & (a < self.g["n"])):
            raise ValueError("Probe outside domain")
        out = np.empty(7, dtype="f")
        self.lib.air_probe(self._ptr(), *map(int, a), out.ctypes.data)
        if not np.isfinite(out).all():
            raise ValueError("Probe in solid")
        return out.astype(float)

    def kernel(self, p, width_m=0.30):
        # Distribute into surrounding free cells using a normalized box kernel.
        g = self.g
        center = (np.asarray(p) - g["origin"]) / g["dx"]
        if not np.all((center >= 0) & (center < g["n"])):
            raise ValueError("Emitter outside room")
        if not np.isfinite(width_m) or width_m <= 0:
            raise ValueError("Positive kernel width required")
        r = 0.5 * width_m / g["dx"]
        a = np.maximum(0, np.floor(center - r)).astype(int)
        b = np.minimum(g["n"], np.ceil(center + r)).astype(int)
        ids = np.indices(tuple(b - a)).reshape(3, -1).T + a
        ids = ids[~g["solid"][tuple(ids.T[::-1])]]
        mass = np.prod(
            np.maximum(
                0, np.minimum(ids + 1, center + r) - np.maximum(ids, center - r)
            ),
            axis=1,
        )
        if mass.sum() < 1e-6:
            raise ValueError("Emitter fully obstructed")
        return np.column_stack((ids, mass / mass.sum()))

    def advance(self, dt, fan, fluxes):
        rows = []
        for kernel, watts, kg_s in fluxes:
            rows.append(
                np.column_stack(
                    (kernel[:, :3], kernel[:, 3] * watts, kernel[:, 3] * kg_s)
                )
            )
        f = np.ascontiguousarray(
            np.concatenate(rows) if rows else np.empty((0, 5)), dtype="d"
        )
        if f.ndim != 2 or f.shape[1] != 5:
            raise ValueError("Invalid flux array")
        if self.lib.air_step(self._ptr(), dt, fan / 3600, f.ctypes.data, len(f)):
            raise RuntimeError(self.lib.air_error().decode())

    def smoke_sources(self, fluxes):
        # Components are normalized kernels and kg/s.
        rows = [np.column_stack((k[:, :3], k[:, 3] * q)) for k, q in fluxes]
        a = np.ascontiguousarray(
            np.concatenate(rows) if rows else np.empty((0, 4)), dtype="d"
        )
        if a.ndim != 2 or a.shape[1] != 4:
            raise ValueError("Aerosol source shape")
        if self.lib.air_smoke(self._ptr(), a.ctypes.data, len(a)):
            raise RuntimeError(self.lib.air_error().decode())

    def aerosol(self, volume=False):
        m = np.empty(3, dtype="d")
        a = np.empty(self.g["solid"].shape, dtype="f") if volume else None
        self.lib.air_aerosol(
            self._ptr(), m.ctypes.data, a.ctypes.data if volume else None
        )
        if volume:
            return a  # mg per m^3
        return dict(
            zip(("emitted_mg", "extracted_mg", "suspended_mg"), (m * 1e6).tolist())
        )
