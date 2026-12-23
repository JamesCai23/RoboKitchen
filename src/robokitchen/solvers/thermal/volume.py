"""Conservative six-face heat and moisture transfer on occupied cubic cells.

Units: m, kg, s, W, J and degrees C. Incoming power is already integrated
over the external faces of each cell. No convection, radiation or contact is
added here. Water and sensible enthalpy use the same datum as cooking.thermo.
"""

import math

import numpy as np

from .thermo import CP, LV, REF

# Match the nominal 3.05 mm transport path in the 10 mm, three-zone Cut.
PORE_LENGTH = 0.00305
BOIL = 100.0
AIR_M_S = 0.012
MAX_DT = 0.05
_KEYS = ("water", "solid_cp", "k", "pore_rate", "soft", "brown", "char", "contact")


def _cells(values, n, name):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite array of length {n}")
    return a


def _edges(ijk):
    """Sparse lexicographic lookup. Never allocate the bounding volume."""
    n = len(ijk)
    # Pad by one lattice unit so +1 cannot wrap into the next row.
    lower = ijk.min(axis=0)
    shape = [int(b) - int(a) + 2 for a, b in zip(lower, ijk.max(axis=0))]
    if math.prod(shape) > np.iinfo(np.intp).max:
        raise ValueError("Voxel index span too large to encode")
    code = np.ravel_multi_index((ijk - lower).T, shape)
    order = np.argsort(code)
    keys = code[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Duplicate voxel index")
    pairs = []
    for stride in (shape[1] * shape[2], shape[2], 1):
        target = code + stride
        pos = np.minimum(np.searchsorted(keys, target), n - 1)
        i = np.flatnonzero(keys[pos] == target)
        pairs.append((i, order[pos[i]]))
    return tuple(np.concatenate(parts) for parts in zip(*pairs))


def _harmonic(a, b):
    den = a + b
    return np.divide(2 * a * b, den, out=np.zeros_like(den), where=den > 0)


class Volume:
    """Voxel order never changes. Disconnected components do not exchange heat."""

    def __init__(self, ijk, pitch, mass_kg, params, initial_C=22.0):
        xyz = np.asarray(ijk)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or len(xyz) == 0
            or not np.issubdtype(xyz.dtype, np.integer)
        ):
            raise ValueError("Expected a nonempty integer array with shape (N,3)")
        if not np.isfinite(pitch) or pitch <= 0:
            raise ValueError("pitch must be a positive distance in metres")
        self.ijk = xyz.astype(np.int64, copy=True)
        self.pitch = float(pitch)
        n = self.n = len(xyz)
        mass = _cells(mass_kg, n, "mass_kg")
        if np.min(mass) <= 0:
            raise ValueError("Only occupied cells of positive mass are allowed")
        self.p = p = {k: _cells(params[k], n, k).copy() for k in _KEYS}
        if (
            any(a.min() < 0.0 for a in p.values())
            or p["water"].max() >= 1.0
            or p["solid_cp"].min() <= 0
        ):
            raise ValueError(
                "Expected nonnegative coefficients, water < 1 and solid_cp > 0"
            )
        self.dry = mass * (1.0 - p["water"])
        self.water0 = mass * p["water"]
        self.water = self.water0.copy()
        self._inv_water = np.divide(
            1.0, self.water0, out=np.zeros(n), where=self.water0 > 0.0
        )
        self._solid = self.dry * p["solid_cp"]
        self.T = np.broadcast_to(np.asarray(initial_C, float), (n,)).copy()
        self._check_temperature(self.T)
        self.H = self.capacity_J_K * (self.T - REF)
        self.soft = np.zeros(n)
        self.brown = np.zeros(n)
        self.char = np.zeros(n)
        self.evaporated = 0.0
        i, j = self.i, self.j = _edges(self.ijk)
        degree = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
        self.exposed_m2 = (6 - degree) * pitch**2
        self._surface = np.flatnonzero(degree < 6)
        self._G = pitch * _harmonic(p["k"][i], p["k"][j])
        self._sum_G = self._row_sum(self._G)
        # Water migrates down a saturation gradient, carrying donor enthalpy.
        mobility = self.water0 * p["pore_rate"] * (PORE_LENGTH / pitch) ** 2
        self._M = _harmonic(mobility[i], mobility[j])
        self._row_rate = self._row_sum(self._M) * self._inv_water
        # Reserve an external feedback allowance for a single pan-contact face
        # and ambient losses. These affect the step limit only, not the energy.
        self._boundary_G = (
            p["contact"] * pitch**2 * (degree < 6) + 25.0 * self.exposed_m2
        )

    def sever(self, broken):
        """Permanently remove bonds from both heat and water transport.

        Each lost shared face creates two exposed cell faces. The contents of
        the cells stay in place. Recompute the explicit stability bound too.
        """
        broken = np.asarray(broken)
        if broken.shape != self.i.shape or broken.dtype.kind != "b":
            raise ValueError("Expected a boolean per live tissue bond")
        if not broken.any():
            return
        keep = ~broken
        self.i, self.j = self.i[keep], self.j[keep]
        self._G, self._M = self._G[keep], self._M[keep]
        self._sum_G = self._row_sum(self._G)
        self._row_rate = self._row_sum(self._M) * self._inv_water
        degree = self._row_sum(np.ones(len(self.i)))
        self.exposed_m2 = (6 - degree) * self.pitch**2
        self._surface = np.flatnonzero(degree < 6)
        self._boundary_G = (
            self.p["contact"] * self.pitch**2 * (degree < 6) + 25.0 * self.exposed_m2
        )

    def fragment(self, mask):
        """Copy a component without re-normalizing or healing older cracks."""
        mask = np.asarray(mask)
        if mask.shape != (self.n,) or mask.dtype.kind != "b" or not mask.any():
            raise ValueError("Expected nonempty component")
        if np.any(mask[self.i] != mask[self.j]):
            raise ValueError("Cannot detach across a live bond")
        child = Volume(
            self.ijk[mask],
            self.pitch,
            (self.water0 + self.dry)[mask],
            {k: v[mask] for k, v in self.p.items()},
        )
        for key in (
            "H",
            "T",
            "water",
            "soft",
            "brown",
            "char",
            "dry",
            "water0",
            "_solid",
            "_inv_water",
        ):
            getattr(child, key)[:] = getattr(self, key)[mask]
        # Edge orientation always follows the positive lattice axis.
        parent_ids = np.flatnonzero(mask)
        codes = self.i * self.n + self.j
        child.sever(~np.isin(parent_ids[child.i] * self.n + parent_ids[child.j], codes))
        child.evaporated = (
            float(np.sum(child.water0) / max(self.water0.sum(), 1e-25))
            * self.evaporated
        )
        return child

    def _row_sum(self, values):
        return np.bincount(self.i, values, self.n) + np.bincount(self.j, values, self.n)

    def _net(self, flux):
        return np.bincount(self.j, flux, self.n) - np.bincount(self.i, flux, self.n)

    def _check_temperature(self, t):
        bad = ~np.isfinite(t) | (t < -10.0) | (t > 600.0)
        if bad.any():
            idx = int(bad.argmax())
            raise FloatingPointError(
                f"Temperature {t[idx]} C at voxel {idx} {self.ijk[idx].tolist()}. "
                "Check W per voxel, cell mass and external time step."
            )

    @property
    def capacity_J_K(self):
        return self._solid + self.water * CP

    @property
    def stable_dt(self):
        """Current conservative external timestep in seconds, capped at 50 ms."""
        # Edge moisture correction uses min(wet_i, wet_j). Therefore this
        # local multiplier bounds each row from above, even across materials.
        factor = 0.31 + 0.69 * (self.water * self._inv_water)
        rate = (self._sum_G * factor + self._boundary_G) / self.capacity_J_K
        fastest = float(np.max(rate + self._row_rate))
        if not math.isfinite(fastest):
            raise FloatingPointError("Nonfinite heat or water transfer rate")
        return 0.75 / max(0.75 / MAX_DT, fastest)

    def stored(self):
        return float(self.H.sum())

    def step(self, dt, power_W, humidity=0.0082, air_area_m2=None):
        """Advance by dt seconds. Return total water evaporated in kg, not kg/s.

        Power and humidity are held throughout this call. With temperature-
        dependent external power, recompute at each stable_dt or sooner.
        """
        if (
            not np.isfinite(dt)
            or dt <= 0.0
            or not np.isfinite(humidity)
            or humidity < 0.0
        ):
            raise ValueError("Expected positive dt and a nonnegative humidity ratio")
        power = _cells(power_W, self.n, "power_W")
        area = self.exposed_m2
        if air_area_m2 is not None:
            area = _cells(air_area_m2, self.n, "air_area_m2")
            tol = self.pitch**2 * 1.0e-6
            if np.any(area < -tol) or np.any(area > self.exposed_m2 + tol):
                raise ValueError("Air-exposed area exceeds voxel exterior")
            area = np.clip(area, 0.0, self.exposed_m2)
        pv = 101325.0 * humidity / (0.621945 + humidity)
        wet_area = area[self._surface]
        remaining = float(dt)
        evaporated = 0.0
        while remaining > 0.0:
            h = min(remaining, self.stable_dt)
            if remaining - h == remaining:
                raise FloatingPointError(
                    "Time step underflow. Check voxel mass and pitch."
                )
            evaporated += self._advance(h, power, pv, wet_area)
            remaining -= h
        return evaporated

    def _advance(self, h, power, pv, area):
        i, j = self.i, self.j
        wet = self.water * self._inv_water
        wi, wj = wet[i], wet[j]
        ti, tj = self.T[i], self.T[j]
        dm = self._M * (wi - wj) * h
        heat = self._G * (0.31 + 0.69 * np.minimum(wi, wj)) * (ti - tj) * h
        heat += dm * CP * (np.where(dm > 0.0, ti, tj) - REF)
        water = self.water + self._net(dm)
        H = self.H + self._net(heat) + h * power
        if not np.isfinite(water).all() or water.min() < 0.0:
            raise FloatingPointError(
                "Water transport produced a negative or nonfinite mass"
            )
        cap = self._solid + CP * water
        # Surface vapour transfer is limited to air-facing area. Any cell that
        # boils vents through connected pores without a separate gas inventory.
        f = self._surface
        ts = np.clip(REF + H[f] / cap[f], 0.0, BOIL)
        ps = 610.94 * np.exp(17.625 * ts / (ts + 243.04))
        vapour = (
            h
            * AIR_M_S
            * area
            * np.maximum(ps - pv, 0.0)
            / (461.5 * (ts + 273.15))
            * (water[f] * self._inv_water[f])
        )
        energy_limit = np.maximum(H[f] + cap[f] * REF, 0.0) / (LV + CP * REF)
        boil = np.maximum(H - (BOIL - REF) * cap, 0.0) / (LV - (BOIL - REF) * CP)
        boil[f] = np.maximum(boil[f], np.minimum(vapour, energy_limit))
        lost = np.minimum(water, boil)
        water -= lost
        H -= lost * LV
        t = REF + H / (self._solid + CP * water)
        self._check_temperature(t)
        self.T[:] = t
        self.H[:] = H
        self.water[:] = water
        evaporated = float(lost.sum())
        self.evaporated += evaporated
        self._react(h)
        return evaporated

    def _react(self, h):
        # Exponential updates remain in [0,1] even under very fast kinetics.
        t = self.T
        maximum = float(t.max())
        if maximum <= 52.0:
            return
        wet = np.clip(self.water * self._inv_water, 0.0, 1.0)
        rate = (
            self.p["soft"]
            * np.clip((t - 52.0) / 40.0, 0.0, 2.0) ** 2
            * (0.25 + 0.75 * wet)
        )
        self.soft += (1.0 - self.soft) * -np.expm1(-h * rate)
        if maximum <= 106.0:
            return
        rate = (
            self.p["brown"]
            * np.clip((t - 106.0) / 49.0, 0.0, 2.7) ** 1.55
            * (1.0 - wet) ** 1.35
        )
        self.brown += (1.0 - self.brown) * -np.expm1(-h * rate)
        if maximum > 177.0:
            rate = (
                self.p["char"]
                * np.clip((t - 177.0) / 44.0, 0.0, 3.5) ** 1.65
                * (1.0 - wet) ** 2
            )
            self.char += (1.0 - self.char) * -np.expm1(-h * rate * self.brown)
