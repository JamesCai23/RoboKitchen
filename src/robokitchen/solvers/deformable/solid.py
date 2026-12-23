"""Finite-strain implicit mechanics on a regular material lattice.

Lengths are mm within the solver, modulus MPa, time seconds, mass kg.
At the adapter boundary 1 mJ = 1 N mm. No dependence on the cooking clock.
"""

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from robokitchen.solvers.native import library


@lru_cache(maxsize=1)
def kernel():
    file = library("food_fem")
    fn = ct.CDLL(str(file)).elastic
    d = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [ct.c_int, ct.c_double, i, d, d, d, ct.c_double, d, d]
    fn.restype = ct.c_double
    return fn


def lattice(ijk, xyz, pitch):
    """Merge coincident voxel corners in a consistent local frame."""
    indices = np.asarray(ijk)
    centres = np.asarray(xyz, dtype=float)
    if (
        indices.shape != centres.shape
        or indices.ndim != 2
        or indices.shape[1] != 3
        or not len(indices)
        or not np.issubdtype(indices.dtype, np.integer)
        or not np.isfinite(pitch)
        or pitch <= 0
        or not np.isfinite(centres).all()
        or len(np.unique(indices, axis=0)) != len(indices)
    ):
        raise ValueError("Expected a nonempty regular lattice without duplicate cells")
    origin = centres - indices * pitch
    if not np.allclose(origin, origin[0], atol=1.0e-10, rtol=0):
        raise ValueError("Cell centres are not registered to lattice indices")
    corners = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    keys, cells = np.unique(
        (indices[:, None, :] + corners).reshape(-1, 3), axis=0, return_inverse=True
    )
    return origin[0] + (keys - 0.5) * pitch, np.ascontiguousarray(
        cells.reshape(-1, 8), dtype=np.int32
    )


def coefficients(young, poisson, shrink, relax_s):
    E, nu, s, tau = map(
        np.asarray, np.broadcast_arrays(young, poisson, shrink, relax_s)
    )
    mu = E / (2 * (1 + nu))
    if (
        not np.isfinite([E, nu, s, tau]).all()
        or np.any(E <= 0)
        or np.any((nu < 0) | (nu >= 0.49))
        or np.any((s <= 0) | (s > 1.1))
        or np.any(tau < 0)
    ):
        raise ValueError("Invalid elastic, shrinkage or relaxation properties")
    return np.column_stack((mu, 2 * mu * nu / (1 - 2 * nu), s, tau * E))


class Solid:
    def __init__(self, ijk, centres_mm, pitch_mm, mass_kg, material):
        self.rest, self.cells = lattice(ijk, centres_mm, pitch_mm)
        self.h = float(pitch_mm)
        self.n = len(self.cells)
        self.material = np.ascontiguousarray(material, dtype=float)
        mass = np.asarray(mass_kg, dtype=float)
        if (
            mass.shape != (self.n,)
            or not np.isfinite(mass).all()
            or np.any(mass <= 0)
            or self.material.shape != (self.n, 4)
            or not np.isfinite(self.material).all()
            or (self.material < 0).any()
            or (self.material[:, [0, 2]] == 0).any()
        ):
            raise ValueError(
                "One positive mass and one admissible material per cell required"
            )
        self.mass = np.bincount(self.cells.ravel(), np.repeat(mass / 8.0, 8))[:, None]
        self.weight = float(mass.sum() * 9.81)
        self.x = self.rest.copy()
        self.velocity = np.zeros_like(self.x)
        self.floor = self.rest[:, 2].min()
        self.bounds = np.full_like(self.rest, -np.inf)
        self.bounds[:, 2] = self.floor
        self._compute = kernel()
        self.support = np.zeros(len(self.rest))

    def energy(self, x, previous, dt):
        x = np.ascontiguousarray(x, dtype=float)
        prev = np.ascontiguousarray(previous, dtype=float)
        if x.shape != self.rest.shape or prev.shape != self.rest.shape or dt < 0:
            raise ValueError("Bad position buffer or time interval")
        grad = np.zeros_like(x)
        values = np.empty(4)
        obj = self._compute(
            self.n, self.h, self.cells, self.material, x, prev, float(dt), grad, values
        )
        return obj, grad, values

    def advance(
        self,
        dt,
        tool=None,
        *,
        friction=0.0,
        slip_mm=0.035,
        drag_s=60.0,
        tol=3e-5,
        maxiter=450,
    ):
        """dt=0 finds the resting shape. Later steps use backward Euler."""
        old = self.x
        if (
            not np.isfinite([dt, drag_s, friction, slip_mm]).all()
            or dt < 0
            or drag_s < 0
            or friction < 0
            or slip_mm <= 0
        ):
            raise ValueError("Invalid mechanical time step")
        predictor = old + dt * self.velocity
        inertia = self.mass / (1000.0 * dt**2) if dt else 0.0
        damping = self.mass * drag_s / (1000.0 * dt) if dt else 0.0
        gravity = self.mass[:, 0] * 9.81
        # Lag the normal reaction one step, then minimize a smooth Coulomb
        # potential in the tangent plane. Only previously supported nodes enter.
        ids = np.flatnonzero(self.support > 0) if dt and friction else []
        bound = friction * self.support[ids]

        def evaluate(flat, report=False):
            x = flat.reshape(old.shape)
            f, g, v = self.energy(x, old, dt)
            f += gravity @ (x[:, 2] - self.floor)
            g[:, 2] += gravity
            if dt:
                a = x - predictor
                b = x - old
                f += 0.5 * np.sum(inertia * a * a + damping * b * b)
                g += inertia * a + damping * b
            shear = 0.0
            if len(ids):
                slip = b[ids, :2]
                length = np.sqrt(np.einsum("ij,ij->i", slip, slip) + slip_mm**2)
                shear = bound @ (length - slip_mm)
                f += shear
                g[ids, :2] += slip * (bound / length)[:, None]
            push = penetration = 0.0
            if tool is not None:
                work, push, penetration = tool.contact(x, g, self.h)
                f += work
            if not report:
                return f, g.ravel()
            on_floor = x[:, 2] <= self.floor + 1.0e-8
            reaction = np.where(on_floor, np.maximum(g[:, 2], 0), 0.0)
            g[:, 2] -= reaction
            return reaction, {
                "friction_mJ": shear,
                "energy_mJ": v[0],
                "viscous_mJ": v[1],
                "min_J": v[2],
                "volume_mm3": v[3],
                "residual_N": float(np.max(np.abs(g))),
                "support_N": float(reaction.sum()),
                "tool_N": float(push),
                "penetration_mm": float(penetration),
                "floor_gap_mm": float(x[:, 2].min() - self.floor),
            }

        result = minimize(
            evaluate,
            old.ravel(),
            jac=True,
            method="L-BFGS-B",
            bounds=(self._bounds()),
            options={
                "ftol": 1e-13,
                "gtol": tol,
                "maxiter": maxiter,
                "maxcor": 9,
                "maxls": 30,
            },
        )
        reaction, data = evaluate(result.x, True)
        if (
            not np.isfinite(list(data.values())).all()
            or data["min_J"] < 0.25
            or data["residual_N"] > max(tol * 5, 2.0e-4)
            or data["floor_gap_mm"] < -1e-8
        ):
            raise RuntimeError(f"Rejected mechanical state {result.message} {data}")
        self.support = reaction
        self.x = result.x.reshape(old.shape).copy()
        self.velocity = (self.x - old) / dt if dt else np.zeros_like(old)
        return dict(data, iterations=result.nit)

    def _bounds(self):
        from scipy.optimize import Bounds

        return Bounds(self.bounds.ravel(), np.inf)
