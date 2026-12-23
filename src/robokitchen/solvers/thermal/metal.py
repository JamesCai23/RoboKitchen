"""Metal conduction and geometry in pan coordinates."""

import math

import numpy as np

from .thermo import REF, radiation


class Pan:
    """Cell centres in pan material coordinates. Edges exchange equal and opposite heat."""

    def __init__(self, spec, profile, n=19):
        self.spec = spec
        r = spec["radius_m"]
        h = self.h = 2 * r / n
        y, x = np.mgrid[:n, :n] * h + h * 0.5 - r
        r0 = np.hypot(x, y)
        valid = r0 < r
        ix = np.full((n, n), -1)
        ix[valid] = np.arange(valid.sum())
        u, v = ix[:, :-1], ix[:, 1:]
        edges = []
        for a, b in [(u, v), (ix[:-1], ix[1:])]:
            mask = (a >= 0) & (b >= 0)
            edges.append(np.stack([a[mask], b[mask]], axis=-1))
        self.i, self.j = np.concatenate(edges).T
        self.z = profile(r0[valid])
        self.xyz = np.stack([x[valid], y[valid], self.z], axis=1)
        self.base_z = self.z - spec["thickness_m"]
        dz = (
            profile(np.minimum(r0[valid] + h * 0.48, r))
            - profile(np.maximum(r0[valid] - h * 0.48, 0))
        ) / (0.96 * h)
        self.area = h * h * np.sqrt(1 + dz * dz)
        self.cap = (
            spec["mass_kg"] * spec["heat_capacity_JkgK"] * self.area / self.area.sum()
        )
        self.G = (
            spec["conductivity_WmK"]
            * spec["thickness_m"]
            * h
            / np.hypot(h, self.z[self.i] - self.z[self.j])
        )
        self.T = np.full_like(self.z, REF, dtype=float)
        self.power = np.zeros_like(self.T)
        self.size = n
        self.valid = valid
        self.inner = r0[valid] <= spec["base_radius_m"]
        self.maxdt = 0.78 * np.min(
            self.cap
            / np.maximum(
                np.bincount(self.i, self.G, len(self.T))
                + np.bincount(self.j, self.G, len(self.T)),
                1.0e-8,
            )
        )

    def stored(self):
        return float(self.cap @ (self.T - REF))

    def flame_map(self, sites, pose, transfer):
        p, R = pose
        # The annular source is normalized on an infinite horizontal plane.
        # Missing footprint, tilt, obstructions and extra standoff reduce capture.
        local = (sites - np.asarray(p)) @ R
        dxy = self.xyz[None, :, :2] - local[:, None, :2]
        dist = np.hypot(dxy[:, :, 0], dxy[:, :, 1])
        height = (self.base_z[None, :] - local[:, 2:3]) * R[2, 2] + dxy @ R[2, :2]
        radius, sigma = 0.068, 0.029
        annulus = (
            np.exp(-0.5 * ((dist - radius) / sigma) ** 2)
            * self.h**2
            / (2 * math.pi * radius * sigma * math.sqrt(2 * math.pi))
        )
        coupling = np.where(
            height >= -0.002,
            np.clip(1.0 - np.maximum(height - 0.027, 0) / 0.082, 0, 1),
            0,
        )
        weights = annulus * coupling * max(0.0, float(R[2, 2])) ** 2
        return transfer * weights / np.maximum(weights.sum(axis=1, keepdims=True), 1.0)

    def face_patch(self, pan_pose, food_pose, slice_spec, force_N):
        """Return material face, cell overlap weights and effective contact fraction."""
        p, R = pan_pose
        c, Q = food_pose
        center = R.T @ (c - p)
        normal = R.T @ Q[:, 2]
        face = 0 if normal[2] >= 0 else 2
        patch = center + normal * ((face - 1) * 0.5 * slice_spec["thickness_m"])
        r = slice_spec["radius_m"]
        delta = self.xyz - patch
        z = delta @ normal
        d2 = np.maximum(0, np.einsum("ij,ij->i", delta, delta) - z * z)
        w = np.clip(0.5 + (r - np.sqrt(d2)) / self.h, 0, 1) * np.clip(
            1 - (np.abs(z) - 0.00085) / 0.0029, 0, 1
        )
        total = w.sum()
        if total < 1e-10 or force_N <= 0:
            return face, None, 0.0
        area_ratio = min(1.0, total * self.h**2 / (np.pi * r * r))
        load = force_N / (slice_spec["mass_kg"] * 9.81)
        return face, w / total, area_ratio * min(1.12, load**0.22) * abs(normal[2]) ** 2

    def advance(self, dt, room):
        steps = max(1, math.ceil(dt / self.maxdt))
        loss = 0.0
        for _ in range(steps):
            flux = self.G * (self.T[self.j] - self.T[self.i])
            net = np.bincount(self.i, flux, len(self.T)) - np.bincount(
                self.j, flux, len(self.T)
            )
            q = (
                2
                * self.area
                * (
                    9.5 * (self.T - room)
                    + self.spec["emissivity"] * radiation(self.T, room)
                )
            )
            loss += float(q.sum()) / steps
            self.T += (net + self.power - q) * (dt / steps) / self.cap
        return loss
