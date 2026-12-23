"""Reduced, body-local Kelvin-Voigt response on a tissue graph (SI).

The nodes are material samples, not rigid-body centres. Tangential continuity
is approximated by one implicit neighbour sweep. Valid for small strains.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


class PatchField:
    def __init__(self, xyz, mass, owner, volume, law):
        self.xyz = np.array(xyz, float)
        self.owner = np.asarray(owner, int)
        self.mass = np.asarray(mass, float)
        self.law = law
        self.pitch = volume.pitch
        self.u = np.zeros_like(xyz, dtype=float)
        self.strain = np.zeros(len(xyz))
        self.n = len(xyz)
        self.count = np.bincount(self.owner)
        self.weight = self.mass / np.bincount(self.owner, self.mass)[self.owner]
        self.ids = np.argsort(self.owner, kind="stable")
        self.start = self.count.cumsum() - self.count
        if (
            self.xyz.shape != (self.n, 3)
            or np.any(self.count == 0)
            or self.mass.shape != (self.n,)
        ):
            raise ValueError("Invalid patch binding")
        self.rewire(volume)

    def rewire(self, volume):
        i, j = volume.i, volume.j
        if np.any(self.owner[i] != self.owner[j]):
            raise ValueError("A mechanical bond crosses independent bodies")
        rows, cols = np.r_[i, j], np.r_[j, i]
        self.bonds = csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(self.n, self.n)
        )
        self.degree = np.asarray(self.bonds.sum(axis=1)).ravel()
        self.surface = volume.exposed_m2 > 0
        self.boundary = np.flatnonzero(self.surface)

    def modulus(self, v):
        # Reversible heating and irreversible softening are distinct effects.
        p = self.law
        return (
            p["E_MPa"]
            * 1e6
            * np.exp(-p["soft_gain"] * v.soft - 0.003 * np.clip(v.T - 22, 0, 100))
            * (1 + 0.5 * v.char)
        )

    def step(self, v, dt, ids, points, loads):
        """Loads in N and contact locations in m in each owner's local basis."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid mechanics timestep")
        ids = np.asarray(ids, int)
        target = np.zeros_like(self.u)
        h = self.pitch
        if len(ids):
            points, loads = np.asarray(points), np.asarray(loads)
            if (
                points.shape != (len(ids), 3)
                or loads.shape != points.shape
                or np.any(ids < 0)
                or np.any(ids >= len(self.count))
                or not np.isfinite(points).all()
                or not np.isfinite(loads).all()
            ):
                raise ValueError("Bad contact patch")
            if len(self.count) == 1:
                # A single dense specimen shares one contact domain. Interior
                # cells have identically zero traction. Do not tile them once
                # per pressure sample. Rewire updates this list for new faces.
                skin = self.boundary
                d2 = cdist(points, self.xyz[skin] + self.u[skin], "sqeuclidean")
                kernel = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (1.1 * h * h))
                kernel /= kernel.sum(axis=1, keepdims=True)
                target[skin] = kernel.T @ loads
            else:
                count = self.count[ids]
                off = np.arange(count.max())
                cells = self.ids[
                    self.start[ids, None] + np.minimum(off, count[:, None] - 1)
                ]
                d = self.xyz[cells] + self.u[cells] - points[:, None]
                d2 = np.einsum("ijk,ijk->ij", d, d)
                valid = (off < count[:, None]) & self.surface[cells]
                d2[~valid] = np.inf
                # One patch per contact. Normalization preserves the applied force.
                kernel = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (1.1 * h * h))
                kernel /= kernel.sum(axis=1, keepdims=True)
                np.add.at(target, cells, kernel[:, :, None] * loads[:, None])
        E = self.modulus(v)
        target *= (2 * h / (h * h * E))[:, None]
        # Coupled viscoelastic foundation, compliance decreases at dry surfaces.
        p = self.law
        loss = np.clip(1 - v.water / v.water0, 0, 1)
        target -= self.xyz * (p["dry_contract"] * loss)[:, None]
        dtau = p["tau_s"] / dt
        lateral = p["nu"] / (1.0 - p["nu"])
        new = (
            target + dtau[:, None] * self.u + lateral[:, None] * (self.bonds @ self.u)
        ) / (1 + dtau + lateral * self.degree)[:, None]
        # Rigid translation belongs to the physics solver.
        for j in range(3):
            new[:, j] -= np.bincount(self.owner, new[:, j] * self.weight)[self.owner]
        mag = np.sqrt(np.einsum("ij,ij->i", new, new))
        ratio = np.maximum(1.0, mag / (0.45 * h))
        peak = np.ones(len(self.count))
        np.maximum.at(peak, self.owner, ratio)
        self.u[:] = new / peak[self.owner, None]
        self.strain[:] = mag / peak[self.owner] / (2 * h)
        return self.u
