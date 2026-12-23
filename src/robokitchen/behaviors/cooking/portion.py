"""A live material domain. Body poses are independent of the specimen frame."""

import numpy as np
from scipy.spatial import cKDTree

from robokitchen.solvers.deformable.patch import PatchField
from robokitchen.solvers.thermal.thermo import LV


class Portion:
    def __init__(self, kind, mesh, xyz, labels, law, volume, indices=None):
        self.kind = kind
        self.mesh = mesh
        self.xyz = xyz
        self.labels = labels
        self.v = volume
        self.law = law
        self.ids = np.arange(volume.n) if indices is None else indices
        self.patch = PatchField(
            xyz, volume.water0 + volume.dry, np.zeros(volume.n, int), volume, law
        )
        self.coat = np.zeros(volume.n)
        self.season = np.zeros((volume.n, 3))
        self.retired = False
        self._binding = None

    @property
    def cell_mass(self):
        return self.v.water + self.v.dry + self.coat + self.season.sum(axis=1)

    @property
    def mass(self):
        return float(self.cell_mass.sum())

    @property
    def centre(self):
        return np.average(self.xyz, weights=self.cell_mass, axis=0)

    def child(self, mask, mesh):
        child = Portion(
            self.kind,
            mesh,
            self.xyz[mask],
            self.labels[mask],
            {k: v[mask] for k, v in self.law.items()},
            self.v.fragment(mask),
            self.ids[mask],
        )
        child.patch.u[:] = self.patch.u[mask]
        child.patch.strain[:] = self.patch.strain[mask]
        child.coat[:] = self.coat[mask]
        child.season[:] = self.season[mask]
        return child

    def binding(self):
        if self._binding is None:
            # A boolean cap can be one polygon with all vertices on its rim.
            # Interior vertices are essential for showing the actual indentation.
            tri = self.mesh.refine_to_length(1.35 * self.v.pitch).to_mesh64()
            x = tri.vert_properties[:, :3].copy()
            dist, idx = cKDTree(self.xyz).query(x, min(4, len(self.xyz)))
            dist = dist.reshape(len(x), -1)
            idx = idx.reshape(len(x), -1)
            weights = 1 / (dist**2 + (0.2 * self.v.pitch) ** 2)
            self._binding = (
                x,
                tri.tri_verts.astype(np.int32),
                idx,
                weights / weights.sum(axis=1, keepdims=True),
            )
        return self._binding

    def surface(self):
        x, f, _, _ = self.binding()
        return x + self.displacement(), f

    def displacement(self):
        _, _, idx, w = self.binding()
        return np.einsum("ij,ijk->ik", w, self.patch.u[idx])

    def deform(self, dt, points, forces):
        if self.retired:
            raise RuntimeError("Detached parent")
        return self.patch.step(self.v, dt, np.zeros(len(points), int), points, forces)

    def inventory(self):
        v = self.v
        return np.r_[
            v.dry.sum(),
            v.water.sum(),
            v.H.sum(),
            self.coat.sum(),
            self.season.sum(axis=0),
        ]


class HotSurface:
    """Finite pan capacity. Return every watt entering a portion to the metal ledger."""

    def __init__(self, pan):
        self.pan = pan
        self.tree = cKDTree(pan.xyz[:, :2])
        self.out_J = self.vapour_kg = self.into_food_J = 0.0
        self.area_m2 = 0.0

    def exchange(self, body, pose, support_N, dt):
        if body.retired or not np.isfinite(support_N) or support_N < 0:
            raise ValueError("Invalid thermal contact")
        v, pan = body.v, self.pan
        x, Q = pose
        pos = x + (body.xyz + body.patch.u) @ Q.T
        h = v.pitch
        # Count only the lowermost exposed cells. Force gates direct conduction.
        near = (pos[:, 2] < 1.75 * h) & (v.exposed_m2 > 0)
        cells = np.flatnonzero(near)
        ids = self.tree.query(pos[near, :2])[1]
        # The rigid transform is referenced to the inner floor of the skillet.
        # A reaction on the bottom layer compresses tissue against the floor.
        # Enforce unilateral support: it cannot open an air gap by itself.
        floor = pan.z[ids] - pan.spec["thickness_m"]
        distance = pos[near, 2] - floor - 0.5 * h
        lift = body.patch.u[near] @ Q[2]
        compressed = np.maximum(0.0, lift)
        distance -= np.minimum(
            compressed, np.clip(0.45 * h - distance + lift, 0, 0.45 * h)
        )
        alpha = np.clip(1 - distance / (0.45 * h), 0, 1)
        # Measured support and deformed contact footprint, saturated at one face.
        weight = support_N / max(1.0e-9, 9.81 * body.mass)
        # A flat-looking voxel face has finite real contact area. Compression
        # closes the local asperities, up to the projected area of one face.
        coverage = 0.79 * weight**0.25
        alpha *= np.minimum(1.0, coverage * (1.0 + compressed / h))
        # Projected area already saturates on flat surfaces under high load.
        # Compression also shortens the thickness of the conducting layer.
        alpha *= np.linalg.norm(pos[near, :2], axis=1) <= pan.spec["radius_m"]
        area = h * h * alpha
        watts = (
            area
            * v.p["contact"][near]
            * (pan.T[ids] - v.T[near])
            / (1.0 - np.minimum(0.225, 0.5 * compressed / h))
        )
        self.area_m2 += float(area.sum())
        self.into_food_J += float(watts.sum()) * dt
        pan.T -= np.bincount(ids, watts, len(pan.T)) * dt / pan.cap
        exposed = v.exposed_m2.copy()
        exposed[cells] -= area
        loss = exposed * 11 * (v.T - 22.0)
        power = -loss
        power[cells] += watts
        vapor = v.step(dt, power, air_area_m2=exposed)
        self.vapour_kg += vapor
        self.out_J += float(loss.sum()) * dt + vapor * LV

    def advance(self, dt, contacts):
        self.area_m2 = 0.0
        for body, pose, support in contacts:
            self.exchange(body, pose, support, dt)
        self.out_J += dt * self.pan.advance(dt, 22.0)
