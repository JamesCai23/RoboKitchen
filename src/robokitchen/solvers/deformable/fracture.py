"""A force-limited cohesive cutting front in the food material frame.

A finite straight edge sweeps a plane. The actuator supplies normal effort
and available travel. The admissible advance is limited by the material.
No tool names or recipe times enter the constitutive law.
"""

from dataclasses import dataclass

import numpy as np

from robokitchen.materials.food import food


def unit(axis):
    a = np.asarray(axis, float)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1.0e-9:
        raise ValueError("Invalid axis")
    return a / np.linalg.norm(a)


@dataclass(frozen=True)
class Edge:
    point: tuple
    normal: tuple
    up: tuple
    width_m: float
    length_m: float

    def basis(self):
        n = unit(self.normal)
        z = unit(self.up)
        if abs(n @ z) > 1e-5:
            raise ValueError("Blade feed must lie in the cutting plane")
        if not 0 < self.width_m <= 0.05 or not 0 < self.length_m <= 2:
            raise ValueError("Invalid blade dimensions")
        o = np.asarray(self.point, float)
        if o.shape != (3,) or not np.isfinite(o).all():
            raise ValueError("Invalid edge centre")
        return o, n, z, unit(np.cross(z, n))


class Front:
    """One irreversible stroke. Pulling back or dwelling does no new work."""

    def __init__(self, body, edge):
        self.body, self.edge = body, edge
        self.o, self.n, self.up, self.axis = edge.basis()
        self.record = food(body.kind)
        self.complete = False
        self.heat_J = self.work_J = self.damage_J = self.resistance_N = self.force_N = (
            0.0
        )
        self.travel = self.fraction = self.elapsed = 0.0
        self.cut_sites = 0
        self.rejected = None
        self.parts = None
        self._prepare()

    def _prepare(self):
        if self.body.retired:
            raise RuntimeError("Detached parent")
        b = self.body
        self.side = ((b.xyz - self.o) @ self.n) >= 0
        v = b.v
        if not self.side.any() or self.side.all():
            self.rejected = "miss"
            return
        if (
            min(float((v.water + v.dry)[s].sum()) for s in (self.side, ~self.side))
            < self.record.minimum_kg
        ):
            self.rejected = "undersize"
            return
        distance = float(self.o @ self.n)
        parts = b.mesh.split_by_plane(self.n, distance)
        if any(piece.volume() <= 0 or len(piece.decompose()) != 1 for piece in parts):
            self.rejected = "nonbinary"
            return
        a = parts[0].to_mesh64()
        xyz = a.vert_properties[:, :3]
        faces = a.tri_verts.astype(int)
        triangles = xyz[
            faces[np.all(np.abs(xyz @ self.n - distance)[faces] < 1.0e-7, axis=1)]
        ]
        if not len(triangles):
            self.rejected = "miss"
            return
        self.area = (
            0.5
            * np.linalg.norm(
                np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                ),
                axis=1,
            ).sum()
        )
        cross_section = triangles.reshape(-1, 3) - self.o
        along = cross_section @ self.axis
        if abs(along).max() > self.edge.length_m / 2:
            self.rejected = "edge_too_short"
            return
        self.height = (b.xyz - self.o) @ self.up
        self.top = float((cross_section @ self.up).max())
        self.bottom = float((cross_section @ self.up).min())
        self.depth = self.top - self.bottom
        self.span = float(np.ptp(along))
        self.line_mid = float((along.max() + along.min()) * 0.5)
        self.parts = parts
        if self.depth <= 0 or self.area <= 0:
            raise ValueError("Degenerate cut")
        # Use the full cross-sectional area for the surface energy. Weights
        # account for different tissue types around the proposed plane.
        mask = self.side[v.i] != self.side[v.j]
        self.path = np.unique(np.r_[v.i[mask], v.j[mask]])
        if not len(self.path):
            self.rejected = "no_bonds"

    @property
    def point(self):
        if self.rejected:
            return self.o.copy()
        return self.o + self.up * (self.top - self.travel) + self.axis * self.line_mid

    def advance(self, feed_m, load_N, dt, supported):
        """feed_m is absolute travel from first contact, including prior travel."""
        if not np.isfinite([feed_m, load_N, dt]).all() or dt <= 0 or load_N < 0:
            raise ValueError("Invalid feed, effort or clock")
        if self.complete or self.body.retired:
            raise RuntimeError("Consumed fracture front")
        self.force_N = 0.0
        if self.rejected or not supported or feed_m <= self.travel or not load_N:
            return
        b = self.body
        v = b.v
        path = self.path
        # Cohesion and bearing strength drop with thermal softening. The
        # extra work to displace a wide edge is dissipated, not fracture work.
        modulus = b.patch.modulus(v)[path]
        ratio = np.sqrt(modulus / 8.0e5)
        g = self.record.fracture_J_m2 * float(np.mean(ratio))
        cohesive = g * self.area / self.depth
        bearing = 0.11 * modulus.mean() * self.span * self.edge.width_m
        self.resistance_N = float(cohesive + bearing)
        self.force_N = float(min(load_N, self.resistance_N))
        self.elapsed += dt
        if load_N < self.resistance_N:
            return
        # A rate cap prevents a single controller teleport cutting a whole sample.
        delta = min(0.060 * dt, feed_m - self.travel, self.depth - self.travel)
        self.travel += delta
        self.work_J += self.force_N * delta
        self.damage_J += cohesive * delta
        # Half the ploughing loss enters the food at the advancing edge.
        # The remainder leaves with the actuator. Keep it out of fracture energy.
        heat = 0.5 * bearing * delta
        self.heat_J += heat
        dist = self.height[path] - (self.top - self.travel)
        region = np.exp(-0.5 * (dist / v.pitch) ** 2)
        v.H[path] += heat * region / region.sum()
        v.T[path] = 22.0 + v.H[path] / v.capacity_J_K[path]
        self.fraction = self.travel / self.depth
        front = self.top - self.travel
        crosses = self.side[v.i] != self.side[v.j]
        broken = crosses & (((self.height[v.i] + self.height[v.j]) * 0.5) >= front)
        if self.fraction >= 1.0 - 1.0e-9:
            broken = crosses
            self.complete = True
        self.cut_sites += int(broken.sum())
        if broken.any():
            v.sever(broken)
            b.patch.rewire(v)
        if self.complete:
            self.children = tuple(
                b.child(mask, mesh)
                for mask, mesh in zip((self.side, ~self.side), self.parts)
            )
            b.retired = True
            return self.children
