"""CPU PhysX rigid batches. SI pan-local poses, quaternions wxyz at the boundary.

Use tensor readback, never infer contact from projected images. Collider geometry
is fixed during a run. The thermal solver owns local strain and the surface mesh.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from robokitchen.solvers.contact.batch import OUTSIDE, PAN, Batch, blade


class PhysX(Batch):
    name = "isaacsim"

    def __init__(self, spec, stage, geometry):
        from robokitchen.backends.isaacsim.physics import Solver

        super().__init__(spec)
        self.stage = geometry(stage, spec)
        self.sim = None
        try:
            self.sim = Solver(self.stage)
            self._views()
        except BaseException:
            self.close()
            raise

    def _views(self):
        paths = [f"/World/piece_{i}" for i in range(len(self.mass))]
        self.food = self.sim.view.create_rigid_body_view("/World/piece_*")
        self.tool = self.sim.body("turner")
        # The order of a wildcard view is backend-dependent.
        self.to_slot = np.asarray([paths.index(p) for p in self.food.prim_paths])
        self.to_body = np.argsort(self.to_slot)
        if not np.array_equal(self.to_slot[self.to_body], np.arange(len(paths))):
            raise RuntimeError("Incomplete food view")
        self.index = np.arange(len(paths), dtype=np.uint32)
        self.zero = np.array([0], np.uint32)
        self.m0 = self.food.get_masses().copy()
        self.inertia0 = self.food.get_inertias().copy()
        self.material = self.food.get_material_properties().copy()
        self.material[:, :, 2] = 0
        self.usd_mu = [
            tuple(
                self.stage.GetPrimAtPath(f"/World/FoodMaterial_{i}").GetAttribute(
                    "physics:" + key + "Friction"
                )
                for key in ("static", "dynamic")
            )
            for i in self.to_slot
        ]
        self.last_mu = np.full(len(paths), np.nan)
        self.mu_error = 0.0
        self.verified = 0
        self.off_pan_force = 0.0
        self.local_contact = False
        self.yield_on_contact = False
        self.relief = None
        self.withdrawals = 0
        self.witness = None
        self.patch = ([], [], [])
        self.substeps = 0
        self.gravity = self.food.get_disable_gravities().copy()
        self.gravity[:] = 1
        self.food.set_disable_gravities(self.gravity, self.index)
        self.tool.set_disable_gravities(
            np.ones_like(self.tool.get_disable_gravities()), self.zero
        )
        self.time = 0.0
        self.mass_error = 0.0
        self.friction_error = 0.0
        self.sensor = self.sim.view.create_rigid_contact_view(
            paths,
            [["/World/skillet", "/World/turner", *paths] for _ in paths],
            max_contact_data_count=2048,
        )
        self.rim = self.sim.view.create_rigid_contact_view(
            ["/World/turner"], [["/World/skillet"]], max_contact_data_count=128
        )
        if (self.sensor.sensor_count, self.sensor.filter_count) != (
            len(paths),
            2 + len(paths),
        ):
            raise RuntimeError("Mismatched contact filters")

    def place(self, ids, poses):
        indices = self.to_body[ids].astype(np.uint32)
        positions = self.food.get_transforms().copy()
        velocities = self.food.get_velocities().copy()
        positions[indices] = poses[:, [0, 1, 2, 4, 5, 6, 3]]
        velocities[indices] = 0.0
        self.gravity[indices] = 0
        self.food.set_transforms(positions, indices)
        self.food.set_velocities(velocities, indices)
        self.food.set_disable_gravities(self.gravity, indices)

    def resize(self, scale, mass, friction):
        # Fixed collision hulls. Only materials, mass and inertia can be updated
        # here without detaching the scene and losing the contact cache.
        self.scale = scale.copy()
        m = mass[self.to_slot, None].astype("f")
        self.food.set_masses(m, self.index)
        inertia = self.inertia0 * (m / self.m0)
        if self.local_contact:
            inertia *= self.moment_ratio[self.to_slot]
        self.food.set_inertias(inertia, self.index)
        requested = friction[self.to_slot, None]
        # Each shape is bound to the food's session-layer USD material.
        # Updating it directly avoids shared tensor material cache aliasing.
        mu = requested.astype("f")
        self.mu_error = max(self.mu_error, float(np.max(abs(mu - requested))))
        self.material[:, :, 0] = mu + 0.04
        self.material[:, :, 1] = mu
        for i in np.flatnonzero(self.last_mu != mu[:, 0]):
            static, dynamic = self.usd_mu[i]
            static.Set(float(self.material[i, 0, 0]))
            dynamic.Set(float(self.material[i, 0, 1]))
        self.last_mu[:] = mu[:, 0]
        self.sim.sim.flush_changes()
        self.mass_error = max(
            self.mass_error, float(np.max(np.abs(self.food.get_masses() - m)))
        )
        self.verified += 1
        actual = self.food.get_material_properties()
        valid = (
            np.arange(actual.shape[1])[None, :]
            < np.where(self.spec.half[self.to_slot], 1, 2)[:, None]
        )
        delta = float(np.abs(actual - self.material)[valid].max())
        self.friction_error = max(self.friction_error, delta)
        if delta > 1.0e-5:
            raise RuntimeError(
                f"Material readback diverged by {delta} at t={self.time} expected {self.material[0]} actual {actual[0]}"
            )

    def _aim(self, pose):
        self.tool.set_transforms(
            pose[None, [0, 1, 2, 4, 5, 6, 3]].astype("f"), self.zero
        )
        self.tool.set_velocities(np.zeros((1, 6), "f"), self.zero)

    def _motor(self, goal, dt):
        current = self.tool.get_transforms()[0]
        rot = Rotation.from_quat(current[3:])
        omega = (
            Rotation.from_quat(goal[3:], scalar_first=True) * rot.inv()
        ).as_rotvec()
        omega = np.clip(omega * 75.0, -5.0, 5.0)
        v = np.clip(
            (goal[:3] - current[:3]) * 75.0, [-0.32, -0.32, -0.2], [0.32, 0.32, 0.50]
        )
        # PhysX commands COM linear velocity but targets the tool edge.
        v += np.cross(omega, rot.apply([0.15, 0, 0.054]))
        desired = np.r_[v, omega]
        if self.max_acceleration:
            cur = self.tool.get_velocities()[0]
            limit = (
                self.max_acceleration
                * dt
                * np.array([1, 1, 1, 1 / 0.15, 1 / 0.15, 1 / 0.15])
            )
            desired = cur + np.clip(desired - cur, -limit, limit)
        self.tool.set_velocities(desired.astype("f")[None], self.zero)

    def _peak(self, view, dt, rim):
        strength, points, _, dist, counts, start = view.get_contact_data(dt)
        used = counts > 0
        if not used.any():
            return
        length = counts[used].astype(int)
        off = start[used].astype(int)
        ix = np.repeat(off - np.cumsum(length) + length, length) + np.arange(
            length.sum()
        )
        if not rim and self.local_contact and self.gather:
            # Centroid over the contact manifold for each body pair.
            vals = np.abs(strength[ix, 0]).astype(float)
            base = np.cumsum(length) - length
            total = np.add.reduceat(vals, base)
            keep = total > 1.0e-5
            if keep.any():
                pair = np.argwhere(used)[keep]
                pts = (
                    np.add.reduceat(points[ix] * vals[:, None], base, axis=0)[keep]
                    / total[keep, None]
                )
                self._contacts = (pair, pts)
        j = int(dist[ix].argmin())
        k = ix[j]
        depth = -float(dist[k, 0])
        if rim:
            self.pan_overlap = max(self.pan_overlap, depth)
            if self.pan_overlap > self.clearance_peak:
                self.clearance_peak = self.pan_overlap
                self.pan_pair = {
                    "time_s": self.time,
                    "point_m": points[k].tolist(),
                    "overlap_mm": depth * 1000,
                    "part": "turner",
                }
        else:
            self.pen = max(self.pen, depth)
            if self.pen > self.worst:
                self.worst = self.pen
                a, b = np.argwhere(used)[
                    np.searchsorted(np.cumsum(length), j, side="right")
                ]
                other = ("pan", "blade")[b] if b < 2 else f"food_{b - 2}"
                if self.local_contact:
                    self.witness = dict(
                        poses=self.food.get_transforms()[self.to_body].copy(),
                        tool=self.tool.get_transforms()[0].copy(),
                        vel=self.food.get_velocities()[self.to_body].copy(),
                        ids=np.array([a, b - 2]),
                        time_s=self.time,
                        point=points[k].copy(),
                        depth=depth,
                    )
                self.peak_contact = {
                    "objects": [f"food_{a}", other],
                    "time_s": self.time,
                    "proxy_overlap_mm": depth * 1000,
                    "contact_point_m": points[k].tolist(),
                }

    def step(self, tip):
        self.press.fill(0)
        self.touch.fill(0)
        self.pen = self.pan_overlap = 0.0
        moving = tip is not None
        new = np.array(tip, copy=True, dtype=float) if moving else blade(0, 0, 0.2, 0.5)
        old = self.last_tip if moving and self.last_tip is not None else new
        if np.dot(old[3:], new[3:]) < 0:
            new[3:] *= -1
        if self.last_tip is None or not moving:
            self.relief = None
            self._aim(new)
        self.last_tip = new if moving else None
        steps = round(self.spec.hz * self.spec.dt)
        if self.local_contact:
            self._contacts = None
            if moving or self.settle < 0.45:
                steps *= 2
            self.settle += self.spec.dt
        self.substeps += steps
        dt = self.spec.dt / steps
        off_pan = (self.where != PAN) & (self.where != OUTSIDE)
        monitor = off_pan.any()
        if moving:
            goals = np.linspace(old, new, steps + 1)[1:]
        for j in range(steps):
            if moving:
                self._motor(self.relief if self.relief is not None else goals[j], dt)
            self.sim.step(dt=dt)
            self.time += dt
            forces = self.sensor.get_contact_force_matrix(dt)
            if monitor:
                # A transferred body must never hit the skillet or its handle.
                self.off_pan_force = max(
                    self.off_pan_force, float(np.abs(forces[off_pan, 0]).max())
                )
            self.touch += (forces[:, 0, 2] > 0.0001) / steps
            if moving:
                press = np.linalg.norm(forces[:, 1], axis=1)
                self.press += press / steps
                self.hits += int((press > 0.001).sum())
                # Disengage the rest of this stroke on a jam. Keep driving the
                # dynamic turner through the same acceleration-limited motor.
                if self.yield_on_contact and self.relief is None and press.sum() > 1.15:
                    self.relief = self.tool.get_transforms()[
                        0, [0, 1, 2, 6, 3, 4, 5]
                    ].astype(float)
                    self.relief[2] = max(0.09, self.relief[2])
                    self.withdrawals += 1
                self._peak(self.rim, dt, True)
            if moving or j == steps - 1:
                if self.local_contact:
                    self._contacts = None
                    self.gather = j == steps - 1
                self._peak(self.sensor, dt, False)
        self.touch *= self.where == PAN
        self.pairs = np.argwhere(
            np.triu(np.linalg.norm(forces[:, 2:], axis=-1) > 0.0001, 1)
        )
        self.tip = self.tool.get_transforms()[0, [0, 1, 2, 6, 3, 4, 5]].astype(float)
        self.blade_force = float(self.press.sum())
        poses = self.food.get_transforms()[self.to_body]
        self.pos[:] = poses[:, :3]
        self.Q[:] = Rotation.from_quat(poses[:, 3:]).as_matrix()
        self.speed[:] = np.linalg.norm(
            self.food.get_velocities()[self.to_body, :3], axis=1
        )
        if self.local_contact:
            self.patch = ([], [], [])
            if self._contacts is not None:
                pair, points = self._contacts
                ids, col = pair.T
                vec = forces[ids, col].astype(float)
                mask = (np.linalg.norm(vec, axis=1) > 1e-5) & (self.where[ids] == PAN)
                ids = ids[mask]
                self.patch = (
                    ids,
                    np.einsum("bij,bi->bj", self.Q[ids], points[mask] - self.pos[ids]),
                    np.einsum("bij,bi->bj", self.Q[ids], vec[mask]),
                )
        self.finish(self.time)
        if np.any((self.where != OUTSIDE) & (self.pos[:, 2] < -0.005)):
            raise RuntimeError("Body passed below support")

    def close(self):
        from pxr import UsdUtils

        if self.sim is not None:
            self.sim.close()
            self.sim = None
        UsdUtils.StageCache.Get().Erase(self.stage)
