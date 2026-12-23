"""Rebuild only the local cooking session at a change of topology.

The rigid proxy is convex between cuts. The deforming, capped display mesh
and the thermal domain have their own vertices and resolution.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def inertia(body, centre):
    p = body.xyz - centre
    second = (p.T * body.cell_mass) @ p
    I = np.trace(second) * np.eye(3) - second
    eig, rotation = np.linalg.eigh(I)
    if np.linalg.det(rotation) < 0:
        rotation[:, 2] *= -1
    return eig, rotation


class NativePortions:
    """A dedicated CPU PhysX scene using the actual kitchen pan."""

    def __init__(self, stage, bodies, pose, velocity, old_centre):
        from pxr import Gf
        from pxr import PhysxSchema as X
        from pxr import UsdPhysics as P

        from robokitchen.backends.isaacsim.mesh import _quat
        from robokitchen.backends.isaacsim.native import body as create_body
        from robokitchen.backends.isaacsim.native import isolated
        from robokitchen.backends.isaacsim.physics import Solver

        self.stage = isolated(stage)
        self.bodies = bodies
        self.centres = [body.centre for body in bodies]
        self.sim = None
        self.ids = np.array([0], dtype=np.uint32)
        self.substeps = 0
        self.pen_mm = 0.0
        self.positions = []
        self.proxies = []
        keys = []
        x, R = pose
        self.velocity = []
        for i, (portion, c) in enumerate(zip(bodies, self.centres)):
            v, faces = portion.surface()
            # A compressed shape frozen into a hull would let the relaxing
            # surface expand through the pan. Use the stress-free envelope.
            hull = portion.binding()[0]
            self.proxies.append(hull)
            key = f"portion_{i}"
            keys.append(key)
            p = x + R @ c
            self.positions.append((x.copy(), R.copy()))
            vel = velocity.copy()
            vel[:3] += np.cross(velocity[3:], R @ (c - old_centre))
            self.velocity.append(vel)
            root = create_body(
                self.stage, key, p, R, portion.mass, [hull - c], (v - c, faces)
            )
            mass = P.MassAPI(root)
            vals, axes = inertia(portion, c)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, vals)))
            mass.CreatePrincipalAxesAttr(_quat(axes))
            rigid = X.PhysxRigidBodyAPI.Apply(root)
            rigid.CreateSleepThresholdAttr(0.0)
            rigid.CreateSolverPositionIterationCountAttr(24)
            rigid.CreateSolverVelocityIterationCountAttr(4)
            rigid.CreateEnableCCDAttr(True)
            rigid.CreateMaxDepenetrationVelocityAttr(1.5)
            X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.0)
            for child in root.GetChildren():
                if child.HasAPI(P.CollisionAPI):
                    config = X.PhysxCollisionAPI.Apply(child)
                    config.CreateContactOffsetAttr(0.00018)
                    config.CreateRestOffsetAttr(0.0)
        X.PhysxSceneAPI.Apply(
            self.stage.GetPrimAtPath("/World/physics")
        ).CreateEnableCCDAttr(True)
        try:
            self.sim = Solver(self.stage)
            self.views = [self.sim.body(key) for key in keys]
            for view, vel in zip(self.views, self.velocity):
                view.set_velocities(vel[None].astype("f"), self.ids)
            self.velocity = [
                view.get_velocities()[0].astype(float) for view in self.views
            ]
            paths = ["/World/" + key for key in keys]
            self.sensor = self.sim.view.create_rigid_contact_view(
                paths,
                [["/World/skillet", *paths] for _ in paths],
                max_contact_data_count=256,
            )
            if self.sensor.sensor_count != len(
                keys
            ) or self.sensor.filter_count != 1 + len(keys):
                raise RuntimeError("Missing portion contact reports")
        except BaseException:
            self.close()
            raise

    def step(self, dt, forces=(), *, impulsive=False):
        """Forces are (body index, world N, world position m), held for dt."""
        frequency = 2400 if impulsive else 1200
        substeps = round(frequency * dt)
        if substeps < 1:
            raise ValueError("Step shorter than a native tick")
        h = dt / substeps
        support = np.zeros(len(self.bodies))
        for v, b in zip(self.views, self.bodies):
            v.set_masses(np.array([[b.mass]], dtype="f"), self.ids)
        # Fracture releases a short impulse. Preserve its integral even if
        # the outer thermal step changes, instead of holding it for 1/60s.
        pulse = min(substeps, round(frequency / 600)) if impulsive else substeps
        for tick in range(substeps):
            for idx, f, p in forces if tick < pulse else ():
                self.views[idx].apply_forces_and_torques_at_position(
                    np.asarray(f * (substeps / pulse), "f")[None],
                    np.zeros((1, 3), "f"),
                    np.asarray(p, "f")[None],
                    self.ids,
                    True,
                )
            self.sim.step(dt=h)
            self.substeps += 1
            support += (
                np.maximum(0.0, self.sensor.get_contact_force_matrix(h)[:, 0, 2])
                / substeps
            )
            _, _, _, sep, count, start = self.sensor.get_contact_data(h)
            for n, off in zip(count[count > 0], start[count > 0]):
                self.pen_mm = max(
                    self.pen_mm, -1000 * float(sep[int(off) : int(off) + int(n)].min())
                )
        for j, (view, c) in enumerate(zip(self.views, self.centres)):
            state = view.get_transforms()[0].astype(float)
            self.velocity[j] = view.get_velocities()[0].astype(float)
            if not np.isfinite(state).all() or not np.isfinite(self.velocity[j]).all():
                raise FloatingPointError("Nonfinite portion pose")
            R = Rotation.from_quat(state[3:]).as_matrix()
            self.positions[j] = (state[:3] - R @ c, R)
        return support

    def close(self):
        from pxr import UsdUtils

        if self.sim is not None:
            self.sim.close()
            self.sim = None
        UsdUtils.StageCache.Get().Erase(self.stage)
