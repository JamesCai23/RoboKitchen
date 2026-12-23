"""MuJoCo implementation of the batch contact interface."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robokitchen.solvers.contact.batch import OUTSIDE, PAN, Batch, blade


def vec(x):
    return " ".join(map(str, x))


def model(spec):
    r, h, m, HALF = spec.r, spec.h, spec.mass, spec.half
    N = len(r)
    parts = []

    def barrier(origin, R, rad, high, steps):
        ox, oy, oz = origin
        parts.append(
            f'<geom type="box" size="{rad} {rad} .007" pos="{ox} {oy} {oz - 0.007}" group="{R}"/>'
        )
        for k in range(steps):
            a = k * 2 * np.pi / steps
            # Segmented slope at the inside wall
            for lo, hi in ((0, 0.48), (0.48, 1)):
                rr = np.array([lo, hi]) * (rad - 0.112) + 0.112
                zz = high * np.array([lo, hi]) ** 1.54
                beta = np.arctan2(np.diff(zz)[0], np.diff(rr)[0])
                center = rr.mean() + 0.002 * np.sin(beta)
                p = [
                    ox + center * np.cos(a),
                    oy + center * np.sin(a),
                    oz + zz.mean() - 0.002 * np.cos(beta),
                ]
                quat = Rot.from_euler("ZY", [a, -beta]).as_quat(scalar_first=True)
                parts.append(
                    f'<geom type="box" group="{R}" size="{np.hypot(*[np.diff(x)[0] for x in (rr, zz)]) * 0.52} {rad * np.tan(np.pi / steps) * 1.01} .002" pos="{vec(p)}" quat="{vec(quat)}"/>'
                )

    barrier(np.zeros(3), 0, 0.135, 0.044, 32)
    barrier(spec.bowl, 1, 0.143, 0.047, 26)
    assets = []
    tool = []
    for k, cloud in enumerate(spec.hulls):
        assets.append(f'<mesh name="wood{k}" vertex="{vec(cloud.ravel())}"/>')
        tool.append(
            f'<geom name="turner_{k}" group="2" type="mesh" mesh="wood{k}" density="660" contype="4" conaffinity="3"/>'
        )
    parts.append(
        '<body name="blade" pos="0 0 .18"><freejoint/>' + "".join(tool) + "</body>"
    )
    for i in range(N):
        if HALF[i]:
            shape = ""
            for y in (0.23, 0.50, 0.76):
                length = r[i] * np.sqrt(1 - y * y) - 0.47 * h[i]
                shape += f'<geom type="capsule" size="{h[i] * 0.5} {length}" pos="0 {r[i] * (y - 0.4244)} 0" quat="0.707107 0 .707107 0" mass="{m[i] / 3}"/>'
        else:
            shape = f'<geom type="ellipsoid" size="{r[i]} {r[i]} {h[i] * 0.365}" condim="6" pos="0 0 {h[i] * 0.135}" mass="{m[i] * 0.88}"/><geom type="capsule" size="{r[i] * 0.364} {h[i] * 0.106}" pos="0 0 {-h[i] * 0.20}" mass="{m[i] * 0.12}"/>'
        parts.append(
            f'<body name="p{i}" pos="{i * 0.05} 1 .1" childclass="food"><freejoint/>{shape}</body>'
        )
    xml = f"""<mujoco><option timestep="{1 / spec.hz}" cone="elliptic" iterations="14" tolerance="1e-8" solver="Newton" gravity="0 0 -9.81"/>
    <default><geom contype="2" conaffinity="0" condim="4" friction=".22 .001 .0002" solref=".006 1" solimp=".93 .99 .001"/>
    <default class="food"><geom group="3" contype="1" conaffinity="3" friction=".34 .0012 .0001" condim="4"/></default></default>
    <asset>{"".join(assets)}</asset><worldbody>{"".join(parts)}</worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


class Dynamics(Batch):
    name = "mujoco"

    def __init__(self, spec):
        super().__init__(spec)
        self.m = m = model(spec)
        self.d = mj.MjData(m)
        self.idx = m.geom_bodyid - 2
        self.geom = np.where(self.idx >= 0)[0]
        self.map = self.idx[self.geom]
        self.rest = m.geom_size[self.geom].copy(), m.geom_pos[self.geom].copy()
        self.rest_inertia = m.body_inertia.copy()

        self.pos = self.d.qpos.reshape(-1, 7)[1:, :3]

    def place(self, ids, poses):
        self.d.qpos.reshape(-1, 7)[ids + 1] = poses
        self.d.qvel.reshape(-1, 6)[ids + 1] = 0
        self.d.qacc_warmstart.reshape(-1, 6)[ids + 1] = 0

    def close(self):
        pass

    def resize(self, scale, mass, friction):
        m = self.m
        self.scale = scale.copy()
        # Capsule half-length is lateral for slices and axial for stems.
        shapes, centers = self.rest
        g = self.geom
        sz = scale[self.map]
        m.geom_pos[g] = centers * sz
        m.geom_size[g] = shapes * sz
        cap = m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE
        m.geom_size[g[cap], 1] = shapes[cap, 1] * sz[cap, 2]
        slices = self.spec.half[self.map]
        m.geom_size[g[slices], 0] = shapes[slices, 0] * sz[slices, 2]
        m.geom_size[g[slices], 1] = shapes[slices, 1] * sz[slices, 0]
        m.geom_friction[g, 0] = friction[self.map]
        ratio = mass / self.mass
        m.body_mass[2:] = mass
        m.body_inertia[2:] = self.rest_inertia[2:] * ratio[:, None] * scale**2

    def step(self, tip):
        m, d = self.m, self.d
        DT, HZ = self.spec.dt, self.spec.hz
        self.pen = 0.0
        self.pan_overlap = 0.0
        self.press.fill(0)
        self.touch.fill(0)
        self.blade_force = 0.0
        moving = tip is not None
        new = (
            np.array(tip, dtype=float, copy=True) if moving else blade(0, 0, 0.20, 0.5)
        )
        old = self.last_tip if self.last_tip is not None and moving else new
        # Quaternion signs are interchangeable. Keep nlerp on the short arc
        # even if an external controller alternates representations.
        if moving and np.dot(old[3:], new[3:]) < 0:
            new[3:] *= -1
        self.tip = new
        if self.last_tip is None:
            q0 = self.d.qpos[:7]
            q0[:] = new
            if moving:
                d.qvel[:6] = 0.0
        self.last_tip = new if moving else None
        q = d.qpos.reshape(-1, 7)
        vel = d.qvel.reshape(-1, 6)
        absent = np.flatnonzero(self.where == OUTSIDE) + 1
        q[absent, :3] = np.c_[
            absent * 0.05, np.ones(len(absent)), 0.2 * np.ones(len(absent))
        ]
        vel[absent] = 0
        steps = round(HZ * DT) * (3 if self.settle < 0.45 else 1)
        self.settle += DT
        m.opt.timestep = DT / steps
        if moving:
            R = Rot.from_quat([old[3:], new[3:]], scalar_first=True)
            rot = (R[0].inv() * R[1]).as_rotvec()
            twist = np.r_[(new[:3] - old[:3]) / DT, rot / DT]
            poses = np.linspace(old, new, steps + 1)[1:]
            poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1)[:, None]
            subs = range(steps)
        else:
            q[0] = new
            vel[0] = 0
            subs = [0]
        pairs = []
        for j in subs:
            if moving:
                # Bounded servo commands. Contact impulses slow the blade.
                dp = poses[j, :3] - q[0, :3]
                limit = self.max_acceleration
                if limit:
                    previous = vel[0].copy()
                vel[0, :3] = np.clip(
                    twist[:3] + 35 * dp, [-0.32, -0.32, -0.2], [0.32, 0.32, 0.50]
                )
                rotation = np.empty(3)
                mj.mju_subQuat(rotation, poses[j, 3:], q[0, 3:])
                vel[0, 3:] = np.clip(twist[3:] + 50 * rotation, -4.0, 4.0)
                if limit:
                    # Limit the servo's velocity correction, preserving recoil.
                    dv = limit * m.opt.timestep
                    vel[0, :3] = previous[:3] + np.clip(
                        vel[0, :3] - previous[:3], -dv, dv
                    )
                    dw = dv / 0.15
                    vel[0, 3:] = previous[3:] + np.clip(
                        vel[0, 3:] - previous[3:], -dw, dw
                    )
            mj.mj_step(m, d, nstep=1 if moving else steps)
            c = d.contact
            if not d.ncon:
                continue
            a, b = self.idx[c.geom1], self.idx[c.geom2]
            who = np.maximum(a, b)
            which = np.minimum(a, b)
            rim = (which == -2) & (who == -1)
            if rim.any():
                ri = np.argmin(np.where(rim, c.dist, np.inf))
                self.pan_overlap = max(self.pan_overlap, float(-c.dist[ri]))
                if self.pan_overlap > self.clearance_peak:
                    self.clearance_peak = self.pan_overlap
                    self.pan_pair = {
                        "time_s": float(d.time),
                        "part": m.geom(int(max(c.geom1[ri], c.geom2[ri]))).name,
                        "point_m": c.pos[ri].tolist(),
                        "overlap_mm": self.pan_overlap * 1000,
                    }
            penetration = float(-c.dist[who >= 0].min(initial=0.0))
            self.pen = max(self.pen, penetration)
            if penetration > self.worst:
                self.worst = penetration
                ci = np.argmin(np.where(who >= 0, c.dist, np.inf))
                names = []
                for g in (c.geom1[ci], c.geom2[ci]):
                    object_id = self.idx[g]
                    if object_id == -2:
                        name = "pan" if m.geom_group[g] == 0 else "bowl"
                    else:
                        name = "blade" if object_id == -1 else f"food_{object_id}"
                    names.append(name)
                self.peak_contact = {
                    "objects": names,
                    "time_s": float(d.time),
                    "contact_point_m": c.pos[ci].tolist(),
                    "proxy_overlap_mm": penetration * 1000,
                }

            support = (which == -2) & (who >= 0)
            self.touch[np.unique(who[support])] += 1 / len(subs)
            blade_hits = np.where((which == -1) & (who >= 0))[0]
            if len(blade_hits):
                force = np.empty(6)
                for ci in blade_hits:
                    mj.mj_contactForce(m, d, int(ci), force)
                    self.press[who[ci]] += max(0.0, force[0]) / len(subs)
                self.hits += len(blade_hits)
            if j == len(subs) - 1:
                pairs = np.stack([a[which >= 0], b[which >= 0]], axis=1)
        if moving:
            self.tip = q[0].copy()
        self.blade_force = float(self.press.sum())
        self.pairs = np.unique(pairs, axis=0) if len(pairs) else np.empty((0, 2), int)
        self.touch = np.minimum(1, self.touch) * (self.where == PAN)
        self.Q[:] = Rot.from_quat(q[1:, 3:], scalar_first=True).as_matrix()
        self.speed = np.linalg.norm(vel[1:, :3], axis=1)
        self.finish(d.time)
