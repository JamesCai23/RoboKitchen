"""Continuous water contact with the USD impeller, between two PhysX fetches."""
import math

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from .narrow import build
from .spec import ARM_I, H, PATHS

ROOT = PATHS['sprayArm']
EPS = 5.e-8  # 0.05 micrometre gap, well below the molded seam scale


def behind_arm(query, native, pos, direction, length, radius):
    """An end-pose sweep may hide a second hit on the stationary rack."""
    if not native['hit'] or not str(native['collision']).startswith(ROOT + '/'):
        return native
    best = {'hit': False}

    def visit(hit):
        path = str(hit.collision)
        if not path.startswith(ROOT + '/') and hit.distance < best.get('distance', math.inf):
            actor = getattr(hit, 'rigid_body', None) or '/World/' + path.split('/')[2]
            best.update(hit=True, collision=path, rigidBody=str(actor), distance=float(hit.distance),
                        normal=list(hit.normal), position=list(hit.position))
        return True

    args = pos.tolist(), direction.tolist(), length, visit, True
    if radius:
        query.sweep_sphere_all(radius, *args)
    else:
        query.raycast_all(*args)
    return best


class ArmSweep:
    def __init__(self, L):
        # Same convex sections as the rigid body, including each wall of
        # each open nozzle. Keep sharp caps and finite-radius edge normals.
        self.parts = []
        for prim in Usd.PrimRange(L.stage.GetPrimAtPath(ROOT)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                path = str(prim.GetPath())
                sample = build(L, path, ARM_I)
                if sample is None:
                    raise ValueError('Unsupported impeller collider ' + path)
                self.parts.append((path, sample))
        self.lo, self.hi = np.asarray([part.bounds for _, part in self.parts]).transpose(1, 0, 2)
        self.extent = np.maximum(abs(self.lo), abs(self.hi)).max(axis=0)

    def fetch(self, L):
        self.origin = L.p[ARM_I, :3]
        self.linear = L.v[ARM_I]
        self.axes = L.axes[ARM_I]
        self.w = L.w[ARM_I]
        self.spin = math.hypot(*self.w)
        x, y, z = self.w
        self.W = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        # Maximum change of a material point's world height over this fetch.
        padding = H * (abs(self.linear[2]) + math.hypot(x,y)*math.hypot(*self.extent))
        self.z_span = float(abs(self.axes[2]) @ self.extent) + padding + EPS

    def nearby(self, z, end_z, radius, curvature):
        return ((np.minimum(z, end_z) <= self.origin[2]+self.z_span+radius+curvature)
                & (np.maximum(z, end_z) >= self.origin[2]-self.z_span-radius-curvature))

    def frame(self, age):
        return Rotation.from_rotvec(-age*self.w).as_matrix() @ self.axes

    def first(self, pos, velocity, acc, dt, radius):
        """Earliest contact on the remaining ballistic arc in the rotating frame."""
        # dt is also the time back from the fetched pose to this arc's start.
        r0 = pos - self.origin + dt*self.linear
        v0 = velocity - self.linear
        r1 = r0 + dt*(v0 + .5*dt*acc)
        q0 = self.frame(dt).T @ r0
        q1 = self.axes.T @ r1
        # For q = R^T r, |q''| <= |a| + 2|w||r'| + |w|^2 |r|.
        # Its deviation from the chord is bounded by max|q''| dt^2/8.
        g = math.hypot(*acc)
        speed = max(math.hypot(*v0), math.hypot(*(v0 + dt*acc)))
        reach = max(math.hypot(*r0), math.hypot(*r1)) + g*dt**2/8
        bound = g + self.spin*(2*speed + self.spin*reach)
        pad = radius + EPS + bound*dt**2/8
        mask = ((self.lo <= np.maximum(q0,q1)+pad) & (self.hi >= np.minimum(q0,q1)-pad)).all(1)
        best = None
        limit = dt
        for j in np.flatnonzero(mask):
            path, sample = self.parts[j]
            t = 0.
            for _ in range(48):
                R = self.frame(dt-t)
                r = r0 + t*(v0 + .5*t*acc)
                distance, n = sample(R.T @ r)
                gap = float(distance - radius)
                normal = R @ n
                vn = float((v0 + t*acc - self.W @ r) @ normal)
                if gap < 0 or (gap <= EPS and vn <= 0):
                    if best is None or t < limit or (t == limit and gap < best['gap']):
                        center = pos + t*(velocity + .5*t*acc)
                        lever = r - distance*normal
                        best = dict(hit=True, collision=path, rigidBody=ROOT,
                                    position=center-distance*normal, normal=normal,
                                    distance=math.hypot(*(center-pos)), elapsed=t, gap=gap,
                                    surface_v=self.linear+self.W @ lever, lever=lever)
                        limit = t
                    break
                # No crossing until the supporting plane can be reached.
                # This bound also allows a separating drop to return later.
                left = limit - t
                if left <= 0 or gap + left*(vn - .5*bound*left) > 0:
                    break
                root = math.sqrt(vn*vn + 2*bound*gap)
                step = 2*gap/(root-vn) if vn < 0 else (root+vn)/bound
                t = min(limit, t+step)
            else:
                raise ArithmeticError(f'Impeller sweep did not converge on {path}, gap={gap}, t={t}')
        return best
