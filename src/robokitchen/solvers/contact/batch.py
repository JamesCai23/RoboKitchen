"""Shared SI, local-pan coordinates and wxyz actuator convention."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

PAN = 0
RESERVE = 1
PLATE = 2
OUTSIDE = 3
BOWL = np.array([0.34, 0.0, 0.0])


def blade(theta, s, z, pitch, lateral=0.0):
    # x runs from the cutting edge up the handle
    Q = Rot.from_euler("ZY", [theta, -pitch])
    tip = Rot.from_euler("z", theta).apply([s, lateral, z])
    return np.r_[tip, Q.as_quat(scalar_first=True)]


@dataclass(frozen=True)
class BatchSpec:
    r: np.ndarray
    h: np.ndarray
    mass: np.ndarray
    half: np.ndarray
    hulls: tuple
    dt: float
    hz: int
    seed: int
    max_acceleration: float | None
    bowl_x_m: float = float(BOWL[0])

    @property
    def bowl(self):
        return np.array([self.bowl_x_m, 0.0, 0.0])

    def __post_init__(self):
        if not np.isfinite(self.bowl_x_m) or self.bowl_x_m < 0.30:
            raise ValueError("Overlapping vessels")
        if self.half.dtype.kind != "b":
            raise ValueError("Expected a boolean half-slice mask")
        for x in (self.r, self.h, self.mass):
            if (
                x.shape != self.half.shape
                or x.ndim != 1
                or not len(x)
                or not np.isfinite(x).all()
                or np.any(x <= 0)
            ):
                raise ValueError("Invalid rigid batch geometry")
        if self.hz <= 0 or self.dt <= 0 or not float(self.dt * self.hz).is_integer():
            raise ValueError("Invalid physics subcycle")


class Batch:
    def __init__(self, spec):
        self.spec = spec
        self.r, self.h, self.mass = spec.r, spec.h, spec.mass
        self.rng = np.random.default_rng(spec.seed)
        self.max_acceleration = spec.max_acceleration
        N = len(self.mass)
        self.where = np.full(N, OUTSIDE)
        self.press = np.zeros(N)
        self.touch = np.zeros(N)
        self.speed = np.zeros(N)
        self.tip = blade(0, 0, 0.20, 0.5)
        self.last_tip = None
        self.worst = 0.0
        self.peak_contact = None
        self.pan_overlap = 0.0
        self.pan_pair = None
        self.clearance_peak = 0.0
        self.hits = 0
        self.escaped = 0
        self.flips = np.zeros(N, int)
        self.recent_hit = np.full(N, -1.0)
        self.following_hit = np.zeros(N, int)
        self.polarity = np.zeros(N)
        self.Q = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
        self.pos = np.zeros((N, 3))
        self.scale = np.ones((N, 3))
        self.settle = 0.0
        self.blade_force = 0.0
        self.pairs = np.empty((0, 2), int)

    def release(self, ids, destination, *, extra_height=0.0):
        HALF = self.spec.half
        if not len(ids):
            return
        plate = destination in (RESERVE, PLATE)
        # Sample separated points in a disk per layer. Gravity settles the portions.
        rng = self.rng
        p = np.zeros((len(ids), 7))
        points = []
        for j, idx in enumerate(ids):
            for _ in range(1500):
                r = rng.uniform(0, 0.085**2) ** 0.5
                angle = rng.uniform(0, 2 * np.pi)
                xy = r * np.array([np.cos(angle), np.sin(angle)])
                if all(
                    np.linalg.norm(xy - q) > 1.09 * (self.r[idx] + self.r[ids[m]])
                    for m, q in enumerate(points)
                    if j // 8 == m // 8
                ):
                    break
            else:
                raise RuntimeError("No clear drop position")
            points.append(xy)
        p[:, :3] = np.c_[points, 0.035 + 0.038 * (np.arange(len(ids)) // 8)]
        if extra_height:
            p[:, 2] += extra_height
        if plate:
            p[:, :3] += self.spec.bowl
        angles = rng.uniform(-0.35, 0.35, (len(ids), 3))
        angles[:, 2] *= 9
        angles[~HALF[ids], 0] += rng.choice([0.0, np.pi], size=sum(~HALF[ids]))
        p[:, 3:] = Rot.from_euler("xyz", angles).as_quat(scalar_first=True)
        self.place(ids, p)
        self.where[ids] = destination
        self.polarity[ids] = 0
        self.recent_hit[ids] = -1.0
        self.settle = 0.0

    def finish(self, time_s):
        sign = np.where(abs(self.Q[:, 2, 2]) > 0.65, np.sign(self.Q[:, 2, 2]), 0.0)
        valid = (self.where == PAN) & (sign != 0)
        self.flips += valid & (self.polarity * sign < 0)
        self.recent_hit[self.press > 0] = time_s
        self.following_hit += (
            valid & (self.polarity * sign < 0) & (time_s - self.recent_hit <= 0.50)
        )
        self.polarity[valid] = sign[valid]
        gone = (
            (self.where == PAN) & (np.linalg.norm(self.pos[:, :2], axis=1) > 0.153)
        ) | (
            ((self.where == PLATE) | (self.where == RESERVE))
            & (np.linalg.norm(self.pos[:, :2] - self.spec.bowl[:2], axis=1) > 0.17)
        )
        self.escaped += int(gone.sum())
        self.where[gone] = OUTSIDE
