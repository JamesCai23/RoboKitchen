"""Unilateral wood contact on the mounted knife. SI, one impulse solve per PhysX substep."""
import numpy as np
from scipy.spatial import ConvexHull
from .produce import BOARD, H

# Mounted edge frame -> centroid. Estimated 60 g handle and 90 g blade,
# with volume centroids (0,-146,34.5) and (1,-11,25) mm in that frame.
COM = np.array([.0006, -.065, .029])
MOUNT = np.array([0., -.094, .034]) - COM
MASS = .15
INERTIA = np.array([.0011, .000055, .0011])
BOARD_SCALE = np.array([1.29, 1.32, 1.18])
BOARD_OFFSET = BOARD - np.array([.00757, .167826, .007834735]) * BOARD_SCALE
MU = .50  # authored friction on both source materials
K = 180000.  # N/m per contact, estimated normal compliance of wood
D = 140.     # N s/m
GRAVITY = np.array([0., 0., -9.81])


def mount(points):
    x, y, z = np.asarray(points, float).T
    return np.column_stack((-y, x, z)) + MOUNT


class BoardContact:
    def __init__(self, knife_points, board_points):
        tool = mount(knife_points)
        # Keep original vertex IDs. Hull reduction is exact for planar support.
        self.ids = ConvexHull(tool).vertices
        self.tool = tool[self.ids]
        board = np.asarray(board_points, float)*BOARD_SCALE + BOARD_OFFSET
        self.z = board[:, 2].max()
        top = board[board[:, 2] >= self.z - 1.e-6, :2]
        self.bounds = ConvexHull(top).equations
        self.loaded = False
        self.previous = {}
        self.row = {}
        self.onsets = 0

    def gap(self, pos, q):
        return (q.apply(self.tool)[:, 2].min() + pos[2] - self.z)

    def solve(self, pos, q, v, omega, force, torque):
        """Projected impulse iterations. PhysX alone advances position and rotation."""
        from .accelerate import clearance
        gap=clearance(self.tool,pos,q.as_matrix(),v,omega,force,torque,INERTIA,self.z,MASS)
        if gap>0:
            self.row=dict(min_gap_m=gap, points=[], onset_J=0.)
            self.previous.clear()
            self.loaded=False
            return np.zeros(6)
        r = q.apply(self.tool)
        g = pos[2] + r[:, 2] - self.z
        R = q.as_matrix()
        inv = np.zeros((6, 6))
        inv[:3, :3] = np.eye(3)/MASS
        inv[3:, 3:] = (R / INERTIA) @ R.T
        free = np.r_[v + H*GRAVITY, omega*(1-.15*H)] + H*(inv @ np.r_[force, torque])
        vn = free[2] + r[:, 1]*free[3] - r[:, 0]*free[4]
        # Test swept vertices against the finite, flat top of the actual board.
        close = np.flatnonzero(g + H*np.minimum(vn, 0.) < .00008)
        if len(close):
            xy = pos[:2] + r[close, :2]
            on = np.all(xy @ self.bounds[:, :2].T + self.bounds[:, 2] <= 0., axis=1)
            close = close[on]
        self.row = dict(min_gap_m=float(g.min()), points=[], onset_J=0.)
        total = np.zeros(6)
        if not len(close):
            self.previous.clear()
            self.loaded = False
            return total

        # One extremal vertex per small material patch. Separate heel, edge,
        # bolster and handle contacts can all carry load and resist twisting.
        zones = np.floor(self.tool[close] / [.004, .016, .006]).astype(int)
        _, group = np.unique(zones, axis=0, return_inverse=True)
        order = np.argsort(g[close] + H*vn[close])
        first = np.unique(group[order], return_index=True)[1]
        ix = close[order[np.sort(first)]]
        n = len(ix)
        J = np.zeros((n, 3, 6))
        J[:, :, :3] = np.eye(3)
        x, y, z = r[ix].T
        J[:, 0, 4], J[:, 0, 5] = z, -y
        J[:, 1, 3], J[:, 1, 5] = -z, x
        J[:, 2, 3], J[:, 2, 4] = y, -x
        B = inv @ J.transpose(0, 2, 1)
        W = J @ B
        # Backward Euler compliance for compression, no damping across an air gap.
        reg = 1/(H*(H*K+D))
        bias = np.maximum(g[ix], 0.)/H + np.minimum(g[ix], 0.)*K/(H*K+D)
        effective = 1/(W[:, 2, 2]+reg)
        tangent = np.linalg.inv(W[:, :2, :2])
        p = np.array([self.previous.get(i, np.zeros(3)) for i in ix])
        speed = free + np.einsum('ijk,ik->j', B, p)
        from .accelerate import friction
        friction(speed,p,J,B,W,tangent,bias,effective,reg,MU)
        total = np.einsum('ijk,ij->k', J, p)
        self.previous = {i:load for i, load in zip(ix, p) if load[2] > 1.e-10}
        for i, load in self.previous.items():
            self.row['points'].append(dict(vertex=int(self.ids[i]), xyz_m=pos+r[i],
                                           gap_m=g[i], free_normal_m_s=vn[i], impulse_Ns=load))
        # Use incoming point velocity before gravity/drive integration. Sustained
        # support and vertex changes within a contact do not create new impacts.
        approach = np.maximum(0., -(J[:,2] @ np.r_[v, omega]))
        energy = .5*float(approach @ p[:,2])
        if not self.loaded and energy > 2.e-7 and approach.max() > .025:
            self.row['onset_J'] = energy
            self.onsets += 1
        if total[2] > 1.e-9:
            self.loaded = True
        self.row['wrench_impulse'] = total
        return total
