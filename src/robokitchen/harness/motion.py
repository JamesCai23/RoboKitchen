"""Detached ALOHA planning. No stage, device control or scene ground truth."""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from .control import InvalidCommand

ARMS = {"left": 0, "right": 8}


def vector(values, n):
    if (
        type(values) is not list
        or len(values) != n
        or any(type(x) not in (float, int) or not -1e4 < x < 1e4 for x in values)
    ):
        raise InvalidCommand("Expected finite vector of length " + str(n))
    return np.asarray(values, float)


def goals_from(items):
    if type(items) is not list or not 1 <= len(items) <= 4:
        raise InvalidCommand("Supply one to four goals")
    goals = {}
    for item in items:
        if not isinstance(item, dict) or type(item.get("target")) is not str:
            raise InvalidCommand("Missing target")
        part = item["target"]
        if part in goals:
            raise InvalidCommand("Repeated part")
        fields = set(item) - {"target"}
        if part in ARMS and fields == {"position", "quaternion_wxyz"}:
            quat = vector(item["quaternion_wxyz"], 4)
            if abs(np.linalg.norm(quat) - 1) > 0.01:
                raise InvalidCommand("Expected a unit quaternion in wxyz order")
            goals[part] = (
                vector(item["position"], 3),
                Rotation.from_quat(np.roll(quat, -1)).as_matrix(),
            )
        elif part == "base" and fields == {"position_xy", "yaw"}:
            goals[part] = np.r_[
                vector(item["position_xy"], 2), vector([item["yaw"]], 1)
            ]
        elif part == "lift" and fields == {"position_z"}:
            goals[part] = vector([item["position_z"]], 1)[0]
        else:
            raise InvalidCommand("Unsupported goal or fields")
    return goals


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Planner:
    def __init__(self, joints, state, last, hz):
        self.joints = joints
        self.limits = np.array([j["limits"] for j in joints]).T
        self.increment = np.array([j["increment"] for j in joints])
        self.frames = [
            (np.array(j["parent"]), np.linalg.inv(j["child"])) for j in joints[:16]
        ]
        self.start = state
        self.q = np.clip(state["joint_positions"], *self.limits)
        self.last = np.asarray(last, float)
        self.hz = hz

    def fk(self, q, arm):
        """Palm orientation and finger midpoint in the movable base frame."""
        start = ARMS[arm]
        m = np.eye(4)
        m[:3, 3] = [0.133, 0.3 if start == 0 else -0.3, q[16]]
        pts = [m[:3, 3].copy()]
        for i in range(start, start + 6):
            a, b = self.frames[i]
            z = np.eye(4)
            z[:3, :3] = rz(q[i])
            m = m @ a @ z @ b
            pts.append(m[:3, 3])
        fingers = []
        for i in (start + 6, start + 7):
            a, b = self.frames[i]
            z = np.eye(4)
            z[2, 3] = q[i]
            fingers.append((m @ a @ z @ b)[:3, 3])
        mid = np.mean(fingers, axis=0)
        pts.append(mid)
        return mid, m[:3, :3], np.array(pts)

    def collision(self, q):
        # Conservative sampled link centerlines. No privileged obstacle queries.
        arms = []
        for arm in ARMS:
            chain = self.fk(q, arm)[2]
            pts = np.linspace(chain[:-1], chain[1:], 6, axis=1)
            for i in range(len(pts) - 3):
                if cdist(pts[i], pts[i + 3 :].reshape(-1, 3)).min() < 0.047:
                    return True
            pts = pts.reshape(-1, 3)
            if np.any(
                (np.linalg.norm(pts[:, :2], axis=1) < 0.115) & (pts[:, 2] < 1.65)
            ):
                return True
            arms.append(pts)
        return bool(cdist(*arms).min() < 0.08)

    def solve(self, items):
        goals = goals_from(items)
        q = self.last.copy()
        if "lift" in goals:
            q[16] = goals["lift"]
        if "base" in goals:
            q[17:] = goals["base"]
        if np.any(q < self.limits[0]) or np.any(q > self.limits[1]):
            return None, "joint_limits"
        for arm, start in ARMS.items():
            if arm not in goals:
                continue
            sl = slice(start, start + 6)
            xyz, rot = goals[arm]

            def residual(x, arm=arm, sl=sl, xyz=xyz, rot=rot):
                q[sl] = x
                p, r, _ = self.fk(q, arm)
                return np.r_[
                    p - xyz, 0.18 * Rotation.from_matrix(rot.T @ r).as_rotvec()
                ]

            result = least_squares(
                residual, self.q[sl].copy(), bounds=self.limits[:, sl], max_nfev=60
            )
            q[sl] = result.x
            if (
                np.linalg.norm(result.fun[:3]) > 0.004
                or np.linalg.norm(result.fun[3:]) > 0.009
            ):
                return None, "target_miss"
        if self.collision(q):
            return None, "self_collision"
        return q, None

    def query(self, name, args):
        if name == "solve_ik":
            candidates = args.get("candidates")
            if (
                set(args) != {"candidates"}
                or type(candidates) is not list
                or not 1 <= len(candidates) <= 16
            ):
                raise InvalidCommand("Expected 1 to 16 candidate goal lists")
            results = []
            for index, items in enumerate(candidates):
                q, reason = self.solve(items)
                entry = {"index": index, "reachable": q is not None}
                if reason:
                    entry["closest_miss"] = {"category": reason}
                else:
                    entry["joint_positions"] = {
                        j["name"]: float(x) for j, x in zip(self.joints, q, strict=True)
                    }
                results.append(entry)
            return {"results": results}
        if name != "plan_motion" or set(args) - {
            "goals",
            "retime",
            "endpoint_hold_steps",
        }:
            raise InvalidCommand("Unknown planning options")
        hold = args.get("endpoint_hold_steps", 0)
        retime = args.get("retime", True)
        if type(hold) is not int or not 0 <= hold <= 40 or type(retime) is not bool:
            raise InvalidCommand("Invalid hold or retime")
        q, reason = self.solve(args.get("goals"))

        def failed(why):
            return {
                "planner_status": "Failure",
                "actions": [],
                "failure": {"category": why},
            }

        if reason:
            return failed(reason)
        delta = q - self.last
        n = max(
            1, math.ceil(np.max(abs(delta) / self.increment) * (1.6 if retime else 2.4))
        )
        if n + hold > 240:
            return failed("too_long")
        rows = []
        for t in np.arange(1, n + 1) / n:
            row = self.last + delta * (3 - 2 * t) * t * t
            if self.collision(row):
                return failed("self_collision")
            rows.append(row.tolist())
        rows.extend([q.tolist() for _ in range(hold)])
        return {
            "planner_status": "Success",
            "actions": rows,
            "start_state": self.start,
            "planned_waypoints": n,
            "endpoint_hold_steps": hold,
            "step_dt": 1 / self.hz,
            "goals": args["goals"],
        }
