"""Inspection-only context for the English scene_detail movable equipment groups."""
from collections import Counter, deque
import json
import math
import re

import numpy as np

from .evidence import RGB, close, digest, require
from .verify import _image


def _angle(rotation):
    return math.degrees(math.acos(float(np.clip((np.trace(rotation)-1)/2, -1, 1))))


def _vector(x):
    v = np.asarray(x, dtype=float)
    require(v.shape == (3,) and np.isfinite(v).all(), "invalid room position")
    return v


class Room:
    def __init__(self, root, key, cook, hashes):
        self.cook = cook
        self.context = None
        self.bodies = {}
        self.rows = self.sampled = 0
        self.report = {"status":"missing", "visual_review":"pending", "issues":[],
                       "hidden_equipment":[], "items":[]}
        files = [root / name for name in ("room.json", "room.jpg")]
        require(not any(p.is_symlink() for p in files), "linked room evidence")
        if not any(p.exists() for p in files):
            self.report["issues"].append("no inspection-only room view")
            return
        if not all(p.is_file() for p in files):
            self.report["status"] = "incomplete"
            self.report["issues"].append("room report or image missing")
            return
        for p in files:
            hashes[p.name] = digest(p)
        info = json.loads(files[0].read_text())
        self.context = info
        require(info["schema"] == "en.room.1" and info["key"] == key, "wrong room evidence")
        rgb = _image(files[1], RGB, "JPEG")
        self.report.update(status="pending_review", image="room.jpg",
                           sha256=hashes["room.jpg"], trace_replay=not cook)
        if rgb.mean() < 4 or rgb[::4,::4].mean(axis=2).std() < 1:
            self.report["issues"].append("dark or flat room view")
        if not info["items"]:
            self.report["issues"].append("no added equipment in this scene")
        for item in info["items"]:
            name = item["body"]
            require(name.startswith("ENRoom") and name not in self.bodies and
                    re.fullmatch("[0-9a-f]{64}", item["sha256"]) and
                    0 < item["mass_kg"] < math.inf and item["triangles"] > 0,
                    "invalid room equipment identity")
            lo, hi, home = map(_vector, (item["lo"], item["hi"], item["at"]))
            require(np.all(lo < hi), "invalid equipment bounds")
            for other, b in self.bodies.items():
                if not (np.any(lo[:2] > b["hi"][:2]+.024) or np.any(hi[:2]+.024 < b["lo"][:2])):
                    self.report["issues"].append(f"inspect initial clearance between {name} and {other}")
            self.bodies[name] = {"lo":lo, "hi":hi, "home":home, "item":item, "peak":0.,
                                 "peak_at_s":0., "peak_rotation":0., "contacts":Counter(),
                                 "poses":deque(maxlen=21), "touches":0}

    def tick(self, row):
        self.rows += 1
        if self.context is None or (self.cook and "room_pose" not in row):
            return
        poses = row["room_pose"]
        require(set(poses) == set(self.bodies), "room body inventory changed")
        self.sampled += 1
        touched = set()
        for pair, impulse in row["contacts_Ns"].items():
            if "ENRoom" not in pair:
                continue
            names = pair.split("/")
            for n in names:
                if n in self.bodies:
                    touched.add(n)
                    if impulse > 0:
                        self.bodies[n]["contacts"]["/".join(j for j in names if j != n)] += impulse
        for name, body in self.bodies.items():
            p, rotation = poses[name]
            p, rot = _vector(p), np.asarray(rotation, dtype=float)
            require(rot.shape == (3,3) and np.isfinite(rot).all() and
                    np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) and np.linalg.det(rot)>0,
                    "non-rigid equipment rotation")
            body["poses"].append((p,rot))
            distance = float(np.linalg.norm(p-body["home"]))
            if distance > body["peak"]:
                body["peak"], body["peak_at_s"] = distance, row["time_s"]
            body["peak_rotation"] = max(body["peak_rotation"], _angle(rot))
            body["touches"] += int(name in touched)

    def finish(self, row, pose_check):
        if self.context is None:
            if "room_pose" in row:
                self.report["status"] = "incomplete"
            return self.report
        complete = self.sampled == self.rows and self.rows > 0
        self.report.update(trace_replay=complete, pose_rows=self.sampled, trace_rows=self.rows)
        if self.cook:
            ctx = self.context["final_view"]
            pose_check(ctx["eye"], ctx["at"], ctx["fov"])
            require(ctx["inspection_only"] is True and self.context["sampled_Hz"] == 20,
                    "invalid room capture mode")
            close(self.context["final_time_s"], row["time_s"], "cook room clock mismatch")
            if self.bodies and not complete:
                self.report["issues"].append("cook equipment summary lacks per-tick poses")
            counts = ctx.get("visible_pixel_counts")
            if counts is not None:
                self._visibility(counts)
        else:
            ctx = self.context["context"]
            require(ctx["file"] == "room.jpg", "room image mismatch")
            pose_check(ctx["eye_m"], ctx["target_m"], ctx["fov_deg"])
            close(ctx["time_s"], row["time_s"], "room clock mismatch")
            close(ctx["sim_s"], row["sim_s"], "room simulation clock mismatch")
            self._visibility(ctx["visible_pixel_counts"])
        for name, body in self.bodies.items():
            item = body["item"]
            info = {"body":name, "label":item["label"], "support":item["support"]}
            if complete:
                pos, rot = body["poses"][-1]
                peak = body["peak"]
                displacement = float(np.linalg.norm(pos-body["home"]))
                excursion = float(max(np.linalg.norm(x-pos) for x,_ in body["poses"]))
                angle = max(_angle(r@rot.T) for _,r in body["poses"])
                stable = bool(len(body["poses"]) >= 21 and excursion < .002 and angle < 2)
                home = bool(peak < .01 and _angle(rot) < 5)
                support = item["support"].split("/")[-1]
                other = {k:round(v, 8) for k,v in body["contacts"].most_common() if k != support}
                info.update(stable_final=stable, within_home=home, peak_time_s=body["peak_at_s"],
                            excursion_last_s_mm=1000*excursion, rotation_last_s_deg=angle,
                            peak_rotation_deg=body["peak_rotation"],
                            non_support_contacts_Ns=other,
                            support_impulse_Ns=body["contacts"][support])
                if not (stable and home):
                    self.report["issues"].append(f"unstable or displaced equipment {name}")
                if body["peak_rotation"] >= 5:
                    self.report["issues"].append(f"inspect transient rotation of {name}")
            if self.cook:
                pos = _vector(item["end_xyz_m"])
                displacement = float(np.linalg.norm(pos - body["home"]))
                close(item["net_displacement_m"], displacement, "cook equipment net mismatch")
                peak = item["peak_displacement_m"]
                require(0 <= peak < math.inf and peak + 1e-6 >= displacement and
                        0 <= item["peak_rotation_deg"] <= 180, "invalid cook equipment peak")
                if complete:
                    close(body["peak"], peak, "cook room peak differs from trace")
                    close(body["peak_rotation"], item["peak_rotation_deg"], "cook room rotation differs from trace")
                    require(np.allclose(body["poses"][-1][0], pos, rtol=0, atol=1e-6),
                            "cook equipment end pose differs from trace")
                elif peak >= .01 or item["peak_rotation_deg"] >= 5:
                    self.report["issues"].append(f"inspect displacement or tilt of {name}")
            else:
                require(complete, "incomplete ops equipment pose history")
                for field, expected in (("displacement_mm",displacement*1000),
                                        ("peak_displacement_mm",peak*1000),
                                        ("excursion_last_s_mm",excursion*1000),
                                        ("rotation_last_s_deg",angle)):
                    close(item[field], expected, f"room {name} {field} mismatch")
                require(np.allclose(_vector(item["final_m"]), pos, atol=1e-6, rtol=0)
                        and np.allclose(item["final_rotation"], rot, atol=1e-6, rtol=0)
                        and item["contact_ticks"] == body["touches"]
                        and item["stable_final"] == stable and item["within_home"] == home,
                        "room motion summary differs from trajectory")
            info.update(peak_displacement_m=peak, net_displacement_m=displacement)
            self.report["items"].append(info)
        return self.report

    def _visibility(self, counts):
        require(all(type(v) is int and v>=0 for v in counts.values()) and
                sum(counts.values()) <= RGB[0]*RGB[1], "invalid context pixel counts")
        self.report["hidden_equipment"] = [n for n in self.bodies if not counts.get(n)]
        self.report["visible_pixel_counts"] = counts
        if self.bodies and len(self.report["hidden_equipment"]) == len(self.bodies):
            self.report["issues"].append("all contextual equipment outside final view")
