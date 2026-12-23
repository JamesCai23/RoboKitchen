"""Record physical surface samples for cut trials and robot preparation."""

import csv, json, time
import numpy as np
from robokitchen.behaviors.interaction.cutting import CFG, variants
from robokitchen.behaviors.interaction.cutting.trial import HotCut


class Capture:
    """Store deformed display geometry and the proxy at creation, separately."""

    def __init__(self):
        self.static = {}
        self.frames = {}

    def record(self, t):
        def keep(key, value):
            self.frames.setdefault(key, []).append(np.asarray(value, dtype=np.float32))

        for j, (b, pose, key) in enumerate(
            zip(t.bodies, t.motion.positions, ("a", "b") if t.split else ("whole",))
        ):
            x, R = pose
            u = b.displacement()
            rest, faces = b.binding()[:2]
            v = rest + u
            if key not in self.static:
                self.static[key + "_f"] = faces
                self.static[key + "_proxy"] = t.motion.proxies[j]
            keep(key + "_pose", np.c_[R, x])
            keep(key + "_xyz", v @ R.T + x)
            keep(key + "_mm", 1000 * np.linalg.norm(u, axis=1))
        if not t.split:
            x, R = t.motion.positions[0]
            f = t.front
            keep("edge", np.array([x + R @ f.point, R @ f.n, R @ f.axis, R @ f.up]))
        keep(
            "trace",
            [
                t.tick * t.dt,
                t.press,
                t.front.travel,
                t.rows[-1]["local_mm"],
                t.rows[-1]["peak_C"],
                t.rows[-1]["pan_to_food_J"],
            ],
        )

    def write(self, path):
        np.savez_compressed(path, **self.static, **self.frames)


def run(stage, out):
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    clock = []
    for label, kind, tool, warm in variants():
        start = time.perf_counter()
        with HotCut(stage, kind, tool, warm) as t:
            cap = Capture()
            core_s = 0.0
            for _ in range(round(CFG["duration_s"] * CFG["hz"])):
                before = time.perf_counter()
                t.step()
                core_s += time.perf_counter() - before
                cap.record(t)
            row = t.result()
            row["wall_s"] = time.perf_counter() - start
            row["solver_s"] = core_s
            row["solver_rtf"] = CFG["duration_s"] / core_s
            summaries[label] = row
            clock.extend(dict(trial=label, **r) for r in t.rows)
            print(
                "COOK TRIAL",
                label,
                row["entities"],
                row["peak_overlap_mm"],
                row["final"]["drift_mm"],
                flush=True,
            )
            cap.write(out / (label + ".npz"))
        (out / "summary.json").write_text(
            json.dumps(summaries, indent=2, allow_nan=False) + "\n"
        )
    with (out / "clock.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(clock[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(clock)
    print("COOK hot cut", len(summaries), flush=True)
