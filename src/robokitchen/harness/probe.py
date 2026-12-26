"""Regression checks for robot resets, negative controls and privileged fixtures."""

import json
import time

import numpy as np

from robokitchen.tasks import load_evaluator

from .reset import setup
from .suite import digest
from .workspace import catalog


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def run(app, out, names, positive=False):
    from robokitchen.backends.isaacsim.robot_camera import RobotCamera

    specs = catalog()
    results = {}
    env = None
    for name in names:
        spec = specs[name]
        print("RESET_START", name, flush=True)
        evaluator = load_evaluator(name)
        env = setup(app, spec, env)
        root = out / name
        root.mkdir()
        (root / "frames").mkdir()
        cook = spec["category"] == "cook"
        batch = spec.get("goal", {}).get("type") == "batch"
        if cook:
            from robokitchen.renderers.audio.microphone import Microphone

            env.microphone = Microphone()
        cam = RobotCamera(env, cook)
        samples = []
        initial = cam.capture(root, 0, 0)
        rows = [evaluator.measure(env)]

        def tick():
            env.step(60 // spec["control_hz"])
            rows.append(evaluator.measure(env))
            if cook and (len(rows) - 1) % 200 == 0:
                samples.append(
                    cam.capture(
                        root, 10 + len(samples), (len(rows) - 1) / spec["control_hz"]
                    )
                )
                write(root / "multimodal.json", samples)

        start = time.monotonic()
        for _ in range(spec["hold_ticks"] + 4):
            tick()
        elapsed = time.monotonic() - start
        try:
            verdict = evaluator.score(spec, rows)
            ok = not verdict["success"]
        except ValueError as exc:
            verdict = {"invalid": str(exc)}
            ok = False
        if "food" in spec:
            ok = (
                ok and not env.food.events and set(env.food.pieces) == set(spec["food"])
            )
        if batch:
            # A missing piece or failed cold reset also makes a no-op fail.
            checks = verdict.get("checks", {})
            ok = ok and checks.get("identity", False) and checks.get("cold", False)
        if name == "split_zucchini":
            ok = ok and rows[0]["food"]["pieces"]["prep_slice"]["support_N"] > 0
        ok = bool(
            ok
            and len(env.joints) == 20
            and np.isfinite(env.state()["joint_positions"]).all()
        )
        details = {
            "ok": ok,
            "score": verdict,
            "definition": digest(spec),
            "rtf": (len(rows) - 1) / spec["control_hz"] / elapsed,
            "initial": initial,
        }
        results[name] = details
        write(root / "stationary.json", dict(rows=rows, **details))
        print("RESET_RESULT", name, ok, verdict.get("invalid", ""), flush=True)
        if positive and ok and batch:
            # A single-serving load spring cannot establish a batch rollout.
            details.update(
                ok=False,
                fixture=dict(success=False, mode="batch fixture unavailable"),
            )
            cam.close()
            write(out / "resets.json", results)
            continue
        if not (cook and positive and ok):
            cam.close()
        write(out / "resets.json", results)
        if positive and ok:
            if name == "split_zucchini":
                from robokitchen.backends.isaacsim.integrated import run as cut

                env.subscription = None
                env.rgb.detach(env.rp)
                env.rp.destroy()
                env.sim.detach_stage()
                env.ctx.close_stage()
                env = None
                for _ in range(5):
                    app.update()
                job = root / "guide"
                job.mkdir()
                cut(app, job)
                trace = json.loads((job / "integrated.json").read_text())
                details["fixture"] = dict(
                    success=all(trace["checks"].values()),
                    rtf=trace["rtf"],
                    mode="guided blade load",
                    checks=trace["checks"],
                )
            else:
                from .fixtures import run as exercise

                begin = time.monotonic()
                held = len(rows)
                mode = exercise(env, spec, rows, tick)
                for _ in range(spec["hold_ticks"] + 4):
                    tick()
                elapsed = time.monotonic() - begin
                final = evaluator.score(spec, rows)
                if not cook:
                    cam = RobotCamera(env, False)
                end = cam.capture(root, 1, (len(rows) - 1) / spec["control_hz"])
                cam.close()
                details["fixture"] = dict(
                    **final,
                    mode=mode,
                    steps=len(rows) - 1,
                    rtf=(len(rows) - held) / spec["control_hz"] / elapsed,
                    view=end,
                )
                write(root / "fixture.json", dict(rows=rows, **details["fixture"]))
            details["ok"] = bool(
                details["fixture"]["success"]
                and details["fixture"].get("steps", 0) <= spec["max_steps"]
            )
            print(
                "FIXTURE_RESULT",
                name,
                details["ok"],
                str(details["fixture"].get("checks"))[:420],
                flush=True,
            )
            write(out / "resets.json", results)
    if env is not None:
        env.subscription = None
