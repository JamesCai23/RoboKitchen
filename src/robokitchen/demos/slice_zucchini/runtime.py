"""Guided knife, full material solver and native fragment motion."""

import json


def reference(obs):
    from robokitchen.behaviors.interaction.cutting import CFG

    t = obs["t"] + 1 / CFG["hz"]
    return dict(
        feed_mm=max(0.0, t - CFG["contact_s"]) * CFG["feed_m_s"] * 1000,
        limit_N=CFG["tools"]["knife"]["load_N"]
        if CFG["contact_s"] < t <= CFG["load_end_s"] and obs["bodies"] == 1
        else 0.0,
    )


def run(app, stage, out, spec, controller, *, clock=None):
    from robokitchen.behaviors.interaction.cutting.trial import HotCut, CFG
    from robokitchen.video.fracture import Capture

    initial = spec["initial_state"]
    capture = Capture()
    if spec["control_hz"] != CFG["hz"]:
        raise ValueError("Knife clock mismatch")
    with HotCut(
        stage,
        initial["ingredient"],
        initial["tool"],
        initial["warm"],
        offset_mm=initial["offset_mm"],
        yaw_deg=initial["yaw_deg"],
    ) as env:
        for k in range(spec["robot_api_call_limit"]):
            t = (k + 1) * env.dt
            if controller or clock:
                obs = (
                    dict(env.rows[-1])
                    if env.rows
                    else dict(t=0.0, bodies=1, support_N=0.0, damage=0.0, cut_mm=0.0)
                )
                a = (
                    clock.action(obs, dict(feed_mm=0.0, limit_N=0.0))
                    if clock
                    else controller(obs)
                )
                feed, load = float(a["feed_mm"]) / 1000, float(a["limit_N"])
            else:
                feed = max(0.0, t - CFG["contact_s"]) * CFG["feed_m_s"]
                load = (
                    env.tool["load_N"]
                    if CFG["contact_s"] < t <= CFG["load_end_s"] and not env.split
                    else 0.0
                )
            if not (
                0 <= feed <= 0.05 and 0 <= load <= spec["evaluation"]["max_load_N"]
            ):
                raise ValueError("Invalid guided knife control")
            env.advance((feed, load))
            env.rows[-1].update(limit_N=load, feed_mm=feed * 1000)
            capture.record(env)
            if clock:
                clock.advance()
        data = dict(result=env.result(), samples=env.rows)
        capture.write(out / "cut.npz")
        (out / "summary.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
