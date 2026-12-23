"""Run the same physical valves, drain and doors used by the live viewer."""

from copy import deepcopy
import json


def reference(obs):
    return {
        4: {"dial_0": 0, "dial_2": 0},
        13: {"tap": 0, "drain": 1},
        21: {"fridge": 0, "freezer": 0},
    }.get(obs["step"], {})


def run(app, stage, out, spec, controller, *, clock=None):
    from robokitchen.backends.isaacsim.live import Kitchen
    from robokitchen.video.cleanup import Capture

    env = Kitchen(app, adaptive_tote=clock is not None)
    setup = spec["initial_state"]
    for name, value in setup["controls"].items():
        env.live.set(name, value)

    def advance(steps, timer=None):
        count = steps
        while steps:
            env.step(min(steps, 4))
            steps -= min(steps, 4)
            if steps and timer:
                timer.pace(1.0 - steps / count)

    advance(setup["settle_steps"])
    samples = [dict(step=0, **env.live.stats)]
    capture = Capture(env, out, spec)
    capture.record(0)
    policy = controller or reference
    for step in range(1, spec["robot_api_call_limit"] + 1):
        obs = deepcopy(samples[-1])
        controls = clock.action(obs, {}) if clock else policy(obs)
        if not isinstance(controls, dict):
            raise ValueError("Expected appliance commands")
        for name, value in controls.items():
            if (
                name not in {*env.live.valves, *env.live.doors, "drain"}
                or type(value) not in (float, int)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid control {name}")
            env.live.set(name, value)
        advance(60 // spec["control_hz"], clock)
        samples.append(dict(step=step, **env.live.stats))
        capture.record(step)
        if clock:
            clock.advance()
    if env.idle_tote:
        (out / "tote_events.json").write_text(json.dumps(env.idle_tote.events) + "\n")
    (out / "states.json").write_text(
        json.dumps(samples, indent=2, allow_nan=False) + "\n"
    )
