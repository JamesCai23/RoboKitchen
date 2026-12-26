"""Skillet action adapter and short installation check."""

import json
from contextlib import contextmanager
from . import DT, CFG
from .task import Action, Task, expert
from .service import Service


def recipe(instruction, observation):
    """Example policy using only the detached pan temperatures and recipe clock."""
    return expert(round(observation["t"], 4), float(observation["pan_C"].mean()))


@contextmanager
def environment(stage):
    """The reference, policy and smoke test share solver settings."""
    with Task(stage=stage, contact_layer_m=0.00055) as task:
        task.b.max_acceleration = 13.0
        task.b.yield_on_contact = True
        task.d.gap_exchange = True
        task.d.f.enable_patch(task.b)
        yield task


def run(app, stage, out, spec, controller, *, clock=None):
    from robokitchen.video.recording import record

    if (
        spec["robot_api_call_limit"] != round(CFG["duration_s"] / DT)
        or spec["control_hz"] != CFG["thermal_hz"]
    ):
        raise ValueError("Recipe and controller clocks disagree")
    initial = spec["initial_state"]
    if initial["pan_C"] != CFG["pan_C"] or initial["outside_pan"] != dict(
        zip(CFG["foods"], CFG["counts"])
    ):
        raise ValueError("Initial inventory differs from the recipe")

    def policy(obs):
        x = controller(obs)
        return x if isinstance(x, Action) else Action(**x)

    with environment(stage) as env:
        record(
            env,
            out,
            service=None if controller else Service(),
            policy=policy if controller else None,
            clock=clock,
        )


def smoke(stage, out):
    with environment(stage) as task:
        service = Service()
        for _ in range(260):
            report = task.step(service.command(task))
        if (
            task.events != ["load"]
            or task.b.escaped
            or task.d.maxpress <= 0
            or task.b.verified != task.world.tick
        ):
            raise RuntimeError("Missing load, contact or PhysX feedback")
        result = dict(
            backend=task.b.name,
            seconds=task.world.elapsed_s,
            ticks=task.world.tick,
            peak_force_N=task.d.maxpress,
            pan_C=report["pan_C"],
            escaped=task.b.escaped,
            readback_ticks=task.b.verified,
        )
        (out / "smoke.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(result, flush=True)
