"""Read-only EN26 bindings. The CLI writes only to stdout."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ROBOKITCHEN_EN26_ROOT", HERE.parents[2])).expanduser().resolve()
IDS = tuple(f"{i:02d}{suffix}" for i in range(1, 11)
            for suffix in ("C1", "C2", "C3", "C4", "C5", "E", "M", "P"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


PROTOCOL = read(HERE / "protocol.json")
# A source checkout and a wheel use the same files, with no second catalog.
_source = HERE.parents[2] / "tasks"
TASKS = (_source if HERE.parent.parent.name == "src" and
         (HERE.parents[2] / "pyproject.toml").is_file() else HERE.parent / "tasks")
BUDGET = {key: PROTOCOL[key] for key in ("review_s", "simulation_budget_s", "wall_budget_s")}
check(BUDGET == dict(review_s=600, simulation_budget_s=10800, wall_budget_s=14400)
      and PROTOCOL["budget_rule"] == "first_of_simulation_or_wall_including_release",
      "invalid EN26 trial limits")


def config(task):
    check(task in IDS, f"Unknown EN26 ID {task}")
    cfg = read(TASKS / task / "config.json")
    check(cfg["task_id"] == task and cfg["kitchen"] == task[:2], f"{task} config ID")
    check(cfg["protocol"] == PROTOCOL["version"] and cfg["budget"] == BUDGET,
          f"{task} timing differs from the active protocol")
    check(cfg["build"] == PROTOCOL["build"] and cfg["reset"] == f"scenes/en26/{task}/scene.usda"
          and cfg["station"] == f"scenes/en26/{task}/station.json",
          f"{task} scene binding differs from the installed release")
    return cfg


def resolve(root=ROOT, tasks=IDS):
    """Use the installed release in both input modes. Local research trees cannot override it."""
    result = {}
    for key in tasks:
        cfg = config(key)
        folder = TASKS / key
        rules = folder / "criteria.json"
        text = folder / "instructions.json"
        spec = read(rules)
        check(cfg["build"] == PROTOCOL["build"] and spec["id"] == key
              and cfg["revision"] == spec["revision"], f"{key} mismatched release")
        check(spec["timing"]["release_s"] == cfg["release_s"]
              and spec["timing"]["control_hz"] == PROTOCOL["control_hz"]
              and [p["id"] for p in spec["checkpoints"][1:]] == cfg["progress_milestones"],
              f"{key} timing or milestones disagree")
        milestones = [p["id"] for p in spec["checkpoints"]]
        check(milestones[0] == "reset" and milestones[-1] == ("served" if "C" in key else "released")
              and len(milestones) == len(set(milestones)), f"{key} invalid checkpoints")
        result[key] = dict(cfg, lots=len(read(text).get("ingredients", ())),
                           paths={"contract": str(rules), "source": str(text),
                                  "scene": cfg["reset"]})
    return result


def public_text(record, root=ROOT):
    return read(TASKS / record["task_id"] / "instructions.json")
