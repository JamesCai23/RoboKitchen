"""Compile a private task specification into a discoverable robot package."""

import argparse
import re
from pathlib import Path

import yaml

from robokitchen.harness.suite import ROOM, validate
from robokitchen.harness.workspace import catalog
from robokitchen.tasks import ROOT, discover


def create(name, spec, root=ROOT, *, scene=None, task_id=None):
    if not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("Use a unique lowercase task name")
    if scene:
        if re.fullmatch(r"[0-9]{2}", scene):
            scene = "kitchen_" + scene
        path = f"scenes/{scene}/scene.usda"
        if spec.get("scene", path) != path:
            raise ValueError("The manifest and --scene select different rooms")
        spec = {**spec, "scene": path}
    spec = {k: v for k, v in spec.items() if k != "name"}
    checksum = validate(name, spec)
    if name in {"close_fridge", "split_zucchini"}:
        raise ValueError("Dedicated evaluator required")
    if (ROOT / f"{name}.py").exists():
        raise ValueError("Task ID would shadow a shared evaluator module")
    fields = ("scene", "goal", "food", "portion", "liquid_ml")
    if any(
        t["instruction"].strip().casefold() == spec["instruction"].strip().casefold()
        or all(t.get(key) == spec.get(key) for key in fields)
        for t in catalog().values()
    ):
        raise ValueError(
            "Duplicate goal or instruction. Reference variants share a task."
        )
    evaluator = "robot_goals" if spec["scene"] == ROOM else "station_goals"
    payload = yaml.safe_dump(
        dict(name=name, **spec), sort_keys=False, width=94, allow_unicode=True
    )
    scene_id = spec["scene"].split("/")[1][-2:]
    _, names = discover(root)
    if name in names or name in catalog():
        raise FileExistsError(f"Task name already in use: {name}")
    room = root / scene_id
    if task_id is None:
        used = [int(p.name) for p in room.glob("[0-9][0-9]")]
        task_id = f"{max(used, default=0) + 1:02}"
    if not re.fullmatch(r"(?!00)[0-9]{2}", task_id):
        raise ValueError("Use a task ID from 01 through 99")
    dst = room / task_id
    room.mkdir(parents=True, exist_ok=True)
    (room / "__init__.py").touch(exist_ok=True)
    dst.mkdir()
    (dst / "__init__.py").write_text("")
    (dst / "evaluator.py").write_text(
        f'from robokitchen.tasks.{evaluator} import measure, score\n\n__all__ = ["measure", "score"]\n'
    )
    # The catalog discovers a package through robot.yaml. Write it last.
    (dst / "robot.yaml").write_text(payload)
    return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("spec", type=Path)
    parser.add_argument(
        "--scene",
        metavar="SS",
        help="Set a missing scene or check that the manifest uses this room.",
    )
    parser.add_argument(
        "--task-id",
        metavar="TT",
        help="Two digits. Defaults to the next ID in the kitchen.",
    )
    args = parser.parse_args()
    checksum = create(
        args.name,
        yaml.safe_load(args.spec.read_text()),
        scene=args.scene,
        task_id=args.task_id,
    )
    print(discover(ROOT)[1][args.name], args.name, checksum)
