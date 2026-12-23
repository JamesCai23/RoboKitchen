"""Compile a private task specification into a discoverable robot package."""

import argparse
from pathlib import Path

import yaml

from robokitchen.harness.suite import ROOM, validate
from robokitchen.harness.workspace import catalog
from robokitchen.tasks import ROOT


def create(name, spec, root=ROOT, *, scene=None):
    if scene:
        path = f"scenes/{scene}/scene.usda"
        if spec.get("scene", path) != path:
            raise ValueError("The manifest and --scene select different rooms")
        spec = {**spec, "scene": path}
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
    payload = yaml.safe_dump(spec, sort_keys=False, width=94, allow_unicode=True)
    dst = root / name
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
        choices=[f"kitchen_{n:02}" for n in range(1, 6)],
        help="Set a missing scene or check that the manifest uses this room.",
    )
    args = parser.parse_args()
    print(create(args.name, yaml.safe_load(args.spec.read_text()), scene=args.scene))
