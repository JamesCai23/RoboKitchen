"""Render the root task index and task pages from the installed task definitions."""
from pathlib import Path
import argparse

from robokitchen.data import DATASET, REVISION
from robokitchen.en26 import IDS, config
from robokitchen.en26.card import prompt

ROOT = Path(__file__).resolve().parents[1]
BASE = f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}"


def pages():
    rows = [
        "# RoboKitchen tasks", "",
        "Choose a task by kitchen and ID. Each link opens its goal, starting state, timing and instructions. "
        "The 50 recipes also include all ingredient amounts.", "",
        "**80 tasks** · 10 kitchens · [Evaluation](../docs/evaluation.md) · "
        f"[Scenes and assets](https://huggingface.co/datasets/{DATASET})", "",
        "| ID | Kitchen | Task | Type |", "| --- | --- | --- | --- |",
    ]
    for key in IDS:
        cfg = config(key)
        name = cfg["title"].replace("|", "&#124;")
        group = "Cooking" if "C" in key else "Kitchen operation"
        rows.append(f"| [{key}]({key}/) | {cfg['kitchen']} | [{name}]({key}/) | {group} |")
        page = prompt(key) + (
            "\n---\n\n[All tasks](../) · [Instructions](instructions.json) · "
            f"[Configuration](config.json) · [OpenUSD reset]({BASE}/{cfg['reset']}) · "
            f"[Station]({BASE}/{cfg['station']}) · [Behavior](behavior.py) · "
            "[Physics](physics/) · [Criteria](criteria.json) · [Run](../../docs/runtime.md)\n"
        )
        yield ROOT / "tasks" / key / "README.md", page
    yield ROOT / "tasks/README.md", "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, content in pages():
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Outdated task page {path}")
        else:
            path.write_text(content, encoding="utf-8")
