"""Dataset, instruction tasks, evaluation and video."""

import argparse
import json
from pathlib import Path

from . import data, tasks
from .backends.isaacsim.launch import launch


def main():
    parser = argparse.ArgumentParser(prog="robokitchen")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download and verify the pinned dataset")
    check = sub.add_parser(
        "verify", help="Check data, optionally exercise the simulator"
    )
    check.add_argument(
        "--usd", action="store_true", help="Resolve all USD dependencies"
    )
    check.add_argument(
        "--smoke",
        action="store_true",
        help="Exercise the skillet for 13 simulated seconds",
    )
    check.add_argument(
        "--fracture", action="store_true", help="Run nine hot/cold material controls"
    )
    ls = sub.add_parser(
        "tasks", help="List robot instructions or show a task specification"
    )
    ls.add_argument("name", nargs="?", choices=tasks.catalog())
    run = sub.add_parser("run", help="Run one task and evaluate it")
    run.add_argument("name", choices=tasks.catalog())
    run.add_argument("--out", type=Path)
    run.add_argument(
        "--policy",
        metavar="MODULE:FUNCTION",
        help="Local Python policy(instruction, observation). Default is the assisted example.",
    )
    run.add_argument(
        "--video", action="store_true", help="Encode a local video after evaluation"
    )
    score = sub.add_parser("eval", help="Evaluate saved task evidence again")
    score.add_argument("folder", type=Path)
    score.add_argument(
        "--geometry",
        action="store_true",
        help="Also check skillet hulls and displayed surfaces",
    )
    vid = sub.add_parser("video", help="Encode a saved run or the archived pi1 clip")
    vid.add_argument("source", metavar="RUN_DIR|pi1")
    vid.add_argument(
        "--preview", action="store_true", help="Produce or locate stills only"
    )
    vid.add_argument(
        "--frames", nargs="+", type=int, help="Render selected pi1 frames in RTX"
    )
    vid.add_argument("--out", type=Path, help="Destination for pi1 only")
    a = parser.parse_args()
    if a.command == "fetch":
        print(data.fetch())
    elif a.command == "verify":
        print(data.verify())
        if a.usd:
            print(json.dumps(data.check_stages(), indent=2))
        for name in ("smoke", "fracture"):
            if getattr(a, name):
                launch(name, Path("runs") / name)
    elif a.command == "tasks":
        if a.name:
            print(json.dumps(tasks.config(a.name), indent=2, ensure_ascii=False))
        else:
            for name, s in tasks.catalog().items():
                print(name, s["instruction"], sep="  ")
    elif a.command == "video":
        from .video import publish

        print(publish(a.source, preview=a.preview, frames=a.frames, out=a.out))
    else:
        if a.command == "run":
            folder = a.out or Path("runs") / a.name
            if a.policy and a.policy.count(":") != 1:
                parser.error("Use --policy MODULE:FUNCTION")
            if folder.exists() and any(folder.iterdir()):
                parser.error("Select an empty --out directory to avoid mixing episodes")
            launch("run", folder, task=a.name, policy=a.policy)
        else:
            folder = a.folder
        result = tasks.evaluate(folder)
        print(json.dumps(result, indent=2))
        if a.command == "eval" and a.geometry:
            if result["task"] != "skillet_mix":
                parser.error("--geometry needs a skillet recording")
            from .evaluation.clearance import scan
            from .evaluation.visible import check_movie

            print(scan(folder))
            print(check_movie(folder))
        if a.command == "run" and a.video:
            from .video import publish

            print(publish(str(folder)))


if __name__ == "__main__":
    main()
