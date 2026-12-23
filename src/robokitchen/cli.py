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
    check.add_argument(
        "--tote",
        metavar="CASE",
        nargs="*",
        help="Run all tote checks or list case IDs to select tests",
    )
    check.add_argument(
        "--profile",
        choices=["live", "original", "wide", "seams", "balanced", "webbing"],
        help="Tote construction for the isolated test",
    )
    check.add_argument(
        "--realtime",
        action="store_true",
        help="Benchmark RGB, appliances and loaded tote wake-up",
    )
    check.add_argument("--repeat", type=int, help="Repeat each tote case from reset")
    check.add_argument(
        "--out", type=Path, help="New directory for tote or realtime evidence"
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
    run.add_argument(
        "--timing",
        choices=("offline", "latency", "realtime"),
        help="Record synchronous, delayed or wall-clock control",
    )
    run.add_argument(
        "--latency-ms",
        type=int,
        default=0,
        help="Fixed simulated observation-to-action delay",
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
        if a.realtime and a.tote is not None:
            parser.error("Use distinct runs for --realtime and --tote")
        if a.realtime:
            target = a.out or Path("runs/realtime")
            if target.exists() and any(target.iterdir()):
                parser.error("Select an empty --out for the benchmark")
        if a.tote is None and (
            a.repeat is not None or a.profile or (a.out and not a.realtime)
        ):
            parser.error("--repeat, --profile and --out require --tote")
        if a.tote is not None:
            from .evaluation.tote import CASES, evaluate

            profile = "webbing" if a.profile in (None, "live") else a.profile
            names = a.tote or [
                key for key in CASES if profile == "webbing" or key != "handle"
            ]
            if "handle" in names and profile != "webbing":
                parser.error("The viewer handle test requires the webbing profile")
            if len(set(names)) != len(names) or set(names) - CASES.keys():
                parser.error("Select distinct tote cases from " + ", ".join(CASES))
            if a.repeat is not None and a.repeat < 1:
                parser.error("--repeat must be positive")
            target = a.out or Path("runs/tote")
            if target.exists() and any(target.iterdir()):
                parser.error(
                    "Select an empty --out directory to avoid mixing tote trials"
                )
        print(data.verify())
        if a.tote is not None:
            launch(
                "tote",
                target,
                names=names,
                repeats=a.repeat or 1,
                profile=profile,
            )
            evaluate(target)
            print(target / "evaluation.json")
        if a.realtime:
            launch("realtime", target)
            print(target / "benchmark.json")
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
            if a.latency_ms < 0 or (a.latency_ms and a.timing != "latency"):
                parser.error(
                    "--latency-ms needs --timing latency and a nonnegative value"
                )
            if a.timing and a.name == "skillet_mix" and not a.policy:
                parser.error(
                    "Timed skillet_mix requires --policy. Assisted service directly moves food."
                )
            launch(
                "run",
                folder,
                task=a.name,
                policy=a.policy,
                timing=a.timing,
                latency_ms=a.latency_ms,
            )
        else:
            folder = a.folder
        if a.command == "eval" and (folder / "tote.json").exists():
            if a.geometry:
                parser.error("--geometry is specific to skillet episodes")
            from .evaluation.tote import evaluate

            evaluate(folder)
            print(folder / "evaluation.json")
            return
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
