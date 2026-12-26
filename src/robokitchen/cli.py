"""Dataset, instruction tasks, evaluation and video."""

import argparse
import json
from pathlib import Path

from . import data, demos, tasks
from .backends.isaacsim.launch import launch
from .harness import cli as robot_cli
from .harness import suite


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
    check.add_argument(
        "--integrated",
        action="store_true",
        help="Probe live knife contact and two foods in the same robot kitchen",
    )
    check.add_argument(
        "--room",
        choices=[f"kitchen_{i:02}" for i in range(2, 11)],
        help="Exercise a standalone baseline room from a dataset containing it",
    )
    check.add_argument(
        "--appliances",
        action="store_true",
        help="Test coupled devices and sensors in kitchens 02–05",
    )
    check.add_argument("--repeat", type=int, help="Repeat each tote case from reset")
    check.add_argument(
        "--out",
        type=Path,
        help="New directory for tote, integrated or realtime evidence",
    )
    robot_cli.add(sub)
    ls = sub.add_parser(
        "tasks", help="List robot instructions or show a task specification"
    )
    demo_names = demos.catalog()

    def select(value):
        return value if value in demo_names else tasks.task_name(value)

    ls.add_argument(
        "name", nargs="?", type=select, metavar="SS/TT", help="Task ID, name or demo"
    )
    ls.add_argument(
        "--scene",
        metavar="SS",
        help="Scene number (01–10) or kitchen name",
        type=lambda v: f"kitchen_{v}" if v.isdigit() else v,
        choices=[f"kitchen_{i:02}" for i in range(1, 11)],
    )
    ls.add_argument("--category", choices=suite.CATEGORIES)
    ls.add_argument(
        "--check", action="store_true", help="Validate robot task definitions offline"
    )
    ls.add_argument(
        "--fixtures",
        action="store_true",
        help="Also test feasibility with private physics fixtures. Requires --probe.",
    )
    ls.add_argument(
        "--probe",
        type=Path,
        metavar="OUT",
        help="Run robot resets and negative controls in Isaac Sim",
    )
    run = sub.add_parser("run", help="Run one task and evaluate it")
    run.add_argument("name", choices=demos.catalog())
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
        if (
            sum(
                [
                    a.realtime,
                    a.integrated,
                    a.tote is not None,
                    a.room is not None,
                    a.appliances,
                ]
            )
            > 1
        ):
            parser.error("Run each hardware check separately")
        if a.realtime or a.integrated or a.room or a.appliances:
            target = a.out or (
                Path("runs") / a.room
                if a.room
                else Path("runs/appliances")
                if a.appliances
                else Path("runs/integrated" if a.integrated else "runs/realtime")
            )
            if target.exists() and any(target.iterdir()):
                parser.error("Select an empty --out for the benchmark")
        if a.tote is None and (
            a.repeat is not None
            or a.profile
            or (a.out and not (a.realtime or a.integrated or a.room or a.appliances))
        ):
            parser.error(
                "Use --repeat and --profile with --tote, --out with a hardware check"
            )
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
        if a.appliances:
            launch("appliances", target)
            print(target / "checks.json")
        if a.room:
            data.asset_path(f"scenes/{a.room}/interaction.json")
            launch("room", target, room=a.room)
            print(target / "checks.json")
        if a.realtime:
            launch("realtime", target)
            print(target / "benchmark.json")
        if a.integrated:
            launch("integrated", target)
            print(target / "integrated.json")
        if a.usd:
            print(json.dumps(data.check_stages(), indent=2))
            count = suite.check_bindings(data.root(), robot_cli.catalog())
            print(f"Validated {count} task definitions against the installation")
        for name in ("smoke", "fracture"):
            if getattr(a, name):
                launch(name, Path("runs") / name)
    elif a.command == "agent":
        robot_cli.run(a, parser)
    elif a.command == "eval" and (a.folder / "robot.json").is_file():
        if a.geometry:
            parser.error("--geometry is only for skillet episodes")
        from .harness.evaluate import evaluate

        print(json.dumps(evaluate(a.folder), indent=2))
    elif a.command == "tasks":
        if a.fixtures and not a.probe:
            parser.error("--fixtures requires --probe")
        if a.scene or a.category or a.check or a.probe:
            suite.run(a)
        elif a.name in robot_cli.catalog():
            print(json.dumps(robot_cli.catalog()[a.name], indent=2))
        elif a.name:
            print(json.dumps(demos.config(a.name), indent=2, ensure_ascii=False))
        else:
            for name, s in demos.catalog().items():
                print("[demo]", name, s["instruction"], sep="  ")
            for name, s in robot_cli.catalog().items():
                print(
                    "[robot]", tasks.identifier(name), name, s["instruction"], sep="  "
                )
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
        result = demos.evaluate(folder)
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
