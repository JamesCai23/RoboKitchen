"""CLI for isolated robot episodes. No provider is selected implicitly."""

import json
from pathlib import Path

from robokitchen.tasks import task_name

from .workspace import catalog


def add(sub):
    agent = sub.add_parser("agent", help="Run a robot task via RoboWild-Harness")
    agent.add_argument(
        "robot_task", type=task_name, metavar="SS/TT", help="Task ID or name"
    )
    agent.add_argument(
        "--runner-python",
        type=Path,
        required=True,
        help="Python from the separate RoboWild-Harness environment",
    )
    agent.add_argument(
        "--backend", choices=("script", "codex", "claude"), required=True
    )
    agent.add_argument("--model", help="Optional model for the chosen provider")
    agent.add_argument(
        "--script", type=Path, help="Local script using only the public robot SDK"
    )
    agent.add_argument(
        "--instruction",
        choices=("goal", "recipe", "video", "video_recipe"),
        default="goal",
    )
    agent.add_argument(
        "--reference",
        type=Path,
        help="Public procedure text or local demonstration video",
    )
    agent.add_argument(
        "--reference-times-s",
        type=float,
        nargs="+",
        metavar="S",
        help="One to eight reviewed times in the source clip. Omit for uniform sampling.",
    )
    agent.add_argument(
        "--audio",
        action="store_true",
        help="Record time-aligned egocentric WAV windows",
    )
    agent.add_argument(
        "--thermal",
        action="store_true",
        help="Include visible pan and food surface temperatures",
    )
    agent.add_argument(
        "--timing", choices=("realtime", "offline", "latency"), default="realtime"
    )
    agent.add_argument("--latency-ms", default=0, type=int)
    agent.add_argument(
        "--timeout", default=None, type=int, help="Wall budget in seconds"
    )
    agent.add_argument("--out", type=Path, required=True)


def run(a, parser):
    from robokitchen.backends.isaacsim.launch import launch
    from robokitchen.data import verify

    from .evaluate import evaluate

    spec = catalog()[a.robot_task]
    if a.timeout is None:
        a.timeout = spec.get("timeout_s", 300)
    if spec["category"] == "cook":
        a.audio = True
        a.thermal = True
    if (a.backend == "script") != (a.script is not None) or (
        a.model and a.backend == "script"
    ):
        parser.error("Use --script only with --backend script and no model")
    if (a.instruction == "goal" and a.reference is not None) or (
        a.instruction in ("video", "video_recipe") and a.reference is None
    ):
        parser.error("Video requires --reference. Goal accepts no reference.")
    if a.reference_times_s is not None:
        times = a.reference_times_s
        if (
            a.instruction not in ("video", "video_recipe")
            or len(times) > 8
            or times != sorted(set(times))
            or not all(0 <= v < float("inf") for v in times)
        ):
            parser.error("Use increasing source times with video or video_recipe.")
    if (
        a.latency_ms < 0
        or (a.latency_ms and a.timing != "latency")
        or not 1 <= a.timeout <= 3600
    ):
        parser.error("Check --timeout (1–3600 s) and --latency-ms (latency mode only)")
    options = vars(a).copy()
    options.pop("command")
    out = options.pop("out")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Select a fresh --out for each attempt")
    for key in ("script", "reference", "runner_python"):
        file = options[key]
        if file is not None:
            if not file.is_file():
                parser.error(f"Missing file for {key}")
            # Resolving a virtualenv symlink can select a different interpreter.
            options[key] = str(file.absolute())
    print(verify())
    launch("agent", out, **options)
    print(json.dumps(evaluate(out), indent=2))
