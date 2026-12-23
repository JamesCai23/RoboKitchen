"""Data, playback and task launcher. Kit and CPU imports stay separate."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import data


def run_task(command, backend, out, stage=None, baseline=False):
    out.mkdir(parents=True, exist_ok=True)
    if command == "cut":
        from .tasks.hot_cut.trial import run

        run(stage, out)
        return
    from .evaluation.episode import check_full, verify_portions
    from .tasks.skillet_mix.recording import record
    from .tasks.skillet_mix.service import Service
    from .tasks.skillet_mix.task import Task

    native = backend == "isaacsim"
    options = dict(
        backend=backend, stage=stage, contact_layer_m=0.00055 if native else 0.0
    )
    policy = None if baseline else Service()
    if command == "smoke":
        with Task(**options) as task:
            task.b.max_acceleration = 13.0
            if native:
                task.d.f.enable_patch(task.b)
            for _ in range(260):
                report = task.step(policy.command(task) if policy else task.expert())
            if task.events != ["load"] or task.b.escaped or task.d.maxpress <= 0:
                raise RuntimeError("Load or turner contact failed")
            stats = dict(
                backend=task.b.name,
                seconds=task.world.elapsed_s,
                ticks=task.world.tick,
                peak_force_N=task.d.maxpress,
                pan_C=report["pan_C"],
                escaped=task.b.escaped,
            )
            if native:
                stats["readback_ticks"] = task.b.verified
                if stats["readback_ticks"] != stats["ticks"]:
                    raise RuntimeError("Missing material feedback")
            (out / "smoke.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False) + "\n"
            )
            print(stats, flush=True)
    elif command == "cook":
        stats = record(
            **options,
            out=out,
            cache=out,
            patch=native,
            acceleration=13.0,
            service=policy,
        )
        check_full(stats)
        print(json.dumps(verify_portions(out, stats), indent=2), flush=True)
    else:
        raise ValueError(command)


def main():
    parser = argparse.ArgumentParser(prog="robokitchen")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="Download and verify the pinned dataset")
    verify = sub.add_parser(
        "verify", help="Verify byte lengths, hashes and optionally USD composition"
    )
    verify.add_argument("--usd", action="store_true")
    sub.add_parser(
        "replay", help="Check the authored PI scene and report video and camera paths"
    )
    materials = sub.add_parser(
        "film-cut", help="Encode the hot and cold fracture trials side by side"
    )
    materials.add_argument("folder", type=Path)
    film = sub.add_parser("film", help="Render a completed skillet episode in Kit")
    film.add_argument("out", type=Path)
    film.add_argument(
        "--preview", action="store_true", help="Render one frame per shot"
    )
    review = sub.add_parser(
        "review", help="Check saved collision hulls and numerical ledgers"
    )
    review.add_argument("folder", type=Path)
    review.add_argument(
        "--visible",
        action="store_true",
        help="Rebuild and inspect displayed food meshes at every film frame",
    )
    for name, help in [
        ("smoke", "First load and turner pass, 13 s"),
        ("cook", "Full 830 s mixed skillet"),
        ("cut", "Hot and cold material trials"),
        ("render", "Render PI replay frames with RTX"),
    ]:
        job = sub.add_parser(name, help=help)
        job.add_argument("--out", type=Path, default=Path("runs") / name)
        if name in ("cook", "smoke"):
            job.add_argument(
                "--backend", choices=["mujoco", "isaacsim"], default="isaacsim"
            )
            job.add_argument(
                "--baseline",
                action="store_true",
                help="Disable sensor-based batch transfers",
            )
        if name == "render":
            job.add_argument("frames", nargs="+", type=int)
    a = parser.parse_args()
    if a.command == "fetch":
        print(data.fetch())
    elif a.command == "verify":
        print(data.verify())
        if a.usd:
            print(json.dumps(data.check_stages(), indent=2))
    elif a.command == "replay":
        from .renderers.visual.replay import inspect

        print(json.dumps(inspect(), indent=2))
    elif a.command == "film-cut":
        from .renderers.visual.hot_cut import movie

        movie(a.folder, a.folder / "materials.mp4")
    elif a.command == "review":
        from .evaluation.clearance import scan
        from .evaluation.episode import check_full, verify_portions

        stats = json.loads((a.folder / "summary.json").read_text())
        check_full(stats)
        print(verify_portions(a.folder, stats))
        if stats["backend"] == "isaacsim":
            print(scan(a.folder))
            if a.visible:
                from .evaluation.visible import check_movie

                print(check_movie(a.folder))
        elif a.visible:
            parser.error("Visible mesh review requires a native recording")
    elif getattr(a, "backend", None) == "mujoco":
        run_task(a.command, a.backend, a.out, baseline=a.baseline)
    else:
        from .backends.isaacsim.workload import run

        with TemporaryDirectory() as work:
            marker = Path(work) / "complete"
            result = run(
                [
                    a.command,
                    str(a.out.resolve()),
                    str(marker),
                    str(
                        int(
                            getattr(a, "baseline", False)
                            or getattr(a, "preview", False)
                        )
                    ),
                    *map(str, getattr(a, "frames", [])),
                ]
            )
            if result or not marker.exists():
                raise SystemExit(
                    f"Isaac job incomplete (exit {result}). See the Kit output."
                )

        if a.command == "film" and not a.preview:
            from .renderers.visual.movie import publish

            publish(a.out)


if __name__ == "__main__":
    main()
