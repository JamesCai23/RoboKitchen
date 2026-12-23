"""Launched as a guarded child process. Import USD after starting Kit."""

import json
import os
import sys
import traceback
from pathlib import Path


def main():
    command, dest, marker, options = sys.argv[1:]
    out = Path(dest)
    options = json.loads(options)
    del sys.argv[1:]
    gpu = int(os.environ.get("GPU", "0"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("OMNICLIENT_HUB_MODE", "disabled")
    from isaacsim import SimulationApp

    threads = os.environ.get("R2S_THREADS", "8")
    app = SimulationApp(
        dict(
            headless=True,
            active_gpu=gpu,
            physics_gpu=0,
            multi_gpu=False,
            renderer="RayTracedLighting",
            extra_args=[
                "--/plugins/carb.tasking.plugin/threadCount=" + threads,
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=" + threads,
                "--/app/asyncRendering=false",
                "--/renderer/multiGpu/enabled=false",
            ],
        )
    )
    try:
        import omni.usd

        from robokitchen.data import asset_path

        from robokitchen import tasks

        name = options.get("task")
        spec = tasks.config(name) if name else {}
        if command in ("tote", "realtime") or spec.get("runtime") == "interactive":
            # The live scene owns its stage, including interactive GPU dynamics.
            stage = None
        else:
            ctx = omni.usd.get_context()
            file = spec.get("scene", "scenes/kitchen_01/scene.usda")
            if command == "pi1":
                file = "scenes/kitchen_01/pi1/playback.usdc"
            if not ctx.open_stage(str(asset_path(file))):
                raise RuntimeError(f"Cannot open {file}")
            for _ in range(6):
                app.update()
            stage = ctx.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
        if command == "run":
            tasks.run(
                name,
                app,
                stage,
                out,
                options["policy"],
                timing=options.get("timing"),
                latency_ms=options.get("latency_ms", 0),
            )
        elif command == "realtime":
            from robokitchen.backends.isaacsim.benchmark import verify

            verify(app, out)
        elif command == "tote":
            from robokitchen.backends.isaacsim.tote import run

            run(app, out, **options)
        elif command == "smoke":
            from robokitchen.tasks.skillet_mix.runtime import smoke

            smoke(stage, out)
        elif command == "fracture":
            from robokitchen.video.fracture import run

            run(stage, out)
        elif command == "skillet":
            from robokitchen.video.skillet import render

            render(stage, out, preview=options["preview"])
        elif command == "pi1":
            from robokitchen.video.replay import render

            render(app, stage, out, options["frames"])
        else:
            raise ValueError(command)
        Path(marker).touch()
        print("SIM_COMPLETE", flush=True)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
