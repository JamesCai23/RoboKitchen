"""Launched as a guarded child process. Import USD after starting Kit."""

import os
import sys
import traceback
from pathlib import Path


def main():
    command, out, marker, baseline, *frames = sys.argv[1:]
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

        ctx = omni.usd.get_context()
        file = "pi1/playback.usdc" if command == "render" else "scene.usda"
        if not ctx.open_stage(str(asset_path("scenes/kitchen_01/" + file))):
            raise RuntimeError(f"Cannot open {file}")
        for _ in range(6):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if command == "film":
            from robokitchen.renderers.visual.skillet import render

            render(stage, Path(out), preview=baseline == "1")
        elif command == "render":
            from robokitchen.renderers.visual.replay import render

            render(app, stage, Path(out), list(map(int, frames)))
        else:
            from robokitchen.cli import run_task

            run_task(command, "isaacsim", Path(out), stage, baseline == "1")
        Path(marker).touch()
        print("SIM_COMPLETE", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
