"""Publish video from recorded state. Only RTX frame rendering starts Kit."""

from pathlib import Path
import shutil
import subprocess


def publish(source, *, preview=False, frames=None, out=None):
    from robokitchen.demos import identify, config
    from robokitchen.backends.isaacsim.launch import launch

    if source == "pi1":
        dest = Path(out or "runs/pi1")
        dest.mkdir(parents=True, exist_ok=True)
        if frames or preview:
            indices = frames or [0, 539, 1078]
            if any(i < 0 or i >= 1079 for i in indices):
                raise ValueError("PI frames must be 0 through 1078")
            launch("pi1", dest, frames=indices)
            return dest
        from .replay import inspect

        path = dest / "pi1.mp4"
        shutil.copyfile(inspect()["movie"], path)
        return path
    if frames is not None or out is not None:
        raise ValueError(
            "--frames and --out are for pi1. Episode videos stay in their run directory."
        )
    folder = Path(source)
    if (folder / "tote.json").exists():
        from .tote import render

        return render(folder, preview)
    task = identify(folder)
    if task == "skillet_mix":
        launch("skillet", folder, preview=preview)
        if preview:
            return folder / "draft"
        from .movie import publish as encode

        encode(folder)
        return folder / "cook.mp4"
    if task == "fracture":
        from .hot_cut import movie

        path = folder / "materials.mp4"
        movie(folder, path, preview=preview)
        return folder / "zucchini.png" if preview else path
    if task == "slice_zucchini":
        from .hot_cut import single

        return single(folder, preview)
    if task == "clean_kitchen":
        if preview:
            return folder / "frames"
        path = folder / "cleanup.mp4"
        spec = config(task)
        import csv

        with (folder / "edit.csv").open() as f:
            edit = list(csv.DictReader(f))
        if (
            not edit
            or int(edit[-1]["step"]) != spec["robot_api_call_limit"]
            or any(
                int(r["frame"]) != i or not (folder / f"frames/{i:04}.jpg").is_file()
                for i, r in enumerate(edit)
            )
        ):
            raise ValueError("Missing cleanup video frames")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-threads",
                "2",
                "-framerate",
                str(spec["control_hz"]),
                "-i",
                str(folder / "frames/%04d.jpg"),
                "-frames:v",
                str(len(edit)),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )
        return path
    raise ValueError(task)
