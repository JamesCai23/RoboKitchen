"""Demand-driven live session using the benchmark's resource guard."""

import os
from pathlib import Path
import sys
import time

from robokitchen import data
from robokitchen.backends.isaacsim.workload import run


def prepare():
    os.umask(0o077)
    dest = Path(os.environ.setdefault("RK_STATE", f"/dev/shm/rk-{os.getuid()}"))
    dest.mkdir(mode=0o700, exist_ok=True)
    if (
        dest.is_symlink()
        or not dest.is_dir()
        or dest.stat().st_uid != os.getuid()
        or dest.stat().st_mode & 0o077
    ):
        raise PermissionError("RK_STATE must be an owner-only directory")
    return dest


def serve(probe=False):
    dest = prepare()
    gpu = str(int(os.environ.get("GPU", "0")))
    os.environ.update(
        GPU=gpu, CUDA_VISIBLE_DEVICES=gpu, ROBOKITCHEN_ASSETS=str(data.root())
    )
    data.verify()
    if probe:
        os.environ.setdefault("RK_REPORT", str(Path("runs/kitchen-probe").resolve()))
        return run([], worker=Path(__file__).with_name("probe.py").resolve())
    first = True
    while True:
        try:
            requested = (dest / "demand").stat().st_mtime
        except FileNotFoundError:
            requested = 0
        if first or time.time() - requested < 4:
            first = False
            try:
                result = run([], worker=Path(__file__).with_name("worker.py").resolve())
            except (OSError, RuntimeError) as exc:
                print("Waiting for capacity:", exc, flush=True)
                result = 1
            if result:
                time.sleep(30)
        else:
            time.sleep(0.5)


if __name__ == "__main__":
    if sys.argv[1:] == ["web"]:
        import server

        prepare()
        server.main()
    elif sys.argv[1:] == ["sim"]:
        serve()
    elif sys.argv[1:] == ["probe"]:
        raise SystemExit(serve(probe=True))
    else:
        raise SystemExit("Specify web, sim or probe")
