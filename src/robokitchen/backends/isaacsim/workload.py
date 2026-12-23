"""Local Linux resource limits for an Isaac process across all worktrees.

The file lock is host- and account-specific. The monitor only controls the
process it starts. Host-wide settings and other jobs are never modified.
"""

import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MiB = 1024**2
GiB = 1024**3


def status(gpu, child=None):
    mem = {
        k.split(":")[0]: int(k.split()[1]) * 1024
        for k in Path("/proc/meminfo").read_text().splitlines()
        if k.startswith(("MemTotal:", "MemAvailable:"))
    }
    free, total, used, temp = map(
        int,
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        .strip()
        .split(","),
    )
    rss = 0
    if child is not None:
        try:
            rss = int(Path(f"/proc/{child}/statm").read_text().split()[1]) * os.sysconf(
                "SC_PAGE_SIZE"
            )
        except (FileNotFoundError, ProcessLookupError, IndexError):
            pass
    disk = shutil.disk_usage(".")
    return dict(
        timestamp=int(time.time()),
        host=socket.gethostname(),
        gpu=gpu,
        system_gib=round(shutil.disk_usage("/").free / GiB, 2),
        disk_gib=round(disk.free / GiB, 2),
        volume_gib=round(disk.total / GiB, 2),
        available_gib=round(mem["MemAvailable"] / GiB, 2),
        total_gib=round(mem["MemTotal"] / GiB, 2),
        rss_gib=round(rss / GiB, 2),
        vram_mib=free,
        capacity_mib=total,
        utilization=used,
        temperature=temp,
        load_1m=round(os.getloadavg()[0], 2),
        cpus=os.cpu_count() or 1,
    )


def problems(s, starting):
    trouble = []
    if s["available_gib"] < min(
        96 if starting else 48, s["total_gib"] * (0.32 if starting else 0.15)
    ):
        trouble.append("host memory")
    if s["rss_gib"] > min(40, s["total_gib"] * 0.55):
        trouble.append("Isaac memory")
    if s["system_gib"] < (7 if starting else 4):
        trouble.append("system disk")
    if s["disk_gib"] < min(
        140 if starting else 90, max(12, s["volume_gib"] * (0.12 if starting else 0.08))
    ):
        trouble.append("working disk")
    if s["vram_mib"] < min(
        20000 if starting else 3072, s["capacity_mib"] * (0.75 if starting else 0.07)
    ):
        trouble.append("GPU memory")
    if s["temperature"] >= (79 if starting else 87):
        trouble.append("GPU temperature")
    if starting and (s["load_1m"] > s["cpus"] * 1.25 or s["utilization"] > 55):
        trouble.append("busy host or GPU")
    return trouble


def run(args, *, worker=None, timeout_s=None):
    gpu = int(os.environ.get("GPU", "0"))
    home = Path.home() / ".cache" / "real2sim"
    home.mkdir(parents=True, exist_ok=True)
    folder = Path("output/logs")
    folder.mkdir(parents=True, exist_ok=True)
    with (home / (socket.gethostname() + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stop = time.monotonic() + 1200
        while True:
            s = status(gpu)
            why = problems(s, True)
            if not why:
                break
            if time.monotonic() > stop:
                raise RuntimeError("Capacity timeout: " + str(why))
            print("RESOURCE_WAIT", why, s, flush=True)
            time.sleep(30)
        print("RESOURCE_START", s, flush=True)
        candidates = sorted(os.sched_getaffinity(0))
        count = min(len(candidates), 10, max(2, len(candidates) // 5))
        os.sched_setaffinity(0, candidates[-count:])
        os.nice(8)
        with (
            tempfile.TemporaryDirectory(
                prefix="isaac-tmp-", dir=folder.resolve()
            ) as tmp,
            (folder / f"resource_{os.getpid()}.jsonl").open("w") as log,
        ):
            env = dict(
                os.environ,
                TMPDIR=tmp,
                OMP_NUM_THREADS="2",
                PXR_WORK_THREAD_LIMIT=str(count),
            )
            env["R2S_THREADS"] = str(count)
            entry = (
                [str(worker)]
                if worker is not None
                else ["-m", "robokitchen.backends.isaacsim.worker"]
            )
            child = subprocess.Popen(
                [sys.executable, *entry, *args],
                env=env,
            )

            def interrupt(sig, frame):
                raise KeyboardInterrupt

            previous = signal.signal(signal.SIGTERM, interrupt)
            strikes = 0
            started = time.monotonic()
            try:
                while child.poll() is None:
                    if timeout_s is not None and time.monotonic() - started > timeout_s:
                        raise TimeoutError("Kit exceeded the worker wall budget")
                    try:
                        s = status(gpu, child.pid)
                        why = problems(s, False)
                    except (OSError, subprocess.SubprocessError, ValueError) as exc:
                        why = ["monitor: " + str(exc)]
                    if log.tell() > 8 * MiB:
                        log.seek(0)
                        log.truncate()
                    log.write(json.dumps(dict(**s, warnings=why)) + "\n")
                    log.flush()
                    strikes = strikes + 1 if why else 0
                    if strikes >= 2 or "host memory" in why or "system disk" in why:
                        raise RuntimeError(
                            "Isaac stopped to protect shared capacity: " + str(why)
                        )
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                signal.signal(signal.SIGTERM, previous)
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            return child.returncode


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
