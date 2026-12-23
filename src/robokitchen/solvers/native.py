"""Build a bundled C++ solver on first use outside the read-only package."""

import hashlib
import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


@lru_cache
def library(name):
    source, flags = {
        "volume": ("atmosphere/volume.cpp", []),
        "food_fem": ("deformable/fem.cpp", ["-I/usr/include/eigen3", "-DNDEBUG"]),
    }[name]
    src = Path(__file__).parent / source
    compiler = os.environ.get("CXX", "g++")
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        *flags,
    ]
    key = hashlib.sha256(
        src.read_bytes() + repr((cmd, platform.machine())).encode()
    ).hexdigest()[:20]
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
        / "robokitchen"
        / "kernels"
    )
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"{name}-{key}.so"
    if not dest.exists():
        with TemporaryDirectory(dir=cache) as work:
            tmp = Path(work) / dest.name
            subprocess.run([*cmd, str(src), "-o", str(tmp)], check=True)
            tmp.replace(dest)
    return dest
