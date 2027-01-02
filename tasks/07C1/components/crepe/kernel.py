"""Compile the selected food kernels privately. Never write into the selected payload."""
from pathlib import Path
import ctypes, os, platform, subprocess, tempfile
from functools import lru_cache
DIR=Path(__file__).resolve().parent.parent
source=None

def bind(payload):
    global source
    chosen=Path(payload).resolve()/'task'
    if source is not None and chosen!=source:
        raise RuntimeError("Cannot switch 07C1 kernel revision inside a live episode")
    for filename in ("ribbon.cpp","enthalpy.cpp","surface.cpp"):
        if not (chosen/filename).is_file():raise FileNotFoundError(chosen/filename)
    source=chosen

@lru_cache(maxsize=1)
def load():
    if source is None:raise RuntimeError("Select the payload before creating food")
    with tempfile.TemporaryDirectory(dir=DIR,prefix='.build-') as stage:
        lib=Path(stage)/'peel.so'
        cpu='-mcpu=native' if platform.machine() in ('arm64','aarch64') else '-march=native'
        args=['c++','-std=c++17','-O3',cpu,'-ffp-contract=off','-fno-math-errno',
              '-fno-trapping-math','-fPIC','-shared']
        args.extend(str(source/f) for f in ('ribbon.cpp','enthalpy.cpp','surface.cpp'))
        subprocess.run([*args,'-o',str(lib)],cwd=stage,check=True,
            env={**os.environ,'TMPDIR':stage,'CLANG_MODULE_CACHE_PATH':stage})
        return ctypes.CDLL(str(lib))
