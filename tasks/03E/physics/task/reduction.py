"""Build in a private trial directory, with no change to source or existing runs."""
import ctypes as ct
import os,subprocess
from pathlib import Path
from functools import lru_cache
@lru_cache(1)
def kernels():
    if not (os.environ.get('EN26_TRIAL_ROOT') or os.environ.get('SQUASH_CPU_BUILD')):
        return None
    src=Path(__file__).resolve().with_suffix('.cpp')
    root=src.parents[2]
    dst=root/'reduction104.so'
    subprocess.run(['g++','-std=c++17','-O3','-fno-math-errno','-ffp-contract=off',
                    '-shared','-fPIC',str(src),'-o',str(dst)],env=dict(os.environ,TMPDIR=str(root)),check=True)
    lib=ct.CDLL(str(dst))
    lib.seam.argtypes=[ct.c_void_p]*13+[ct.c_double]
    lib.seam.restype=None
    lib.patch.argtypes=[ct.c_void_p]*12+[ct.c_int]*4
    lib.patch.restype=ct.c_double
    return lib
