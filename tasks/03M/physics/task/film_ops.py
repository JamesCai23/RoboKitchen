"""Native double-precision free-surface kernels with exact NumPy fallback."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np


@lru_cache(maxsize=1)
def load():
    path = Path(__file__).with_name("film_kernel.cpp")
    try:
        with tempfile.TemporaryDirectory(prefix="rtfilm_", dir=Path.cwd()) as temp:
            target = Path(temp)/"film_ops.so"
            subprocess.run(["c++", "-O3", "-std=c++17", "-ffp-contract=off", "-fno-math-errno",
                            "-fPIC", "-shared", str(path), "-o", str(target)], check=True)
            lib = ct.CDLL(str(target))
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(f"Using original NumPy film kernel. Compiler unavailable: {error}")
        return None
    f64, i32, bit = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64,np.int32,np.bool_))
    f32=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
    lib.refinement.argtypes=[ct.c_int]+[f64]*8+[ct.c_double,i32]
    lib.refinement.restype=ct.c_double
    lib.split_mesh.argtypes=[i32,bit,ct.c_int,ct.c_int,ct.c_int,i32,i32]
    lib.split_mesh.restype=ct.c_int
    lib.compact_fields.argtypes=[i32,ct.c_int]+[f64]*6+[f32]*6
    lib.compact_fields.restype=None
    lib.make_patch.argtypes=[f64,i32,ct.c_int,ct.c_double,f64,f64,f64,f64,f64]
    lib.make_patch.restype=None
    lib.patch_distance.argtypes=[f64,i32,ct.c_int,f64,ct.c_int,f64]
    lib.patch_distance.restype=None
    lib.contact_sphere.argtypes=[ct.c_int,f64,f64,f64,ct.c_int,f64,f64,f64,f64,i32,f64]
    lib.contact_sphere.restype=None
    pointers=np.ctypeslib.ndpointer(dtype=np.uintp,flags="C_CONTIGUOUS")
    lib.first_witness.argtypes=[ct.c_int,f64,f64,f64,ct.c_int,pointers,ct.c_double,f64,ct.c_double,
                                i32,i32,i32,f64,f64]
    lib.first_witness.restype=ct.c_int
    lib.submerged.argtypes=[ct.c_int,f64,i32,ct.c_int,pointers,ct.c_double,ct.c_double,f64,bit]
    lib.submerged.restype=None
    lib.accumulate_faces.argtypes = [f64,i32,ct.c_int,f64,bit,bit]
    lib.wave_slopes.argtypes = [f64,i32,ct.c_int,f64,ct.c_int,f64]
    lib.optical_fields.argtypes = [f64,f64,f64,f64,ct.c_int,f64,*([ct.c_double]*5),f64,f64,f64,f64]
    for func in (lib.accumulate_faces, lib.wave_slopes, lib.optical_fields):
        func.restype = None
    return lib


def ranks(faces, vertices):
    """Dense inverse in original ascending vertex order, including empty groups."""
    selected=np.zeros(vertices, bool)
    selected[faces]=True
    used=np.flatnonzero(selected)
    lookup=np.empty(vertices, np.int32)
    lookup[used]=np.arange(len(used),dtype=np.int32)
    return used, lookup[faces]
