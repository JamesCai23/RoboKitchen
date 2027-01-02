"""Fused, CPU-vectorized evaluation of the existing free surfaces for imaging."""
import ctypes as ct
import os
import subprocess
from pathlib import Path
import numpy as np


lib=None
def prepare(runtime):
    global lib
    output=Path(runtime)/'mousse_height.so'
    source=Path(__file__).with_suffix('.cpp')
    # Only display vertices. No solver translation unit is built with these options.
    obj=Path(runtime)/'mousse_height.o'
    subprocess.run(['g++','-c','-fPIC','-std=c++17','-O3','-march=native',
                    '-fopenmp-simd','-ffast-math','-ffp-contract=off',str(source),
                    '-o',str(obj)],check=True,env=dict(os.environ,TMPDIR=str(runtime)))
    # Link separately to keep global floating-point flags intact in the physics process.
    subprocess.run(['g++','-shared',str(obj),'-o',str(output)],check=True,env=dict(os.environ,TMPDIR=str(runtime)))
    lib=ct.CDLL(str(output))
    ar=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.whites.argtypes=[ct.c_int,ar,ar,ar,ar]
    f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    lib.mix.argtypes=[ct.c_int]+[ar]*5+[ct.c_int]*2+[ar]*3+[ct.c_int]
    # Short, bounded byte comparisons need no thread handoff. Longer
    # surface kernels above and below still release the GIL.
    lib.equal_grid=ct.PyDLL(str(output)).equal_grid
    lib.equal_grid.argtypes=[ct.c_size_t,ct.c_void_p,ct.c_void_p]
    lib.equal_grid.restype=ct.c_int
    lib.vessel.argtypes=[ct.c_int]*4+[ar]*7+[ct.c_int,f32,ar,f32,ct.c_int,
                         ct.c_int,ct.c_int,ar,ar,ar,f32,ct.c_int,ar,ct.c_int]
    lib.vessel.restype=lib.mix.restype=lib.whites.restype=None

    idx=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.strip_layout.argtypes=[ct.c_int,ar,ar,ar,f32,idx,ar,ar]
    lib.strip_layout.restype=None

def identical(a,b):
    if a is None or a.shape!=b.shape or a.dtype!=b.dtype:return False
    if lib is None or not (a.flags.c_contiguous and b.flags.c_contiguous):
        return np.array_equal(a,b)
    return bool(lib.equal_grid(a.nbytes,a.ctypes.data,b.ctypes.data))

def vectors(points):
    """Construct a new, unshared Vec3f array. Never edit published Vt storage."""
    from pxr import Vt, Gf
    xyz=np.ascontiguousarray(points,dtype=np.float32).reshape(-1,3)
    # Flatten the source for USD's general strided-buffer importer.
    if len(xyz)<1024:
        return Vt.Vec3fArray.FromBuffer(xyz.ravel())
    # The owning constructor and a mutable element write force private,
    # contiguous storage before any view exists. The Python Vt buffer is
    # exported read-only for COW. Only use a native bulk initialization
    # on our new allocation, never on a value obtained from USD or a cache.
    owned=Vt.Vec3fArray(len(xyz))
    owned[0]=Gf.Vec3f(0.)
    dst=np.asarray(owned)
    if (dst.shape==xyz.shape and dst.dtype==xyz.dtype and dst.flags.c_contiguous
            and isinstance(dst.base,memoryview) and dst.base.obj is owned):
        ct.memmove(dst.ctypes.data,xyz.ctypes.data,xyz.nbytes)
        if identical(np.asarray(owned),xyz):return owned
    return Vt.Vec3fArray.FromBuffer(xyz.ravel())
