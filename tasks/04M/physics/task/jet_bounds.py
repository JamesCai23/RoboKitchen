"""Return (pixel,triangle) pairs in the order used by the original projector."""
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np


@lru_cache(maxsize=1)
def load():
    func=ct.CDLL(os.environ['JET_LIB']).select_faces
    f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    func.argtypes=[f64,ct.c_int,f64,f64,ct.c_int,i64,i64,ct.c_int64]
    func.restype=ct.c_int64
    return func


def candidates(xyz,hits,tolerance):
    xyz,hits,tolerance=(np.ascontiguousarray(x,dtype=np.float64) for x in (xyz,hits,tolerance))
    if xyz.shape!=(len(xyz),3,3) or hits.shape!=(len(hits),3) or tolerance.shape!=(len(hits),):
        raise ValueError('Bad dimensions for optical projection')
    if len(xyz)>=2**31 or len(hits)>=2**31:raise ValueError('Unexpected native scene dimensions')
    n=16*len(hits)
    while True:
        pairs=np.empty((2,n),np.int64)
        count=load()(xyz,len(xyz),hits,tolerance,len(hits),*pairs,n)
        if count<0:raise MemoryError('Cannot allocate live jet bounds')
        if count<=n:return pairs[0,:count],pairs[1,:count]
        n=count
