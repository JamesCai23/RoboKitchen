"""Same wet-grid interpolation and vertex reductions as sweat67."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

_smooth=ct.CDLL(str(Path(os.environ['EN26_TRIAL_ROOT'])/'kit_runtime'/'smooth.so')).smooth
_smooth.argtypes=(ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p)
_smooth.restype=None

def smooth(p,f):
    p=np.ascontiguousarray(p,np.float32)
    f=np.ascontiguousarray(f,np.int32)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or f.ndim!=2 or f.shape[1]!=4:
        raise ValueError('Invalid surface dimensions')
    if f.size and (f.min()<0 or f.max()>=len(p)):raise ValueError('Invalid quad indices')
    normal=np.empty_like(p)
    bounds=np.empty((2,3),np.float32)
    _smooth(p.ctypes.data,len(p),f.ctypes.data,len(f),normal.ctypes.data,bounds.ctypes.data)
    return normal,bounds

@lru_cache(None)
def cubic_basis(n):
    # Local linspace endpoints can shift an interior abscissa by one ULP.
    # Keep every distinct coordinate of this lattice, not a rounded key.
    pts=np.unique(np.concatenate([np.linspace(i,j,5*(j-i)+1)
                  for i in range(n) for j in range(i,n)]))
    basis=np.stack([map_coordinates(row,[pts],order=3,mode='nearest')
                    for row in np.eye(n)],axis=1)
    return pts,basis

@lru_cache(256)
def spline(n,a,b):
    # The nearest-edge cubic interpolant is separable and linear in its input.
    # Only the 1-D stencil is cached. Every field is reconstructed per exposure.
    points=np.linspace(a,b,5*(b-a)+1)
    pts,basis=cubic_basis(n)
    return basis[np.searchsorted(pts,points)]

def compact(ff):
    seen=np.bincount(ff.ravel())!=0
    return np.flatnonzero(seen),(np.cumsum(seen)-1)[ff.ravel()]
