"""Mass per column. The kernel is constant, all parcel inputs are live."""
import ctypes as ct
import os
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d

N=65
DX=.005
lib=ct.CDLL(str(Path(os.environ['EN26_TRIAL_ROOT'])/'kit_runtime'/'smooth.so'))
depth=lib.depth
depth.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_double,ct.c_void_p]
depth.restype=None

@lru_cache(None)
def weights(width):
    r=int(4*width+.5)
    assert 0<r<N//2
    delta=np.zeros(2*r+1);delta[r]=1
    return gaussian_filter1d(delta,width,mode='constant')[r:]

def smooth_mass(p,m,width=2.1):
    if not len(m):return np.zeros((N,N))
    p=np.ascontiguousarray(p,np.float64)
    m=np.ascontiguousarray(m,np.float64)
    if p.ndim!=2 or p.shape[1]<2 or m.shape!=(len(p),):raise ValueError('Parcel dimensions')
    w=weights(width)
    result=np.empty((N,N))
    depth(p.ctypes.data,p.shape[1],m.ctypes.data,len(m),len(w)-1,w.ctypes.data,DX,result.ctypes.data)
    return result

def gradient_at(field,indices):
    # Same central differences, including the one-sided outer boundary.
    i,j=indices.T
    x1=np.minimum(i+1,N-1);x0=np.maximum(i-1,0)
    y1=np.minimum(j+1,N-1);y0=np.maximum(j-1,0)
    return np.column_stack(((field[x1,j]-field[x0,j])/((x1-x0)*DX),
                            (field[i,y1]-field[i,y0])/((y1-y0)*DX)))

# All inputs belong to the live parcel solver, in contiguous SI arrays.
P=ct.c_void_p
lib.pressure.argtypes=[ct.c_int,ct.c_double]+[P]*9+[ct.c_int,P,P]
lib.flight.argtypes=[ct.c_int,ct.c_double]+[P]*5
lib.pressure.restype=lib.flight.restype=None
lib.gather.argtypes=[ct.c_int,ct.c_double]+[P]*12
lib.leaf_push.argtypes=[ct.c_int,ct.c_int]+[P]*8
lib.gather.restype=lib.leaf_push.restype=None

def gather(p,plates,radius,fields):
    vessel=np.empty(len(p),np.int64)
    floor,base,white=np.empty((3,len(p)))
    lib.gather(len(p),radius,p.ctypes.data,plates.ctypes.data,
               *(None if field is None else field.ctypes.data for field in fields),
               vessel.ctypes.data,floor.ctypes.data,base.ctypes.data,white.ctypes.data)
    return floor,vessel,base,white

def pressure(f,h,ground,plates):
    args=(len(f.p),h,f.p.ctypes.data,f.v.ctypes.data,f.support.ctypes.data,
          f.base.ctypes.data,f.white.ctypes.data,ground.ctypes.data,
          f.soft.ctypes.data,f.phase.ctypes.data,plates.ctypes.data)
    for j,(a,w) in f.heights.items():
        lib.pressure(*args,j,a.ctypes.data,w.ctypes.data)

def flight(f,h,free,plates):
    lib.flight(len(f.p),h,f.p.ctypes.data,f.v.ctypes.data,free.ctypes.data,
               f.thick.ctypes.data,plates.ctypes.data)

lib.leaf_caps.argtypes=[ct.c_int,ct.c_int]+[P]*8
lib.leaf_caps.restype=None
