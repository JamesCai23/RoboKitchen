"""Live triangle temperatures intersected with same-exposure RTX depth."""
import ctypes as ct
import numpy as np
from process import here
lib=ct.CDLL(str(here/'librays.so'))
draw=lib.project
draw.restype=None
draw.argtypes=[ct.c_int]*2+[ct.c_void_p]*9+[ct.c_double]*2
box=lib.bounds
box.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
box.restype=None

def extent(points):
    e=np.empty((2,3),'f')
    box(len(points),points.ctypes.data,e.ctypes.data)
    return e

def project(items,matrix,fx,fy):
    z=np.full((162,288),np.inf,'f');c=np.zeros_like(z);idx=np.zeros_like(z,'i')
    matrix=np.ascontiguousarray(matrix,'d')
    for _,p,f,_,T,part,e in items:
        draw(len(p),len(f),*(v.ctypes.data for v in (p,f,part,T,matrix,e,z,c,idx)),fx,fy)
    return z,c,idx

def register(projected,d):
    z,c,idx=projected
    residual=np.full_like(d,np.inf)
    np.subtract(z,d,out=residual,where=np.isfinite(z)&np.isfinite(d))
    ok=(idx>0)&(np.abs(residual)<(.001+.002*np.minimum(1.,d)))
    ck=np.zeros_like(idx,'<u2')
    ck[ok]=np.clip(np.rint((273.15+c[ok].astype('d'))*100),1,65535)
    return ck,np.where(ok,idx,0).astype('uint16'),z,residual,np.where(ok,c,np.nan)

carry_quarters=lib.quarters
carry_quarters.argtypes=[ct.c_int]+[ct.c_void_p]*5
carry_quarters.restype=None
different=lib.changed
different.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
different.restype=ct.c_int

def changed(a,b):
    if a is b:return False
    if a.shape!=b.shape or a.dtype!=b.dtype:return True
    # Mesh blocks are immutable packed float32/int32 arrays.
    if not (a.flags.c_contiguous and b.flags.c_contiguous):return not np.array_equal(a,b)
    return bool(different(a.ctypes.data,b.ctypes.data,a.nbytes))
