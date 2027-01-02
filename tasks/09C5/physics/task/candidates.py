"""Culling and grid reductions on the host. No references outlive a call."""
import ctypes as ct
import numpy as np
from .finish import _lib

def array(x, dtype, shape):
    a=np.ascontiguousarray(x,dtype=dtype)
    if a.shape!=shape:raise ValueError(a.shape)
    return a

_I=np.ctypeslib.ndpointer(np.int64,ndim=1,flags='C_CONTIGUOUS')
_D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
_sweep=_lib.sweep
_sweep.argtypes=[ct.c_int,ct.c_int]+[_I]*4+[_D]*4
_sweep.restype=None

def sweep(a,b,x,y,height,lower):
    n,m=len(a),len(x)
    z,top=np.empty((2,n))
    if not m or len(b)!=n or len(y)!=m:raise ValueError('empty or mismatched grid')
    # drop() generates integer candidates in [-66,66] x [-45,45],
    # offset by samples in [-15,15]^2 around cell (90,90).
    if any(v.min() < -limit or v.max()>limit for v,limit in [(a,66),(b,45),(x,15),(y,15)]):
        raise ValueError('outside drop grid')
    _sweep(n,m,a,b,x,y,array(height,'d',(181,181)),array(lower,'d',(m,)),z,top)
    return z,top

_near=_lib.nearby
_near.argtypes=[ct.c_int]+[ct.c_void_p]*5+[ct.c_int,ct.c_void_p,ct.c_double,ct.c_void_p]
_near.restype=ct.c_int

class Candidates:
    def __init__(self,s):
        self.ids=np.empty(s.count,np.int64)
        self.x=array(s.x,'d',(s.count,3))
        self.owner=array(s.owner,np.int64,(s.count,))
        assert self.owner is s.owner and self.x is s.x
        self.addr=self.x.ctypes.data,self.owner.ctypes.data
        self.output=self.ids.ctypes.data
        self.planes=[array(e,'d',(len(e),4)) for e in s.planes]
        self.geometry=[(len(e),e.ctypes.data) for e in self.planes]

    def begin(self,w):
        n=len(self.geometry)
        self.pose=array(w.pose,'d',(n,7))
        self.rot=array(w.rot,'d',(n,3,3))
        self.p=self.pose.ctypes.data
        self.r=self.rot.ctypes.data

    def nearby(self,i,free,support):
        n=_near(len(free),free.ctypes.data,*self.addr,self.p+56*i,self.r+72*i,
                *self.geometry[i],support,self.output)
        return self.ids[:n]

_profiles=_lib.profiles
_profiles.argtypes=[ct.c_int,ct.c_int]+[_D]*5
_profiles.restype=None

def profiles(projected,bias,dz):
    m,n=projected.shape
    lower,upper=np.empty((2,m))
    _profiles(m,n,projected,array(bias,'d',(n,)),array(dz,'d',(n,)),lower,upper)
    return lower,upper
