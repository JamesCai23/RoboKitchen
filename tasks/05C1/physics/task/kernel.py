"""Compile in the private run directory. All input arrays remain owned during calls."""
import ctypes as ct,subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache

@lru_cache(None)
def api():
 src=Path(__file__).with_name('visible.cpp')
 lib=src.parents[2]/'surface110.so'
 subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
 dll=ct.CDLL(str(lib))
 dll.ribbon_floor.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*8
 dll.ribbon_floor.restype=ct.c_int
 dll.ribbon_push.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*6
 dll.ribbon_push.restype=None
 for name,args in [('ribbon_force','ipppppp'),('ribbon_impulses','iiipppp'),('ribbon_arcs','iipppppppp'),('ribbon_feet','iiippp'),('capfield','ippppp'),('normals','iipppp'),('meat','iipppppp'),('cast_world','iippppppfppp')]:
  func=getattr(dll,name)
  func.argtypes=[dict(i=ct.c_int,p=ct.c_void_p,f=ct.c_float)[a] for a in args]
  func.restype=None
 dll.support.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*8
 dll.support.restype=ct.c_double
 dll.ballistic.argtypes=[ct.c_int,ct.c_double,ct.c_void_p]
 dll.ballistic.restype=None
 dll.cloud.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*7
 dll.cloud.restype=None
 dll.register_rays.argtypes=[ct.c_int]*2+[ct.c_void_p]*11
 dll.register_rays.restype=ct.c_int
 return dll
def addresses(*args):
 return [a.ctypes.data for a in args]
def normal_bounds(v,f):
 norm=np.empty_like(v);box=np.empty((2,3),'f')
 api().normals(len(v),len(f),*addresses(v,f,norm,box))
 return norm,box
