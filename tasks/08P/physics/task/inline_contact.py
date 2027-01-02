"""Native loops for the same double-precision triangular cutter samples."""
import ctypes as C
import subprocess,os
from pathlib import Path
import numpy as np
from .contact import SPAN,RAIL,WIDTH,BEVEL
from .surface import N

def build():
    global _flank,_crossings,_covered,_clipped
    dll=Path.cwd()/'local_contact.so'
    src=Path(__file__).resolve().with_name('local_contact.cpp')
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(src),'-o',str(dll)],check=True)
    api=C.CDLL(str(dll))
    INT=C.c_int;PTR=C.c_void_p;D=C.c_double
    _covered=api.covered
    _covered.argtypes=[INT,PTR,PTR,PTR];_covered.restype=D
    _clipped=api.clip_faces
    _clipped.argtypes=[INT,PTR,INT,PTR,PTR,PTR,PTR];_clipped.restype=None
    _flank=api.flank
    _flank.argtypes=[INT,PTR,PTR,INT,D,D,D,D,PTR]
    _flank.restype=None
    _crossings=api.edge_inside
    _crossings.argtypes=[INT,INT,PTR,D,D,PTR]
    _crossings.restype=INT

def flank(face,score,sign):
    face=np.ascontiguousarray(face,dtype=np.float64)
    assert face.shape[1:]==(3,)
    if score is not None:
        score=np.ascontiguousarray(score,dtype=np.float64)
        assert score.shape==(len(face),)
    out=np.empty(7)
    _flank(len(face),face.ctypes.data,None if score is None else score.ctypes.data,
           sign,SPAN,RAIL,WIDTH,BEVEL,out.ctypes.data)
    return out

def edge_hit(p,edge):
    p=np.ascontiguousarray(p,dtype=np.float64)
    assert p.shape[1:]==(3,) and not len(p)%N
    v=np.empty(3)
    return v if _crossings(len(p),N,p.ctypes.data,edge,SPAN,v.ctypes.data) else None

def covered(tri,score,w):
    score=np.ascontiguousarray(score,np.float64);w=np.ascontiguousarray(w,np.float64)
    return _covered(len(tri),tri.ctypes.data,score.ctypes.data,w.ctypes.data)

def clipped(tri,score):
    score=np.ascontiguousarray(score,np.float64)
    t=np.empty((len(tri)*2,3),np.int32)
    edges=np.empty((len(tri)*2,2),np.int32)
    size=np.empty(2,np.int32)
    _clipped(len(tri),tri.ctypes.data,len(score),score.ctypes.data,t.ctypes.data,edges.ctypes.data,size.ctypes.data)
    return t[:size[0]],edges[:size[1],0],edges[:size[1],1]
