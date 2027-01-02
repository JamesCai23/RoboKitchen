"""Contiguous metric vertex buffers. No collision or heat solve in this module."""
import numpy as np
import ctypes as c
from pathlib import Path

lib=c.CDLL(str(Path.cwd()/'skin.so'))
lib.ring.argtypes=[c.c_int,c.c_int,c.c_double]+[c.c_void_p]*10
lib.normal.argtypes=[c.c_int]+[c.c_void_p]*3
lib.ring.restype=lib.normal.restype=None

def addresses(*arrays):
    return [x.ctypes.data for x in arrays]

def build(peel,p,col,crust,R,wet):
    from geometry import refine,SKIN_W
    if not hasattr(peel,'micro'):
        coverage=refine(peel.u+.32*peel.noise+.10*peel.ridge-.09*peel.domes)
        peel.micro=np.ascontiguousarray(np.column_stack([coverage,peel.bead,peel.crumb,peel.grain,peel.relief]),'d')
        delta=np.tile([-SKIN_W,SKIN_W],(len(peel.micro)//SKIN_W,1)).astype('i')
        idx=peel.sites//112
        delta[0,0]=delta[idx,0]=0
        delta[-1,1]=delta[idx-1,1]=0
        peel.delta=delta
    q=peel.fine_faces
    n=len(peel.micro)
    xyz=np.empty((n,3),'f')
    rgb=np.empty_like(xyz)
    film=np.empty(n)
    mask=np.empty(len(q),bool)
    buffers=[np.ascontiguousarray(x,'d') for x in (p,col,crust,peel.micro,R)]
    assert q.flags.c_contiguous and q.dtype==np.int32 and n==4*len(p) and R.shape==(3,3)
    lib.ring(n,len(q),wet,*addresses(*buffers,q,xyz,rgb,film,mask))
    return xyz,rgb,mask

def normals(peel,p):
    out=np.empty_like(p)
    assert p.dtype==np.float32 and p.flags.c_contiguous and len(p)==len(peel.delta)*448
    lib.normal(len(p),*addresses(p,peel.delta,out))
    return out
