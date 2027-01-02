"""Exact, current-sample geometry. No USD access or mutable state on the native side."""
import ctypes as C
import numpy as np
from pxr import UsdGeom,Vt

_vessel=_film=None

def bind(lib):
    global _vessel,_film
    _vessel=lib.optical_vessel
    _vessel.argtypes=[C.c_int]*3+[C.c_void_p]*5
    _vessel.restype=None
    _film=lib.optical_film
    _film.argtypes=[C.c_int]*2+[C.c_void_p]*3+[C.c_double]*4+[C.c_int]+[C.c_void_p]*5
    _film.restype=C.c_int

def vessel(mesh,top,layers):
    if _vessel is None:return False
    top=np.ascontiguousarray(top,dtype=np.float64)
    wall=np.ascontiguousarray(layers,dtype=np.float64)
    m,n,d=top.shape
    if d!=3 or m<2 or n<2 or wall.shape!=(len(layers),n,3):raise ValueError('Vessel dimensions')
    xyz=np.empty(((m+len(layers))*n,3),np.float32)
    normal=np.empty_like(xyz)
    extent=np.empty((2,3),np.float32)
    _vessel(m,n,len(layers),*(a.ctypes.data for a in (top,wall,xyz,normal,extent)))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal))
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
    return True

def film(mesh,x,y,h,bed,spacing,level):
    if _film is None or any(np.ndim(s) for s in spacing):return None
    x,y,h=(np.ascontiguousarray(v,dtype=np.float64) for v in (x,y,h))
    if x.shape!=h.shape or y.shape!=h.shape or h.ndim!=2:raise ValueError('Surface dimensions')
    # A wet node belongs to at most six triangles. A clipped triangle
    # contributes no more than four output vertices. Keep exact-size Vt arrays.
    limit=min(2*(h.shape[0]-1)*(h.shape[1]-1),6*np.count_nonzero(bed+h>level))
    if not limit:return False
    count=np.empty(limit,np.int32)
    xyz=np.empty((4*limit,3),np.float32)
    normal=np.empty_like(xyz)
    extent=np.empty((2,3),np.float32)
    nverts=np.empty(1,np.int32)
    nf=_film(*h.shape,x.ctypes.data,y.ctypes.data,h.ctypes.data,bed,level,*spacing,limit,
             *(a.ctypes.data for a in (count,xyz,normal,extent,nverts)))
    if nf<0:raise RuntimeError('Surface exceeded allocation')
    if nf==0:return False
    n=int(nverts[0])
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(count[:nf]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(n,dtype=np.int32)))
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz[:n]))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal[:n]))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
    mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    return True
