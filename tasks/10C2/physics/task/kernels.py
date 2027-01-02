import ctypes as ct
from pathlib import Path
import numpy as np

lib=ct.CDLL(str(Path(__file__).resolve().parents[1]/'surface.so'))
ptr=ct.c_void_p
lib.oven_steps.argtypes=[ct.c_int]*4+[ct.c_double]+[ptr]*12
lib.oven_steps.restype=ct.c_double
lib.shell.argtypes=[ct.c_int]*2+[ptr]*6
lib.shell.restype=None
lib.extrema.argtypes=[ct.c_int,ptr,ptr]
lib.extrema.restype=None

def heat(b,n,shut,inside,dial):
    boundary=np.array([b.ovenT,b.tray.t],float)
    coverage=np.minimum(1,np.array([p.glaze for p in b.pieces])/1.25)
    on=np.array([p.support=='tray' for p in b.pieces],float)
    arrays=(boundary,b.masses,*b.full,b.loss,b.sets,b.expansion,b.brown,coverage,on)
    ds=lib.oven_steps(n,shut,inside,b.case=='cold',dial,*(a.ctypes.data for a in arrays))
    b.ovenT,b.tray.t=map(float,boundary)
    if ds:b.sound(3,ds,b.tray.p)

def bounds(points):
    out=np.empty((2,3),'f')
    lib.extrema(len(points),points.ctypes.data,out.ctypes.data)
    return out

lib.refresh_temperature.argtypes=[ct.c_int]*2+[ptr]*3
lib.refresh_temperature.restype=None
lib.cut_floor.argtypes=[ct.c_double,ct.c_double,ct.c_int,ct.c_double]+[ptr]*3
lib.cut_floor.restype=None
lib.compact.argtypes=[ct.c_int]*3+[ptr]*6
lib.compact.restype=ct.c_int
lib.normals.argtypes=[ct.c_int]*2+[ptr]*3
lib.normals.restype=None

def compact(group,tri,wet,melt):
    keep=np.empty(wet.size,'i')
    dst=np.empty_like(tri)
    n=ct.c_int()
    nf=lib.compact(group,len(tri),wet.size,tri.ctypes.data,wet.ctypes.data,melt.ctypes.data,
                   keep.ctypes.data,dst.ctypes.data,ct.byref(n))
    return keep[:n.value],dst[:nf]

def normals(p,f):
    a=np.empty_like(p)
    lib.normals(len(p),len(f),p.ctypes.data,f.ctypes.data,a.ctypes.data)
    return a
lib.outside.argtypes=[ptr,ptr]
lib.outside.restype=ct.c_int

lib.flow.argtypes=[ct.c_int,ct.c_double]+[ptr]*9
lib.flow.restype=None
lib.conduction.argtypes=[ct.c_int]+[ct.c_double]*3+[ptr]*8
lib.conduction.restype=None
lib.film.argtypes=[ct.c_int]+[ptr]*8
lib.film.restype=None
lib.coating.argtypes=[ct.c_int]*2+[ptr]*10
lib.coating.restype=None

lib.difference.argtypes=[ct.c_int]+[ptr]*5
lib.difference.restype=None
lib.project_parts.argtypes=[ct.c_int]+[ptr]*6
lib.project_parts.restype=None
lib.dressed.argtypes=[ct.c_double,ct.c_double,ct.c_int,ct.c_double]+[ptr]*15
lib.dressed.restype=None

lib.pack_parts.argtypes=[ct.c_int]+[ptr]*5
lib.pack_parts.restype=None
def pack_parts(rows,nv,nf):
    parts=np.asarray(rows,dtype=np.intp)
    xyz=np.empty((nv,3),'f')
    indices=np.empty((nf,3),'i')
    rgb=np.empty_like(xyz)
    boxes=np.empty((len(rows),2,3),'f')
    lib.pack_parts(len(rows),*(a.ctypes.data for a in (parts,xyz,indices,rgb,boxes)))
    return xyz,indices,rgb,boxes

lib.press.argtypes=[ct.c_int]+[ct.c_double]*8+[ptr]*10
lib.press.restype=None
lib.exchange_face.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ptr]*13
lib.exchange_face.restype=None
lib.service_piece.argtypes=[ct.c_int]+[ptr]*8+[ct.c_double]+[ptr]*8
lib.service_piece.restype=None

lib.same_bytes.argtypes=[ct.c_size_t,ptr,ptr]
lib.same_bytes.restype=ct.c_int
def changed(a,b):
    """Published buffers are immutable. Avoid a full temporary bool plane."""
    if a is b:return False
    if a is None or a.shape!=b.shape or a.dtype!=b.dtype:return True
    if not (a.flags.c_contiguous and b.flags.c_contiguous):
        return not np.array_equal(a,b)
    return not lib.same_bytes(a.nbytes,a.ctypes.data,b.ctypes.data)
lib.visible_parts.argtypes=[ct.c_int,ptr,ptr]
lib.visible_parts.restype=ct.c_int
lib.merge_planes.argtypes=[ct.c_int,ptr]
lib.merge_planes.restype=None
