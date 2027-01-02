"""Contiguous NumPy views for the local C++17 kernels."""
import ctypes as ct
from pathlib import Path
import numpy as np

c=ct.CDLL(str(Path(__file__).with_name('support.so')))
def array(dtype,ndim,write=False):
    flags=('C_CONTIGUOUS','ALIGNED')+(('WRITEABLE',) if write else ())
    return np.ctypeslib.ndpointer(dtype=dtype,ndim=ndim,flags=flags)
D=array('d',2)
F=array('f',2)
I=ct.c_int
c.advance.argtypes=[array('d',2,True),D,array('d',3,True),I,I,array('d',1,True)]
c.advance.restype=I
c.deposit.argtypes=[array('d',3,True),D,I,D]
c.normals.argtypes=[F,array('i',2),array('f',2,True),I,I]
c.spatial_index.argtypes=[F,I]
c.spatial_index.restype=ct.c_void_p
c.dispose_index.argtypes=[ct.c_void_p]
c.dispose_index.restype=None
c.lookup.argtypes=[ct.c_void_p,F,D,I,array('d',1,True),array('i',1,True)]
c.deposit.restype=c.normals.restype=c.lookup.restype=None

def flux(h,z,v):
    if z.shape!=h.shape or h.shape[0]!=h.shape[1] or v.shape[1:]!=h.shape:raise ValueError('film dimensions')
    loss=np.zeros(2)
    mobile=c.advance(h,np.ascontiguousarray(z),v,len(v),len(h),loss)
    return bool(mobile),float(loss[0]),float(loss[1])

def support(z,v,plates):
    if v.shape[1]!=3 or z.shape!=(4,193,193) or plates.shape!=(4,3):raise ValueError('support geometry')
    c.deposit(z,np.ascontiguousarray(v,dtype='d'),len(v),plates)

def normals(v,f):
    if v.shape[1]!=3 or f.shape[1]!=3 or (len(f) and (f.min()<0 or f.max()>=len(v))):
        raise ValueError('invalid face')
    result=np.zeros(v.shape,'f')
    c.normals(v,f,result,len(v),len(f))
    return result

from thermal import Registration
import weakref

class Thermometry(Registration):
    """Only immutable point arrays can share a spatial index. Never cache readings."""
    def __init__(self):
        super().__init__()
        self.trees={}

    def locate(self,key,v,points):
        if not len(v) or v.shape[1:]!=(3,) or points.shape[1:]!=(3,):
            raise ValueError('empty thermal geometry')
        entry=self.trees.get(key)
        if entry is None or entry[0]() is not v:
            tree=c.spatial_index(v,len(v))
            self.trees[key]=(weakref.ref(v),tree)
            weakref.finalize(v,c.dispose_index,tree)
        else:tree=entry[1]
        dist=np.empty(len(points));indices=np.full(len(points),-1,'i')
        c.lookup(tree,v,np.ascontiguousarray(points),len(points),dist,indices)
        if (indices<0).any():raise ValueError('no finite thermal match')
        return dist,indices

def query(v,xyz):
    return Thermometry().locate('vertices',np.ascontiguousarray(v),xyz)

c.limits.argtypes=[F,I,F]
c.limits.restype=None
def extrema(v):
    if not len(v) or v.shape[1]!=3:raise ValueError('empty optical mesh')
    out=np.empty((2,3),'f')
    c.limits(np.ascontiguousarray(v),len(v),out)
    return out

geometry={'fines':(30,48),'grist':(70,120)}
# Spatial keys are computed anew from each moving fragment's centroid.
def _spread(q):
    r=np.zeros_like(q)
    for i in range(10):r|=((q>>i)&1)<<(3*i)
    return r
_bits=_spread(np.arange(1024,dtype='uint32'))

c.pierce.argtypes=[array('d',5),D,array(np.intp,1),I,I,array('d',1,True),array('d',1,True)]
c.pierce.restype=None
def intersections(faces,xy,ids):
    if faces.shape[:2]!=(2,48) or faces.shape[3:]!=(3,3) or xy.shape!=(48,2):
        raise ValueError('probe faces')
    top=np.empty(len(ids));low=np.empty_like(top)
    c.pierce(faces,xy,ids,len(ids),faces.shape[2],top,low)
    return top,low

c.film_bed.argtypes=[array('d',2,True),D,I,array('d',1)]
c.film_bed.restype=None
def film_bed(z,v,plate):
    if z.shape!=(97,97) or v.shape[1:]!=(3,) or plate.shape!=(3,):
        raise ValueError('hydraulic bed')
    c.film_bed(z,np.ascontiguousarray(v),len(v),plate)

from functools import lru_cache
c.half_grid.argtypes=[D,array('d',2,True)]
c.half_grid.restype=None
c.film_filter.argtypes=[D,array('d',2,True),I,array('d',1)]
c.film_filter.restype=None
c.wet_faces.argtypes=[D,array('i',1,True),array('i',2,True),array('i',2,True),array('i',1,True)]
c.wet_faces.restype=I

def fine(x):
    if x.shape!=(97,97):raise ValueError(x.shape)
    result=np.empty((193,193))
    c.half_grid(np.ascontiguousarray(x),result)
    return result

@lru_cache(None)
def weights(sigma):
    from scipy.ndimage import gaussian_filter1d
    radius=int(4*sigma+.5)
    impulse=np.zeros(2*radius+1);impulse[radius]=1.
    return gaussian_filter1d(impulse,sigma,mode='constant')

def smooth(x,sigma):
    if x.shape!=(193,193):raise ValueError(x.shape)
    y=np.empty_like(x,order='C')
    w=weights(sigma)
    c.film_filter(np.ascontiguousarray(x),y,len(w)//2,w)
    return y

def film_faces(x):
    if x.shape!=(193,193):raise ValueError(x.shape)
    n=x.size
    pts=np.empty(2*n,'i');faces=np.empty((10*n,3),'i')
    edges=np.empty((3*n,2),'i');lengths=np.empty(2,'i')
    count=c.wet_faces(np.ascontiguousarray(x),pts,faces,edges,lengths)
    if not count:return None,None,None
    m,e=lengths
    return pts[:count],faces[:m].copy(),edges[:e].T

class Derived(ct.Structure):
    _fields_=[(k,ct.c_void_p) for k in ('points','faces','extent','directions')]+[('n',I),('m',I)]
c.derived.argtypes=[ct.POINTER(Derived),I]
c.derived.restype=I
def derive(work):
    jobs=[]
    for key,v,f,extent,directions in work:
        if (v.dtype!='f' or f.dtype!='i' or v.shape!=(len(v),3) or f.shape!=(len(f),3)
            or not len(v) or not v.flags.c_contiguous or not f.flags.c_contiguous):
            raise ValueError(('bad optical buffer',key))
        jobs.append(Derived(v.ctypes.data,f.ctypes.data,extent.ctypes.data if extent is not None else None,
            directions.ctypes.data if directions is not None else None,len(v),len(f)))
    if jobs and c.derived((Derived*len(jobs))(*jobs),len(jobs)):raise ValueError('invalid face')
