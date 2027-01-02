"""Single-thread CPU kernels. The caller retains exclusive access to live fields."""
import ctypes as ct
from pathlib import Path
import numpy as np

lib=ct.CDLL(str(Path(__file__).with_name('surface.so')))
ptr=ct.c_void_p
lib.waves.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,ct.c_double]
lib.waves.restype=None

def waves(h,v,inside,sink,factor):
    n=len(h)
    if n not in (35,45) or any(a.shape!=(n,n) or not a.flags.c_contiguous or a.dtype!=dtype
            for a,dtype in ((h,np.float64),(v,np.float64),(inside,np.bool_))):
        raise ValueError('unexpected wave grid')
    if sink is not None:sink=np.ascontiguousarray(sink,dtype=np.float64).reshape(n,n)
    lib.waves(n,h.ctypes.data,v.ctypes.data,inside.ctypes.data,
              None if sink is None else sink.ctypes.data,factor)

lib.sample_grid.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ptr,ptr]
lib.sample_grid.restype=None
lib.same_points.argtypes=[ct.c_int,ptr,ptr]
lib.same_points.restype=ct.c_int
lib.memcmp.argtypes=[ptr,ptr,ct.c_size_t]
lib.memcmp.restype=ct.c_int

def same_rgb(a,b):
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape or not (a.flags.c_contiguous and b.flags.c_contiguous):
        raise ValueError('RGB readback layout changed')
    return lib.memcmp(a.ctypes.data,b.ctypes.data,a.nbytes)==0

def same_points(v,last):
    return (last is not None and v.shape==last.shape and v.dtype==np.float64
            and v.flags.c_contiguous and last.flags.c_contiguous and last.dtype==np.float32
            and lib.same_points(v.size,v.ctypes.data,last.ctypes.data))

def sampler(a,b,cell,side):
    a,b=[np.ascontiguousarray(x,dtype=np.float64) for x in (a,b)]
    cell=np.ascontiguousarray(cell,dtype=np.int32)
    if (cell.shape!=a.shape or cell.shape!=b.shape or (cell.size and
            (cell.min()<0 or cell.max()+side+1>=side*side))):
        raise ValueError('surface sample indices')
    def sample(field):
        field=np.ascontiguousarray(field,dtype=np.float64).reshape(side,side)
        out=np.empty_like(a)
        lib.sample_grid(a.size,side,cell.ctypes.data,a.ctypes.data,b.ctypes.data,field.ctypes.data,out.ctypes.data)
        return out
    return sample

lib.place.argtypes=[ct.c_int,ct.c_int]+[ptr]*7
lib.place.restype=None

def place(p,a,x,y,z,n,m):
    p=np.ascontiguousarray(p,dtype=np.float64).reshape(-1,3)
    a=np.broadcast_to(np.asarray(a,dtype=np.float64).reshape(-1),(len(p),))
    shape=(len(p),n,m)
    xyz=[np.ascontiguousarray(np.broadcast_to(t,shape),dtype=np.float64) for t in (x,y,z)]
    out=np.empty((len(p)*n*m,3))
    inputs=[p,np.cos(a),np.sin(a),*xyz,out]
    lib.place(len(p),n*m,*(t.ctypes.data for t in inputs))
    return out

lib.film_heat.argtypes=[ct.c_int]+[ptr]*5
lib.film_heat.restype=None

def film_weights(count,indices,weights,use):
    ends=np.cumsum([v.size for v in indices],dtype=np.int32)
    cell=np.concatenate(indices,dtype=np.int32)
    coeff=np.concatenate(weights,dtype=np.float64)
    if ends[-1]!=cell.size or cell.size!=coeff.size or cell.min()<0 or cell.max()>=count:
        raise ValueError('dollop layout')
    def apply(temperatures):
        t=np.ascontiguousarray(temperatures,dtype=np.float64).reshape(len(ends))
        grid=np.zeros(count)
        lib.film_heat(t.size,ends.ctypes.data,cell.ctypes.data,coeff.ctypes.data,t.ctypes.data,grid.ctypes.data)
        return grid[use]
    return apply

lib.group_hits.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ptr]
lib.group_hits.restype=None
def front_hits(z,ids):
    if (z.shape==ids.shape==(162*288,) and z.dtype==np.float32 and ids.dtype==np.uint32
            and z.flags.c_contiguous and ids.flags.c_contiguous and int(ids.max())<65536):
        bins=int(ids.max())+1
        order=np.empty(ids.size,np.int32)
        edges=np.zeros(bins+1,np.int32)
        lib.group_hits(ids.size,bins,ids.ctypes.data,z.ctypes.data,edges.ctypes.data,order.ctypes.data)
        for i in np.flatnonzero(edges[1:]!=edges[:-1]):
            yield int(i),order[edges[i]:edges[i+1]]
    else:
        valid=np.flatnonzero((z>0)&np.isfinite(z))
        order=valid[np.argsort(ids[valid],kind='stable')]
        tagged=ids[order]
        for idx in np.split(order,np.flatnonzero(tagged[1:]!=tagged[:-1])+1):
            if idx.size:yield int(ids[idx[0]]),idx

lib.shift_hulls.argtypes=[ct.c_int,ptr,ptr,ptr]
lib.shift_hulls.restype=None
def shift_hulls(offset,pos):
    pos=np.ascontiguousarray(pos,dtype=np.float64).reshape(-1,3)
    offset=np.ascontiguousarray(offset,dtype=np.float64).reshape(len(pos),60,3)
    result=np.empty_like(offset)
    lib.shift_hulls(len(pos),offset.ctypes.data,pos.ctypes.data,result.ctypes.data)
    return result.reshape(-1,3)
