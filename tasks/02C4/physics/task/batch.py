"""Typed interfaces. All buffers are local to one material step."""
import numpy as np
from ctypes import c_int,c_void_p,c_double
from recipe import TINE_X,TINE_Y,TINE_Z,GLASS
from linecontact import lib
def kernel(name,*args):
    fn=getattr(lib,name)
    fn.restype=None
    fn.argtypes=list(args)
    return fn
P=c_void_p
sample=kernel('sample_tines',c_int,*([P]*6))
roll=kernel('roll',c_int,*([P]*11),c_int,*([P]*4))
bed=kernel('wet_bed',c_int,c_int,*([P]*14),c_double)
clear=kernel('clearance',c_int,P,P,P)
def ptr(*items):
    return (a.ctypes.data for a in items)
def axes(points):
    assert points.flags.c_contiguous and points.dtype==np.float64
    out=np.empty_like(points)
    rad=np.empty(len(points))
    sample(len(points),*ptr(points,TINE_X,TINE_Y,TINE_Z,out,rad))
    return out,rad

def clearance(points):
    assert points.dtype==np.float32 and points.flags.c_contiguous
    out=np.empty(3)
    clear(len(points),*ptr(points,GLASS,out))
    return dict(vertices_over_glass=int(out[0]),through_glass=int(out[1]),
                min_glass_gap_mm=1000*out[2] if out[0] else None)
nearest=kernel('in_pan',c_int,*([P]*8))
nearest.restype=c_int

plate=kernel('plate_grid',c_int,*([P]*11),c_double)
begin_bed=kernel('begin_bed',*plate.argtypes)
finish_bed=kernel('finish_bed')
begin_bed.restype=finish_bed.restype=c_int
touched=kernel('fork_samples',*([P]*10))
touched.restype=c_int
fractions=np.linspace(0,1,10)
def fork_samples(r,center,rot):
    if not hasattr(r,'sample_space'):
        r.sample_space=(np.empty(r.u.size,np.int64),np.empty((r.u.size,10,10)))
    ids,samples=r.sample_space
    args=(r.x,np.ascontiguousarray(center,float),np.ascontiguousarray(rot.inv().as_matrix()),
          r.u,TINE_X,TINE_Y,TINE_Z,fractions,ids,samples)
    assert all(v.flags.c_contiguous and v.itemsize==8 for v in args)
    n=touched(*ptr(*args))
    return ids[:n],samples[:n].reshape(-1,10)

heat=kernel('heat_nodes',c_double,c_double,*([P]*10))
absorb=kernel('absorb',c_double,c_double,c_double,*([P]*4))
drift=kernel('drift',c_double,*([P]*6),c_double,c_double,c_int,c_int)
drift.restype=c_int
panside=kernel('panside',c_int,*([P]*4))
skillet=kernel('skillet',c_int,c_double,*([P]*11))
beam_heat=kernel('beam_heat',c_double,c_double,*([P]*16))
surface_gain=kernel('surface_gain',c_double,c_double,c_double,*([P]*8))

pan_impulses=kernel('pan_impulses',c_int,*([P]*10),c_double,c_double)
gravity=kernel('gravity',c_double,P,P,P,P,c_double,c_int)
stick_distance=kernel('stick_distance',P,P,P)
stick_distance.restype=c_int
stir_drag=kernel('stir_drag',c_double,P,P,P,P,P,P,c_int)
liquid_vertices=kernel('liquid_vertices',c_int,P,c_int,P,c_int,P,P,P,P,P)
air_cooling=kernel('air_cooling',c_double,c_double,*([P]*10))
air_cooling.restype=c_double

transfer=kernel('transfer',c_int,*([P]*4),c_int,*([P]*15),c_double,c_double,*([P]*7))
pull_nodes=kernel('pull_nodes',c_int,*([P]*10),c_double,c_double,*([P]*4))

def pull(r,ids,target,dt):
    n=len(ids)
    if not n:return
    fields=(target,r.x,r.v,r.u,*r.film.values())
    assert (ids.shape==(n,) and ids.dtype==np.int64 and ids.flags.c_contiguous and
            ids.min()>=0 and ids.max()<4680 and target.shape==(n,3) and
            len(fields)==9 and all(a.dtype==np.float64 and a.flags.c_contiguous for a in fields))
    if not hasattr(r,'pull_work') or len(r.pull_work[1])!=n:
        r.pull_work=(np.empty((n,3)),np.empty(n),np.empty((n,3)),np.empty((n,3)))
    at,norm,power,_=r.pull_work
    pull_nodes(n,*ptr(ids,*fields),r.mass,dt,*ptr(*r.pull_work))
    r.grip_at=at.mean(axis=0).tolist()
    r.gripN+=float(norm.sum())
    r.gripW+=float(power.sum()*dt)

wrench=kernel('fork_wrench',c_int,P,P,P)
feedback=kernel('fork_feedback',c_int,*([P]*6),c_double,P)
wrench.restype=feedback.restype=c_int
