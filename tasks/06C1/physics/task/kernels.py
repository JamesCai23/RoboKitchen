"""Local CPU kernels. Compile from the selected private sources before control."""
from pathlib import Path
import ctypes as ct
import os, subprocess
import numpy as np

def build(name):
    src=Path(__file__).with_name(name+'.cpp')
    trial=os.environ.get('EN26_TRIAL_ROOT')
    directory=Path(trial)/'kit_runtime/tmp' if trial else src.parents[2]
    dest=directory/(name+'06C1_'+str(os.getpid())+'.so')
    subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',
                    '-fno-math-errno',str(src),'-o',str(dest)],check=True,env=dict(os.environ,TMPDIR=str(directory)))
    return ct.CDLL(str(dest))

def typed(fn,*args):
    fn.argtypes=args
    fn.restype=None
    return fn

double=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
index=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
step_lib=build('step')
_supported=typed(step_lib.supported,ct.c_int,*([double]*9))

def free_step(b):
    # No torque is discarded. This path is used only when no grip, lateral
    # motion requiring confinement, wet contact or cutting callback is present.
    a=np.array([b.knife,b.turnrate,b.torque,b.angref,b.impulse])
    _supported(len(b.m),b.p,b.v,b.m,b.bottom,b.f,b.peak,b.work,b.normal,a)
    b.knife,b.turnrate,b.torque,_,b.impulse=a

flags=np.ctypeslib.ndpointer(dtype='bool',flags='C_CONTIGUOUS')
_driven=typed(step_lib.driven,*([ct.c_int]*5),index,*([double]*11),index,double,double,flags,flags,ct.c_double,double,ct.c_void_p)
_driven.restype=ct.c_int

def guided(b,ids,target,pan,spoon,knife,callbacks,dry=None):
    """Yield at each fluid/transfer boundary. The callbacks may change mass,
    temperature, impinging momentum and the set of hot pieces in place."""
    ids=np.ascontiguousarray(ids,'i')
    goals=np.ascontiguousarray(target,'d') if len(ids) else np.empty((0,3))
    if goals.shape!=(len(ids),3) or len(b.p)!=48 or not b.onions:
        raise RuntimeError('unexpected food layout')
    pairs=np.empty(1+2*153,dtype=np.int32)
    args=(len(b.m),spoon,knife,len(ids),ids,goals,b.p,b.v,b.m,b.bottom,b.f,
          b.peak,b.work,b.normal,b.timeHeld,pan,pairs,b.toss,b.onang,b.grip,b.hot)
    a=np.array([b.knife,b.turnrate,b.torque,b.angref,b.impulse,b.speed,b.spat,b.slide,
                b.shear,b.drag[spoon]])
    sub=0
    while sub<12:
        a[4],a[6]=b.impulse,b.spat
        sub+=_driven(1 if callbacks else 12-sub,*args,b.left.sum(),a,
                     dry[sub].ctypes.data if dry is not None else None)
        if pairs[0]:b.project(pairs[1:1+2*pairs[0]].reshape(-1,2))
        (b.knife,b.turnrate,b.torque,_,b.impulse,b.speed,b.spat,b.slide,
         b.shear,b.drag[spoon])=a
        if callbacks:yield sub-1

rotate_grid=typed(step_lib.rotate_grid,ct.c_int,double,double,double,ct.c_double,double)
layer_grid=typed(step_lib.layer_grid,ct.c_int,*([double]*7))
surface_layers=typed(step_lib.surface_layers,ct.c_int,*([double]*5),ct.c_double,*([double]*3))
