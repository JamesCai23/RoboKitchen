"""Exact 4 mm registration against a frozen set of pre-render mesh arrays."""
from pathlib import Path
import ctypes as C
import math
import os, shutil, subprocess
import numpy as np

def build():
    folder=Path(__file__).resolve().parent
    source=folder/'register.cpp'
    kernel=folder/'material.cpp'
    so=folder.parents[1]/'register.so'
    if not so.exists() or so.stat().st_mtime<max(source.stat().st_mtime,kernel.stat().st_mtime,(folder/'fields.h').stat().st_mtime):
        subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC',
                        '-shared','-pthread',str(source),str(kernel),'-o',str(so)],check=True)
    return C.CDLL(str(so))

class Surface(C.Structure):
    _fields_=[('vertices',C.c_void_p),('temp',C.c_void_p),('count',C.c_int),('tag',C.c_int)]+[
        (s,C.c_double) for s in 'xyzcs']

lib=build()
lib.register_hits.argtypes=[C.POINTER(Surface),C.c_int,C.c_void_p,C.c_void_p,
                            C.c_double,C.c_double,C.c_double,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
lib.accumulate_normals.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
lib.register_hits.restype=lib.accumulate_normals.restype=None

def normals(v,f):
    v=np.ascontiguousarray(v,dtype=np.float32)
    f=np.ascontiguousarray(f,dtype=np.int32)
    n=np.zeros_like(v);cross=np.empty(f.shape,np.float32)
    lib.accumulate_normals(v.ctypes.data,f.ctypes.data,len(f),cross.ctypes.data,n.ctypes.data)
    return n/(np.linalg.norm(n,axis=1)[:,None]+1e-16)

def thermal(surfaces,r,hits,eye,width,angle,preferred=None,ties=None):
    eye=np.ascontiguousarray(eye,dtype=np.float64)
    points=np.ascontiguousarray(hits,dtype=np.float64)
    assert points.shape==(162,288,3) and eye.shape==(3,) and width>0.
    table={};live=[];refs=[]
    for tag,(name,(j,v,t)) in enumerate(surfaces.items(),1):
        table[tag]=name
        if not len(v):continue
        if j<13:
            b=r.b[j];pose=(*b[:3],np.cos(b[6]),np.sin(b[6]))
        else:pose=(0.,0.,0.,1.,0.)
        if j==0 and name not in ('pan_grip','pan_tang'):
            t=np.where(np.linalg.norm(v[:,:2],axis=1)<.055,r.s[1],r.s[2])
        if j==12:t=np.full(len(v),r.s[3])
        assert v.shape==(len(t),3) and v.flags.c_contiguous and v.dtype==np.float32
        t=np.ascontiguousarray(t,dtype=np.float64)
        refs.append(t)
        live.append(Surface(v.ctypes.data,t.ctypes.data,len(v),tag,*pose))
    mask=np.zeros(points.shape[:2],np.uint16)
    if preferred is None:preferred=np.zeros(mask.shape,np.uint16)
    if ties is None:ties=np.zeros(mask.shape,np.uint8)
    assert preferred.shape==ties.shape==mask.shape and preferred.dtype==np.uint16 and ties.dtype==np.uint8
    assert preferred.flags.c_contiguous and ties.flags.c_contiguous and ties.flags.writeable
    temps=np.full(mask.shape,-273.15)
    best=np.full(mask.shape,.004**2)
    lib.register_hits((Surface*len(live))(*live),len(live),points.ctypes.data,eye.ctypes.data,
                      width,math.sin(angle),math.cos(angle),best.ctypes.data,temps.ctypes.data,mask.ctypes.data,
                      preferred.ctypes.data,ties.ctypes.data)
    return np.rint((temps+273.15)*100).astype(np.uint16),mask,table

field_layout=np.dtype([('temperature','f8'),('height','f8'),('bump','f8',(3,)),
                       ('color','f4',(3,)),('film','f4')])
sample_args=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p]
lib.sample_cpu.argtypes=sample_args
lib.sample_cpu.restype=None
gpu=None
checked=False

def enable_fields():
    global gpu
    folder=Path(__file__).resolve().parent
    so=folder.parents[1]/'fields.so'
    try:
        subprocess.run([os.environ.get('NVCC') or shutil.which('nvcc') or str(Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))/'bin/nvcc'),'-O3','-arch=sm_86','--fmad=false',
                        '-std=c++17','-Xcompiler=-fPIC','-shared',str(folder/'fields.cu'),
                        '-o',str(so)],check=True)
        kernel=C.CDLL(str(so)).sample_gpu
        kernel.argtypes=sample_args
        kernel.restype=C.c_int
        gpu=kernel
    except (OSError,subprocess.CalledProcessError) as exc:
        print('SURFACE_CPU build',exc,flush=True)

def sample_fields(v,mix,label,axes,base):
    global checked,gpu
    out=np.empty(len(v),field_layout)
    v=np.ascontiguousarray(v,np.float32)
    mix=np.ascontiguousarray(mix,np.float64)
    assert mix.shape==(len(mix),27) and v.shape==(len(v),3) and out.itemsize==56
    if axes is not None:
        axes=np.ascontiguousarray(axes,np.float64)
        base=np.ascontiguousarray(base,np.float64)
        assert axes.shape==(len(mix),3,3) and base.shape==(len(mix),3)
    args=(v.ctypes.data,len(v),mix.ctypes.data,len(mix),
          None if axes is None else axes.ctypes.data,None if base is None else base.ctypes.data,
          {'mass':0,'yolk':1,'butter':2}[label],int(label=='mass' and mix[:,13].mean()<.04))
    if gpu is not None:
        err=gpu(*args,out.ctypes.data)
        if err:
            print('SURFACE_CPU cuda status',err,flush=True)
            gpu=None
        elif not checked:
            reference=np.empty_like(out)
            lib.sample_cpu(*args,reference.ctypes.data)
            if all(np.allclose(reference[k],out[k],rtol=1e-6,atol=1e-8) for k in out.dtype.names):
                checked=True
                print('SURFACE_CUDA reset agrees with CPU',len(v),flush=True)
            else:
                print('SURFACE_CPU cuda reset mismatch',flush=True)
                gpu=None
    if gpu is None:lib.sample_cpu(*args,out.ctypes.data)
    return out
