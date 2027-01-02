"""One scheduling thread integrates the four physical free-surface grids."""
import ctypes as C
import os
from pathlib import Path
import subprocess
import numpy as np

_cycle=None
_film=None
_steel=None
_sweep=None
_wet4=None

class Grid(C.Structure):
    _fields_=[('n',C.c_int),('initialized',C.c_int),('radius',C.c_double),('dx',C.c_double),
              *[(k,C.c_void_p) for k in ('inside','h','u','v','ux','vy','capillary','last','field','scratch')]]

def prepare(directory):
    global _cycle,_film,_steel,_sweep,_wet4
    directory=Path(directory).resolve()
    binary=directory/'09e_wave_kernel.so'
    source=Path(__file__).with_name('wave_kernel.cpp')
    subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(source),str(source.with_name('hydro_kernel.cpp')),str(source.with_name('wet_surface.cpp')),str(source.with_name('optics635.cpp')),'-o',str(binary)],
                   cwd=directory,env=dict(os.environ,TMPDIR=str(directory)),check=True)
    lib=C.CDLL(str(binary))
    from . import optics635
    optics635.bind(lib)
    _wet4=lib.wet4
    _wet4.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*4
    _wet4.restype=None
    from .hydro import bind
    bind(lib)
    function=lib.wave_cycle
    function.argtypes=(C.POINTER(Grid),C.c_int,C.c_void_p,C.c_void_p,C.c_double,C.c_double,C.c_int)
    function.restype=None
    _cycle=function
    _film=lib.film_step
    _film.argtypes=([C.c_int]*2+[C.c_double]*4+[C.c_void_p]*8)
    _film.restype=None
    _steel=lib.steel_clear
    _steel.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
    _steel.restype=C.c_int
    _sweep=lib.scoop_sweep
    _sweep.argtypes=[C.c_int]+[C.c_void_p]*5+[C.c_int,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_double,C.c_void_p,C.c_void_p]
    _sweep.restype=None

def sweep(centre,start,axis,across,rails,foot):
    if _sweep is None:return None
    rim,lower,padding=foot
    arrays=[np.ascontiguousarray(a,dtype=np.float64) for a in (centre,start,axis,across,rim,lower,rails)]
    c,s,a,v,r,l,rs=[x.ctypes.data for x in arrays]
    result=np.empty(len(centre),dtype=bool);margin=np.empty(len(centre))
    _sweep(len(centre),c,s,a,v,r,len(rim),l,len(lower),rs,len(rails),padding,result.ctypes.data,margin.ctypes.data)
    return result,margin

def clear(cells,rotation,origin,rails):
    if _steel is None:return None
    mat=np.ascontiguousarray(rotation)
    return bool(_steel(len(cells),cells.ctypes.data,mat.ctypes.data,origin.ctypes.data,len(rails),rails.ctypes.data))

def film(counter,dt,pot,bowls):
    if _film is None:return False
    if counter.flux_memory is None:
        counter.flux_memory=[np.empty_like(counter.ml),np.empty_like(counter.heat),np.empty_like(counter.support)]
    vessels=np.vstack((pot,bowls))
    arrays=(counter.support,counter.bed,vessels,counter.ml,counter.heat,*counter.flux_memory)
    _film(*counter.ml.shape,counter.dx,*counter.origin,dt,*[a.ctypes.data for a in arrays])
    return True

class NativeGrid:
    def __init__(self,w):
        self.buffers=[np.zeros_like(w.h) for _ in range(3)]
        planes=[w.inside,w.h,w.u,w.v,w.ux,w.vy,w.capillary,*self.buffers]
        self.grid=Grid(w.n,0,w.r,w.dx,*[a.ctypes.data for a in planes])
        self.ref=C.pointer(self.grid)
    def advance(self,xy,volume,depth,dt,pulse=0):
        xy=np.ascontiguousarray(xy,dtype=np.float64);volume=np.ascontiguousarray(volume,dtype=np.float64)
        if xy.shape!=(len(volume),2):raise ValueError('Wave source shape mismatch')
        _cycle(self.ref,len(volume),xy.ctypes.data,volume.ctypes.data,depth,dt,pulse)

def grid(w):
    return NativeGrid(w) if _cycle is not None else None

def sample_wet(a,pin,support):
    if _wet4 is None:return None
    a,pin,support=(np.ascontiguousarray(b,dtype=t) for b,t in
                   ((a,np.float64),(pin,np.float64),(support,np.bool_)))
    assert pin.shape==support.shape==tuple(4*(s-1)+1 for s in a.shape)
    result=np.empty_like(pin)
    _wet4(*a.shape,a.ctypes.data,pin.ctypes.data,support.ctypes.data,result.ctypes.data)
    return result
