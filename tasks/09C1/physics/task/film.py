"""Keep exact precomputed material shapes. Never cache solved states or exposures."""
import subprocess,ctypes as ct,os
from pathlib import Path
from functools import lru_cache
from threading import Lock
import numpy as np
@lru_cache(None)
def renderer():
 src=Path(__file__).with_name('wet_surface.cpp')
 so=src.parent.parent/'wet_surface.so'
 if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
  tmp=so.with_suffix('.tmp%d'%os.getpid())
  subprocess.run(['g++','-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off','-fno-math-errno','-fPIC','-shared',str(src),'-o',str(tmp)],env={**os.environ,'TMPDIR':str(so.parent)},check=True)
  tmp.replace(so)
 lib=ct.CDLL(str(so))
 p,i,d=ct.c_void_p,ct.c_int,ct.c_double
 for fn,spec in [(lib.wet_union,[p,i,d,p,i,i]),(lib.sample_height,[p,p,p,i,d,p]),(lib.bounds,[p,i,p]),(lib.kernels,[i,i]+[p]*7)]:
  fn.argtypes=spec;fn.restype=None
 lib.wet_triangles.argtypes=[p,p,i,d,p];lib.wet_triangles.restype=i
 lib.marker_height.argtypes=[i,i]+[d]*5+[p]*7;lib.marker_height.restype=None
 lib.produce.argtypes=[i,i,i]+[p]*6;lib.produce.restype=None
 lib.leaf_surface.argtypes=[i,i,i]+[d]*5+[p]*10;lib.leaf_surface.restype=None
 lib.marker_rows.argtypes=[i,i]+[d]*5+[p]*11;lib.marker_rows.restype=None
 lib.scanlines.argtypes=[p,p,i,i,p];lib.scanlines.restype=i
 lib.register_depth.argtypes=[p]*11;lib.register_depth.restype=i
 lib.dish_depth.argtypes=[i,d,d]+[p]*4;lib.dish_depth.restype=None
 lib.project_vertices.argtypes=[i,p,p,p,ct.c_float,p];lib.project_vertices.restype=None
 lib.identical.argtypes=[p,p,ct.c_size_t];lib.identical.restype=i
 lib.grain_shapes.argtypes=[i,i,i,p,p,p];lib.grain_shapes.restype=None
 lib.add_caps.argtypes=[i,p,p];lib.add_caps.restype=None
 lib.pan_depth.argtypes=[i]+[d]*6+[p]*5;lib.pan_depth.restype=None
 lib.dish_vertices.argtypes=[i,i,i,d,d,d]+[p]*10;lib.dish_vertices.restype=i
 lib.level.argtypes=[i]+[p]*4+[d]*4;lib.level.restype=d
 return lib

def wet_faces(f,h,lim):
 h=np.ascontiguousarray(h,np.float64)
 assert f.dtype==np.int32 and f.flags.c_contiguous
 faces=np.empty_like(f)
 n=renderer().wet_triangles(h.ctypes.data,f.ctypes.data,len(f),lim,faces.ctypes.data)
 faces.resize((n,3))
 return faces

def bounds(x):
 assert x.flags.c_contiguous and x.dtype==np.float32 and len(x)>0
 b=np.empty((2,3),np.float32)
 renderer().bounds(x.ctypes.data,len(x),b.ctypes.data)
 return b

def field(src,x,y,dx):
 sh=np.shape(x)
 src=np.ascontiguousarray(src,np.float64)
 x=np.ascontiguousarray(x,np.float64);y=np.ascontiguousarray(y,np.float64)
 assert x.shape==y.shape and src.size==441
 z=np.empty_like(x)
 renderer().sample_height(src.ctypes.data,x.ctypes.data,y.ctypes.data,x.size,float(dx),z.ctypes.data)
 return z.reshape(sh)

@lru_cache(24)
def kernel_topology(n,size,tri):
 f=np.frombuffer(tri,'i').reshape(-1,3)
 return (f[None]+np.arange(n,dtype='i')[:,None,None]*size).reshape(-1,3)

class Grains:
 def __init__(self,material):
  self.lock=Lock()
  self.material=material
  self.table={};self.bank=None
 def pack(self,ids,template,position,size,colour,angle,o,slope=None,rotation=None):
  with self.lock:
   return self._pack(ids,template,position,size,colour,angle,o,slope,rotation)
 def _pack(self,ids,template,position,size,colour,angle,o,slope,rotation):
  # The original material shape is a function of phase alone.
  u=np.mod(ids*.61803398875,1.)
  if len(self.table)+len(u)>15400:self.table.clear()
  if self.bank is None:self.bank=np.empty((15400,len(template),5),np.float64)
  loc=np.empty(len(u),'i');unseen=[];tab=self.table
  for i,phase in enumerate(u.tolist()):
   idx=tab.get(phase)
   if idx is None:idx=len(tab);tab[phase]=idx;unseen.append(phase)
   loc[i]=idx
  if unseen:
   phases=np.asarray(unseen,dtype=np.float64)
   start=len(tab)-len(unseen)
   assert template.dtype==np.float64 and template.flags.c_contiguous
   assert self.bank.shape[1:]==(len(template),5) and len(tab)<=len(self.bank)
   renderer().grain_shapes(('dry','grain','pearl').index(self.material),len(unseen),len(template),
                           phases.ctypes.data,template.ctypes.data,self.bank[start:].ctypes.data)
  sizes=np.broadcast_to(size,(len(u),3));cols=np.broadcast_to(colour,(len(u),3))
  if slope is None:slope=np.zeros((len(u),2))
  xf=np.ascontiguousarray(np.column_stack([position,sizes,np.cos(angle),np.sin(angle),cols,slope]),np.float64)
  assert xf.shape==(len(u),13)
  o=np.ascontiguousarray(o,np.float64)
  xyz=np.empty((len(u)*len(template),3),np.float32);rgb=np.empty_like(xyz)
  if rotation is not None:rotation=np.ascontiguousarray(rotation,np.float64)
  renderer().kernels(len(u),len(template),loc.ctypes.data,self.bank.ctypes.data,xf.ctypes.data,o.ctypes.data,
                     None if rotation is None else rotation.ctypes.data,xyz.ctypes.data,rgb.ctypes.data)
  return xyz,rgb
# Give each vessel its own lock and shape table.
grains=[{m:Grains(m) for m in ('dry','grain','pearl')} for _ in range(3)]

def dish_depth(dx,rich,basis,z0,caps):
 raw=np.empty_like(caps)
 assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in (basis,z0,caps,raw))
 assert basis.shape==(*raw.shape,10) and z0.size==441
 renderer().dish_depth(raw.size,dx,rich,*[x.ctypes.data for x in (basis,z0,caps,raw)])
 return raw

def dish_mesh(tag,o,grid,basis,raw,caps,faces,rho,rgb,energy,capacity,dx,rich,scale):
 cells=np.ascontiguousarray(np.vstack((rho,rgb.T*rho,energy,capacity)))
 rows,n=raw.shape
 xyz=np.empty((rows*n,3),'f');col=np.empty_like(xyz);heat=np.empty(rows*n,'f')
 assert grid.shape==(rows,n,3) and basis.shape==(rows,n,10) and cells.shape==(6,441)
 assert all(q.dtype==np.float64 and q.flags.c_contiguous for q in (grid,basis,raw,caps,cells,o))
 assert faces.dtype==np.int32 and faces.flags.c_contiguous and faces.flags.owndata
 size=renderer().dish_vertices(n,rows,len(faces),dx,rich,scale,*[x.ctypes.data for x in
                   (grid,basis,raw,caps,cells,o,faces,xyz,col,heat)])
 return xyz[:size],faces,col[:size],heat[:size],np.full(size,tag,'i')
