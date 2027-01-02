"""Reuse local surface coordinates only while a settled piece keeps its shape."""
import numpy as np

class Chart:
 def __init__(self,m,I,j,groups):
  b=m.b
  self.groups=groups
  self.I=I
  self.state=(b.p.copy(),b.skin_g.copy(),b.angles[I],b.orient[I],
              b.done[I],b.wet[I],b.z[j],b.heights[j],b.split,b.indent)
  self.old_records={k:b.mesh_film[k] for k in map(str,I) if k in b.mesh_film}
  self.parts={};self.coeff={}
  for name,(p,f,c,t,i) in groups.items():
   if name=='emulsion':
    owner,h,w=(np.concatenate(x) for x in zip(*m.basis))
    self.parts[name]=np.ascontiguousarray(owner,'i')
    self.h=np.ascontiguousarray(h,'f')
    self.w=np.ascontiguousarray(w,'f')
    assert self.h.shape==p.shape and len(self.w)==len(owner)==len(p)
   else:
    owner=i%100
    if name!='coated':owner=np.where(owner<56,owner+100,owner)
    self.parts[name]=np.ascontiguousarray(owner,'i')
    delta=b.core[owner]-b.surface[owner] if name=='coated' else b.surface[owner]-21
    self.coeff[name]=((t-b.surface[owner])/np.where(abs(delta)<1.e-4,1.,delta)).astype('f')
    if name=='cooked':
     self.blades=np.flatnonzero(i<2156)

 def fits(self,b,I,j):
  if not np.array_equal(I,self.I):return False
  p,g,a,r,d,w,z,height,split,indent=self.state
  if b.split!=split or b.indent!=indent:return False
  if (abs(z-b.z[j])>3e-6 or abs(height-b.heights[j])>3e-6 or
      not np.array_equal(b.angles[I],a) or not np.array_equal(b.orient[I],r)):return False
  # No accumulation of incremental errors. All comparisons and displacements
  # are relative to the last full solve of this material coordinate system.
  if (np.max(abs(b.done[I]-d))*.05>3e-6 or np.max(abs(b.wet[I]-w))*.01>3e-6 or
      np.max(abs(b.p[I]-p[I]))>.00025 or np.max(abs(b.p[I,2]-p[I,2]))>.00005):return False
  mass=b.skin_g[I]
  return (np.array_equal(mass>.0001,g[I]>.0001) and
          np.all(abs(mass-g[I])<=np.minimum(.005,g[I]*.005)))

 def emit(self,b,j,move=None,bed=None):
  p0,mass=self.state[:2]
  surface=b.surface.astype('f')
  core=(b.core-b.surface).astype('f')
  if move:
   delta=(b.p-p0).astype('f')
   ratio=np.divide(b.skin_g,mass,out=np.ones_like(mass),where=mass>.0001).astype('f')
   for k,record in self.old_records.items():
    r=float(ratio[int(k)])
    b.mesh_film[k]=dict(g=record['g']*r,peak_mm=record['peak_mm']*r,
                        bare_area_fraction=record['bare_area_fraction'])
  out={}
  for name,(p,f,c,t,i) in self.groups.items():
   who=self.parts[name]
   film=name=='emulsion'
   if move:
    q=np.empty_like(p)
    if film:
     wt=np.empty_like(self.w)
     args=(self.h.ctypes.data,ratio.ctypes.data,self.w.ctypes.data,q.ctypes.data,wt.ctypes.data)
    else:args=(None,None,None,q.ctypes.data,None)
    move(len(p),p.ctypes.data,who.ctypes.data,delta.ctypes.data,*args)
    p=q
    if bed is not None:
     if film:bed.films[j].append((q,wt))
     elif name=='coated':bed.bed[j].append(q)
     elif name=='cooked':bed.bed[j].append(q[self.blades])
   T=('film',float(b.T[j])) if film else ('tissue',who,self.coeff[name],surface,core if name=='coated' else surface-21)
   out[name]=p,f,c,T,i
  return out
