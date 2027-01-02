"""Compile the authored cross-sections into reusable material coordinates."""
from shapes import *
from strand import THREADS
from concurrent.futures import ThreadPoolExecutor
import copy

def egg_material(k):
 rng=np.random.default_rng(16290)
 strands=k.strands
 table=[];spans=[];faces=[];base=0
 for sl,steps in strands.groups:
  size=2*steps-1
  t=np.arange(size)*.5
  parent=strands.f[sl,:2].sum(1).reshape(THREADS,steps)
  idx=np.rint(.5*(parent[:,np.floor(t).astype(int)]+parent[:,np.ceil(t).astype(int)])).astype(int)
  phase=rng.uniform(0,2*pi,(THREADS,1))
  r0=strands.f[sl,5].reshape(THREADS,steps)[:,:1]
  radius=r0*(.99+.039*np.sin(t*.98+phase)+.028*np.cos(t*1.83-phase))
  edge=np.minimum(t/rng.uniform(.65,2.35,(THREADS,1)),(t[-1]-t)/rng.uniform(.6,2.4,(THREADS,1)))
  radius*=.66+.34*np.minimum(1,edge)**.66
  radius[:,[0,-1]]*=.46
  radius*=1+.013*np.cos(phase+2.49*t)
  shade=rng.uniform(.82,1.075,(THREADS,1))*(1+.054*np.sin(phase+.65*t))
  spans.extend([steps]*THREADS)
  faces.append(grid(size,9,THREADS)+base);base+=size*9*THREADS
  table.append(np.stack([idx,radius,shade],-1).reshape(-1,3))
 return np.array(spans,'i'),np.concatenate(table),np.concatenate(faces)

def pork_material(k):
 group=np.flatnonzero(k.n[:,8]==0)
 idx,raw,center,grain,fat,shade,toast=muscle(len(group))
 delta=(raw-center)*(.38*grain-.22*fat)[...,None]
 pat=np.concatenate([raw,delta,grain[...,None],shade[...,None]],axis=-1)
 return group[idx].astype('i'),np.ascontiguousarray(pat),np.column_stack([fat.ravel(),toast.ravel()])

class Surface:
 def __init__(self,k):
  self.pool=ThreadPoolExecutor(4);self.last={}
  self.meat=pork_material(k);self.egg=egg_material(k)
  # Partition only at whole filament boundaries. Each range writes its
  # own original indices, with identical parent, tangent and seam order.
  self.bands=[]
  spans=self.egg[0]
  first=np.r_[0,np.cumsum(spans)]
  for group in np.array_split(np.arange(len(spans)),3):
   lo,hi=int(group[0]),int(group[-1])+1
   u,w=2*int(first[lo])-lo,2*int(first[hi])-hi
   self.bands.append((slice(lo,hi),int(first[lo]),slice(u,w),slice(9*u,9*w)))
  self.fixed={}
  self.indices={'noodle':k.strands.egg,'mince':np.flatnonzero(k.n[:,8]==0),
                'vegetable':np.flatnonzero((k.n[:,8]>=2)&(k.n[:,8]<=6))}
  self.optical=[0,1,2,7,8,9,10,13,14,15,16,17,18,23,24]
  self.pc=np.repeat(1000+self.meat[0],120); self.pf=grid(10,12,len(self.meat[0]))
  self.ec=np.repeat(self.egg[1][:,0].astype('i')+1000,9)
  zero=copy.copy(k);zero.n=k.n.copy()
  zero.n[:,15:17]=0;zero.n[:,23]=0
  veg=Mesh();solids(veg,zero,produce_only=True)
  rows=veg.parts['vegetable'];spans=[];table=[];pat=[]
  for tag,(v,c,t,ids,f) in zip(np.unique(k.n[(k.n[:,8]>=2)&(k.n[:,8]<=6),9]),rows):
   ix=np.flatnonzero(k.n[:,9]==tag);a=k.n[ix];j=int(a[0,8])
   H=hermite(np.eye(len(ix)),{2:10,3:16,6:7}.get(j,4))
   path=H@a[:,:3];size=len(H);spans.append(size);sides=len(v)//size
   tan=unit(np.gradient(path,axis=0));side=unit(np.cross(tan,[0,0,1]));up=np.cross(tan,side)
   offset=v.reshape(size,sides,3)-path[:,None]
   uv=np.einsum('ijk,ilk->ijl',offset,np.stack([side,up],1))
   pat.append(np.column_stack([uv.reshape(-1,2),c]))
   pick=np.argsort(-abs(H),axis=1)[:,:4]
   table.append(np.column_stack([ix[pick],np.take_along_axis(H,pick,axis=1),ids[::sides]-1000,np.full(size,sides)]))
  self.veg=np.array(spans,'i'),np.concatenate(table),np.concatenate(pat)
  self.vc,self.vf=next(row[4:] for row in veg.finish() if row[0]=='vegetable')
  self.initial=k.b.copy();self.rigid_last={};tools=Mesh();utensils(tools,k)
  self.tools=[]
  for label,v,c,t,ids,f in tools.finish():
   owner=np.where(ids==80,D,ids-10)
   groups=[]
   for lo,hi in zip(np.r_[0,np.flatnonzero(np.diff(owner))+1],np.r_[np.flatnonzero(np.diff(owner))+1,len(v)]):
    u=slice(lo,hi);j=owner[lo]
    groups.append((j,u,v[u].astype(float)-k.b[j,:3]))
   self.tools.append((label,v,c,t,ids,f,groups))
 def rigid(self,k):
  for name,v,c,t,ids,f,groups in self.tools:
   # Only pose affects rigid vertices. Keep every temperature live,
   # including the strainer, wooden blade and the ceramic ray probe.
   prev,points=self.rigid_last.get(name,(self.initial,v))
   out=points;temp=t.copy()
   for j,u,local in groups:
    b=k.b[j]
    if b[6]!=prev[j,6] or not np.array_equal(b[:3],prev[j,:3]):
     if out is points:out=points.copy()
     if b[6] or not np.array_equal(b[:3],self.initial[j,:3]):out[u]=local@rot(b[6])+b[:3]
     else:out[u]=v[u]
    if j==D:temp[u]=22. # ceramic evaluated at each visible ray
    elif j==T:
     temp[u]=22+np.exp(-local[:,2]*40)*(max(0,k.b[W,18]-22)*.27 if b[28] else 0)
    elif name=='grip':temp[u]=22+(b[18]-22)*np.repeat(np.exp(-np.linspace(0,1,18)*5),16)
    elif j==B:
     temp[u]=b[18]
     temp[u.start+8*96:u.start+8*96+40*7*64]=k.b[P,18] if b[2]<1.03 else k.n[k.strands.egg,11].mean()
    else:temp[u]=b[18]
   self.rigid_last[name]=k.b.copy(),out
   yield name,out,c,temp,ids,f
 def make(self,k,fibre=None,on_ready=None):
  # Only egg_skin reads the draped positions. All other meshes and
  # thermal attributes can use this immutable tick immediately.
  def solid(item):
   pair=self.tissue(k,*item)
   if on_ready:on_ready(*pair)
   return pair
  tasks=[self.pool.submit(solid,item) for item in (
        ('mince',self.pc,self.pf,self.meat,k.lib.pork_skin),
        ('vegetable',self.vc,self.vf,self.veg,k.lib.produce_skin))]
  # Submit the filament continuation now. The observer may still be
  # building the shallow pools and individual tool temperatures when the
  # strand solver finishes. Leave two workers available for the skin bands.
  def noodles_ready():
   pair=self.noodle(k,fibre)
   if on_ready:on_ready(*pair)
   return pair
  noodle_job=self.pool.submit(noodles_ready)
  scene=Mesh();solids(scene,k,aroma_only=True);fluids(scene,k,False)
  result=list(self.rigid(k))+list(scene.finish())
  d=k.flow()
  if len(d):result.append(spray(d))
  if on_ready:
   for mesh in result:
    on_ready(mesh,None)
  normals={}
  egg=noodle_job.result()
  for mesh,norm in [tasks[0].result(),tasks[1].result(),egg]:
   if norm is not None:normals[mesh[0]]=norm
   result.append(mesh)
  return result,normals
 def noodle(self,k,fibre):
   if fibre is not None:k.strands.p=fibre.result()
   return self.tissue(k,'noodle',self.ec,self.egg[2],self.egg,k.lib.egg_skin)
 def tissue(self,k,name,part,faces,pattern,fn):
   # Cache only geometry for unactuated, unchanged raw ingredients.
   # The thermal samples always come from the current solver nodes.
   vessel={'noodle':B, 'mince':M, 'vegetable':V}[name]
   held=bool(k.static&(1<<vessel)) and (name!='noodle' or k.m[10]==0)
   if held and name in self.last:
    # Check mechanical and optical inputs as well as the fixture bit.
    a=k.n[self.indices[name]]
    held=np.array_equal(a[:,self.optical],self.fixed[name])
   if held and name in self.last:
    # The dry section can already conduct heat from the first water
    # parcels before measurable uptake and motion start.
    mesh,norm=self.last[name]
    temp=k.n[part-1000,11].astype('f')
    return (name,mesh[1],mesh[2],temp,part,faces),norm
   normals={}
   v=np.empty((len(part),3),'f');c=np.empty_like(v);t=np.empty(len(v),'f')
   args=[ptr(k.n)]
   if name=='mince':args.append(ptr(k.b))
   if name=='noodle':args.append(ptr(k.strands.p))
   args.extend([len(pattern[0]),ptr(pattern[0]),ptr(pattern[1])])
   if name!='noodle':args.append(ptr(pattern[2]))
   args.extend([ptr(v),ptr(c),ptr(t)])
   if name!='vegetable':
    normals[name]=np.empty_like(v);args.append(ptr(normals[name]))
   if name=='noodle':
    def skin(band):
     rows,start,rings,vertices=band
     span=pattern[0][rows]
     fn(ptr(k.n),ptr(k.strands.p[start:]),len(span),ptr(span),ptr(pattern[1][rings]),
        ptr(v[vertices]),ptr(c[vertices]),ptr(t[vertices]),ptr(normals[name][vertices]))
    work=[self.pool.submit(skin,b) for b in self.bands[1:]]
    skin(self.bands[0])
    for f in work:f.result()
   else:fn(*args)
   result=(name,v,c,t,part,faces),normals.get(name)
   if held:
    self.fixed[name]=k.n[self.indices[name]][:,self.optical].copy()
    self.last[name]=result
   return result
