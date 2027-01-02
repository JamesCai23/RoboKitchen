"""CPU surface workers. No USD or Kit access from these threads."""
from .model import *
from functools import lru_cache
from .anatomy import oval,pack
import copy
from .relief627 import kernels as exact


@lru_cache(None)
def kernels():
 src=here/'visual.cpp'; dst=here.parent/'visual.so'
 if not dst.exists() or dst.stat().st_mtime<src.stat().st_mtime:
  subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(dst)],check=True,env=dict(os.environ,TMPDIR=str(here.parent)))
 lib=ct.CDLL(str(dst))
 for name,fmt in dict(tissues='ippppppp',fragments='iipppppppp',split='ipppp',normals='iippp',disturbance='iiiippppppp',film='iipppppdddddpp',projected='iipppp').items():
  fn=getattr(lib,name);fn.restype=None
  fn.argtypes=[{'i':ct.c_int,'p':ct.c_void_p,'d':ct.c_double}[a] for a in fmt]
 return lib

def addr(*arrays):
 for a in arrays:
  assert a.flags.c_contiguous
  yield a.ctypes.data

def freeze(m):
 v=copy.copy(m)
 for name in ('b','q','d','e','film_turn','temp_delta','bowlT','contact_Ns'):
  setattr(v,name,getattr(m,name).copy())
 v.impacts=list(m.impacts)
 return v

def tissue(m):
 f=m.food
 v=np.empty_like(f.mesh);coat=np.empty(len(v),'f')
 kernels().tissues(len(m.q),*addr(m.q,f.starts,f.mesh,f.fold,f.c,v,coat))
 return (v,f.f),coat

def film(m,i,x,y,u,rr,col,dairy):
 from .flow import mottling
 tint=np.empty((*x.shape,3));dz=np.empty_like(x)
 lipid=min(1.,max(0.,(u[42]+u[33]+.18*u[38])/u[50]*17.))
 wet=min(1.,u[50]/.015)*dairy
 field=mottling(i)
 kernels().film(x.size,x.shape[1],*addr(x,y,rr,field,col),m.film_turn[i],u[52],lipid,dairy,wet,*addr(tint,dz))
 dz-=np.mean(2*rr*dz)
 return tint,dz

def disturbance(m,i,x,y,u):
 h=u[28];R=u[8];pieces=[];hits=[];tools=[]
 for t,j,xy,energy in m.impacts:
  age=m.seconds-t
  if j==i and age<=1:
   hits.append([*xy,age*math.sqrt(9.81*min(.012,h)),min(1,energy/.017)*math.exp(-age*(4+25*u[29])),.014+.028*age,0])
 q=m.q
 for p in q[(q[:,6]==i)&(abs(q[:,2]-u[2]-h)<q[:,9]+.002)]:
  depth=(p[2]-u[2]-h)/p[9]
  pieces.append([p[0]-u[0],p[1]-u[1],p[8]*math.sqrt(max(0.,1-depth*depth)),p[3]-u[4],p[4]-u[5]])
 if i==0:
  for j in (5,16):
   a=m.b[j]
   if a[2]-abs(sin(a[3]))*a[8]<u[2]+h and np.linalg.norm(a[:2]-u[:2])<R:
    tools.append([a[0]-u[0],a[1]-u[1],a[8],*a[4:7]])
 pieces,hits,tools=map(np.asarray,(pieces,hits,tools))
 dz=np.zeros_like(x);foam=np.zeros_like(x)
 kernels().disturbance(x.size,len(pieces),len(hits),len(tools),*addr(x,y,pieces,hits,tools,dz,foam))
 r=np.hypot(x,y)/R
 dz+=np.minimum(.003,(u[30]*r*R)**2/19.62)+u[52]*x/R
 dz+=.00165*np.exp(-(1-r)*R/.0027)
 dz-=np.mean(dz*2*r)
 return np.clip(dz,-.005,.005),np.clip(foam,0,1)

@lru_cache(None)
def lens_layout(i,n,bubbling):
 rng=np.random.default_rng(330+i)
 v,f=oval(6,10)
 layout=[]
 for j in range(n):
  ph,r=rng.uniform(0,6.28),np.sqrt(rng.uniform(.002,.955))
  bubble=bubbling and j<48
  layout.append([ph,r,.00019+.00104*rng.random()**3,bubble,0 if bubble else rng.uniform(.22,.68)])
 idx=(f[None,:,:]+len(v)*np.arange(n,dtype='i')[:,None,None]).reshape(-1,3)
 return np.array(layout).T,v,idx

def lenses(m,i,col,dairy,liquid):
 N=int(245*(m.b[i,8]/.081)**2) if dairy>0 else 65
 (ph,r,radius,mask,w),v,idx=lens_layout(i,N,bool(i==0 and m.bubble>.13))
 j=np.arange(N)
 angle=ph+m.film_turn[i]+np.sin(.65*m.seconds+j)*m.bubble*.14*(i==0)
 ix=(r*95).astype(int)*252+((angle%(2*pi))/(2*pi)*252).astype(int)
 t=liquid[0][ix]
 rad=radius*np.where(mask,.68+.55*np.sin(14*m.seconds+angle+j),1.)
 shape=rad[:,None]*np.stack([np.ones(N),np.ones(N),np.where(mask,.66,.17)],1)
 c=t[:,3:6]+([.686,.281,.028]-t[:,3:6])*w[:,None]
 c[mask>0]=col*1.07
 pts=np.empty((len(t)*len(v),8),'f')
 assert t.dtype==np.float32 and t.shape==(N,8) and all(a.dtype==np.float64 for a in (v,shape,c))
 exact().lens_vertices(N,len(v),i,*addr(t,v,shape,c,pts))
 return pts,idx

def fresh(vt,n,vec=True):
 # A newly allocated private value can be populated directly by the same
 # C++ POD producer used before Set. Never mutate exposed or shared arrays.
 shape=(n,3) if vec else (n,)
 if vt is not None and n>=1024:
  owner=(vt.Vec3fArray if vec else vt.FloatArray)(n)
  v=np.asarray(owner)
  if (v.shape==shape and v.dtype==np.float32 and v.flags.c_contiguous
      and v.flags.aligned and isinstance(v.base,memoryview) and v.base.obj is owner):
   return v
 return np.empty(shape,'f')

def same(a,b):
 if b is None or a.shape!=b.shape:return False
 if a.size and (a.flat[0]!=b.flat[0] or a.flat[-1]!=b.flat[-1]):return False
 return np.array_equal(a,b)

def buffers(k,mesh,prev=None,vt=None):
 v,f=mesh
 if not len(f):return None
 pt=fresh(vt,len(v));color=fresh(vt,len(v));box=np.empty((2,3),'f')
 kernels().split(len(v),*addr(v,pt,color,box))
 normal=None
 if k in ('liquid','tissue'):
  if prev is not None and same(pt,prev[0]):return prev[0],color,prev[2],prev[3]
  normal=fresh(vt,len(v))
  kernels().normals(len(v),len(f),*addr(pt,f,normal))
 return pt,color,box,normal

def project(mesh,cam):
 z=np.zeros((162,288,3),'f')
 for v,f in mesh.values():
  if len(f):kernels().projected(len(v),len(f),*addr(v,f,cam,z))
 return z

# Stable contiguous lots. The same index rows feed both RGB and thermal.
feeds=('base','potato','salmon','haddock','smoked','shellfish','parsley')
tissues=tuple('tissue_'+tag for tag in feeds)
liquids=tuple('liquid_'+str(i) for i in range(6))+('liquid_jugs','liquid_jet')
def material(name):return name.split('_',1)[0]

class Geometry:
 def __init__(self,track,m):
  from concurrent.futures import ThreadPoolExecutor
  kernels()
  exact()
  self.fluid_inputs=None
  self.fluid_results=None
  def mask():
   if 'CHOWDER_SURFACES' in os.environ:os.sched_setaffinity(0,set(map(int,os.environ['CHOWDER_SURFACES'].split(','))))
  self.track=track
  self.packetize=None
  self.vt=None
  self.build=ThreadPoolExecutor(6,thread_name_prefix='fields',initializer=mask)
  self.join=ThreadPoolExecutor(1,thread_name_prefix='surfaces',initializer=mask)
  self.cache={}
  self.parts={}
  self.ranges={}
  f=m.food
  bounds=np.searchsorted(m.k,[0,2,3,4,5,6,9,10])
  assert np.all(np.diff(m.k)>=0)
  for name,a,b in zip(tissues,bounds,bounds[1:]):
   lo,hi=f.starts[a],f.starts[b]
   idx=f.f[(f.f[:,0]>=lo)&(f.f[:,0]<hi)]-lo
   assert idx.min()>=0 and idx.max()<hi-lo
   self.ranges[name]=(slice(a,b),slice(lo,hi),f.starts[a:b+1]-lo,idx)
 def edible(self,m,name):
  group,span,starts,idx=self.ranges[name]
  q=m.q[group];f=m.food
  prev=self.cache.get(name)
  if prev and np.array_equal(q,prev[0]):return prev[1]
  v=np.empty_like(f.mesh[span]);coat=fresh(self.vt,len(v),False)
  kernels().tissues(len(q),*addr(q,starts,f.mesh[span],f.fold[span],f.c[span],v,coat))
  mesh=v,idx
  result=mesh,buffers('tissue',mesh,prev[1][1] if prev else None,self.vt),coat
  self.cache[name]=q,result
  return result
 def fluid(self,m,i):
  from .flow import jets
  from .anatomy import joined
  parts=jets(m) if i==7 else self.track.liquid(m,range(6,20) if i==6 else [i])
  mesh=parts[0] if len(parts)==1 else joined(parts)
  return mesh,buffers('liquid',mesh,vt=self.vt)
 def powder(self,m):
  from .flow import powder
  d=m.d
  active=(d[:,6]>0)&((abs(d[:,8])==9)|(abs(d[:,8])==12))
  # Both the original parcel index and its current state affect the heap.
  key=(m.b[[9,12]].tobytes(),active.tobytes(),d[active].tobytes())
  prev=self.cache.get('powder')
  if prev and key==prev[0]:return prev[1]
  mesh=powder(m)
  result=mesh,buffers('powder',mesh)
  self.cache['powder']=key,result
  return result
 def prepare(self,m):
  t=time.monotonic()
  shot=freeze(m)
  return self.join.submit(self.assemble,shot,t)
 def assemble(self,m,t):
  # One assembly at a time. Shards write different cache entries and
  # never mutate any array owned by an in-flight exposure.
  # Same immutable geometry rule as rigid and edible, now for the liquid
  # mesh too. The render, registered depth, thermal projection and writes
  # always run. A new step always invalidates this memo.
  inputs=(m.tick,m.seconds,m.bubble,m.b.tobytes(),m.q.tobytes(),m.d.tobytes(),
          m.temp_delta.tobytes(),m.film_turn.tobytes(),
          tuple((a,b,np.asarray(c).tobytes(),d) for a,b,c,d in m.impacts))
  liquid=None if inputs==self.fluid_inputs else {
       name:self.build.submit(self.fluid,m,i) for i,name in enumerate(liquids)}
  edible={k:self.build.submit(self.edible,m,k) for k in tissues}
  powder_task=self.build.submit(self.powder,m)
  key=(m.b[:,:4].tobytes(),m.b[[5,16,17],13].tobytes(),m.panT,m.bowlT.tobytes(),
       m.b[1:5,13].tobytes(),m.b[1:5,50].tobytes())
  rigid=self.cache.get('rigid')
  if rigid is None or key!=rigid[0]:
   data=self.track.bodies(m,self.parts)
   faces={k:buffers(k,a) for k,a in data.items()}
   self.cache['rigid']=key,data,faces
  _,data,faces=self.cache['rigid']
  data=data.copy();faces=faces.copy();coat={}
  data['powder'],faces['powder']=powder_task.result()
  for k,fut in edible.items():data[k],faces[k],coat[k]=fut.result()
  if liquid is not None:
   self.fluid_results={k:fut.result() for k,fut in liquid.items()}
   self.fluid_inputs=inputs
  for k,result in self.fluid_results.items():data[k],faces[k]=result
  if self.packetize is not None:m.pending_attrs=self.packetize(data,faces,coat)
  return m,data,faces,coat,t,time.monotonic()
 def close(self):
  self.join.shutdown()
  self.build.shutdown()
