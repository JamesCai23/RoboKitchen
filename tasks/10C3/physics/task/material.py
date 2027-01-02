"""Cache only material coordinates and evaluate deformation in the solver frame."""
from .surface import *
from .finish import topcoat, bowl_grid
from .grain import sample
from .transport import Chart
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct,subprocess
from .batch import Path
from functools import lru_cache

@lru_cache(None)
def lib():
 root=Path(__file__).resolve().parent
 so=root/'wet.so'
 if not so.exists() or so.stat().st_mtime<(root/'wet.cpp').stat().st_mtime:
  subprocess.run(['c++','-std=c++17','-O3','-march=native','-fno-math-errno','-fopenmp','-fPIC','-shared',str(root/'wet.cpp'),'-o',str(so)],check=True)
 dll=ct.CDLL(str(so))
 for name,ni,np_ in [('roots',3,11),('leaves',3,9),('normals',2,3)]:
  f=getattr(dll,name)
  f.argtypes=[ct.c_int]*ni+[ct.c_void_p]*np_
  f.restype=None
 dll.blades.argtypes=[ct.c_int]+[ct.c_void_p]*7
 dll.blades.restype=None
 dll.advect.argtypes=[ct.c_int]+[ct.c_void_p]*8
 dll.advect.restype=None
 dll.active.argtypes=[ct.c_int]+[ct.c_void_p]*3
 dll.active.restype=None
 dll.conform.argtypes=[ct.c_int,ct.c_void_p]+[ct.c_double]*5+[ct.c_int,ct.c_void_p]
 dll.bed.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_double]*3+[ct.c_int]
 dll.bed.restype=None
 dll.level.argtypes=[ct.c_int]+[ct.c_void_p]*6+[ct.c_double]
 dll.level.restype=ct.c_double
 return dll

def ptr(*arr):
 for v in arr:
  assert v.dtype in (np.dtype('i'),np.dtype('f')) and v.flags.c_contiguous
  yield v.ctypes.data
def normals(p,f):
 n=np.empty_like(p)
 lib().normals(len(p),len(f),*ptr(p,f,n))
 return n

@lru_cache(None)
def basis(res):
 # Curved vascular fibre coordinates evaluated once, independently of cooking.
 b=Batch()
 s=np.linspace(0.,1.,res)
 g=.5-.5*np.cos(pi*s)
 if res>17:g=.59*s+.41*g
 u,h=np.meshgrid(g,g)
 nodes=[];faces=[]
 for i,(idx,j,q,a,c,center) in enumerate(b.roots):
  patches=[]
  def emit(x,phi,rho,style):
   x,phi,rho=np.broadcast_arrays(x,phi,rho)
   r=profile(idx,x,phi)
   co=np.stack([x,r*rho*np.cos(phi-q*pi/2),r*rho*np.sin(phi-q*pi/2)],-1)
   raw=np.stack([x,r*rho*np.cos(phi),arc(idx,x)+r*rho*np.sin(phi)],-1)
   # Store arc separately through a per-node local z offset.
   N=noise(raw)
   flecks=.032*np.sin(590*x+17*raw[...,1]+N)+.075*N+.024*np.sin(rho*74+2*N)
   base=tint(style,1+flecks+.029*cos(idx+i))
   base+=np.exp(-((rho-.80)/.065)**2)[...,None]*A([.0112,.0432,.01072])
   fields=sauce_fields(raw,i)
   shoulder=np.clip(.76+.25*noise(raw*.53+i)+.13*fields[1],.32,1.16)
   x,y,z=np.moveaxis(raw,-1,0)
   bump=.00052*np.sin(286*x+i+136*z)+.00024*N
   signal=(.49*np.sin(211*x+96*z+i+.86*np.sin(175*y))+.38*np.cos(207*y-91*x+1.73*i)+.22*np.sin(386*z+81*y+2.9*i)+.1*N)
   m=raw*1000
   X,Y,Z=np.moveaxis(m,-1,0)
   m[...,1]+=.51*np.sin(.21*X+.16*Z+idx)
   m[...,2]+=.38*np.sin(.15*X-.21*Y-idx)
   strand=sample(m,(4.8,.79,.81),8321+idx)
   cell=sample(m,(.93,.54,.53),8325+idx)
   patch=sample(m,(4.2,2.85,2.85),8329+idx)
   torn=np.clip((.68*strand+.39*cell+.52*patch-.61)*1.1,0,1)
   deep=np.clip((-strand-.5*cell-1.04)*.78,0,1)
   relief=.001*(.112*strand+.071*cell-.33*torn-.17*deep)
   starch=.66*np.clip(.42*strand+.31*cell+.28*patch,0,1)+.34*torn
   base*=np.clip(.99+.081*patch+.092*cell-.32*deep,.42,1.23)[...,None]
   patches.append(np.dstack([co,base,emulsion_color(fields),r*.977,bump,signal,shoulder,relief,starch,fields[0],.18*(1-rho),arc(idx,x)]).reshape(-1,18))
  emit(a+u*(c-a),(q+h)*pi/2,.977,'coated')
  for w in [0,1]:
   emit(a+u*(c-a),(q+w)*pi/2,h*.977,'coated')
   emit(a+w*(c-a),(q+u)*pi/2,h*.977,'coated')
  nodes.append(np.concatenate(patches))
 # Normal direction of each parametric patch is fixed in its material frame.
 tri=grid(res,res,False)
 f=np.concatenate([(tri[:,::-1] if flip else tri)+k*res*res for k,flip in enumerate([1,1,0,0,1])])
 return np.ascontiguousarray(nodes,'f'),np.ascontiguousarray(f,'i')

def group_tri(f,count,n):
 return np.ascontiguousarray((f[None]+(np.arange(count,dtype='i')*n)[:,None,None]).reshape(-1,3))
@lru_cache(maxsize=20)
def root_tri(res,count):
 return group_tri(basis(res)[1],count,5*res*res)
def bend(mesh,I,p):
 b=mesh.b
 if not mesh.cup:return
 for j,i in enumerate(I):
  if i not in mesh.cup:continue
  v=p[j].reshape(-1,3)
  g=b.tools['ladle'];rpt=np.empty(3);a=np.ascontiguousarray(v,'f')
  lib().conform(len(a),a.ctypes.data,*g.p,g.a,mouth(b.aperture),int(b.kind[i]==2),rpt.ctypes.data)
  v[:]=a
  raw,r,gap=rpt
  if gap>1:gap=None
  rec=b.mesh_contact.setdefault(str(i),dict(kind=int(b.kind[i]),raw_max_m=0.,max_radius_m=0.,iris_gap_m=None))
  rec['raw_max_m']=max(rec['raw_max_m'],raw);rec['max_radius_m']=max(rec['max_radius_m'],r)
  if gap is not None:rec['iris_gap_m']=min(gap,rec['iris_gap_m'] or 1)
def film_record(mesh,I,report,shell,wt,dry):
 if hasattr(mesh,"basis"):
  mesh.basis.append((np.repeat(I,shell.shape[1]),(shell-dry).reshape(-1,3),wt.ravel()))
 for j,i in enumerate(I):
  if mesh.b.skin_g[i]<=.0001:continue
  a,c,d=report[j]
  mesh.b.mesh_film[str(i)]=dict(g=a,peak_mm=c,bare_area_fraction=d)
  loc=mesh.b.loc[i]
  if loc>0:mesh.films[loc].append((shell[j].reshape(-1,3),wt[j].reshape(-1)))

def roots(mesh,I,res):
 b=mesh.b
 I=np.ascontiguousarray(I,'i')
 data,f=basis(res)
 n=data.shape[1]
 state=[]
 for i in I:
  idx,j,q,a,c,center=b.roots[i]
  R=rz(b.angles[i])@ry(.42*sin(i*6.8)+b.orient[i])@rx((q+.5)*-pi/2+.14*sin(4*i))
  spun=R@rx(q*pi/2)
  soft=b.done[i]
  origin=b.p[i]-R@(center+A([0,0,.00057*soft]))
  shift=R[:,2]
  probe=i==b.test_id
  axis=rz(b.angles[i])@b.press_axis
  floor=b.bottom(b.loc[i])+.0001 if b.loc[i]>=0 else .915
  state.append([*origin,*spun.ravel(),*axis,a,c,soft,b.wet[i],b.skin_g[i],b.probe_z,b.indent if probe else 0,b.split if probe else 0,
    (.00016+.0049*soft)*(.94+.09*sin(4.38*i)),floor,1.,*shift,*b.p[i]])
 state=A(state,'f')
 p,base,film,paint=(np.empty((len(I),n,3),'f') for _ in range(4))
 wt,dry=(np.empty((len(I),n),'f') for _ in range(2))
 report=np.zeros((len(I),3),'f')
 lib().roots(len(I),n,len(f),*ptr(I,state,data,f,p,base,film,paint,wt,dry,report))
 bend(mesh,I,p)
 tag=np.full((len(I),n),1100,'i')+I[:,None]
 tag[:,:res*res]-=100
 ts=b.surface[I,None];T=ts-dry*(ts-b.core[I,None])
 mesh.add('coated',tag[:,None],p[:,None],T[:,None],base[:,None],False,faces=f)
 for k,i in enumerate(I):
  if b.loc[i]>0:mesh.bed[b.loc[i]].append(p[k])
 J=b.skin_g[I]>.0001
 if not J.any():return
 if not J.all():
  I,film,paint,wt,report=[a[J] for a in (I,film,paint,wt,report)]
 bend(mesh,I,film)
 film_record(mesh,I,report,film,wt,p if J.all() else p[J])
 loc=b.loc[I]
 ids_=np.where(loc>=0,500+loc,np.where(loc==-2,25,601))
 temp=np.where(loc>=0,b.T[loc],b.cT)
 F=root_tri(res,len(I))
 take=libmask(F,wt)
 mesh.add('emulsion',np.repeat(ids_,n)[None],film.reshape(1,-1,3),np.repeat(temp,n)[None],paint.reshape(1,-1,3),False,faces=F if take.all() else F[take])

def libmask(f,w):
 m=np.empty(len(f),'?')
 lib().active(len(f),*ptr(f,w),ct.c_void_p(m.ctypes.data))
 return m

@lru_cache(None)
def blade_coords():
 # Material coordinates only. No wilt, load, pose or temperature here.
 x,y=np.meshgrid(np.linspace(-1,1,23),np.linspace(-1,1,15))
 t=np.linspace(0,1,5)
 xv=np.r_[x.ravel(),np.linspace(-1,1,18),np.tile(np.concatenate([a+.32*t for a in [-.54,-.06,.34]]),2)]
 yv=np.r_[y.ravel(),np.zeros(18),np.repeat([-1.,1.],15)*np.tile(.89*t,6)]
 x,y=xv,yv
 return np.column_stack((x,y,np.maximum(.0001,1-x*x)**.61*(.96-.26*x),
    .003*np.cos(2*y)*np.exp(-36*(x+.81)**2),.19*np.cos(x*6-y*4),(.6*x-abs(y))*.04))

def leaves(mesh,I):
 b=mesh.b
 i=I[:,None]; wilt=b.done[i]
 ang=b.angles[i];tilt=.32*np.cos(i*6.51)*(1-wilt)+.25*np.sin(i*2.7)*wilt
 length=(.037+.008*np.sin(i*74.5))*(1-(.49+.065*np.sin(i*5.3))*wilt)
 width=(.021+.004*np.sin(i*7.1))*(1-(.47+.055*np.cos(i*3.2))*wilt)
 S,C=np.sin(ang),np.cos(ang)
 loc=b.loc[I]
 floor=np.where(loc==-1,src[2][2],np.where(loc<0,.915,b.z[loc]+np.where(loc==0,.009,.008)+np.where(b.liq[loc].sum(1)>0,np.maximum(0,b.heights[loc]-.004),0)))
 base=A(mat['fresh'][0])*(1-wilt)+A(mat['cooked'][0])*wilt
 J=b.skin_g[I]>.0001
 state=np.ascontiguousarray(np.column_stack((I,wilt,ang,tilt,length,width,b.p[I],floor,b.surface[I],base,J,loc>0)),'d')
 coords=blade_coords()
 n=len(I)
 pos=np.empty((n,393,3),'d')
 color=np.empty((n,345,3),'f');paint=np.empty_like(color)
 T=np.empty((n,345),'f');signal=np.empty_like(T)
 assert state.shape==(n,16) and coords.shape==(393,6) and coords.flags.c_contiguous
 lib().blades(n,*(a.ctypes.data for a in (state,coords,pos,color,T,paint,signal)))
 p=pos[:,:345].copy()
 # The same rail section and tangent frame as the utensil sweeps.
 def rib(path,radius,n):
  tang=np.gradient(path,axis=-2)
  tang/=np.linalg.norm(tang,axis=-1,keepdims=True)+1e-16
  side=np.cross(tang,[0,0,1])
  side/=np.linalg.norm(side,axis=-1,keepdims=True)+1e-15
  N=np.cross(tang,side);a=np.arange(n)*TAU/n
  return path[...,None,:]+radius[...,None,None]*(side[...,None,:]*np.cos(a)[:,None]+N[...,None,:]*np.sin(a)[:,None])
 line=pos[:,345:363]+[0,0,.00045]
 d=-.012*(1-wilt*.65)*np.cos(tilt)+.0005*np.sin(tilt)
 line[:,0]=line[:,1]+np.hstack([d*C,d*S,.0005*np.cos(tilt)+.012*(1-wilt*.65)*np.sin(tilt)])
 stalk=rib(line,.00015+.00064*(1-np.linspace(-1,1,18))*.5,5)
 veins=rib(pos[:,363:].reshape(len(i),6,5,3)+[0,0,.00041],.00028-.00014*wilt[:,:,None],4)
 for a in [stalk,veins]:bend(mesh,I,a)
 def rails(a,style,mask,c=None):
  if not mask.any():return
  sel=I[mask];v=a[mask]
  sh=(len(sel),)+(1,)*(v.ndim-2)
  mesh.add(style,(2100+sel).reshape(sh),v,b.surface[sel].reshape(sh),None if c is None else c[mask].reshape(sh+(3,)))
 for key,mask in [('fresh',wilt[:,0]<.54),('cooked',wilt[:,0]>=.54)]:
  if not mask.any():continue
  v=p[mask].copy()
  bend(mesh,I[mask],v)
  mesh.add(key,2000+I[mask,None,None],v.reshape(-1,15,23,3),T[mask].reshape(-1,15,23),color[mask].reshape(-1,15,23,3),False)
  rails(veins,key,mask,base*(1.7-.48*wilt))
 rails(stalk,'rib',wilt[:,0]<.66)
 rails(stalk,'cooked',wilt[:,0]>=.66)
 for k,j in enumerate(loc):
  if j>0:mesh.bed[j].append(p[k])
 J=b.skin_g[I]>.0001
 if not J.any():return
 I=I[J];loc=loc[J]
 paint=paint[J];signal=signal[J]
 f=grid(15,23,False)
 m,pts,base,paint,signal=[np.ascontiguousarray(a,'f') for a in (b.skin_g[I],p[J],color[J],paint,signal)]
 film=np.empty_like(pts);wt=np.empty_like(signal);report=np.empty((len(I),3),'f')
 lib().leaves(len(I),345,len(f),*ptr(f,m,pts,base,film,paint,wt,signal,report))
 bend(mesh,I,film)
 film_record(mesh,I,report,film,wt,pts)
 F=group_tri(f,len(I),345)
 tag=np.where(loc>=0,500+loc,np.where(loc==-2,25,601));temp=np.where(loc>=0,b.T[loc],b.cT)
 mesh.add('emulsion',np.repeat(tag,345)[None],film.reshape(1,-1,3),np.repeat(temp,345)[None],paint.reshape(1,-1,3),False,faces=F[libmask(F,wt)])

class Model:
 def __init__(self):
  lib()
  self.previous={}
  self.old={}
  self.cells={}
  self.charts={}
  self.workers=ThreadPoolExecutor(3,thread_name_prefix='bed')
  basis(17);basis(31);basis(61)
  self.close=True
  # Fixed ceramic profile, pigment noise and convolution kernels only.
  # No occupancy, height, mass or exposed surface is known here.
  bowl_grid(1);bowl_grid(2)
  for j in range(1,5):topcoat(j)
 def make(self,b):
  b.mesh_contact={};b.mesh_pool={};b.mesh_film={}
  self.rigid=set()
  b.chart_moves=[]
  out={}
  def part(name,key,build):
   if name not in self.previous or self.previous[name][0]!=key:
    m=Surface(b)
    build(m)
    self.previous[name]=(key,m.finish())
   out.update({(name,k):g for k,g in self.previous[name][1].items()})
  dynamic=Surface(b)
  part('equipment',0,Surface.tools)
  part('sources',0,lambda m:m.cups('source'))
  for k in supply:
   g=b.tools[k]
   part('cup'+str(k),(b.issued[k],g.p.tobytes(),g.a),lambda m:m.cups(k))
  part('hand',(b.cut,b.yaw,b.aperture,b.spin.tobytes(),tuple((b.tools[k].p.tobytes(),b.tools[k].a) for k in rack),b.phase if b.carry.sum() else 0),Surface.hand)
  if 'vessel' not in self.cells:
   m=Surface(b);m.vessels()
   self.cells['vessel']=m.finish(),b.z.copy()
  v,z0=self.cells['vessel']
  if self.cells.get('vessel_z')!=b.z.tobytes():
   dz=b.z-z0
   for k,(p,f,c,t,i) in v.items():
    u=p.copy();u[:,2]+=dz[i-10]
    self.cells['vessel',k]=u
   self.cells['vessel_z']=b.z.tobytes()
  for k,(p,f,c,t,i) in v.items():
   out['vessel',k]=self.cells['vessel',k],f,c,b.heat[i-10].astype('f'),i
  dynamic.liquid(True)
  out.update({('kitchen',k):g for k,g in dynamic.finish().items()})
  part('lime',(b.strain,b.bisect,b.tools['citrus'].p.tobytes()),Surface.citrus)
  part('skin',(b.spin.tobytes(),b.peel.tobytes()),Surface.peels)
  # Rigid material coordinates, including internal tissue, are transformed
  # from the current spindle pose. Cut geometry is described before use.
  if 'uncut' not in self.cells:
   m=Surface(Batch());m.root();self.cells['uncut']=m.finish()
  for k,(p,f,c,t,i) in self.cells['uncut'].items():
   N=56;size=len(p)//N
   J=ids(b.loc[:N]==-1)
   if not len(J):break
   n=len(f)//N
   def grab(v):return v.reshape((N,size)+v.shape[1:])[J].reshape((-1,)+v.shape[1:])
   checkkey=(J.tobytes(),b.p[J].tobytes(),b.spin.tobytes())
   if k in self.old and self.old[k][0]==checkkey:
    out['uncut',k]=self.old[k][1]
    continue
   abc=(p.reshape(N,size,3)[J]-b.rest[J,None,:])@A([rx(b.spin[a//28]).T for a in J])
   pos=(abc+b.p[J,None]).reshape(-1,3).astype('f')
   out['uncut',k]=pos,group_tri(f[:n],len(J),size),grab(c),grab(t),grab(i)
   self.old[k]=(checkkey,out['uncut',k])
  # The changing cup wall constrains its passengers separately from the pan.
  I=ids((b.kind==2)&(b.loc==-1))
  if len(I):part('rawleaf',I.tobytes(),lambda m:leaves(m,I))
  for kind,base in ((0,'potato'),(2,'wilt')):
   for moving,mask in ((False,b.loc==0),(True,b.loc < -1)):
    I=ids((b.kind==kind)&mask)
    if len(I):self.food(b,I,base+('_travel' if moving else ''),out)
  rice=ids(b.kind==3)
  key=b.p[rice].tobytes(),b.loc[rice].tobytes()
  if key!=self.cells.get('grainkey'):
   m=Surface(b);m.grain(self.cells)
   self.cells['grain']=m.finish()['rice']
   self.cells['bed']=m.bed
   self.cells['grainkey']=key
  p,f,c,t,i=self.cells['grain']
  out['pilaf','rice']=p,f,c,np.repeat(b.surface[rice].astype('f'),len(p)//len(rice)),i
  if 'nuts' not in self.cells:
   m=Surface(b);peanuts(m);p,f,c,t,i=m.finish()['kernel']
   self.cells['nuts']=p-b.p[i-4000],f,c,i
  p,f,c,i=self.cells['nuts']
  if b.p[-52:].tobytes()!=self.cells.get('lastnut'):
   self.cells['nutpos']=(p+b.p[i-4000]).astype('f')
   self.cells['lastnut']=b.p[-52:].tobytes()
  out['nuts','kernel']=self.cells['nutpos'],f,c,np.repeat(b.surface[-52:].astype('f'),len(i)//52),i
  # Each porous bed is independent. Its new surface uses this input's
  # grain tips, solid positions, attached mass and returning free liquid.
  tasks=[]
  for j in range(1,5):
   I=ids((b.loc==j)&(b.kind!=4))
   if not np.any(b.skin_g[I]>.0001):
    self.charts.pop(j,None)
    continue
   tasks.append((j,self.workers.submit(self.dish,b,j,I)))
  for j,job in tasks:
   groups,moved=job.result()
   tag='dish'+str(j)
   if moved:b.chart_moves.append(tag)
   for name,g in groups.items():
    out[tag,name]=g
    if moved and name in ('coated','cooked'):self.rigid.add((tag,name))
  return out

 def dish(self,b,j,I):
  m=Surface(b)
  m.bed[j].extend(self.cells['bed'][j])
  old=self.charts.get(j)
  moved=old is not None and old[0]==self.close and old[1].fits(b,I,j)
  if moved:
   g=old[1].emit(b,j,lib().advect,m)
  else:
   r=I[b.kind[I]==0];l=I[b.kind[I]==2]
   m.basis=[]
   if r.size:roots(m,r,61 if self.close else 31)
   if l.size:leaves(m,l)
   chart=Chart(m,I,j,m.finish())
   self.charts[j]=self.close,chart
   g=chart.emit(b,j)
   m.groups={}
  if b.pool(j)>.0001:
   service_surface(m,j,1 if self.close else 2)
   g.update(m.finish())
  return g,moved

 def food(self,b,I,name,out):
  # Reuse an unchanged dry mesh and its material interpolation weights.
  # No sharing across a grasp, fracture, or change to a support.
  root=name.startswith('potato')
  key=(I.tobytes(),b.loc[I].tobytes(),b.test_id)
  dirty=((b.loc[I]<0).any() or (b.jaw is not None and b.swept['source']==0) or b.testing)
  # Direct tool loads and any change of support always invalidate the
  # material chart. In particular, preserve every iris contact and pour.
  if not dirty and not b.stir and b.task in ('service','wilt'):
   old=self.charts.get(name)
   if old is not None and old.fits(b,I,0):
    g=old.emit(b,0,lib().advect)
    b.chart_moves.append(name)
    self.rigid.update((name,k) for k in g if k in ('coated','cooked'))
   else:
    m=Surface(b);m.basis=[]
    if root:roots(m,I,17)
    else:leaves(m,I)
    self.charts[name]=Chart(m,I,0,m.finish())
    g=self.charts[name].emit(b,0)
   out.update({(name,k):v for k,v in g.items()})
   self.old.pop(name,None)
   return
  self.charts.pop(name,None)
  sig=np.r_[b.p[I].ravel(),.03*b.angles[I],.03*b.orient[I],.05*b.done[I],.01*b.wet[I],.01*b.skin_g[I],.01*b.split,b.z[0],b.heights[0] if not root else 0]
  old=self.old.get(name)
  if dirty or not old or key!=old[0] or np.max(abs(sig-old[1]))>.000003:
   m=Surface(b)
   if root:roots(m,I,17)
   else:leaves(m,I)
   g=m.finish()
   th={}
   for k,(p,f,c,t,i) in g.items():
    if k=='emulsion':continue
    j=i%100
    if not root:j=np.where(j<56,j+100,j)
    d=(b.core-b.surface if root else b.surface-21)[j]
    th[k]=j,((t-b.surface[j])/np.where(abs(d)<1.e-4,1.,d)).astype('f')
   rec={str(i):b.mesh_film[str(i)] for i in I if str(i) in b.mesh_film}
   self.old[name]=None if dirty else (key,sig,g,th,rec)
   out.update({(name,k):v for k,v in g.items()})
  else:
   _,_,g,th,rec=old
   b.mesh_film.update(rec)
   for k,(p,f,c,t,i) in g.items():
    if k=='emulsion':T=np.full_like(t,b.T[0])
    else:
     j,a=th[k]
     T=b.surface.astype('f')[j]+a*(b.core-b.surface if root else b.surface-21).astype('f')[j]
    out[name,k]=p,f,c,T,i
