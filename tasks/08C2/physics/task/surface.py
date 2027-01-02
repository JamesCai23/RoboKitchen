"""Procedural surface tessellation in metres, with point-aligned contact IDs and temperatures."""
import numpy as np,math
from scipy.ndimage import gaussian_filter
import ctypes as ct
from .ribbon import lib,ptr
from .physics import X,Y,rot,V,unit,norm,TOP,BOARD,MICRO
from functools import lru_cache
from types import SimpleNamespace
from .ribbon import footprint,coat_all
from .wetting import WET
from . import teaspoon,marble
tau=math.tau
cream=V([.99,.79,.48]);ivory=V([.96,.83,.56]);gold=V([.83,.49,.12])
jam=V([.43,.009,.036]);cocoa=V([.224,.064,.021]);steel=V([.55,.57,.56])
crock=V([.89,.84,.68]);wood=V([.365,.134,.044]);batter=V([.435,.184,.047])
def lerp(a,b,t):
 t=np.asarray(t)[...,None];return a+(b-a)*t
def signpower(x,k):return np.sign(x)*abs(x)**k
@lru_cache(128)
def tri(r,n,wrap=True):
 a=np.arange((r-1)*n);a=a if wrap else a[a%n!=n-1]
 b=a-a%n+(a+1)%n
 return np.vstack((np.column_stack([a,b,a+n]),np.column_stack([b,b+n,a+n]))).astype('i')
def strip(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def tube(p,r,n=12):
 p=V(p);v=np.gradient(p,axis=0)
 def unit(v):return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
 v=unit(v);a=unit(np.cross(v,[.073,.231,.98]));b=np.cross(v,a)
 t=np.arange(n)*tau/n
 return p[:,None,:]+np.broadcast_to(r,(len(p),))[:,None,None]*(np.cos(t)[None,:,None]*a[:,None]+np.sin(t)[None,:,None]*b[:,None])
def bowl(profile,stretch=1,n=72):
 u=np.arange(n)[None,:]*tau/n
 r,z=V(profile).T
 return strip(r[:,None]*np.cos(u),r[:,None]*np.sin(u)*stretch,z[:,None])
def rim(rx,ry,z,rad=.006,n=18):
 r=min(rad,rx,ry)
 a=np.arange(4*n)*tau/(4*n)
 return strip((rx-r)*np.where((a<tau/4)|(a>=3*tau/4),1,-1)+r*np.cos(a),(ry-r)*np.where(a<tau/2,1,-1)+r*np.sin(a),z)
def bevel(x,y,h,r=.003):return _bevel(x,y,h,r).copy()
@lru_cache(64)
def _bevel(x,y,h,r):
 r=min(r,h*.42,x*.4,y*.4)
 return np.stack([rim(x-d,y-d,z,r*1.4,6) for d,z in [(min(x,y)*.96,0),(r,0),(.17*r,.34*r),(0,r),(0,h-r),(.17*r,h-.34*r),(r,h),(min(x,y)*.96,h)]])
def blob(center,rx,ry,rz,pow=.92,n=18):
 return blob_shape(pow,n)*[rx,ry,rz]+center
@lru_cache(16)
def blob_shape(pow,n):
 a=np.arange(n)[None,:]*tau/n;t=np.linspace(-1.57,1.57,10)[:,None]
 return strip(signpower(np.cos(t)*np.cos(a),pow),signpower(np.cos(t)*np.sin(a),pow),signpower(np.sin(t),pow))
class Parts:
 def __init__(self):self.parts={};self.profile=[];self.id=1;self.t=21.;self.offset=np.zeros(3);self.R=np.eye(3)
 def add(self,p,col,mat='dry',temp=None,ID=None,wrap=True):
  r,n,_=p.shape;v=p.reshape(-1,3)@self.R.T+self.offset;shape=(r,n)
  t=np.broadcast_to(self.t if temp is None else temp,shape).ravel()
  c=np.broadcast_to(col,p.shape).reshape(-1,3)
  ids=np.broadcast_to(self.id if ID is None else ID,shape).ravel()
  self.parts.setdefault(mat,[]).append((v,tri(r,n,wrap),c,t,ids))
 def compote(self,mat,film):
  # Partition the existing faces. Keep the very same boundary vertices,
  # temperatures and IDs under both shaders, including after a cut.
  v,f,c,t,i=self.parts[mat][-1]
  if not film.size or film.max()<=.40:return
  t0=film.ravel()
  shiny=(t0[f[:,0]]+t0[f[:,1]]+t0[f[:,2]])/3>.40
  if shiny.any():
   self.parts[mat][-1]=(v,f[~shiny],c,t,i)
   self.parts.setdefault('compote',[]).append((v,f[shiny],c,t,i))
 def patch(self,p,col,temp,ids,wet,film=None):
  # Retain only triangles touching real liquid. At the contact line the
  # free surface meets the parchment, with no hidden rectangular underlay.
  r,n=wet.shape
  f=tri(r,n,False)
  if wet.all():
   self.parts.setdefault('wet',[]).append((p.reshape(-1,3)+self.offset,f,
    col.reshape(-1,3),temp.ravel(),ids.ravel()))
   if film is not None:self.compote('wet',film)
   return
  mask=wet.ravel()
  f=f[mask[f[:,0]]|mask[f[:,1]]|mask[f[:,2]]]
  mask=np.zeros(wet.size,bool);mask[f]=True
  ix=np.flatnonzero(mask);faces=(mask.cumsum(dtype="i")-1)[f]
  self.parts.setdefault('wet',[]).append((p.reshape(-1,3)[ix]+self.offset,faces.reshape(-1,3),
   col.reshape(-1,3)[ix],temp.ravel()[ix],ids.ravel()[ix]))
  if film is not None:self.compote('wet',film.ravel()[ix])
 def pack(self):
  data={}
  for mat,L in self.parts.items():
   p,f,c,t,i=zip(*L)
   start=np.cumsum([0]+list(map(len,p)))[:-1]
   # Append directly into the final arrays, avoiding a second face buffer.
   faces=np.empty((sum(map(len,f)),3),'i')
   j=0
   for a,b in zip(f,start):
    np.add(a,int(b),out=faces[j:j+len(a)])
    j+=len(a)
   data[mat]=(np.concatenate(p,dtype="f",casting="unsafe"),faces,np.clip(np.concatenate(c,dtype="f",casting="unsafe"),.001,1.),np.concatenate(t,dtype="f",casting="unsafe"),np.concatenate(i,dtype="i",casting="unsafe"))
  return data
def vessel(m,c,b):
 n=c.name;r=c.r;h=c.h
 if n=='teaspoon':
  m.add(bowl(teaspoon.shell(),teaspoon.STRETCH,88),steel,'metal')
  # Swept neck clears the rolled liner even in the far row.
  p=V([[0.,.019,.010],[0,.022,.013],[0,.026,.026],[0,.032,.039],
       [0,.046,.054],[0,.094,.094],[0,.106,.102],[0,.109,.104]])
  handle=tube(p,[.002,.002,.0021,.0023,.0026,.0043,.0037,.0004],20)
  handle[:,:,0]*=1.42
  handle[:,:,1:]=p[:,None,1:]+.52*(handle[:,:,1:]-p[:,None,1:])
  m.add(handle,steel,'metal')
  return
 if c.kind in ('pan','bowl','cup','spoon','sieve'):
  stretch=1.29 if c.kind=='spoon' else 1
  metal=c.kind in ('pan','spoon','sieve')
  colour=steel if metal else crock
  if c.kind=='sieve':
   t=np.linspace(-1,1,36)
   for i in range(2):
    for u in t[1:-1]:
     v=math.sqrt(1-u*u)
     q=V([[u*r,-v*r,.001],[u*r,v*r,.001]])
     if i:q=q[:,[1,0,2]]
     m.add(tube(q,.00042,6),steel,'metal')
   shape=[[r,.001],[r,h],[r-.002,h],[r-.002,.001]]
  else:
   d=min(.003,r*.08)
   shape=[[.0001,0],[.69*r,0],[.84*r,.001],[.932*r,h*.135],[.979*r,h*.5],[r,h-d],[r+d*.28,h],[r-.45*d,h+.2*d],[r-d,h],[.974*r-d,h*.34],[.94*r-d,h*.17],[.872*r-d,.004],[.66*r,.003],[.0001,.003]]
  p=bowl(shape,stretch)
  if c.kind in ('bowl','cup'):
   a=np.arctan2(p[...,1],p[...,0])
   colour=lerp(colour,V([.009,.067,.123]),np.where((np.cos(a*19+p[...,2]*81)>.25)&(p[...,2]>.017),.8,.06))
  m.add(p,colour,'metal' if metal else 'glaze')
  if c.kind=='pan':
   m.add(tube([[-r+.004,0,h*.65],[-r-.016,0,h*.66],[-r-.07,0,h*.92],[-r-.144,0,h*1.05]],[.008,.007,.009,.008]),steel,'metal')
   m.add(tube([[-r-.057,0,h*.87],[-r-.08,0,h*.95],[-r-.168,0,h*1.1]],[.012,.013,.010]),V([.027,.026,.024]))
  if c.kind=='spoon':
   m.add(tube([[0,r,h*.76],[0,r+.014,h+.008],[0,r+.108,h+.096],[0,r+.122,h+.101]],[.0024,.003,.004,.003]),steel,'metal')
 elif n in ('tin','paper'):
  paper=n=='paper';x=.149 if paper else .152;y=.099 if paper else .102
  d=.0005 if paper else .002;z=.00045 if paper else .003
  profile=[(.995,0),(.05,0),(.005,z*.42),(0,z),(0,h),(.011,h),(.017,h-.002),(.017,z+.001),(.06,z),(.995,z)]
  p=np.stack([rim(x*(1-f),y*(1-f),a,.0035,36) for f,a in profile])
  if paper:
   # folded edges settle under the loaded slab after removal
   out=unit((norm(c.p-b.b['tin'].p)-.008)*15) if b.slab.started else 0.
   a=np.linspace(0,2*tau,p.shape[1]);p[4:7,:,2]*=(1+.05*np.sin(a*17)+.08*np.sin(a*7))*(1-out*.92)
   p[4:7,:,:2]*=1+.09*out
   if out>0:
    p[4:8,:,2]=p[4:8,:,2]*(1-out)+out*.00054
  m.add(p,V([.77,.651,.47]) if paper else V([.17,.183,.205]),'dry' if paper else 'metal')
  if paper:
   # Close the central aperture of the rolled liner profile.
   m.add(strip(V([[-.012,.012],[-.012,.012]]),V([[-.010,-.010],[.010,.010]]),.00045),V([.77,.651,.47]),wrap=False)
  if not paper and b.slab.film.sum()>0:
   z=.00305+b.slab.film*.00004
   m.add(strip(X,Y,z),lerp(V([.17,.183,.205]),gold,np.clip(b.slab.film*210,0,1)),'wet',wrap=False)
 elif n in ('board','chop'):
  y=.152 if n=='board' else .076
  m.add(bevel(r,y,h,.004),wood*.49)
  x,y=np.meshgrid(np.linspace(-r+.003,r-.003,160),np.linspace(-y+.003,y-.003,140))
  grain=.59+.078*np.sin(1200*y+5*np.sin(34*y+14*x))+.042*np.sin(3010*y-9*x)+.035*np.cos(4319*y+x*64)
  m.add(strip(x,y,h+.000015),wood*grain[...,None],wrap=False)
 elif n in ('knife','cross'):
  length=.115 if n=='knife' else .159
  if n=='cross':m.R=V([[0.,-1,0],[1,0,0],[0,0,1]])
  q=np.linspace(-length,length,56)
  p=np.stack([strip(q*0+a,q,z+(.00017 if z==0 else .0011)*(q/length)**6) for a,z in [(-.001,.035),(-.001,.009),(-.00007,0),(.00007,0),(.001,.009),(.001,.035),(-.001,.035)]])
  m.add(p,steel,'metal')
  m.add(tube([[0,length-.004,.026],[0,length+.018,.028],[0,length+.122,.029],[0,length+.127,.028]],[.007,.012,.011,.008]),V([.044,.023,.017]))
 elif n=='whisk':
  for a in np.arange(8)*tau/8:
   t=np.linspace(0,tau,25);m.add(tube(strip(.021*np.sin(t)*math.cos(a),.021*np.sin(t)*math.sin(a),.043*(1+np.cos(t))+.001),.0008,6),steel,'metal')
  m.add(tube([[0,0,.086],[0,0,.22]],.009),steel,'metal')
 elif n in ('wood','pin','spatula','brush'):
  col=wood if n!='spatula' else jam
  if n!='pin':m.add(blob([0,0,.019],.017,.008,.019,.78),col)
  m.add(tube([[0,0,0],[0,.012,.063],[0,.058,.196]],[.001,.0015,.002] if n=='pin' else [.003,.005,.007]),wood)

def stalk(m,k,centre,scale,angle,soft,rng,pigment):
 a=np.arange(40)[None,:]*tau/40
 t=np.linspace(-1,1,15)[:,None]
 taper=(1+.049*np.sin(3*t+k)+.055*t+.017*np.sin(a*11+1.8*t+k))
 width=(.0095+.00065*math.sin(1.34*k))*scale
 x=t*(.013+.0023*math.sin(k*5))*scale+width*.064*np.sin(a+2)
 y=width*(np.cos(a)*taper+.065*t*t)
 z=width*(np.sin(a)*taper-.47*np.maximum(np.sin(a),0)**5+.045*np.sin(13*a+2*t))*(1-soft*.46)
 p=strip(x,y,z)
 f=(.5+.5*np.sin(12*a+.47*t+k))**3
 red=np.clip(.42+np.sin(k*2.76)*.33+.28*np.cos(a-1.4+t*.45)+.12*f,0,1)
 color=lerp(V([.57,.635,.16]),V([.65,.037,.063]),red)
 color=lerp(color,gold*.69,soft*.65)*(1-.21*f[...,None])
 color=lerp(color,jam,pigment*.9)
 rotz=V([[math.cos(angle),math.sin(angle),0.],[-math.sin(angle),math.cos(angle),0],[0,0,1.]])
 m.add(p@rotz+centre,color,'wet',ID=200+k)
 for face in [0,-1]:
  cap=p[face][None].copy()
  q=cap*np.array([1.,0.,0.])
  rad=np.linspace(.002,1,9)[:,None,None]
  cap=cap*rad+q*(1-rad)
  vein=np.exp(-((rad[:,:,0]-.76)/.11)**2)*(.5+.5*np.sin(14*a))**4
  col=lerp(lerp(V([.74,.77,.347]),V([.41,.49,.113]),vein),color[face],rad[:,:,0]**9)
  col=lerp(col,jam,pigment*.87)
  m.add(cap@rotz+centre,col,'wet',m.t*.55+getattr(m,'core',m.t)*.45,240+k)
def food(m,c,b):
 if c.grams<1e-6 or c.name in ('paper','tin'):return
 n=c.name;m.id+=100;m.core=c.core;r=c.r-.0045;h=c.depth;g=c.grams
 rng=np.random.default_rng(112)
 if n in ('sticks','fruit'):
  s=b.soft if n=='fruit' else 0.;count=round(26*c.lot.get('rhubarb',0)/max(.1,200-b.fev))
  count=round(count*(1-s*.76));k=0
  for j in range(6):
   for i in range(5):
    if (j in (0,5) and i in (0,4)) or k>=count:continue
    x=(i-2)*.028;y=(j-2.5)*.022
    a=c.turn*.3;cx=math.cos(a)*x-math.sin(a)*y;cy=math.cos(a)*y+math.sin(a)*x
    z=.014-s*.0055
    stalk(m,k,V([cx,cy,z]),1-s*.29,a+rng.uniform(-.12,.12),s,rng,b.colour)
    k+=1
  if n=='sticks':return
  if g-c.lot.get('rhubarb',0)<.05 and s<.02:return
  h=.004+(g-c.lot.get('rhubarb',0)*(1-s))*1e-6/(3.14*r*r)
 if n in ('chop','reserve','butter','cubes'):
  if n=='chop':
   for i in range(11):
    if i*150/11>=g:continue
    for j in range(4):
     gap=.0006*(b.chop[i-1] if i else 0.)
     p=bevel(.007-gap,.0092,.010,.001)
     p[:,:,0]+=.00062*np.sin(p[:,:,1]*290+j*5.2)
     m.add(p+[(i-5)*.014,(j-1.5)*.019,.014],ivory*rng.uniform(.91,1),'dry',ID=280+i)
   return
  choc=n=='reserve';k=c.lot.get('white_chocolate_chips' if choc else 'salted_butter',0)
  melt=b.cocoa if choc else (0 if n=='cubes' else b.melt)
  scale=(1-melt)**(1/3)
  if k>1e-4 and scale>.08:
   for i in range(min(16,math.ceil(k/(100 if choc else 225)*16))):
    a=(.024 if choc else .034)
    x=(i%4-1.5)*a;y=(i//4-1.5)*a
    p=bevel(a*.45,a*.438,.011 if choc else .017,.0016)
    p*=scale
    p[:,:,2]*=1+.097*math.sin(i*9)
    m.add(p+[x,y,.003],ivory if choc else V([.97,.731,.245]),'glaze',c.core,300+i)
  if n=='cubes':return
  h=.0035+(g-k*(1-melt))*1e-6/(math.pi*r*r)
  if choc:h=.0035+g*melt*1.e-6/(math.pi*r*r*1.26)
  if h<.0036:return
 dry=n in ('brown','caster','sugar','flour','powder','boost','sieve') or n=='mix' and not c.lot.get('brown_sugar',0)
 col={'jam':jam,'fruit':lerp(V([.57,.37,.076]),jam,b.colour),'cream':cream,'custard':cream,'eggs':V([.91,.58,.116]),'sugar':crock,'caster':crock,'water':V([.38,.42,.39]),'brown':cocoa,'butter':lerp(cocoa,batter,b.egg_shear),'mix':lerp(crock,lerp(cocoa,batter,b.mixed),unit(c.lot.get('brown_sugar',0)/145.)),'dye':jam,'vanilla':cocoa,'powder':cream,'brush':gold}.get(n,ivory)
 if n=='brush':m.add(blob([0,0,.004],.013,.01,.004),gold);return
 t=np.linspace(.001,1.,29)[:,None];a=np.arange(80)[None,:]*tau/80
 x=r*t*np.cos(a);y=r*t*np.sin(a)
 noise=rng.normal(size=x.shape)
 z=h+.001*t**15+(.00032 if dry else .00012)*noise
 if dry:z+=max(0,h-.004)*.48*(.56-t*t)
 if n=='fruit':z+=.0012*(.65*np.cos(x*219+y*149)+.7*np.sin(y*197-x*46)+.33*noise)*b.soft
 if c.a>.02:z+=x*math.tan(min(c.a,1.1))
 z=np.clip(z,.0033,c.h+.0002)
 if n=='dye':x*=.24;y*=.24
 if n=='icing':
  # The moving spoon wetting front reaches the downstream metal lip.
  # The liquid patch deforms along the tilted spoon, tapering as it empties.
  col=V([1.,.93,.747])
  fill=unit(g/10.)
  w=unit((c.a-.36)*2.2)
  x=x*(1.-.48*w*(1.-fill))
  x+=w*(c.r+.00018-r*(1.-.48*(1.-fill)))
  y*=1.27*(1.-w*.48*(1.-fill))
  z=np.minimum(c.h+.00031,.0034+(c.h-.0034)*w*unit(1.)*np.clip((x+.007)/(.007+c.r),0.,1.)+.0038*fill+.00016*noise)
 if n=='reserve':
  col=V([1.,.918,.670])
  z-=.000115*noise
  z+=.00029*np.sin(a*2.+t*11.)*t*(1.-t)*4.
 if n=='mix' or n=='butter':
  z+=.0007*np.sin(5*(a-t-c.turn)+6*t)*b.stirring
 if n=='fruit' and b.hotgas>.02:
  for j in range(27):
   ang=j*2.4+b.t*.034;rad=r*math.sqrt((.5+j)/28)
   v=.003*unit((c.T-88)*.1)*(.6+.4*math.sin(j+1.73*b.material_s))
   if v>.0003:m.add(blob([rad*math.cos(ang),rad*math.sin(ang),h],v,v,v*.65,n=10),col*1.24,'wet')
 if n in ('eggs','butter') and c.lot.get('egg',0)>1 and b.egg_shear<.95:
  for i in range(min(3,math.ceil(c.lot['egg']/51))):
   m.add(blob([.029*math.cos(i*2.1),.029*math.sin(i*2.1),h],.017,.017,.013*(1-b.egg_shear)),gold,'wet')
 if n=='mix' and c.lot.get('white_chocolate_chips',0)>1:
  for j in range(round(50*(1-.85*b.fold))):
   u=j*2.4;v=.09*math.sqrt(j/50)
   m.add(blob([v*math.cos(u),v*math.sin(u),h],.006,.004,.003,.36,10),ivory,'glaze')
 m.add(strip(x,y,z),col*(1+noise[:,:,None]*(.1 if dry else .035)),'dry' if dry else 'wet',c.T+(c.core-c.T)*(.33-.33*t*t))
# Material coordinates are fixed under rigid translation. Reuse only data
# independent of the evolving field. Temperature and contact stay live.
@lru_cache(1)
def material_basis():
 u,v=np.meshgrid(np.linspace(-.148,.148,257),np.linspace(-.098,.098,193))
 g=np.random.default_rng(821);noise=g.normal(size=u.shape)
 broad=gaussian_filter(noise,3)*9
 warp=gaussian_filter(noise,7)*18
 x=u+.0014*broad+.0017*np.sin(110*v+warp*1.2)
 y=v+.0016*warp+.0009*np.sin(199*u-.8*broad)
 pulp=gaussian_filter(noise,(.68,2.32))*4.2
 return u,v,x,y,noise,broad,warp,pulp,g.bit_generator.state
@lru_cache(2)
def texture(chips):
 u,v,x,y,noise,broad,warp,pulp,state=material_basis()
 g=np.random.default_rng(821);g.bit_generator.state=state
 chip=np.zeros_like(u);depth=np.zeros_like(u)
 for x0,y0,d,mass in chips[::max(1,len(chips)//180)]:
  ix=int(np.clip(128+x0*815+g.normal(0,44),6,249));iy=int(np.clip(96+y0*835+g.normal(0,34),6,185))
  chip[iy,ix]=1;depth[iy,ix]=d
 Ck=gaussian_filter(chip,2.2);Dz=gaussian_filter(depth,2.2)/(Ck+1e-10)
 return u,v,x,y,noise,broad,warp,pulp,Ck,Dz,g.bit_generator.state
@lru_cache(1)
def boundary():
 u,v=material_basis()[:2]
 return (u/.15)**23,(v/.10)**21

def pastry(m,b):
 s=b.slab
 if s.base.sum()<.001:return
 scale=s.shrink
 u,v,x,y,noise,broad,warp,pulp,Ck,Dz,seed=texture(tuple(map(tuple,s.chips)))
 g=np.random.default_rng(821);g.bit_generator.state=seed
 # The frozen tracer map excludes temperatures. Always recompute the
 # surface from the current water, set, temperature and deposition fields.
 raw=not s.started
 if raw or not hasattr(s,'fixed_traces'):
  traces=marble.traces(s,u.shape)
  if not raw:s.fixed_traces=traces
 else:traces=s.fixed_traces
 ft,ctemp=s.fields(temperature=True)[2:] if raw else (s.T[2],s.T[2])
 z,temp,syrup,rf,rc,df,dc,done=np.empty((8,*u.shape))
 top=np.empty((*u.shape,3));occupied=np.empty(u.shape,bool)
 args=(x,y,noise,broad,warp,pulp,Ck,Dz,*traces,
       s.base,s.set[1],s.edge,s.brown,s.water[2],s.water0[2] if not raw else s.base,
       s.T[2],ft,ctemp,z,top,temp,syrup,rf,rc,df,dc,done,occupied)
 assert all(a.dtype==np.float64 for a in args[:-1])
 fn=lib().crust
 fn.argtypes=[ct.c_void_p]*len(args)+[ct.c_double,ct.c_double,ct.c_int]
 fn.restype=None
 fn(*ptr(*args),s.m_to_z,WET,raw)
 # Raw pastry meets the liner at 0.45 mm. No sheet at dry nodes.
 if raw:
  z-=.00015
  if b.spoon_tick is not None:
   # The bowl excludes liquid. Return displaced volume to the meniscus.
   w=b.b['teaspoon'].p-b.paper.p
   underside=teaspoon.underside(u-w[0],v-w[1])
   rr=(underside/teaspoon.H)**(1/3)
   indent=np.maximum(0.,z+.0006-w[2]-underside)*(rr<=1.)
   if indent.any():
    rim=np.exp(-((rr-1.15)/.24)**2)*occupied*(rr>1.)
    z+=rim*(indent.sum()/rim.sum())-indent
 if raw:
  m.offset=b.paper.p+[0.,0.,.0006];m.R=np.eye(3)
  ids=np.where(rf>.59,420,np.where(rc>.53,440,400))
  # Keep inclusions in wetted cells only. Dry paper owns its own temperature.
  m.patch(strip(u,v,np.where(occupied,z,-.00015)),top,temp,ids,occupied,syrup)
  for ss in (np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]):
   w=occupied[ss]
   if w.any():
    L=strip(u[ss],v[ss],np.stack((np.full_like(z[ss],-.00015),z[ss])))
    m.patch(L,np.stack([top[ss]]*2),np.stack([temp[ss]]*2),np.stack([ids[ss]]*2),np.stack([w]*2))
  return
 m.tiles=[];m.origins=[];m.heat=[];m.jaws=[]
 ruby=V([.36,.008,.025])*(.90+.21*broad[...,None]+.15*pulp[...,None])
 cream_silk=V([1.,.748,.20])*(1.+.046*pulp[...,None])
 bottom=regular(s.T[0]);centre=regular(s.T[1])
 skin='crumb' if done.mean()>.28 else 'wet'
 # Edge relief depends on material coordinates only.
 ux,vy=boundary()
 for index in range(12):
  j,i=divmod(index,4);sl=np.s_[j*64:j*64+65,i*64:i*64+65]
  origin=V([.074*(i-1.5),.196*(j-1)/3])*scale
  m.offset=b.paper.p+[*origin,.0006] if not b.pieces else b.pieces[index].p
  m.R=np.eye(3);m.id=400+index
  t=strip(scale*u[sl]-origin[0],scale*v[sl]-origin[1],z[sl])
  if i:t[:,0,0]+=s.gap[i-1]*.5
  if i<3:t[:,-1,0]-=s.gap[i]*.5
  if j:t[0,:,1]+=s.gap[j+2]*.5
  if j<2:t[-1,:,1]-=s.gap[j+3]*.5
  t[...,0]+=ux[sl]*(broad[sl]*.00036-.00086)
  t[...,1]+=vy[sl]*(broad[sl]*.00032-.00085)
  # Flatten the contact band of the exposed edge. The pad inside the
  # first kerf contacts the cut face. Both sides indent under pressure.
  if index==0:
   band=np.clip((.017-np.abs(t[:,0,1]))/.003,0,1)
   for sign,k in [(-1,0),(1,-1)]:
    t[:,k,0]+=band*(sign*(.037*scale-s.gap[0]/2)-t[:,k,0])
  m.tiles.append((t,syrup[sl]));m.origins.append(m.offset.copy())
  m.heat.append((index,sl,top.shape,[]))
  m.add(t,top[sl],skin,temp[sl],m.id+np.where(rf[sl]>.59,20,np.where(rc[sl]>.53,40,0)),False)
  m.compote(skin,syrup[sl])
  for side,ss in enumerate([np.s_[0,:],np.s_[:,-1],np.s_[-1,::-1],np.s_[::-1,0]]):
   outer=[j==0,i==3,j==2,i==0][side]
   cut=[j+2,i,j+3,i-1][side]
   if not outer and s.cut[cut].max()==0:continue
   a=t[ss];f=np.linspace(0,1,24)[:,None]
   def at(q):return q[sl][ss][None,:]
   zz=a[:,2]*f
   L=strip(a[:,0],a[:,1],zz);nd=g.normal(0,1,zz.shape)
   L[:,:,:2]+=(np.sin(np.pi*f)*.00023*nd)[:,:,None]*V([0,1] if side%2==0 else [1,0])
   if index==0 and side in (1,3):
    m.jaws.append((len(m.parts.get("crumb",[])),side,L.copy()))
    sign=1 if side==1 else -1
    jaw=b.pinch
    band=np.clip((.016-np.abs(L[:,:,1]))/.002,0,1)
    L[:,:,0]+=band*(sign*(.037*scale-s.gap[0]/2)-L[:,:,0])
    if jaw.normal[int(sign>0)]>0:
     local=jaw.wrist.p-m.offset
     along=np.clip((jaw.span+.0015-abs(L[:,:,1]-local[1]))/.0015,0,1)
     up=np.clip((np.minimum(zz-local[2],local[2]+jaw.depth-zz)+.002)/.002,0,1)
     L[:,:,0]+=along*up*(local[0]+sign*jaw.aperture-L[:,:,0])
   tone=V([.45,.166,.035]) if outer else V([.74,.409,.147])
   porous=np.maximum(-nd-1.1,0)
   col=tone*np.clip(.96+.082*nd-.255*porous+.11*at(broad),.26,1.21)[:,:,None]
   if outer:col*=1.-.28*np.exp(-((f-.86)/.11)**2)[:,:,None]
   col=lerp(col,ivory,np.clip(84*(at(Ck)-.009),0,1)*(abs(at(Dz)-f)<.106))
   # Lateral faces on both sides of each kerf use the same depth and
   # parent concentrations. Keep the random crumb roughness out of the IDs.
   fruit_cut=at(rf)*np.clip((f+at(df)-1)*16,0,1)
   cream_cut=at(rc)*np.clip((f+at(dc)-1)*16,0,1)
   col=col*(1.-fruit_cut-cream_cut)[...,None]+ruby[sl][ss]*fruit_cut[...,None]+cream_silk[sl][ss]*cream_cut[...,None]
   tt=np.where(f<.5,at(bottom)*(1-2*f)+2*f*at(centre),at(centre)*(2-2*f)+(2*f-1)*at(temp))
   m.heat[-1][3].append(ss)
   m.add(L,col,'crumb',tt,m.id+np.where(fruit_cut>.59,20,np.where(cream_cut>.53,40,0)),wrap=False)
   m.compote('crumb',at(syrup)*np.minimum(1.,1.35*(fruit_cut+cream_cut)))
  m.add(t[[0,-1]][:,[0,-1]]*[1,1,0],wood,'crumb',bottom[sl][[0,-1]][:,[0,-1]],wrap=False)
@lru_cache(1)
def axes():
 def axis(n,r):
  x=np.linspace(0,r,n);i=np.minimum(x.astype(int),r-1)
  return i,x-i
 return axis(257,60),axis(193,40)
def regular(d):
 (i,a),(j,c)=axes()
 g=d[:,i]*(1-a)+d[:,i+1]*a
 return g[j]*(1-c[:,None])+g[j+1]*c[:,None]

def cooled(b,m):
 s=b.slab
 # Rebuild when a new cut opens. After that, move only the two
 # facing strips with the widening kerf, including their icing substrate.
 key=(s.shrink,tuple(s.cut.max(1)>0))
 if not hasattr(s,'template') or s.template[0]!=key:
  a=Parts();pastry(a,b);a.gap=s.gap.copy()
  s.template=(key,a)
 else:a=s.template[1]
 half=(s.gap-a.gap)*.5
 m.tiles=list(a.tiles)
 deformation={}
 bottom,centre,temp=map(regular,s.T)
 origins=np.asarray([o.p for o in b.pieces]) if b.pieces else np.asarray(a.origins)+(b.paper.p-a.anchor if hasattr(a,'anchor') else 0.)
 if not hasattr(a,'anchor'):a.anchor=b.paper.p.copy()
 # Refresh all surfaces including the duplicated glossy subset of each face.
 f=np.linspace(0,1,24)[:,None]
 shift=origins-np.asarray(a.origins)
 rows=[];jaws={k:(side,L) for k,side,L in a.jaws}
 for i,sl,_,sides in a.heat:
  j,x=divmod(i,4)
  if ((x and half[x-1]) or (x<3 and half[x]) or (j and half[j+2]) or (j<2 and half[j+3])):
   tile,coat=a.tiles[i]
   d=np.zeros_like(tile)
   if x:d[:,0,0]+=half[x-1]
   if x<3:d[:,-1,0]-=half[x]
   if j:d[0,:,1]+=half[j+2]
   if j<2:d[-1,:,1]-=half[j+3]
   if i==0:d[:,0,0]+=half[0]*np.clip((.017-abs(tile[:,0,1]))/.003,0,1)
   m.tiles[i]=(tile+d,coat)
   k=len(rows);deformation[k]=d.reshape(-1,3)
   for n,ss in enumerate(sides,1):
    deformation[k+n]=np.tile(d[ss],(24,1))
   deformation[k+1+len(sides)]=d[[0,-1]][:,[0,-1]].reshape(-1,3)
  rows.append((i,temp[sl].ravel()))
  for ss in sides:
   cc=centre[sl][ss]
   r=np.where(f<.5,bottom[sl][ss]*(1-2*f)+2*f*cc,cc*(2-2*f)+(2*f-1)*temp[sl][ss])
   rows.append((i,r.ravel()))
  rows.append((i,bottom[sl][[0,-1]][:,[0,-1]].ravel()))
 assert len(rows)==len(a.parts['crumb'])
 changed={}
 for k,(v,faces,c,old,ids) in enumerate(a.parts['crumb']):
  i,t=rows[k]
  if k in jaws:
   side,L=jaws[k]
   sign=1 if side==1 else -1
   jaw=b.pinch
   L=L.copy();zz=L[:,:,2]
   if k in deformation:L+=deformation[k].reshape(L.shape)
   band=np.clip((.016-abs(L[:,:,1]))/.002,0,1)
   L[:,:,0]+=band*(sign*(.037*s.shrink-s.gap[0]/2)-L[:,:,0])
   if jaw.normal[int(sign>0)]>0:
    local=jaw.wrist.p-origins[0]
    along=np.clip((jaw.span+.0015-abs(L[:,:,1]-local[1]))/.0015,0,1)
    up=np.clip((np.minimum(zz-local[2],local[2]+jaw.depth-zz)+.002)/.002,0,1)
    L[:,:,0]+=along*up*(local[0]+sign*jaw.aperture-L[:,:,0])
   new=L.reshape(-1,3)+origins[0]
  else:
   new=v+shift[i] if shift[i].any() else v
   if k in deformation:new=new+deformation[k]
  changed[id(v)]=(new,t)
  m.parts.setdefault('crumb',[]).append((new,faces,c,t,ids))
 for v,faces,c,old,ids in a.parts.get('compote',[]):
  new,t=changed[id(v)]
  m.parts.setdefault('compote',[]).append((new,faces,c,t,ids))
 m.origins=origins

def cached_item(m,c,b,i):
 n=c.name
 k=(c.p.tobytes(),c.a,c.T,c.core,tuple(c.lot.items()),c.turn)
 if n=='fruit' and c.grams>1.e-6:
  boiling=b.hotgas>.02 and c.T>88.
  k+=(b.soft,b.colour,b.fev,b.t if boiling else None)
 if n=='sticks' and c.grams>1.e-6:k+=(b.colour,b.fev)
 if n in ('butter','mix','eggs'):k+=(b.mixed,b.fold,b.egg_shear,b.stirring,b.melt)
 if n=='reserve':k+=(b.cocoa,)
 if n=='chop':k+=(b.chop.tobytes(),)
 if n=='tin':k+=(b.slab.film.sum(),)
 if n=='paper':k+=(b.slab.started,b.b['tin'].p.tobytes())
 cache=getattr(c,'draw',None)
 if cache is None or cache[0]!=k:
  a=Parts();a.id=1+i;a.t=c.T;a.offset=c.p;a.R=rot(c.a)
  if c.kind=='sieve' or n in ('whisk','teaspoon','pin','wood','brush','spatula','knife'):
   if not hasattr(c,'shell'):
    shell=Parts();shell.id=1+i
    vessel(shell,c,b)
    c.shell=shell.pack()
   for mat,(v,f,col,t,ids) in c.shell.items():
    a.parts[mat]=[(v@a.R.T+a.offset,f,col,np.full_like(t,c.T),ids)]
  else:vessel(a,c,b)
  food(a,c,b)
  c.draw=(k,a.pack())
 for mat,part in c.draw[1].items():m.parts.setdefault(mat,[]).append(part)

def new_coat(s,tiles,origins):
 a=Parts()
 coat_all(a,tiles,origins,footprint(s))
 return a.pack()['melt'],a.profile

def reheat(s,tiles,origins,expected):
 # Temperatures come only from the immutable exposure state. Validate
 # the entire coating mesh before using them for that exposure.
 actual,_=new_coat(s,tiles,origins)
 if not (np.array_equal(expected[1],actual[1]) and np.array_equal(expected[4],actual[4])
     and np.max(abs(expected[0]-actual[0]))<5.e-7):
  raise RuntimeError("Coating changed while tracing")
 return actual

def build(b,pool=None):
 s=b.slab
 cake=Parts()
 if s.ready and s.T.max()<68 and s.brown.max()>0:
  cooled(b,cake)
 else:pastry(cake,b)
 s.film_job=None;job=None;bound=None
 if len(s.white):
  origins=np.asarray(cake.origins)
  key=(len(s.white),s.shrink,tuple(s.gap))
  saved=getattr(s,'pinned',None)
  if pool:
   snapshot=SimpleNamespace(white=s.white.copy(),shrink=s.shrink)
   if (saved and saved[0]==key and not any(q[5]=='icing' for q in b.drops)
       and s.T.max()<68 and np.array_equal(saved[3],s.white[:,[0,1,2,4,5]])):
    _,base,(pts,f,col,old,ids),_=saved
    shift=origins-base
    if shift.any():pts=(pts+shift[ids-480]).astype('f')
    bound=pts,f,col,old,ids
    s.film_job=pool.submit(reheat,snapshot,cake.tiles,origins,bound)
   else:
    job=pool.submit(new_coat,snapshot,cake.tiles,origins)
 m=Parts()
 for i,c in enumerate(b.b.values()):
  cached_item(m,c,b,i)
 m.offset=np.zeros(3);m.R=np.eye(3);m.t=21.
 # In the steady stream the simulated packets stretch along the
 # trajectory. Join only adjacent, airborne parcels from the same lip.
 flight=[d for d in b.drops if d[5]=='icing']
 stream=False
 if len(flight)>3 and b.b['icing'].grams>1e-6 and b.b['icing'].held:
  spoon=b.b['icing']
  if (np.diff([p[6] for p in flight])==1).all() and norm(flight[-1][0]-spoon.lip)<.002:
   centre=V([x[0] for x in flight]+[spoon.lip])
   length=np.linalg.norm(np.diff(centre,axis=0),axis=1)
   vol=V([sum(x[3].values()) for x in flight])/1.26e6
   if min(length)>.00001 and max(length)<.0045:
    rad=np.sqrt(vol/(math.pi*length))
    r=V([rad[0],*(.5*(rad[1:]+rad[:-1])),rad[-1]])
    # Integrate as a regular 16-gon frustum on each segment.
    volume=8*math.sin(math.pi/8)*np.dot(length,r[1:]**2+r[1:]*r[:-1]+r[:-1]**2)/3
    r*=math.sqrt(vol.sum()/volume)
    temps=V([x[4] for x in flight]+[flight[-1][4]])[:,None]
    m.add(tube(centre,r,16),V([1.,.934,.76]),'melt',temps,500+flight[0][6])
    stream=True
 for p,v,d,lot,T,k,idx in b.drops:
  if stream and k=='icing':continue
  rad=(sum(lot.values())*.75e-6/np.pi)**(1/3)
  col={'cream':cream,'jam':jam,'mix':batter,'dye':jam,'brown':cocoa,'cubes':gold,'butter':cocoa,'eggs':gold,'vanilla':cocoa,'sticks':V([.65,.345,.115])}.get(k,ivory)
  m.add(blob(p,rad*.78,rad*.78,rad*1.55,.49 if k in ('sticks','chop','cubes') else .91,10),col,'wet',T,500+idx)
 jaw=b.pinch
 for j in [-1,1]:
  p=jaw.wrist.p+V([j*(jaw.aperture+jaw.thickness/2),0.,0.])
  # Thin lower leaves fit the measured kerf. Keep the rigid stems
  # above the crust while lowering into the supported slab.
  m.add(bevel(jaw.thickness/2,jaw.span,jaw.depth,.00012)+p,steel*.72,'metal',21.,900)
  m.add(bevel(jaw.thickness/2,.008,.029,.0001)+p+[0,0,jaw.depth-.0004],steel,'metal',21.,900)
  m.add(tube([p+[0,0,.039],p+[.009*j,0,.076],p+[-.035*j,0,.146]],[.0026,.0032,.004]),steel,'metal',21.,900)
 m.add(bevel(.007,.006,.046)+jaw.wrist.p+[0,0,.141],wood*.36,'dry',21.,900)
 # Custom microwave insert replacing the blockout cavity in SpeedOven
 for dx,dy,dz,xx,yy,h in [(0,0,-.043,.227,.311,.043),(0,0,.31,.227,.311,.035),(.21,0,0,.017,.31,.31),(0,-.29,0,.211,.019,.31),(0,.29,0,.211,.019,.31)]:
  m.add(bevel(xx,yy,h)+MICRO+[dx,dy,dz],steel*.43,'metal',21.,901)
 m.R=rot(-b.microdoor);m.offset=MICRO+[-.228,0,0]
 m.add(bevel(.015,.307,.312,.006),V([.045,.046,.049]),'metal',21.,902)
 m.add(tube([[-.026,-.271,.29],[-.026,.271,.29]],.009),steel,'metal',21.,902)
 for mat,parts in cake.parts.items():m.parts.setdefault(mat,[]).extend(parts)
 if len(s.white):
  if bound is not None:
   assert 'melt' not in m.parts
   m.parts['melt']=[bound]
  else:
   coating,m.profile=job.result() if job else new_coat(s,cake.tiles,origins)
   m.parts.setdefault('melt',[]).append(coating)
   if s.T.max()<68:s.pinned=(key,origins.copy(),coating,s.white[:,[0,1,2,4,5]])

 if m.profile:
  height=np.concatenate([item[2] for item in m.profile])
  b.slab.mesh_profile=dict(portion_g={k:g for k,g,_ in m.profile},total_g=sum(g for k,g,_ in m.profile),
     p50_p95_max_mm=np.percentile(height,[50,95,100]),coated_vertex_fraction=len(height)/(12*193**2))
 data=m.pack()
 return data
