"""Parametric material surfaces. Every submitted vertex carries a part id and current temperature."""
from model import *
from bed import WALL, cavity, section
from functools import lru_cache
from itertools import groupby
from copy import copy
TAU=2*pi
@lru_cache(None)
def grid(n,m):
 i=np.arange((n-1)*m);j=i-i%m+(i+1)%m
 return np.vstack([np.column_stack([i,j,i+m]),np.column_stack([j,j+m,i+m])]).astype('i')
def lathe(rz,n=64):
 a=np.arange(n)*TAU/n;r,z=np.array(rz).T
 return np.stack([np.outer(r,np.cos(a)),np.outer(r,np.sin(a)),np.outer(z,np.ones(n))],axis=2).reshape(-1,3),grid(len(r),n)
def S(x):return np.sign(x)*np.abs(x)**.71
@lru_cache(None)
def seed(n=12,sq=False):
 a=np.linspace(-pi/2,pi/2,n//2+1)
 v,f=lathe(np.column_stack([np.cos(a),np.sin(a)]),n)
 return (S(v) if sq else v),f
def blend(a,b,t):return np.array(a)+(np.array(b)-a)*np.asarray(t)[...,None]
def disk(n,r,seed):return _disk(n,r,seed).copy()
@lru_cache(128)
def _disk(n,r,seed):
 rng=np.random.default_rng(seed)
 a=rng.random(n)*TAU;d=r*np.sqrt(rng.random(n))
 return np.column_stack([d*np.cos(a),d*np.sin(a),np.zeros(n)])
def rotate(v,a):
 c=np.cos(a);s=np.sin(a);u=v.copy()
 u[...,0]=v[...,0]*c-v[...,1]*s;u[...,1]=v[...,0]*s+v[...,1]*c
 return u
def roll(v,a):
 c=cos(a);s=sin(a);u=v.copy()
 u[...,0]=v[...,0]*c+v[...,2]*s;u[...,2]=v[...,2]*c-v[...,0]*s
 return u
class Skin:
 def __init__(self):self.by={};self.count={}
 def put(self,id,v,f,c,T=21,mat='satin'):
  n=len(v);i=self.count.get(mat,0)
  self.by.setdefault(mat,[]).append((v,np.add(f,i,dtype=np.int32),np.broadcast_to(c,(n,3)),np.broadcast_to(T,(n,)),np.broadcast_to(id,(n,))))
  self.count[mat]=i+n
 def finish(self):
  return {k:tuple(np.ascontiguousarray(np.concatenate(col,dtype=t)) for col,t in zip(zip(*rows),['f','i','f','f','i'])) for k,rows in self.by.items()}
 def cloud(self,id,p,r,c,T=21,mat='satin',n=10,sq=False,a=0,noise=0):
  p=np.asarray(p).reshape(-1,3);m=len(p);x,f=seed(n,sq)
  if m>=8:
   # Pack one row per cluster member instead of expanding every attribute
   # and the shared triangle index array through NumPy temporaries.
   args=np.empty((m,12));args[:,:3]=p;args[:,3:6]=r
   args[:,6]=np.cos(a);args[:,7]=np.sin(a);args[:,8:11]=c;args[:,11]=T
   v=np.empty((m*len(x),3),'f');col=np.empty_like(v);temp=np.empty(len(v),'f')
   idx=np.empty((m*len(f),3),'i')
   api().cloud(m,len(x),len(f),noise,*addresses(x,f,args,v,idx,col,temp))
   self.put(id,v,idx,col,temp,mat)
   return
  v=x*np.broadcast_to(r,(m,3))[:,None,:]
  if noise:v=v*(1+noise*np.sin(5*v[:,:,0:1]*230+np.arange(m)[:,None,None]+np.arange(len(x))[None,:,None]*2.58))
  v=rotate(v,np.broadcast_to(a,(m,))[:,None])+p[:,None,:]
  self.put(id,v.reshape(-1,3),(f+len(x)*np.arange(m)[:,None,None]).reshape(-1,3),np.broadcast_to(c,(m,3)).repeat(len(x),0),np.broadcast_to(T,(m,)).repeat(len(x)),mat)
 def tube(self,id,points,r,c,T=21,mat='satin',n=10):
  pts=np.asarray(points);v=np.gradient(pts,axis=0);v/=np.maximum(1.e-9,np.linalg.norm(v,axis=1,keepdims=True))
  d=np.cross(v,A(.11,.03,1) if abs(v[0,2])<.94 else A(.01,1,0));d/=np.maximum(1e-9,np.linalg.norm(d,axis=1,keepdims=True))
  e=np.cross(v,d);a=np.arange(n)*TAU/n
  ring=pts[:,None,:]+(d[:,None,:]*np.cos(a)[None,:,None]+e[:,None,:]*np.sin(a)[None,:,None])*np.broadcast_to(r,(len(pts),))[:,None,None]
  self.put(id,ring.reshape(-1,3),grid(len(pts),n),c,T,mat)
def vessels(m,w):
 H=w.heat;p=w.pan.p;green=[.012,.094,.061];metal=[.58,.54,.47]
 rng=np.random.default_rng(100)
 v,f=lathe([(.0001,0),(.136,0),(.145,.001),(.152,.006),(.157,.019),(.166,.077),(.166,.081),(.164,.082),(.161,.082)],128)
 m.put(1,p+v,f,green,H.pan,'enamel')
 v,f=lathe(WALL[::-1]+[(.0001,.008)],128)
 m.put(2,p+v,f,[.38,.327,.27]*rng.uniform(.77,1.13,(len(v),1)),H.pan-(v[:,2]*110 if H.pan>35 else 0))
 v,f=lathe([(.165,.08),(.165,.082),(.163,.0826),(.16,.082)],128)
 m.put(3,p+v,f,metal,H.pan,'steel')
 for j in [-1,1]:
  q=p+A(0,j*.19,.063)
  m.tube(4,q+np.array([[-.043,-j*.034,0],[-.043,j*.016,0],[-.037,j*.021,0],[.037,j*.021,0],[.043,j*.016,0],[.043,-j*.034,0]]),.009,green,H.pan,'enamel',16)
  if w.mitts:
   m.cloud(5,q+A(.032,j*.006,.011),[.088,.045,.037],[.037,.042,.051],23,'matte',24,True)
   m.cloud(5,q+A(.015,j*.027,-.021),[.05,.022,.016],[.042,.049,.062],23,'matte',18)
   for k in range(8):m.tube(5,q+A(k*.012,0,0)+np.array([[0,-.034,.041],[0,0,.049],[0,.034,.04]]),.001,[.102,.1,.085])
 q=w.bodies['lid'].p
 v,f=lathe([(.001,.014),(.145,0),(.166,0),(.166,.004),(.16,.006),(.15,.014),(.146,.014),(.145,.013),(.143,.016),(.12,.022),(.118,.02),(.115,.023),(.084,.03),(.08,.028),(.077,.031),(.025,.035),(.001,.035)],112)
 m.put(6,q+v,f,green,H.lid,'enamel')
 v,f=lathe([(.021,.034),(.015,.046),(.025,.054),(.026,.058),(.019,.062),(.001,.062)])
 m.put(7,q+v,f,metal,H.lid,'steel')
 v,f=lathe([(.0001,0),(.064,0),(.07,.002),(.084,.018),(.104,.072),(.106,.095),(.105,.098),(.101,.099),(.099,.097),(.095,.069),(.081,.022),(.067,.011),(.001,.011)],96)
 m.put(8,w.ph.bowl.p+v,f,[.774,.699,.575],21,'enamel')
 for i,(c,r) in enumerate([(BOARD+A(0,-.015,0),[.198,.249,.009]),(BENCH,[.115,.124,.009])]):
  x,f=seed(72);v=np.sign(x)*np.abs(x)**.135*r
  grain=1+.08*np.sin(1230*v[:,0]+np.sin(v[:,1]*37))+.06*np.sin(v[:,0]*410)
  m.put(9+i,c-Z*.009+v,f,grain[:,None]*[.54,.28,.119],21,'matte')
 v,f=lathe([(.0001,0),(.046,0),(.063,.02),(.062,.024),(.058,.024),(.044,.006),(.001,.006)])
 m.put(11,WASTE-.006*Z+v,f,[.22,.25,.25])
from kernel import api,addresses
@lru_cache(None)
def tissue_field(i,raw):
 k=i//2;side=2*(i%2)-1
 # Short, ragged ends. Extra rings near the blunt tip resolve torn bundles.
 u,t=np.meshgrid(np.sin(np.linspace(0,pi/2,48)),np.arange(88)*TAU/88,indexing='ij')
 u=u.ravel();t=t.ravel();x=side*u
 R=np.maximum(0.,1-u**(3.1+.57*sin(4*k)))**.39
 y=R*S(np.cos(t));z=R*S(np.sin(t))
 def field(x,y,z,t,cap):
  # A continuous material-coordinate field across each pair. Multi-scale
  # noise along the bent grain breaks up the sheaths and fascicle ends.
  offset=5.31*k+7.
  xyz=np.column_stack([x,y,z])
  grain=fleck(xyz,1.83,offset)
  marbling=fleck(xyz,4.6,offset+21)
  fray=fleck(xyz,10.4,offset+37)
  curvature=.104*np.sin(x*3.4+k+z*.95)+.092*grain+.043*marbling
  fibre=np.column_stack([x*.39,y+curvature,.65*z+.14*x+.061*grain])
  cord=fleck(fibre,6.7,offset)
  strands=fleck(fibre,17.9,offset+3)
  skin_fold=y-.2*sin(4*k)-.32*np.sin(3*x+2.85*k)-.13*grain
  cleft=np.exp(-26*skin_fold**2)*np.clip(z,0,1)
  fascia=np.clip(.73-2.9*np.abs(skin_fold+.14*cord),0,1)*np.clip(.61+.42*grain,0,1)
  fat=np.clip(.83*fascia+.71*np.maximum(0,cord+.63*marbling-.69)+.1*fray,0,1)
  # Fraying into unequal fibres at the poles, and several larger notches.
  end=np.clip((abs(x)-.46)*1.86,0,1)
  tear=np.clip(.43*grain+.31*cord+.2*strands+.16*fray,-1,1)
  X=x*(.05+.002*sin(k)+end*(.0062*tear+.0041*y*sin(k+2)))+.00042*fray*(1-abs(x))
  Y=.0257*(y*(1+.072*grain+.036*cord+.018*strands)+.076*np.sin(4*x+1.8*k)+.063*x)
  # A flattened underside and a bifurcated, irregular upper lobe. No
  # post-cook scaling except loss of the actual measured juice volume.
  Z1=.0137*(1+z*(1+.085*grain+.07*marbling+.051*cord+.037*strands)-.37*cleft)
  Z1+=.00103*grain+.00045*fray+.00082*fat
  if cap:X+=.00036*(1-np.maximum(abs(y),abs(z)))*strands
  V=np.column_stack([X,Y,np.maximum(.00001,Z1)])
  shade=np.clip(.88+.125*marbling+.086*cord+.096*strands+.075*fray,.45,1.22)
  crust=1.27-z+.61*grain+.38*fray+.44*cord
  edge=np.clip((y*y+z*z+x*x)*.6,0,1) if cap else (z+1)*.5
  V[:,0]-=side*.025
  return np.column_stack((V,fat,shade,crust,edge))
 skin=field(x,y,z,t,False)
 r,t=np.meshgrid(np.linspace(1,0,21),np.arange(88)*TAU/88,indexing='ij')
 r=r.ravel();t=t.ravel();y=r*S(np.cos(t));z=r*S(np.sin(t))
 cap=field(y*0,y,z,t,True)
 ext=grid(48,88)[:,::side];cut=grid(21,88)[:,::-side]
 vv=np.vstack((skin[:,:3],cap[:,:3]));ff=np.vstack((ext,cut+len(skin)))
 da,z=section(vv,ff)
 vv[:len(u),0]+=x*.05
 db,_=section(vv,ff)
 skin[:,0]+=x*.05*(raw*1e-3/(1040.*1.11)-da@z)/((db-da)@z)
 return ((skin,ext),(cap,cut)),ff
def muscle(m,w,i,rest=False):
 H=w.heat;b=w.bodies['m'+str(i)]
 parts,ff=tissue_field(int(i),float(H.raw[i]))
 if rest:
  v=rotate(np.vstack([item[:,:3] for item,_ in parts]),b.yaw)
  v[:,2]*=1.11
  return v,ff
 film=H.film[i] if w.inpan[i] and w.level>.008 else 0.
 squash=1-.043*clamp(norm(b.force)) if b.gripped and not w.inpan[i] else 1.
 state=A(*b.p,b.yaw,1.11*H.mass[i]/H.raw[i],H.cooked[i],H.sear[i],H.core[i],H.edge[i],H.rim[i],film,w.pan.p[2]+w.level,H.sauce,squash,i)
 for cap,(field,faces) in enumerate(parts):
  n=len(field);v=np.empty((n,3),'f');c=np.empty_like(v);t=np.empty(n,'f')
  api().meat(n,cap,*addresses(field,state,grain_table(),v,c,t))
  m.put(100+i+20*cap,v,faces,c,t,'wet')
@lru_cache(None)
def grain_table():
 return np.random.default_rng(5501).normal(size=(53,53,53))
def fleck(xyz,scale,offset):
 from scipy.ndimage import map_coordinates
 return map_coordinates(grain_table(),xyz.T*scale+offset,order=1,mode='grid-wrap',prefilter=False)

def curls(n,rng):
 u=np.linspace(-1,1,8)[None,:,None];a=np.arange(6)[None,None,:]*pi/3
 L=rng.uniform(.0016,.0062,(n,1,1));az=rng.random((n,1,1))*TAU
 bend=rng.uniform(-1.,1.,(n,1,1));taper=1-.53*u**4
 width=rng.uniform(.00048,.00138,(n,1,1))*taper
 x=L*u+0*a
 f=grid(8,6)+48*np.arange(n,dtype='i')[:,None,None]
 return (width,np.cos(a),np.sin(a),.002*bend*(u*u-.4),.0012*bend*np.sin(3*u),
         .00084*u*u,x*np.cos(az),x*np.sin(az),np.cos(az),np.sin(az),f.reshape(-1,3))

def shavings(m,id,p,colour,T,shape,melt=0.):
 # Only local rest coordinates are reusable. Resolve width and thickness
 # from the current melt fraction, then translate with the rising surface.
 n=len(p)
 if not n:return
 width,ca,sa,dy,dz,arch,x1,x2,c,s,f=shape
 width=width*(1+.67*melt)
 y=width*ca+dy
 z=(width*.47*sa+dz+arch)*(1-.67*melt)
 v=np.stack([x1-y*s,y*c+x2,z],axis=-1)
 m.put(id,(v+p[:,None,None,:]).reshape(-1,3),f,
       np.broadcast_to(colour,(n,3)).repeat(48,0),np.broadcast_to(T,(n,)).repeat(48),'satin')

def crust_field(unit,i,heat):
 # Shared local coordinates for each blistered skin and deposited cheese.
 az=1.84*i
 macro=fleck(unit,2.25,11+az);fine=fleck(unit,8.7,29+az)
 pore=fleck(unit,18.2,41+az)
 crack=np.maximum(0.,1.-np.abs(fleck(unit,3.1,az)+.35*macro)*8)
 lift=np.clip(unit[:,2]*3,0,1)
 q=1+lift*((.068+.037*heat)*macro+.05*fine+.023*pore-(.042+.043*heat)*crack)
 return np.clip(q,.79,1.21),macro,fine,pore,crack

@lru_cache(24)
def topping_field(i,n):
 rng=np.random.default_rng(700+i)
 unit=disk(225,.86,35+i)[:n]
 unit[:,2]=np.sqrt(1-(unit[:,:2]**2).sum(1))
 _,macro,fine,pore,crack=crust_field(unit,i,0.)
 return unit,np.clip(unit[:,2]*3,0,1),macro,fine,pore,crack,rng.random(n),curls(n,rng)

@lru_cache(None)
def half(i,sign,n,l):
 x,t=np.meshgrid(np.sin(np.linspace(0,pi/2,l)),np.arange(n)*TAU/n,indexing='ij')
 x=x.ravel()*sign;t=t.ravel();y=np.sqrt(1-x*x)*np.cos(t);z=np.sqrt(1-x*x)*np.sin(t)
 unit=np.column_stack([x,y,z])
 _,detail,grain,pore,fold=crust_field(unit,i,0.)
 lift=np.clip(z*3,0,1)
 q=1+lift*(.068*detail+.05*grain+.023*pore-.042*fold)
 dq=lift*(.037*detail-.043*fold)
 field=np.column_stack((unit,q,dq,np.maximum(z,0)**.56,np.maximum(-z,0)**.6,
        .66+.19*detail+.24*grain+.72*(x*x+y*y)+.12*pore,.64+grain+.43*pore+fold,
        np.clip(1+.091*pore+.062*grain-.135*fold,.64,1.11),.12*pore))
 return unit,grain,pore,field
@lru_cache(None)
def crumb_rings(n):
 rho,t=np.meshgrid(np.linspace(.0001,1,25),np.arange(n)*TAU/n,indexing='ij')
 rho=rho.ravel()
 return rho,rho*np.sin(t.ravel())

def dome(m,w,i):
 H=w.heat;r=H.radius[i];u0=i*pi/4
 radial=A(cos(u0),sin(u0),0.)
 if w.mixplace=='portions':
  base=w.bodies['d'+str(i)].p.copy()
 else:base=w.bodies['dough'].p+.041*radial+.021*Z
 shape=w.free[i];b=H.brown[i];char=H.char[i];heat=H.set[i];wet=H.bound[i]
 # Bonded radial sectors share their faces at reset. The rotating pad
 # progressively releases, compresses and rounds each section via work.
 progress=smooth(clamp(shape/.92))
 for sign in [-1,1]:
  n=84;l=43
  unit,grain,pore,field=half(i,sign,n,l)
  state=A(heat,r,sign*w.opening if i==1 else 0.,H.center[i],H.top[i],H.bottom[i],b,char,wet)
  v=np.empty_like(unit);c=np.empty(unit.shape,'f');temp=np.empty(len(unit),'f')
  api().capfield(len(unit),*addresses(field,state,v,c,temp))
  if progress<1.:
   cube=unit/np.max(np.abs(unit),axis=1,keepdims=True)
   U,V,W=cube.T
   angle=V*(pi/8);radius=.5*(U+1)*(.056+.006*w.knead)
   wedge=np.column_stack([radius*np.cos(angle)-.041,radius*np.sin(angle),
          (.5+.5*W)*(.029+.006*(1-w.knead))-.021])
   wedge[:,2]+=.00085*(grain+.5*pore)*np.clip(W,0,1)
   v=rotate((1.-progress)*wedge+progress*v,u0)
  if w.forming==i and w.pad_N>0:
   delta=v+base-w.bodies['pads'].p
   squash=np.maximum(0.,delta[:,2]-.25*(delta[:,0]**2+delta[:,1]**2)/.009)
   v[:,2]-=squash
  m.put(200+i,base+v,grid(l,n)[:,::sign],c,temp,'matte')
  if i==1 and progress==1.:
   rim=v[:n].copy()
   rho,z=crumb_rings(n)
   v=np.tile(rim,(25,1))
   v*=rho[:,None]
   pores=fleck(v/r,16.,5)
   layers=fleck(v/r,5.4,23)
   air=np.clip((pores+.37*layers-.39)*1.7,0,1)*heat
   v[:,0]+=r*(1-rho**5)*(.023*layers+sign*.13*air*clamp(w.opening/.004))
   c=blend([.97,.82,.52],[.21,.106,.021],air)*(.94+.06*layers[:,None])
   c=blend(c,[.59,.18,.026],np.clip((rho-.873)*9*b,0,1))
   temp=H.center[i]+np.maximum(z,0)**3*(H.top[i]-H.center[i])+np.maximum(-z,0)**3*(H.bottom[i]-H.center[i])
   m.put(220,base+v,grid(25,n)[:,::sign],c,temp,'matte')
 if w.topping[i]>.01:
  n=max(1,int(137*w.topping[i]/3.75))
  unit,lift,macro,fine,pore,crack,u,shape=topping_field(i,n)
  q=1+lift*((.068+.037*heat)*macro+.05*fine+.023*pore-(.042+.043*heat)*crack)
  cp=unit*np.clip(q,.79,1.21)[:,None]*r
  if i==1:cp[:,0]+=np.sign(cp[:,0])*w.opening*np.clip(cp[:,2]/r,0,1)
  melt=H.melt[i]
  fc=blend([.99,.865,.59],[.78,.25,.019],b*(.35+u*.86))
  fc=blend(fc,[.113,.019,.001],np.clip(char*(u-.65)*10,0,1))
  shavings(m,240+i,cp+base+.00032*Z,fc,H.top[i]-3*u,shape,melt)
palette={OIL:[.66,.465,.042],ON:[.885,.843,.637],FLOUR:[.923,.875,.723],TOM:[.6,.017,.008],PEST:[.328,.035,.002],STOCK:[.86,.521,.074],'butter':[.97,.727,.258],'milk':[.939,.9,.772],'parsley':[.048,.261,.012],'salt':[.93,.91,.859],'garlic_clove':[.875,.712,.396],'chilli_flakes':[.48,.037,.003],'black_pepper':[.057,.03,.012],'sugar':[.905,.835,.766],CHE:[.947,.762,.413]}
def cups(m,w,only=None):
 for i,(k,(_,_,r,H)) in enumerate(CUPS.items()):
  if only is not None and k!=only:continue
  b=w.bodies[k];v,f=lathe([(.001,0),(.7*r,0),(.77*r,.002),(r+.003,H-.002),(r+.003,H),(r,H+.0008),(r-.001,H),(r*.72,.005),(.001,.005)],40)
  m.put(301+i,b.p+roll(v,b.ang),f,[.47,.592,.53] if i%2 else [.803,.724,.64],21,'enamel')
  fill=w.reserve[k]/GRAM[k]
  if fill<1e-6:continue
  rz=.006+(.74*H-.006)*fill
  v,f=lathe([(.001,.005),(.67*r,.005),((.70+.27*rz/H)*r,rz),(.001,rz+.002)],40)
  v[:,2]+=np.clip(v[:,0]*sin(b.ang)*.62,-(rz-.006),H-rz)*(v[:,2]>.005)
  m.put(325+i,b.p+roll(v,b.ang),f,palette[k],21,'wet' if k in (STOCK,OIL,TOM,'milk') else 'matte')
  if k not in (STOCK,OIL,'milk'):
   rng=np.random.default_rng(i);p=disk(56,r*.68,23+i);p[:,2]+=rz+.002*rng.random(56)
   m.cloud(325+i,b.p+roll(p,b.ang),[r*.141,r*.111,r*.08],np.array(palette[k])*rng.uniform(.7,1.03,(56,1)),n=8,noise=.16,a=rng.random(56)*pi)
 if only is None:streams_in_flight(m,w)
def streams_in_flight(m,w):
 # Cross-section comes from the volume of each moving parcel and its
 # distance to adjacent parcels. Separate drops survive the end of flow.
 streams={OIL:.91,STOCK:1.01,'milk':1.03,TOM:1.04}
 for k,density in streams.items():
  groups=[a for a in reversed(w.air) if a[0]==k]
  if len(groups)<2:continue
  pts=np.array([a[2] for a in groups])
  volume=np.array([a[1] for a in groups])*1e-6/density
  ds=np.maximum(.0007,np.linalg.norm(np.gradient(pts,axis=0),axis=1))
  radius=np.sqrt(volume/(pi*ds))
  if k==TOM:radius*=.73
  lip=w.lip(w.bodies[k])
  if norm(lip-pts[0])<.008:
   pts=np.vstack((lip,pts));radius=np.r_[radius[0],radius]
  m.tube(350+list(GRAM).index(k),pts,radius,palette[k],21,'wet',16)
 # Preserve source order, mass, parcel centres and the individual seed's
 # local noise phase. Batch the same triangles in a single mesh append.
 for k,rows in groupby(w.air,key=lambda a:a[0]):
  if k in streams and k!=TOM and len(w.air)>1:continue
  drops=list(rows)
  factor=.47 if k==TOM else 1.
  r=np.array([min(.012,(a[1]*factor/4200000)**(1/3)) for a in drops])
  p=np.array([a[2] for a in drops])
  x,f=seed(8)
  v=x*(r[:,None,None]*[.8,.8,1.28])
  v*=1+.14*np.sin(5*v[:,:,0:1]*230+np.arange(len(x))[None,:,None]*2.58)
  tri=f+len(x)*np.arange(len(r),dtype='i')[:,None,None]
  m.put(350+list(GRAM).index(k),(v+p[:,None,:]).reshape(-1,3),tri.reshape(-1,3),palette[k],21,'wet')
@lru_cache(4)
def oil_sheet(depth,xyz,base):
 # In the absence of tomato, the two wave terms have zero coefficient.
 # Keep the same meniscus and radial gradient at the current fill level.
 R=cavity(depth)[1]
 r,a=np.meshgrid(R*np.sqrt(np.linspace(.000001,1,68)),np.arange(168)*TAU/168,indexing='ij')
 r=r.ravel();a=a.ravel()
 height=depth+.0025*np.exp((r-R)/.002)
 points=np.ascontiguousarray(xyz+np.column_stack([r*np.cos(a),r*np.sin(a),height]),'f')
 return points,grid(68,168)[:,::-1],np.array(base),(r/R)**3

def stew(m,w):
 q=w.pan.p;H=w.heat;rng=np.random.default_rng(450)
 if w.used[OIL]:
  T=H.sauce if w.soup>120 else H.oil
  dep=w.level
  if not w.soup and not w.used['parsley'] and not H.loss and not any(w.used[k] for k in
          (STOCK,TOM,PEST,'sugar','garlic_clove','black_pepper','chilli_flakes')):
   v,f,c,radial=oil_sheet(dep,tuple(q),tuple(palette[OIL]))
   m.put(21,v,f,c,T+np.clip((H.pan-T)*.18,-7,8)*radial,'wet')
   return
  R=cavity(dep)[1]
  r,a=np.meshgrid(R*np.sqrt(np.linspace(.000001,1,68)),np.arange(168)*TAU/168,indexing='ij')
  r=r.ravel();a=a.ravel();x=r*np.cos(a);y=r*np.sin(a)
  vigor=clamp(H.evap*3);phase=w.t*5.8
  lump=np.sin(147*x+1.5*np.sin(61*y))*np.cos(182*y+3*np.sin(81*x))+np.sin(355*y+67*x)*.46+np.cos(x*631+y*105)*.246
  flow=np.sin(176*r+3*np.cos(3*a)+phase)+np.sin(70*y-104*x+phase)
  wet=clamp(w.used[TOM]/650);height=dep+.0025*np.exp((r-R)/.002)+wet*(.00189*lump+.00079*flow*vigor)
  color=blend(palette[OIL],[.466,.014,.002],clamp((w.used[TOM]+w.used[PEST])/400))
  color=blend(color,[.265,.010,.002],clamp((H.loss-140)/640))
  colors=np.maximum(.002,color*(1+.32*lump[:,None]*wet+.08*flow[:,None]*wet))
  m.put(21,q+np.column_stack([x,y,height]),grid(68,168)[:,::-1],colors,T+np.clip((H.pan-T)*.18,-7,8)*(r/R)**3+.6*lump*wet,'wet')
  if wet:
   n=max(1,int(wet*175));v=rotate(disk(n,.14,268),.14*w.swirl)
   v[:,2]=dep+rng.random(n)*.004-.002
   size=rng.uniform(.005,.012,(n,3))*[1.1,.78,.61]*(1-.23*clamp(H.loss/500))
   m.cloud(22,q+v,size,rng.uniform(.62,1.15,(n,1))*[.63,.027,.008],T-rng.random(n)*2.4,'wet',12,True,rng.uniform(0,6,n),.19)
   p=disk(270,.149,455);p[:,2]=dep+.002+np.sin(110*p[:,0])*.001
   m.cloud(23,q+p,rng.uniform(.0007,.0028,(270,1))*[1,1,.46],rng.uniform(.71,1.06,(270,1))*[.789,.107,.006],T,'wet',6)
   if vigor>.05:
    p=disk(98,.14,98);p[:,2]=dep+.001
    m.cloud(24,q+p,(.0005+vigor*.003*(1+np.sin(phase+np.arange(98)*13)))[:,None]*[1,1,.78],[.528,.048,.004],T,'wet',8)
  if w.used[PEST] and not wet:
   m.cloud(25,q+A(.022,-.031,.039),[.046,.04,.016],palette[PEST],(T+40)*.5,'wet',24,noise=.22)
  for k in ('chilli_flakes','garlic_clove','sugar','black_pepper','parsley'):
   if not w.used[k]:continue
   n=max(1,int((243 if k=='parsley' else 57)*w.used[k]/GRAM[k]))
   d=disk(n,.146,102+len(k));d[:,2]=dep+.003
   if k=='parsley':
    d[:,2]+=np.sin(d[:,0]*120)*.002
    for i in np.where(w.placed)[0]:
     dv=d-w.anchors['d'+str(i)]
     z=w.anchors['d'+str(i)][2]+np.sqrt(np.maximum(0,H.radius[i]**2-(dv[:,:2]**2).sum(1)))
     keep=(dv[:,:2]**2).sum(1)<H.radius[i]**2;d[keep,2]=z[keep]+.001
   size=[.0048,.0026,.00077] if k=='parsley' else [.0023,.001,.00086]
   m.cloud(26+list(GRAM).index(k),q+d,size,np.array(palette[k])*rng.uniform(.45,1.04,(n,1)),(21+.18*(T-21)) if k=='parsley' else T,'matte',8,False,rng.random(n)*TAU,.32)

@lru_cache(None)
def flour_grain():
 v,_=seed(100,True)
 return fleck(v,6,32),fleck(v,24,15)

@lru_cache(None)
def cheese_grain():
 v,_=seed(56)
 block=np.sign(v)*np.abs(v)**.19
 return block,fleck(block,13,37)

def mixture(m,w):
 rng=np.random.default_rng(151);H=w.heat
 if w.mix and w.mixplace not in ('bench','portions'):
  a=w.gluten;f=w.crumb
  b=w.ph.bowl.p+.011*Z if w.mixplace=='bowl' else w.bodies['dough'].p
  r=.077-.013*a;hgt=.025*(w.mix/334.5)**.64*(1+.52*a)
  if w.mixplace=='bench':r+=.008
  color=blend(palette[FLOUR],[.919,.703,.349],f*.71+a*.27)
  v,fac=seed(100,True)
  crumbs,dust=flour_grain()
  skin=v*[r,r,hgt*.87]
  skin[:,2]+=hgt*.87+np.clip(v[:,2],0,1)*(.0035*crumbs+.0019*dust)
  m.put(51,b+skin,fac,color*np.clip(1+.084*dust+.072*crumbs,.67,1.09)[:,None],16,'matte')
  cr=disk(630,.97*r,883)
  cr[:,2]=hgt*(.93+.88*np.sqrt(1-(cr[:,:2]**2).sum(1)/r**2))+rng.uniform(-.003,.002,630)
  cr[:,2]=np.maximum(.001,cr[:,2]-.001)
  m.cloud(52,b+cr,rng.uniform(.0006,.0048,(630,1))*rng.uniform(.54,1.16,(630,3)),color*rng.uniform(.65,1.09,(630,1)),16,'matte',8,False,rng.random(630)*6,.17)
  if w.used['butter']:
   pp=cr[:22];pp[:,2]+=.003
   m.cloud(53,b+pp,np.array([.009,.008,.008])*(1-.868*f),palette['butter'],7+11*f,'satin',12,True,rng.random(22)*pi,.06)
  if w.used[CHE]:
   count=int(365*(w.used[CHE]/50)*(1-.94*a))
   shavings(m,54,b+cr[50:50+count]+.002*Z,np.array(palette[CHE])*rng.uniform(.79,1.21,(count,1)),16,curls(count,rng))
 if w.mixplace in ('bench','portions'):
  for i in range(8):dome(m,w,i)
 b=w.bodies[CHE];p=b.p
 if w.reserve[CHE]>.001:
  hgt=.054*w.reserve[CHE]/80
  v,fac=seed(56)
  rest,pores=cheese_grain()
  block=rest.copy()
  block[:,:2]*=np.array([.022,.018])*(1+.019*pores[:,None])
  block[:,2]=(.5+.5*block[:,2])*hgt
  m.put(55,p+block,fac,palette[CHE]*np.clip(1.+.12*pores,.61,1.08)[:,None],16,'matte')
def blades(m,w):
 silver=[.63,.61,.56];dark=[.045,.031,.022]
 for k in ('blade','knife'):
  b=w.bodies[k];p=b.p
  length=.042 if k=='blade' else .029
  # Projected sharpened edge, spine, raked tang and offset grip are
  # one tool in the blade body's frame. Keep the tang outboard of d1.
  stations=[(-length,length,0,.00019),(-length,length,.004,.00055),
            (-length+.0005,length,.023,.00113),(-length+.003,length+.001,.027,.00118),
            (.022,length+.003,.030,.00132),(.031,.040,.043,.00142),(.039,.045,.057,.00175)]
  if k=='blade':
   stations=[(-length,length,0,.00018),(-length,length,.013,.00069),
             (-length+.001,length,.044,.00116),(-length+.004,length,.05,.00122),
             (.032,.045,.052,.00145),(.039,.045,.063,.0017)]
  v=np.array([pt for lo,hi,z,d in stations for pt in ((-d,lo,z),(d,lo,z),(d,hi,z),(-d,hi,z))])
  top=len(v)-4
  f=np.vstack([grid(len(stations),4),[[0,2,1],[2,0,3]],np.array([[0,1,2],[2,3,0]])+top])
  m.put(60 if k=='blade' else 61,p+rotate(v,b.yaw),f,silver,21,'steel')
  grip=GRIP.copy()
  if k=='blade':grip[:,2]+=.006
  m.tube(62,p+rotate(grip[1:],b.yaw),RADIUS[1:],dark,21,'satin',22)
  m.tube(62,p+rotate(grip[:2],b.yaw),RADIUS[:2]+.00018,silver,21,'steel',22)
def spoon(m,w):
 wood=[.47,.219,.075]
 p=w.bodies['spoon'].p
 m.cloud(63,p+A(0,0,.023),[.012,.024,.031],wood,n=24)
 m.tube(63,p+np.array([[.0,0,.03],[.011,0,.072],[.056,0,.212],[.06,0,.219]]),[.011,.007,.009,.004],wood,n=16)
def pads(m,w):
 p=w.bodies['pads'].p
 for j in (-1,0,1):
  m.cloud(64,p+A(.003*abs(j),.015*j,.028+.006*abs(j)),[.009,.0074,.028],[.14,.211,.247],21,'matte',24,True)
def grater(m,w):
 silver=[.63,.61,.56]
 p=w.bodies['grater'].p+.003*Z
 m.cloud(65,p,[.027,.048,.002],silver,21,'steel',24,True)
 for i in range(6):
  m.cloud(65,p+np.array([[.008*(i-2.5),.008*(j-4.5),.002] for j in range(10)]),[.0024,.002,.001],[.31,.29,.246],21,'steel',12)
def dough_rows(w):
 m=Skin();mixture(m,w)
 return m

class Frame(dict):
 # The ray caster always receives the original world-space material samples.
 # Only the render mesh can factor out an actual rigid translation.
 onion_origin=(0.,0.,0.)
 onion_local=None
 def display(self,key):
  if key=='wet_onion' and self.onion_local is not None:
   return (self.onion_local,*self[key][1:])
  return self[key]

class Assembly(Skin):
 # Keep references to the preceding immutable component arrays. Offset
 # indices and concatenate only columns which changed, including heat.
 def __init__(self,previous):
  super().__init__()
  self.previous=previous
  self.sources={}
 def attach(self,mat,v,f,c,t,ids):
  offset=self.count.get(mat,0)
  refs=self.sources.setdefault(mat,[])
  old=self.previous.get(mat)
  i=len(self.by.get(mat,()))
  if old and i in old[0] and old[0][i][0] is f and old[0][i][1]==offset:
   indices=old[1][i][1]
  else:indices=f+offset if offset else f
  refs.append((i,(f,offset)))
  self.by.setdefault(mat,[]).append((v,indices,c,t,ids))
  self.count[mat]=offset+len(v)
 def finish(self):
  mesh=Frame()
  for mat,rows in self.by.items():
   old=self.previous.get(mat)
   fields=[]
   for j,(arrays,dt) in enumerate(zip(zip(*rows),('f','i','f','f','i'))):
    if old and len(rows)==len(old[1]) and all(a is b[j] for a,b in zip(arrays,old[1])):
     fields.append(old[2][j])
    else:fields.append(np.ascontiguousarray(np.concatenate(arrays,dtype=dt)))
   mesh[mat]=tuple(fields)
   self.previous[mat]=(dict(self.sources.get(mat,())),rows,mesh[mat])
  return mesh

class Parts:
 # Split the dense wet surfaces at persistent boundaries. Moving a spoon
 # or pouring into the pan cannot dirty a stationary 97k-vertex batch.
 def __init__(self,workers=None):
  self.blocks={};self.workers=workers
  self.inner_z=lathe(WALL[::-1]+[(.0001,.008)],128)[0][:,2]
  self.draw_bulb=None
  self.packed={}
  self.rest_source=None
 def onion(self,w):
  # The drawing cache belongs to the serial geometry pipeline. A frozen
  # copy of a live bulb otherwise loses the cache on every exposure.
  b=copy(w.bulb)
  prev=self.draw_bulb
  if prev is not None and prev.base_color is b.base_color:
   for name in ('draw_key','points','world_xyz','color_key','colors','bond_cache'):
    setattr(b,name,getattr(prev,name))
  self.draw_bulb=b
  return b.surface(w)
 def cookware(self,m,w):
  # Pose changes re-evaluate the shell. Recompute temperatures using the
  # original double local z (not the quantized world-space points).
  pose=(*w.pan.p,*w.ph.bowl.p,*w.bodies['lid'].p,w.mitts)
  group=self.cached('vessels',pose,vessels,w)
  H=w.heat
  for mat,(v,f,c,t,ids) in group.items():
   if mat in ('enamel','satin','steel'):
    t=t.copy()
    if mat=='satin':
     t[ids==2]=H.pan-(self.inner_z*110 if H.pan>35 else 0)
    else:
     t[(ids==1)|(ids==3)|(ids==4)]=H.pan
     t[(ids==6)|(ids==7)]=H.lid
   m.attach(mat,v,f,c,t,ids)
 def cached(self,key,signature,draw,w):
  if key not in self.blocks or self.blocks[key][0]!=signature:
   sub=Skin();draw(sub,w);self.blocks[key]=(signature,sub.finish())
  return self.blocks[key][1]
 def meat(self,w,start):
  H=w.heat
  ids=range(start,start+8)
  def inputs(i):
   b=w.bodies['m'+str(i)]
   film=H.film[i] if w.inpan[i] and w.level>.008 else 0.
   coating=(film,w.pan.p[2]+w.level,H.sauce) if film>0. else ()
   return (*b.p,b.yaw,norm(b.force) if b.gripped and not w.inpan[i] else 0.,
           H.mass[i],H.raw[i],H.cooked[i],H.sear[i],H.core[i],H.edge[i],H.rim[i],coating)
  def draw(m,w):
   for i in ids:muscle(m,w,i)
  return self.cached(start,tuple(map(inputs,ids)),draw,w)['wet']
 def make(self,w):
  m=Assembly(self.packed)
  mixing=w.mix or w.mixplace!='bowl'
  dough=self.workers.submit(dough_rows,w) if mixing and self.workers else None
  jobs=[self.workers.submit(self.meat,w,i) for i in (0,8)] if self.workers else []
  if self.workers:onion=self.workers.submit(self.onion,w)
  def group(key,signature,draw):
   for mat,block in self.cached(key,signature,draw,w).items():m.attach(mat,*block)
  group('knives',tuple((*w.bodies[k].p,w.bodies[k].yaw) for k in ('blade','knife')),blades)
  for k,draw in [('spoon',spoon),('pads',pads),('grater',grater)]:
   group(k,tuple(w.bodies[k].p),draw)
  group('tongs',(*w.bodies['tongs'].p,w.jaws.aperture),lambda m,w:w.jaws.draw(m,w.bodies['tongs'].p,[.63,.61,.56]))
  for k in CUPS:
   b=w.bodies[k]
   group(k,(*b.p,b.ang,w.reserve[k]),lambda m,w:cups(m,w,k))
  streams_in_flight(m,w)
  stems=self.cached('stems',(*w.bodies[THY].p,w.jaws.soak,w.jaws.aperture,*w.jaws.normal),
                    lambda m,w:w.jaws.stems(m,w.bodies[THY].p),w)
  for mat,(v,f,c,T,ids) in stems.items():
   m.attach(mat,v,f,c,np.full(len(v),w.jaws.temperature,'f'),ids)
  self.cookware(m,w)
  stew(m,w)
  if dough:
   block=dough.result()
   for mat,rows in block.by.items():
    off=m.count.get(mat,0)
    m.by.setdefault(mat,[]).extend((v,f+off,c,T,ids) for v,f,c,T,ids in rows)
    m.count[mat]=off+block.count[mat]
  elif mixing:mixture(m,w)
  else:group('block',(*w.bodies[CHE].p,w.reserve[CHE]),mixture)
  mesh=m.finish()
  mesh['wet_onion']=onion.result() if jobs else self.onion(w)
  if not w.bulb.free and w.bulb.damage.min()>=.99999:
   # The fixture still carries all cut scales together. Use the very
   # same damage/kerf field as Bulb.vertices(), never an initial proxy.
   rest=self.draw_bulb.bonded()
   if self.rest_source is not rest:
    self.local=np.ascontiguousarray(rest.reshape(-1,3),'f')
    self.rest_source=rest
   mesh.onion_local=self.local
   mesh.onion_origin=tuple(map(float,w.bodies[ON].p))
  for j,i in enumerate((0,8)):
   mesh['wet_meat'+str(i)]=jobs[j].result() if jobs else self.meat(w,i)
  return mesh
def make(w):return Parts().make(w)
