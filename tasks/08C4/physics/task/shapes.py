"""Surface coordinates shared by native USD and the depth-gated radiometer."""
from model import *
from functools import lru_cache
from collections import defaultdict
pi=np.pi
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def rot(a):return np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
def col(x):return np.array(x,dtype=float)
@lru_cache(None)
def grid(rows,cols,batch=1):
 a=np.arange(rows*cols).reshape(rows,cols)[:-1].ravel()
 b=np.roll(a.reshape(-1,cols),-1,axis=1).ravel()
 f=np.concatenate([np.stack([a,b,b+cols],1),np.stack([a,b+cols,a+cols],1)])
 return (f[None]+(np.arange(batch)*rows*cols)[:,None,None]).reshape(-1,3).astype('i')
def shell(profile,k=64):
 p=np.asarray(profile);t=np.arange(k)*2*pi/k;r=p[:,0,None]
 return np.stack([r*np.cos(t),r*np.sin(t),p[:,1,None]+0*t],-1)
def ribbon(path,rx,ry=None,k=10,twist=0,ref=(0,0,1)):
 path=np.asarray(path);e=unit(np.gradient(path,axis=-2))
 u=unit(np.cross(e,ref));v=np.cross(e,u)
 a=np.arange(k)*2*pi/k+np.asarray(twist)[...,None]
 return path[...,None,:]+(np.asarray(rx)[...,None]*np.cos(a))[...,None]*u[...,None,:]+(np.asarray(rx if ry is None else ry)[...,None]*np.sin(a))[...,None]*v[...,None,:]
def hermite(p,count=4):
 t=np.arange(count)[None,:,None]/count
 a=p[:-1,None];b=p[1:,None];v=np.gradient(p,axis=0)
 q=a+(b-a)*t*t*(3-2*t)+t*(1-t)*((1-t)*v[:-1,None]-t*v[1:,None])
 return np.concatenate([q.reshape(-1,p.shape[1]),p[-1:]])
class Mesh:
 def __init__(self):self.parts=defaultdict(list)
 def add(self,name,p,c,temp,id,faces=None):
  p=np.asarray(p);shape=p.shape[:-1]
  if faces is None:faces=grid(*shape[-2:],int(np.prod(shape[:-2])))
  self.parts[name].append((p.reshape(-1,3),np.broadcast_to(c,p.shape).reshape(-1,3),np.broadcast_to(temp,shape).ravel(),np.broadcast_to(id,shape).ravel(),faces))
 def finish(self):
  for label,parts in self.parts.items():
   v,c,t,i,f=zip(*parts);offset=np.cumsum([0]+[len(x) for x in v])
   yield (label,np.concatenate(v).astype('f'),np.maximum(.001,np.concatenate(c)).astype('f'),np.concatenate(t).astype('f'),np.concatenate(i).astype('i'),np.concatenate([q+l for q,l in zip(f,offset)]).astype('i'))
def china_C(k,xy,side):
 # Bilinear read of the finite-volume field. At a rim edge normalize
 # only over cells belonging to the ceramic, never surrounding air.
 uv=np.clip(xy/.004+50,0,99.99999)
 ij=uv.astype(int)
 f=uv-ij
 num=np.zeros(xy.shape[:-1]);den=np.zeros_like(num)
 for i,j in ((0,0),(0,1),(1,0),(1,1)):
  x,y=ij[...,0]+i,ij[...,1]+j
  w=(f[...,0] if i else 1-f[...,0])*(f[...,1] if j else 1-f[...,1])*(k.plate[2,y,x]>0)
  num+=k.plate[side,y,x]*w
  den+=w
 return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
def utensils(scene,k):
 rng=np.random.default_rng(558)
 for j,b in enumerate(k.b):
  r,h,f=b[8:11];p=b[:3];t=b[18];basis=rot(b[6]);id=10+j
  def put(mat,x,c,T=t,part=id,faces=None):scene.add(mat,x@basis+p,c,T,part,faces)
  metal=[.42,.45,.47];ivory=[.84,.785,.66];clay=[.40,.058,.042];navy=[.025,.105,.189]
  if j==T:
   z=col([-.004,-.002,.006,.019,.031,.039,.05,.061,.075,.095,.145,.194,.209,.212])
   x=col([0,0,.001,.003,.005,.006,.007,.008,.009,.012,.018,.022,.023,.023])
   a=np.arange(24)*2*pi/24
   u=np.sign(np.cos(a))*abs(np.cos(a))**.56;v=np.sign(np.sin(a))*abs(np.sin(a))**.56
   w=col([.001,.030,.037,.037,.034,.027,.017,.010,.009,.008,.010,.012,.009,.0001])
   q=col([.0001,.004,.006,.009,.01,.009,.008,.007,.006,.006,.007,.009,.008,.0001])
   pts=np.stack([x[:,None]+q[:,None]*u,w[:,None]*v,z[:,None]+0*a],2)
   grain=1+.13*np.sin(pts[:,:,1]*2800+3*np.sin(z[:,None]*58))+.035*rng.normal(size=pts.shape[:2])
   put('wood',pts,col([.393,.161,.053])*grain[...,None],22+np.exp(-z[:,None]*40)*(max(0,k.b[W,18]-22)*.27 if b[28] else 0))
   continue
  thickness=[.008,.010,.002,.009,.010,.008,.008,.007,.007,.004,.005,.005,.006,.006,.006][j]
  base=col([.001,.25,.52,.75,.9,1])*f;rr=np.linspace(f,r,26)
  profile=[(x,0) for x in base[:-1]]+[(x,h*((x-f)/(r-f))**2) for x in rr]+[(r+.00045,h+.00085),(r+.0019,h+.0015),(r+.003,h+.0005),(r+.003,h-.001)]
  profile+=[(x+.0027,h*((x-f)/(r-f))**2-.0035) for x in rr[-2::-1]]
  profile+=[(f*.91,-.004),(f*.84,-thickness),(f*.75,-thickness),(f*.74,-thickness*.75),(.00001,-thickness*.75)]
  steel=j in (W,B,P,K,U)
  shape=shell(profile,96 if j<5 else 56)
  a=np.arctan2(shape[:,:,1],shape[:,:,0]);dist=np.linalg.norm(shape[:,:,:2],axis=2)
  if j==B:
   # spun rim and real open mesh of the draining insert
   put('steel',shape[28:36],metal)
   for radius in np.linspace(.006,r,40):
    zz=h*(max(0,radius-f)/(r-f))**2
    ring=shell([(radius+.00056*np.cos(a),zz+.00056*np.sin(a)) for a in np.linspace(0,2*pi,7)],64)
    put('steel',ring,metal,k.b[P,18] if b[2]<1.03 else k.n[k.n[:,8]==1,11].mean())
   a=np.arange(73)*2*pi/73
   rr=np.r_[np.linspace(.001,f,6),np.linspace(f+.001,r,20)]
   path=np.stack([rr[None]*np.cos(a[:,None]),rr[None]*np.sin(a[:,None]),h*(np.maximum(0,rr[None]-f)/(r-f))**2+0*a[:,None]],2)
   put('steel',ribbon(path,.00068,k=5,ref=(0,0,1)),metal)
  else:
   color=np.ones_like(shape)*col(metal if steel else ivory)
   if j==W:color*=.118+.06*(dist/r)[...,None];color[31:34]=metal
   if j==S:color[34:]=clay
   if j==K:color[34:]=navy
   if j==D:
    color[28:30]=navy;color[33:35]=navy
    pattern=(np.sin(a*37+np.sin(a*4))+.28*np.cos(107*a)>.22)&(dist>.171)&(dist<.187)
    color[pattern]=[.068,.188,.32]
   color*=1+rng.normal(0,.018,dist.shape)[...,None]
   temp=t+0*dist
   part=id
   if j==D:
    # Interior through the lip, then the outer return and foot. Raster
    # tag 80 only disambiguates layers and is folded back into vessel 11.
    back=(np.arange(len(profile))[:,None]>=33).astype(int)
    part=np.where(back,80,id)
    temp=china_C(k,shape[...,:2],back)
   put('steel' if steel else 'china',shape,color,temp,part)
  if j in (W,P,K,U):
   a=np.linspace(0,1,18)
   length={W:.177,P:.14,K:.095,U:.101}[j];wid={W:.017,P:.015,K:.011,U:.004}[j]
   direction={W:(.22,-.975),P:(.6,-.8),K:(1.,0),U:(0.,-1.)}[j]
   d=r+.001+length*a;z=h-.003+a*(.027 if j!=U else .071)
   if j==U:
    # High crank at the neck clears the mixing bowl before extending outward.
    d=r+.001+.012*a+.077*a**2.9
    z=h-.001+.131*a
   if j==K:d=r+.001+.051*np.sin(a*pi);z=h*.84-.097*a
   pts=np.stack([direction[0]*d,direction[1]*d,z],1)
   u=wid*(.82+.17*np.cos(a*2*pi));u[-1]=.0003
   put('steel' if j==U else 'grip',ribbon(pts,u,u*.71,16),metal if j==U else [.038,.026,.019],22+(t-22)*np.exp(-a[:,None]*5))
   put('steel',ribbon(pts[:4],wid*1.04,wid*.79,16),metal)
  if j==B:
   for sign in (-1,1):
    a=np.linspace(0,pi,24)
    pts=np.stack([sign*(r-.005+.042*np.sin(a)),.033*np.cos(a),h+.009*np.sin(a)],1)
    put('steel',ribbon(pts,.003,k=9),metal)
def smooth_path(p):
 # Cubic through the sub-section points with a little corner rounding.
 v=np.gradient(p,axis=1)
 a=.19*p[:,1:]+.62*p[:,:-1]+.19*np.concatenate([p[:,:1],p[:,:-2]],1)
 q=np.concatenate([a,p[:,-1:]],1);q[:,0]=p[:,0]
 mid=.5*(q[:,1:]+q[:,:-1])+.125*(v[:,:-1]-v[:,1:])
 return np.concatenate([np.stack([q[:,:-1],mid],2).reshape(len(p),-1,3),q[:,-1:]],1)

def sweep_frame(path,w,h,sides,grain=None):
 # Transport cross sections along each individual tangent without a fixed
 # up vector singularity at lifted and folded ends.
 e=unit(np.gradient(path,axis=1))
 seed=e[:,0]
 u=unit(np.cross(seed,np.eye(3)[np.argmin(abs(seed),axis=-1)]))
 side=np.empty_like(e);side[:,0]=u
 for l in range(1,e.shape[1]):
  r=e[:,l]
  u=unit(u-r*np.sum(r*u,axis=-1,keepdims=True))
  side[:,l]=u
 vertical=np.cross(e,side)
 a=np.arange(sides)*2*pi/sides
 skin=side[:,:,None,:]*(w[:,:,None]*np.cos(a))[...,None]+vertical[:,:,None,:]*(h[:,:,None]*np.sin(a))[...,None]
 if grain is not None:skin*=grain[...,None]
 return path[:,:,None,:]+skin

@lru_cache(None)
def muscle(count):
 # A torn central seam, coarse irregular lobes and finer exposed fragments.
 # Stable material coordinates for each of the 171 breakable mince regions.
 rng=np.random.default_rng(460829)
 sizes=rng.integers(9,20,count)
 idx=np.repeat(np.arange(count),sizes)
 order=np.arange(len(idx))-np.repeat(np.cumsum(sizes)-sizes,sizes)
 def draw(a,b):return rng.uniform(a,b,(len(idx),1,1))
 def section(a,b):return rng.uniform(a,b,(count,1,1))[idx]
 s=np.linspace(-1,1,10)[None,:,None]
 th=np.arange(12)[None,None,:]*pi/6
 phi=draw(0,2*pi)
 # Unequal neighbours and a broken outline, with no closed loops of mince.
 az=order[:,None,None]*2.39996+section(-pi,pi)+draw(-.45,.45)
 el=2*((order[:,None,None]-.5)/np.maximum(1,sizes[idx,None,None]-1)) - 1
 el=np.clip(el+draw(-.23,.23),-.99,.99)
 off=np.sqrt(1-el**2)
 radial=draw(.48,.84)
 center=np.stack([off*np.cos(az),off*np.sin(az),el],-1)*radial[...,None]
 center[order==0]=0
 central=(order[:,None,None]==0)
 fat=(draw(0,1)<.145)&~central
 long=draw(.24,.52)*(1-.26*fat)
 width=draw(.195,.341)*(1-.26*fat)*(13/sizes[idx,None,None])**.28
 long[central]=.81
 width[central]=.58
 # Frayed ends, stretched muscle grain and short gristly flakes.
 envelope=np.maximum(.00001,1-s*s)**draw(.24,.54)*(1+draw(-.34,.34)*s)
 grain=.115*np.sin(th*3+phi+s*4)+.081*np.sin(th*5-phi+s*7)
 grain+=.085*np.cos(11*s+2*th+az)+rng.normal(0,.082,grain.shape)
 rad=width*envelope*(1+grain)
 y=rad*np.cos(th)+width*(draw(-.56,.56)*s**2+.17*np.sin(4*s+phi))
 z=rad*draw(.63,1.13)*np.sin(th)+width*.18*np.sin(5*s-phi)
 x=long*s+width*grain*.38*envelope
 axis=unit(rng.normal(size=(len(idx),1,1,3)))
 side=unit(np.cross(axis,rng.normal(size=axis.shape)))
 local=x[...,None]*axis+y[...,None]*side+z[...,None]*np.cross(axis,side)
 stretch=rng.uniform(.79,1.14,(count,1,1,3))[idx]
 raw=(center+local)*stretch
 # Soft compression of the outside tips at the contact envelope.
 raw*=np.minimum(1,1.085/np.maximum(.001,np.linalg.norm(raw,axis=-1)))[...,None]
 shade=section(.79,1.12)*draw(.78,1.17)+grain*.64
 return idx,raw,center,grain,fat,shade,section(-.14,.14)+draw(-.34,.23)

def mince(scene,k):
 group=np.flatnonzero(k.n[:,8]==0)
 idx,raw,center,grain,fat,shade,toast=muscle(len(group))
 ids=group[idx];a=k.n[ids]
 setf=a[:,16,None,None];dry=np.clip(3.5*a[:,14,None,None]/a[:,7,None,None],0,1)
 oil=np.clip(a[:,17,None,None]/a[:,7,None,None]*10,0,1)
 sauce=np.clip(a[:,18,None,None]/a[:,7,None,None]*4,0,1)
 # As water leaves the mince, crevices deepen and fat inclusions contract.
 shape=raw+(raw-center)*(dry*(.38*grain-.22*fat))[...,None]
 skin=shape*a[:,None,None,None,24]+a[:,None,None,:3]
 for owner in (M,W,D):
  sel=a[:,10]==owner
  if not sel.any():continue
  b=k.b[owner];basis=rot(b[6])
  q=(skin[sel]-b[:3])@basis.T
  d=np.linalg.norm(q[...,:2],axis=-1)
  height=b[9]*np.maximum(0,(np.minimum(d,b[8])-b[10])/(b[8]-b[10]))**2
  q[...,2]=np.maximum(q[...,2],height+.00005)
  skin[sel]=q@basis+b[:3]
 cold=np.where(fat[...,None],col([.97,.74,.60]),col([.74,.192,.147]))
 lean=cold*(1-setf[...,None])+np.where(fat[...,None],col([.9,.69,.45]),col([.70,.448,.309]))*setf[...,None]
 crust=np.where(fat[...,None],col([.62,.35,.17]),col([.37,.167,.086]))
 brown=np.clip(a[:,15,None,None]*(1+toast-.66*grain),0,1)
 color=(lean*(1-brown[...,None])+crust*brown[...,None])*shade[...,None]
 color*=1-sauce[...,None]*col([.042,.156,.23])-.035*oil[...,None]
 scene.add('mince',skin,color,a[:,11,None,None],1000+ids[:,None,None])

def noodles(scene,k):
 rng=np.random.default_rng(16290)
 from strand import THREADS
 strands=k.strands
 for sl,steps in strands.groups:
  p=strands.p[sl].reshape(THREADS,steps,3)
  path=smooth_path(p)
  t=np.arange(path.shape[1])*.5
  parent=strands.f[sl,:2].sum(1).reshape(THREADS,steps)
  idx=np.rint(.5*(parent[:,np.floor(t).astype(int)]+parent[:,np.ceil(t).astype(int)])).astype(int)
  a=k.n[idx]
  wet=np.clip(a[:,:,13]/a[:,:,7],0,1)
  r0=strands.f[sl,5].reshape(THREADS,steps)[:,:1]
  # Hydrated oval pasta, with rounded tapered ends and local coating.
  phase=rng.uniform(0,2*pi,(THREADS,1))
  coat=np.clip(a[:,:,18]/a[:,:,7]*4.7,0,1)
  oil=np.clip(a[:,:,17]/a[:,:,7]*12,0,1)
  # A film thickens at concave bends. Carry the lobes with the material
  # coordinates, leaving specular reflections to the live surface shader.
  tangent=unit(np.gradient(path,axis=1))
  bend=np.gradient(tangent,axis=1)
  radius=r0*(1+.38*wet+.046*coat)*(.99+.039*np.sin(t*.98+phase)+.028*np.cos(t*1.83-phase))
  # Taper to a narrow uneven cut. Keep the tip round, never a long spike.
  edge=np.minimum(t/rng.uniform(.65,2.35,(THREADS,1)),(t[-1]-t)/rng.uniform(.6,2.4,(THREADS,1)))
  radius*=.66+.34*np.minimum(1,edge)**.66
  radius[:,[0,-1]]*=.46
  radius*=1+.013*np.cos(phase+2.49*t)
  xyz=sweep_frame(path,radius*1.075,radius*.89,9)
  offset=xyz-path[:,:,None,:]
  inner=np.maximum(0,(unit(offset)*bend[:,:,None,:]).sum(axis=-1))
  xyz+=offset*(.14*coat[:,:,None]*inner)[...,None]
  # Optical absorption from the transported sauce deposit. Round menisci
  # collect extra emulsion in concave folds, with a thinner shoulder.
  film=np.clip(coat[:,:,None]*(.55+.72*inner)+.32*oil[:,:,None],0,1)
  color=col([.985,.788,.339])-wet[...,None]*col([.006,.037,.065])-coat[...,None]*col([.026,.109,.081])
  color*=rng.uniform(.82,1.075,(THREADS,1,1))*((1+.054*np.sin(phase+.65*t))*(1-.044*oil))[...,None]
  pigment=color[:,:,None,:]*(1-film[...,None]*col([.033,.146,.283]))
  scene.add('noodle',xyz,pigment,a[:,:,11,None],1000+idx[...,None])

def solids(scene,k,produce_only=False,aroma_only=False):
 n=k.n
 rng=np.random.default_rng(81)
 if not (produce_only or aroma_only):mince(scene,k)
 if not (produce_only or aroma_only):noodles(scene,k)
 for j in (7,8):
  ids=np.flatnonzero(n[:,8]==j);a=n[ids];cnt=len(a);nb=3
  lat=np.linspace(-pi/2,pi/2,6)[None,None,:,None];phi=np.linspace(0,2*pi,8,endpoint=False)[None,None,None,:]
  u=np.stack(np.broadcast_arrays(np.cos(lat)*np.cos(phi),np.cos(lat)*np.sin(phi),np.sin(lat)),-1)
  offset=unit(rng.normal(size=(cnt,nb,3)));offset[:,0]=0
  radius=rng.uniform(.28,.48,(cnt,nb,1,1));radius[:,0]=.77
  scale=rng.uniform(.87,1.09,(cnt,nb,1,1,3))
  arg=rng.uniform(0,2*pi,(cnt,nb,1,1))
  noise=.109*np.cos(3*phi+arg)*np.cos(lat*4+arg)+.079*rng.normal(size=(cnt,nb,lat.size,phi.size))
  rough=radius*(1+noise*(1+.35*a[:,15,None,None,None]))
  q=offset[:,:,None,None,:]*.55+u*rough[...,None]*scale
  xyz=a[:,None,None,None,:3]+q*a[:,None,None,None,24,None]
  brown=a[:,15,None,None,None,None]
  base=col([.82,.56,.158] if j==7 else [.88,.76,.48])*(1-.41*brown)
  color=base*(rng.uniform(.73,1.19,(cnt,nb,1,1,1))+.69*noise[...,None])
  scene.add('aroma',xyz,color,a[:,11,None,None,None],1000+ids[:,None,None,None])
 if aroma_only:return
 for tag in np.unique(n[(n[:,8]>=2)&(n[:,8]<=6),9]):
  ids=np.flatnonzero(n[:,9]==tag);a=n[ids];j=int(a[0,8])
  x=hermite(a[:,[0,1,2,11,12,16,24]],{2:10,3:16,6:7}.get(j,4));path=x[:,:3]
  frac=np.linspace(0,1,len(x));r=x[:,6]
  roll=rng.uniform(-.97,.97)+frac*rng.uniform(-1.17,1.17)
  if j==2:
   # Curved pea wall with an asymmetrical string and a row of young peas.
   centers=np.linspace(.14,.85,rng.integers(4,7))+rng.uniform(-.042,.042)
   peas=np.exp(-((frac[:,None]-centers)/.067)**2).max(1)
   w=r*(.035+np.sin(pi*frac)**rng.uniform(.38,.73))*rng.uniform(1.17,1.34)
   thick=w*(.19+.21*peas)
   color=col([.16,.54,.028]);a1=24
  elif j==3:
   w=r*(.94-.19*frac);thick=w*.95
   color=col([.97,.833,.353]);a1=48
  elif j==4:
   w=r*(.41-.23*frac+.64*np.exp(-((frac-.075)/.081)**2));thick=w*.8
   color=col([.89,.845,.63]);a1=10
  elif j==5:
   w=r*(.827-.19*frac);thick=w*.62;color=col([.95,.20,.012]);a1=12
  else:
   w=r*(.75+.39*np.sin(pi*frac));thick=w*.48;color=col([.91,.032,.011]);a1=20
  w[[0,-1]]*=.09;thick[[0,-1]]*=.09
  tan=unit(np.gradient(path,axis=0))
  side=unit(np.cross(tan,[0,0,1]))
  side=side*np.cos(roll[:,None])+np.cross(tan,side)*np.sin(roll[:,None])
  up=np.cross(tan,side)
  phi=np.arange(a1)[None,:]*2*pi/a1
  u=w[:,None]*np.cos(phi);v=thick[:,None]*np.sin(phi)
  if j==2:
   v+=w[:,None]*(.12*np.cos(phi)**2+.037*np.cos(phi)*np.sin(frac[:,None]*15))
  if j==6:v+=w[:,None]*.34*np.cos(phi)**2
  pts=path[:,None]+side[:,None]*u[...,None]+up[:,None]*v[...,None]
  colr=color*rng.uniform(.82,1.14,3)*rng.uniform(.94,1.06,pts.shape)
  if j==3:
   rows=frac[:,None]*rng.uniform(9,13)
   ridges=(.5+.5*np.cos(phi*10+frac[:,None]*3))*(.5+.5*np.sin(rows*2*pi+.49*np.cos(phi*5)))
   pts=path[:,None]+(pts-path[:,None])*(.97+.16*ridges[...,None]);colr*=.81+.32*ridges[...,None]
  if j==2:
   colr*=.84+.23*peas[:,None,None]
   colr[:,[0,1,a1//2]]*=[1.69,1.28,1.48]
  if j==4:colr[:3]*=[.94,.78,.32]
  if j==6:colr[:,a1//2:]*=[1.13,4.1,2.5]
  colr[[0,-1]]*=1.24
  cells=ids[np.rint(frac*(len(ids)-1)).astype(int)]
  colr*=1-.12*x[:,5,None,None]-.076*n[cells,23,None,None]
  scene.add('vegetable',pts,colr,n[cells,11,None],1000+cells[:,None])
@lru_cache(None)
def volume_profile(r,h,f):
 z=np.linspace(0,h,201);dr=(r-f)*np.sqrt(z/h)
 return 1e6*pi*z*(f*f+4*f*dr/3+.5*dr**2),z

_RHO=np.linspace(0,1,15)[:,None]
_PHI=np.arange(72)*2*pi/72
_WAVE=np.sin(7*_PHI+_RHO*11)+.57*np.sin(13*_PHI-_RHO*16)
_LAT=np.linspace(-pi/2,pi/2,7)[None,:,None]
_AZ=np.arange(9)[None,None,:]*2*pi/9
_LOBE=np.stack(np.broadcast_arrays(np.cos(_LAT)*np.cos(_AZ),np.cos(_LAT)*np.sin(_AZ),1.4*np.sin(_LAT)),-1)
_TINT=col([[.35,.48,.47],[.9,.84,.73],[.048,.009,.002],[.58,.054,.008],[.47,.61,.64],[.39,.196,.044]])
_VOLUME=col([1,1.8,1/1.16,1/1.2,1,1/.92])
def spray(d):
 # One ordered 7 x 9 surface per actual ballistic parcel. Only the unit
 # lobe and face connectivity are shared between exposures.
 n=len(d)
 p=d[:,None,None,:3]+_LOBE*(d[:,16,None,None,None]*1e-6*3/(4*pi))**(1/3)
 colors=(d[:,6:12]@_TINT)/d[:,16,None]
 return ('drop',p.reshape(-1,3).astype('f'),np.repeat(np.maximum(.001,colors).astype('f'),63,0),
         np.repeat(d[:,12].astype('f'),63),np.repeat((200+d[:,15]).astype('i'),63),grid(7,9,n))
def fluids(scene,k,include_drops=True):
 for j,b in enumerate(k.b):
  ml=b[12:18]@_VOLUME
  if ml<.0001:continue
  r,h,f=b[8:11]
  depth=np.interp(ml,*volume_profile(r,h,f))
  rad=f+(r-f)*np.sqrt(depth/h)
  if j==W and ml<60:rad*=min(1,(ml/28)**.29)
  rho,phi=_RHO,_PHI
  # Surface reconstructed in gravity frame. At high inclinations the remaining
  # pool recedes into the low lip as the rim discharge removes volume.
  tilt=b[6];u=np.clip(abs(tilt)/1.32,0,.984);sgn=np.sign(tilt)
  a=rad*(1-u)*rho*np.cos(phi)+sgn*u*(r-.001);d=rad*np.sqrt(1-u)*rho*np.sin(phi)
  zz=depth+(h-depth)*u**3+(a-sgn*u*(r-.001))*np.sin(tilt)
  swirl=np.sin(phi*3+rho*19+k.tick*.39)*min(.002,b[30]*.004+k.b[U,3:6].dot(k.b[U,3:6])*.007) if j==S else 0
  if j==W and ml<60:
   # Oil meniscus on the hot curved floor. Surface ripples respond to
   # measured evaporation and paddle work, including quiescent intervals.
   wav=_WAVE
   spread=1+.019*rho**5*wav
   a*=spread;d*=spread
   zz+=rho*.00019*wav*min(1.,k.m[8]*600+k.m[7]*9)
  zz=np.minimum(h,np.maximum(zz+swirl+.0006*rho**10,h*(np.maximum(0,np.hypot(a,d)-f)/(r-f))**2+.00015))
  pts=np.stack([a,d,zz],2)@rot(tilt)+b[:3]
  pal=col([[.24,.355,.373],[.92,.885,.78],[.067,.012,.004],[.562,.046,.005],[.47,.61,.64],[.107,.057,.022]])
  color=(b[12:18]@pal)/b[12:18].sum()
  if b[14]>0:color=color*(1-b[19]) + b[19]*col([.302,.067,.011])
  if b[13]>0 and b[20]<1:color=color+col([.71,.69,.59])*(1-b[20])*(np.sin(6*phi+rho*10)>.83)[...,None]
  temp=k.m[29] if j==W else b[18]
  scene.add('film',pts,color,temp,100+j)
 if include_drops:
  d=k.flow()
  if len(d):scene.parts['drop'].append(spray(d)[1:])
def make(k):
 scene=Mesh();utensils(scene,k);solids(scene,k);fluids(scene,k)
 return list(scene.finish())
