"""Free surfaces and loose aggregates from the contact kernel, in SI units."""
from .anatomy import *

bulk=np.array([1.]*9+[.008/.000015,1.,460.,520.,1.,1200.,510.])
pigment=np.zeros((16,3))
pigment[[9,11,12,14,15]]=[[.986,.917,.777],[.52,.211,.05],[.52,.044,.008],[.97,.95,.89],[.043,.023,.012]]

@lru_cache(None)
def grains(capacity):
 # Material coordinates only. Retain the same fragment and vertex RNG order
 # irrespective of how many parcels are actually in flight or wet.
 rng=np.random.default_rng(3838)
 v,f=oval(4,6,.78,.85)
 weights=rng.uniform(.05,.55,(capacity,6))
 weights[:,0]=1.15
 weights/=weights.sum(1,keepdims=True)
 center=rng.normal(size=(capacity,6,3))
 center[:,0]=0
 rough=rng.uniform(.76,1.23,(capacity,6,len(v)))
 tint=rng.uniform(.69,1.11,(capacity,6,len(v)))
 faces=(f[None,:,:]+np.arange(capacity*6,dtype='i')[:,None,None]*len(v)).reshape(capacity,-1,3)
 return v,np.cbrt(weights),center,rough,tint,faces

def powder(m):
 out=[]
 for i in [9,12]:
  b=m.b[i];vol=b[32:48]/bulk
  if vol.sum()<1e-13:continue
  # Loose heap, moving into the downhill corner and along the lip as the
  # spoon turns. Integrate height on the actual cup domain to preserve volume.
  slope=.66 if i==9 else .55
  R,H=b[8:10]
  rr=np.linspace(.00001,.999,36)[:,None];a=np.arange(96)*2*pi/96
  x=R*rr*np.cos(a);y=R*rr*np.sin(a)
  center=R*min(1,b[3]*.85)
  rng=np.random.default_rng(71+i)
  bed=-slope*np.hypot(x-center,y)+x*min(6.,math.tan(min(1.41,b[3])*.91))
  bed+=rng.uniform(-.00048,.00048,x.shape)
  lo=-.35;hi=.35
  for _ in range(23):
   t=(lo+hi)/2
   z=np.clip(t+bed,0,H)
   if 2*pi*R*R*np.mean(z*rr)>vol.sum():hi=t
   else:lo=t
  v=xyz(x,y,z);f=grid(len(rr),len(a));f=f[np.any(z.ravel()[f]>0,1)]
  lots=rng.choice(16,len(v),p=vol/vol.sum())
  c=pigment[lots]*rng.uniform(.77,1.07,(len(v),1))
  out.append(pack(transform(v,b[:3],b[3]),f,c,b[13],700+lots))
 ix=np.where((m.d[:,6]>0)&np.isin(abs(m.d[:,8]),[9,12]))[0]
 if len(ix):
  # Each mass-carrying parcel resolves into a broken cluster with a few fines.
  d=m.d[ix];lot=d[:,9:].argmax(1)
  from .fast import kernels,addr
  v,scale,offset,rough,tint,faces=grains(len(m.d))
  size=np.cbrt(d[:,6]*.2387324/bulk[lot])
  r=size[:,None]*scale[ix]
  center=offset[ix]*(size[:,None,None]*1.68)
  wet=d[:,8]<0
  center[wet,:,2]*=.23
  radii=r[:,:,None]*np.array([1.13,.94,.94])
  radii[wet]*=[1.46,1.43,.48]
  center+=d[:,None,:3]
  colors=np.column_stack((pigment[lot],d[:,7],720+lot))
  pts=np.empty((len(ix)*6*len(v),8),'f')
  ids=ix.astype('i')
  kernels().fragments(len(ix),len(v),*addr(ids,v,radii,center,colors,rough,tint,pts))
  out.append((pts,faces[:len(ix)].reshape(-1,3)))
 if len(out)==1:return out[0]
 return joined(out)

def jets(m):
 # Reconstruct connected sections from consecutive material samples. Adjacent
 # cross sections use local volume per unit arc length. Preserve detached drops.
 out=[]
 d=m.d
 active=np.where((d[:,6]>0)&np.isin(d[:,8],[5,6,10,13,15]))[0]
 for source in np.unique(d[active,8]).astype(int):
  group=active[d[active,8]==source]
  group=group[np.argsort(-d[group,2])]
  b=m.b[source]
  lip=transform(np.array([[b[8],0,b[9]]]),b[:3],b[3])[0]
  col={5:[.937,.759,.468],6:[.56,.31,.058],10:[.62,.288,.061],
       13:[.976,.916,.824],15:[.964,.862,.674]}[source]
  gap=np.linalg.norm(np.diff(d[group,:3],axis=0),axis=1)
  spacing=np.maximum(.0005,np.linalg.norm(d[group,3:6],axis=1)/240)
  radius=np.sqrt(d[group,6]/(1018*pi*spacing))
  breaks=np.where((gap>spacing[1:]*1.9+.001)|(gap>4.5*radius[1:]))[0]+1
  for ids in np.split(np.arange(len(group)),breaks):
   idx=group[ids]
   if len(idx)<3:
    for j in idx:
     v,f=oval(8,12)
     r=(d[j,6]*.2387324/1018)**(1/3)
     out.append(pack(v*r*[.94,.94,1.13]+d[j,:3],f,col,d[j,7],800+j))
    continue
   points=d[idx,:3].copy();rr=radius[ids]
   temps=d[idx,7];names=idx+800
   # The free edge of a broken stream rounds off, a flowing one wets the lip.
   if ids[0]==0 and np.linalg.norm(lip-points[0])<.002+spacing[0]*2.2:
    points=np.vstack([lip+[0,0,.0015],points])
    rr=np.r_[rr[0],rr];temps=np.r_[temps[0],temps];names=np.r_[names[0],names]
   else:rr[0]*=.32
   points[1:-1]=.25*(points[:-2]+2*points[1:-1]+points[2:])
   rr[1:-1]=.25*(rr[:-2]+2*rr[1:-1]+rr[2:])
   rr*=np.sqrt((d[idx,6].sum()/1018)/(pi*np.sum(np.linalg.norm(np.diff(points,axis=0),axis=1)*.5*(rr[:-1]**2+rr[1:]**2))))
   v,f=tube(points,rr,24)
   out.append(pack(v,f,col,np.repeat(temps,24),np.repeat(names,24)))
 return out

@lru_cache(None)
def mottling(i):
 return np.random.default_rng(78256+i).uniform(-1,1,(256,256))

def emulsion(m,i,x,y,u,rr,col,dairy,height_only=False):
 # A thin cream/fat film carried by the same free surface. Dispersed
 # globules cluster along the distorted boundaries of larger cream patches.
 field=mottling(i)
 if height_only and x.shape==(96,252) and all(q.flags.c_contiguous and q.dtype==np.float64 for q in (x,y,field)):
  from .relief627 import emulsion as exact
  return exact(m,i,x,y,u,rr,dairy,field)
 def sample(x,y):
  ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
  a=x-ix;b=y-iy
  a=a*a*(3-2*a);b=b*b*(3-2*b)
  def row(j):return (1-a)*field[j%256,ix%256]+a*field[j%256,(ix+1)%256]
  return (1-b)*row(iy)+b*row(iy+1)
 turn=m.film_turn[i]
 a=x*cos(turn)+y*sin(turn)-u[52]*.71
 b=y*cos(turn)-x*sin(turn)
 coarse=sample(a*72,b*72)
 a=a+.005*sample(b*82,a*92)
 b=b+.005*coarse
 fine=sample(195*a,195*b)
 skin=sample(467*a,467*b)
 lipid=clip((u[42]+u[33]+.18*u[38])/u[50]*17.)
 oil=lipid*clip(.63*coarse+.47*fine+.56*skin+.19)**1.55
 albedo=None
 if not height_only:
  scattering=clip(.38-.61*coarse+.23*skin-.32*fine)
  base=combine(col,[1.,.866,.676],.57*scattering*dairy)
  albedo=combine(base,[.765,.347,.047],oil*.73)
 # Microrelief changes the actual reflection normal. Keep the volume
 # unchanged in polar quadrature and taper the relief at the wall.
 wet=clip(u[50]/.015)*dairy
 dz=wet*(.00016*coarse+.000134*fine+.000093*skin+.00011*oil)*(1-rr**14)
 dz-=np.mean(2*rr*dz)
 return albedo,dz

def add_wakes(dz,x,y,u,exposed):
 # Batch the NumPy ufuncs for the mechanical surface. Keep double precision,
 # both terms and the original sum order at each one of the 96x252 samples.
 if not len(exposed):return
 h=u[28]
 radii=np.array([p[8]*math.sqrt(max(0.,1-((p[2]-u[2]-h)/p[9])**2)) for p in exposed])
 if x.shape==(96,252) and exposed.shape==(len(exposed),33) and all(q.flags.c_contiguous and q.dtype==np.float64 for q in (x,y,u,dz,exposed,radii)):
  from .relief627 import wakes
  return wakes(dz,x,y,u,exposed,radii)
 for a in range(0,len(exposed),6):
  rows=exposed[a:a+6,:,None,None]
  rx=x-rows[:,0]+u[0];ry=y-rows[:,1]+u[1]
  dist=np.hypot(rx,ry)
  dist-=radii[a:a+6,None,None]
  terms=np.empty((1+2*len(rows),*x.shape))
  terms[0]=dz
  cap=terms[1::2];wake=terms[2::2]
  np.divide(dist,.0032,out=cap)
  np.divide(dist,.009,out=wake)
  args=terms[1:]
  np.square(args,out=args)
  np.negative(args,out=args)
  np.exp(args,out=args)
  cap*=.00058
  wake*=np.clip((rx*(rows[:,3]-u[4])+ry*(rows[:,4]-u[5]))*.67,-.002,.002)
  np.add.accumulate(terms,axis=0,out=terms)
  dz[:]=terms[-1]

def waves(m,i,x,y,u,height_only=False):
 h=u[28];T=u[13];s=m.seconds;R=u[8]
 r=np.hypot(x,y)/R
 # Gravity waves from momentum flux, spreading at the shallow water speed.
 dz=np.zeros_like(x);foam=None if height_only else np.zeros_like(x)
 for t,j,xy,energy in m.impacts:
  age=s-t
  if j!=i or age>1:continue
  d=np.hypot(x-xy[0],y-xy[1])
  front=d-age*np.sqrt(9.81*min(.012,h))
  atten=min(1,energy/.017)*np.exp(-age*(4+25*u[29]))
  dz+=atten*(.0017*np.cos(front*210)*np.exp(-(front/.024)**2)-.0018*np.exp(-(d/.013)**2))
  if not height_only:foam+=atten*np.exp(-(d/(.014+.028*age))**2)
 # Local capillary rise, displaced liquid and wakes at exposed chunks.
 q=m.q
 add_wakes(dz,x,y,u,q[(q[:,6]==i)&(abs(q[:,2]-u[2]-h)<q[:,9]+.002)])
 if i==0:
  for tool in (5,16):
   a=m.b[tool];rx=x-a[0]+u[0];ry=y-a[1]+u[1]
   if a[2]-abs(sin(a[3]))*a[8]<u[2]+h and np.linalg.norm(a[:2]-u[:2])<R:
    d=np.hypot(rx,ry)-a[8]
    dz+=np.clip(.0012- a[6]*.021+rx*a[4]+ry*a[5],-.004,.004)*np.exp(-(d/.011)**2)
 dz+=np.minimum(.003,(u[30]*r*R)**2/19.62)+u[52]*x/R
 dz+=.00165*np.exp(-(1-r)*R/.0027)
 dz-=np.mean(dz*2*r)
 return np.clip(dz,-.005,.005),None if height_only else clip(foam)

@lru_cache(None)
def bowl_grid(R):
 rr=np.linspace(.0002,.999,96)[:,None];theta=2*pi*np.arange(252)/252
 return rr,(R-.0002)*rr*np.cos(theta),(R-.0002)*rr*np.sin(theta)

def bowl_surface(m,i,height_only=False):
 # One surface for both the mechanical sampler and the native tissue view.
 u=m.b[i];R,H=u[8:10];rr,x,y=bowl_grid(R)
 dairy=clip((u[36]+u[38]*2.3)/u[50]*2.69)
 col=None if height_only else combine([.628,.295,.067],[.917,.764,.543],dairy)
 dz,foam=waves(m,i,x,y,u,height_only)
 wave=.000035*np.sin(97*x+41*y+8*m.seconds)*np.cos(101*y-5*m.seconds)
 z=np.clip(u[28]+wave+dz,.00012,H)
 if dairy>0:
  col,relief=emulsion(m,i,x,y,u,rr,col,dairy,height_only)
  z=np.clip(z+relief*clip(np.minimum(z,H-z)/.001),0,H)
 return z,foam,col
