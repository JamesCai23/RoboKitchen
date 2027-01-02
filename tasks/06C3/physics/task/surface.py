"""Metric deformed surfaces. All colours are linear reflectance, with procedural tissue variation."""
from functools import lru_cache
import numpy as np
from math import sin,cos,pi
from .stew import sites,vec,rot,HOME,TARE,LAD,LID,TONG,SPOON,PRESS,KNIFE,DRAIN,lib,addr,C
@lru_cache(None)
def meshgrid(n,m,wrap=True):
 a=np.arange((n-1)*m,dtype=np.int32).reshape(n-1,m)
 b=np.roll(a,-1,axis=1)
 if not wrap:a,b=a[:,:-1],b[:,:-1]
 return np.stack([a,b,b+m,a,b+m,a+m],axis=-1).reshape(-1,3)
@lru_cache(None)
def unit(n=14,m=24):
 a,b=np.meshgrid(np.arange(m)*2*pi/m,np.linspace(-pi/2+.0001,pi/2-.0001,n))
 return np.stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)],-1).reshape(-1,3),meshgrid(n,m)
def yaw(a):return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]])
def turn(v,q):return v@q.T
def join(rows):
 vs,fs,cs=[],[],[];n=0
 for v,f,c in rows:
  vs.append(v);fs.append(f+n);cs.append(np.broadcast_to(c,v.shape));n+=len(v)
 return np.vstack(vs),np.vstack(fs),np.vstack(cs)
def ring(profile,colour,m=68,span=2*pi,phase=0):
 r,z=np.array(profile).T;a=phase+np.arange(m)*span/(m if span==2*pi else m-1)
 v=np.stack((np.outer(r,np.cos(a)),np.outer(r,np.sin(a)),np.broadcast_to(z[:,None],(len(r),m))),2)
 return v.reshape(-1,3),meshgrid(len(r),m,span==2*pi),colour
def seed(xyz,d,c,n=9,m=14):
 v,f=unit(n,m)
 return v*d+xyz,f,c
def tube(a,b,r,c,end=None,m=12):
 return static_tube(tuple(a),tuple(b),r,tuple(c),end,m)
@lru_cache(256)
def static_tube(a,b,r,c,end,m):
 a,b=np.array(a),np.array(b);u=b-a;h=np.linalg.norm(u);u=u/h
 q=np.cross(u,(0,0,1) if abs(u[2])<.9 else (1,0,0));q/=np.linalg.norm(q)
 end=r if end is None else end
 v,f,_=ring([(.001*r,0),(.92*r,0),(r,h*.035),(end,h*.97),(.94*end,h),(.001*end,h)],c,m)
 return v@np.array([q,np.cross(u,q),u])+a,f,c
def noise(x,y,z,phase):
 return (.46*np.sin(8*x+3*y+phase)*np.cos(7*z-2*x)+.31*np.cos(14*y+10*z+phase)+.17*np.sin(22*z-8*x+6*y)+.12*np.cos(36*y+41*z))
def mix(a,b,t):return np.asarray(a)+(np.asarray(b)-a)*np.asarray(t)[...,None]
def mushroom(a,i):
 # A meridional solid, divided into four true sectors through cap, lamellae and foot.
 theta=a[9]-pi/4;ph=i//4
 profile=[(.00001,-.78),(.24,-.78),(.29,-.76),(.31,-.63),(.27,-.37),(.32,-.16),(.40,-.09),(.59,-.15),(.79,-.23),(.91,-.25),(.98,-.17),(1,-.04),(.99,.11),(.94,.28),(.83,.47),(.71,.595),(.56,.69),(.39,.76),(.23,.795),(.08,.813),(.00001,.815)]
 cream=[.82,.65,.47];gill=[.16,.066,.039];cap=[.285,.112,.047]
 v,f,_=ring(profile,None,25,pi/2,theta)
 idx=np.arange(len(v))//25
 c=np.array([cream]*len(v));c[(idx>=6)&(idx<=8)]=gill;c[idx>=9]=cap
 v[:,2]+=(.018*np.sin(np.arctan2(v[:,1],v[:,0])*68+ph))*((idx>=6)&(idx<=8))
 rows=[(v,f,c)]
 # Radial lamellae run along the cap underside. Alternating short
 # lamellulae stop before the stem. Rim scalloping follows the same field.
 rng=np.random.default_rng(728+ph)
 for k in range(22):
  phi=theta+(k+.5+rng.uniform(-.19,.19))*pi/44
  t=np.linspace(0,1,10)
  rad=(.41 if k%3 else rng.uniform(.55,.69))*(1-t)+rng.uniform(.847,.9)*t
  curve=phi+.025*np.sin(t*pi+ph*.83+k*.51)
  root=np.interp(rad,[.4,.59,.79,.91],[-.09,-.15,-.23,-.25])+.011
  height=(.049+.08*np.sin(t*pi)**.6)*rng.uniform(.68,1.1)
  ang=curve[:,None]+np.array([-.015,-.004,.003,.015])
  z=root[:,None]-height[:,None]*np.array([0.,.88,1.,0.])
  lam=np.stack([rad[:,None]*np.cos(ang),rad[:,None]*np.sin(ang),z],2)
  col=np.array([.186,.071,.041])*rng.uniform(.65,1.22)
  rows.append((lam.reshape(-1,3),meshgrid(10,4,False),col))

 for ang in (theta,theta+pi/2):
  # fill from cut axis to outline, matching x-section on opposite child
  rr,zz=np.array(profile).T
  r=rr[:,None]*np.linspace(0,1,12)
  v=np.stack([r*np.cos(ang),r*np.sin(ang),np.broadcast_to(zz[:,None],r.shape)],-1).reshape(-1,3)
  c=np.broadcast_to(cream,v.shape).copy();c[(np.arange(len(v))%12==11)&(np.arange(len(v))//12>=9)]=cap
  c[(np.arange(len(v))//12==7)&(np.arange(len(v))%12>6)]=gill
  rcut=np.hypot(v[:,0],v[:,1])
  c*=1+(.093*np.sin(rcut*98+v[:,2]*4+ph)*np.exp(-6*rcut))[:,None]
  rows.append((v,meshgrid(len(profile),12,False),c))
 v,f,c=join(rows)
 x,y,z=v.T;q=noise(x,y,z,ph)
 v[:,:2]*=(1+.031*q+.027*np.sin(4*y+ph))[:,None]
 v[:,2]+=.024*q*(z+.78);c*=np.clip(1+q[:,None]*.36,.56,1.35)
 v[:,:2]-=.58*vec(cos(a[9]),sin(a[9]))
 return v/.493,f,c
def broccoli(i,l):
 rng=np.random.default_rng(i+32);rows=[]
 stem=[.084,.268,.019]
 rows.append(tube((-l,0,0),(.53*l,.05,.14),.45,stem,.66))
 for k in range(9):
  y=rng.uniform(-1.05,1.05);z=rng.uniform(-.26,.97)
  x=rng.uniform(.48,.96)*l
  rows.append(tube((.08*l,.12,.13),(x,y,z),.17,stem,.29))
  rows.append(seed((x,y,z),(.69,.68,.66),[.033,.105,.013],6,8))
  for d in range(24):
   u=rng.normal(size=3);u=u/np.linalg.norm(u);r=rng.uniform(.12,.21)
   rows.append(seed(vec(x,y,z)+.63*u,r,np.array([.045,.14,.016])*rng.uniform(.46,1.78),5,6))
 for d in (-1,1):
  v,f=unit(8,18);v=v*vec(l*.6,.40,.10);v[:,1]+=d*(.71+.42*np.sin(v[:,0]));v[:,2]+=.41+.25*v[:,1]**2
  rows.append((v,f,[.017,.15,.025]))
 return join(rows)
@lru_cache(None)
def tissue(i,k,l,a):
 rng=np.random.default_rng(5100+i)
 if k==1:return mushroom([0]*9+[a],i)
 if k==6:return broccoli(i,l)
 if k==9:
  rows=[]
  for twig in range(3):
   base=rng.uniform(-.44,.44,3)
   ang=rng.uniform(0,2*pi)
   axis=vec(cos(ang),sin(ang),rng.uniform(-.48,.48))
   rows.append(tube(base-axis*.69,base+axis*.79,.039,[.19,.14,.034],.021,m=6))
   for q in range(9):
    twist=ang+(-1 if q%2 else 1)*rng.uniform(.46,1.35)
    v,f=unit(6,8);v=v*vec(.34,.116,.035)
    v[:,2]+=.42*v[:,0]**2
    v=turn(v+vec(.24,0,0),yaw(twist))
    rows.append((v+base+axis*(q*.16-.65),f,vec(.057,.134,.018)*rng.uniform(.53,1.45)))
  return join(rows)
 if k==2:
  rows=[]
  layers=int(rng.integers(5,9))
  arc=rng.uniform(.89,1.27);bend=rng.uniform(-.34,.39);slant=rng.uniform(-.26,.28)
  tilt=rot(rng.uniform(-.47,.48))
  for h in range(layers):
   v,f=unit(16,33);x,y,z=v.T
   g=h/(layers-1)
   A=y*arc*(1+.045*sin(h+i))+.083*np.sin(z*2+i)+slant*z
   R=.39+g*.96+(.44/(layers-1))*x+.044*np.sin(4*y+h*.27+i)+.046*z
   V=np.stack([R*np.cos(A)-.74,R*np.sin(A),z*(.84+.15*g)],-1)
   V[:,1]*=.84+.14*z;V[:,0]+=bend*z+.13*y*y
   V[:,2]+=.062*np.sin(y*6+h*.69+i)+slant*y
   col=mix([.83,.67,.61],[.315,.012,.077] if h!=layers-1 else [.235,.003,.027],np.clip((x+.4)*1.04,0,1))
   rows.append((turn(V,tilt),f,col))
  return join(rows)
 if k==3:
  u=np.linspace(-1,1,29);a0=np.arange(20)*2*pi/20
  y,z=np.cos(a0),np.sin(a0)
  rr=np.array([np.zeros_like(u)+1-.22*u+.027*np.sin(u*13+i)]).T
  rr[[0,-1]]=.015;rr[[1,-2]]*=.98
  x=np.broadcast_to(u[:,None]*(l+.66),(len(u),len(y))).copy();x+=np.sign(u[:,None])*.18*y
  y=rr*np.sign(y)*abs(y)**.67;y+=.128*np.cos(x+.45*i)
  z=rr*np.sign(z)*abs(z)**.74
  V=np.stack([x,y,z],-1).reshape(-1,3)
  return V,meshgrid(len(u),20),mix([.98,.193,.017],[.92,.314,.04],(np.abs(V[:,0])>l+.45).astype(float))
 v,f=unit(42,72) if k==0 else unit(24,44) if k in [4,5] else unit(13,24)
 x,y,z=v.T;q=noise(x,y,z,i)
 V=np.sign(v)*abs(v)**(rng.uniform(.61,.91) if k==0 else rng.uniform(.57,.89))
 V=V*(1+(.136 if k==0 else .071)*q[:,None])*(1+.097*x[:,None]*z[:,None])
 V[:,0]+=.105*y*z+.082*z;V[:,1]+=.064*x+.095*z*z
 V*=vec(rng.uniform(1.,1.14),rng.uniform(.89,1.03),1)
 if k==0:
  fascia=np.exp(-((y+.24*np.sin(2.8*x+1.2*i)+.18*z)/.086)**2)
  grain=np.sin(45*y+7*z+4*x+1.45*q+1.2*np.cos(3*x+i))
  stria=np.exp(-((grain+.88)/.32)**2)
  V[:,2]-=.029*stria*np.sign(z)
  V[:,0]+=.034*q*grain
  V*=1+.012*grain[:,None]+.013*fascia[:,None]
  col=mix([.395,.021,.031],[.92,.59,.416],fascia*.84)
  col*=(.92+.31*q+.123*grain)[:,None]
 elif k==7:
  V=v*vec(l+1,1.53,.075);V[:,2]+=.37*y*y+.28*x
  col=np.broadcast_to([.078,.145,.017],V.shape)
 else:
  col=([.823,.554,.162] if k==4 else [.901,.762,.449] if k==5 else [.854,.672,.37])*(1+q[:,None]*.115)
 return V,f,col
@lru_cache(480)
def anatomy(i,k,ratio,angle):
 v,f,c=tissue(i,k,ratio,angle if k==1 else 0.)
 x,y,z=v.T
 q=noise(x,y,z,40+i if k in (4,5) else i)
 fibre=np.sin(45*y+7*z+4*x+1.45*q+1.2*np.cos(3*x+i))
 detail=np.maximum(.3,1+.27*fibre+.20*np.sin(24*y+9*z+2*q+i)) if k==0 else np.sin(y*3+i)
 extra=np.zeros_like(v)
 if k==0:
  g=np.sin(45*y-7*z+4*x+1.45*q+1.2*np.cos(3*x+i))
  extra[:,0]=g;extra[:,1]=np.maximum(.3,1+.27*g+.20*np.sin(24*y-9*z+2*q+i))
 if k==1:extra=v@yaw(-angle).T@rot((1 if i%3 else -1)*(.72+.61*sin(i*4.17)+.34*sin(i*.87))).T
 if k in (4,5):extra=.175*q[:,None]+.035*np.sin(63*v)
 c=np.broadcast_to(c,v.shape)
 buf=np.column_stack((v,c,q,fibre,detail,np.clip(.33+2.15*c.max(1),.46,1.),extra))
 return np.ascontiguousarray(buf,'d'),f
@lru_cache(128)
def fractures(i):
 rng=np.random.default_rng(i);v,f=unit(5,8)
 base=[];delta=[]
 for q in range(14):
  u=rng.normal(size=3);u/=np.linalg.norm(u);u[2]=abs(u[2])
  base.append(u*.965);delta.append(rng.uniform(.09,.31)*vec(1,.84,.72)*v)
 return np.array(base)[:,None,:],np.array(delta),np.vstack([f+h*len(v) for h in range(14)])
@lru_cache(None)
def crock(j,r,h):
 dish=2<=j<=5;metal=j in [0,1,LAD];board=j==10
 thick=[.009,.009,.013,.013,.013,.013][j] if j<6 else round(HOME[j,2]-(.952 if j in [11,12,16,17,18] else .932),4)
 if j==LAD:
  # 1.2 mm bowl wall around the same conical centre surface as the solver.
  return ring([(.00001,-.0006),(.0292,-.0006),(r+.00035,h-.00050),
    (r+.00060,h),(r+.0003,h+.00052),(r-.00032,h+.00052),
    (.02882,.0006),(.00001,.0006)],[.475,.488,.487],96)
 c=[.061,.055,.051] if j==0 else [.5,.46,.4] if metal else [.76,.661,.565] if dish else [.355,.174,.06] if board else [.72,.749,.73]
 outer=r+.008 if dish else r+.004
 profile=[(.0001,-thick),(.77*r,-thick),(.81*r,-thick),(.825*r,-thick+.003),(.90*r,-thick+.004),(r,-.003),(r+.004,.002),(outer,h-.003),(outer,h-.0008),(outer-.0016,h+.0004),(outer-.003,h),(r,h-.002),(r,.005),(r-.003,.0012),(r-.007,0),(.0001,0)]
 if dish:profile[11:13]=[(outer-.005,h-.002),(r,.005)]
 if dish:
  # Keep the same flat contact datum. Subdivide the old near-degenerate fan.
  profile=profile[:-1]+[(r0,0.) for r0 in np.linspace(r-.007,.00005,22)[1:]]
 v,f,c=ring(profile,c,128 if dish else 88);col=np.broadcast_to(c,v.shape).copy()
 if board:col*=1+.2*np.sin(610*v[:,0]+np.sin(85*v[:,1]))[:,None]
 if dish:col*=1+.053*np.sin(716*v[:,0]+np.cos(94*v[:,1]))[:,None]
 return v,f,col
@lru_cache(32)
def liquid_grid(r):
 u=np.linspace(.0001,1,68);a=np.arange(144)*2*pi/144
 x=np.outer(r*u,np.cos(a));y=np.outer(r*u,np.sin(a))
 return u,x,y,np.broadcast_to(u[:,None],x.shape),.0014*u[:,None]**23,np.repeat(u**4,len(a))

@lru_cache(64)
def repeated_faces(n,m,count):
 unitv,unitf=unit(n,m)
 return (unitf+len(unitv)*np.arange(count,dtype='i')[:,None,None]).reshape(-1,3)

def bubbles(s,j,level):
 r=s.b[j,3]
 k=np.arange(42)
 radii=r*(.51+.45*abs(np.sin(3.72*k)))
 centres=np.column_stack((radii*np.cos(k*2.4),radii*np.sin(k*2.4),np.full(42,level)))
 size=.0007+.0037*(.5+.5*np.sin(24*s.sec+9*k))
 xyz=unit(6,8)[0]*np.column_stack((size,size,.9*size))[:,None,:]+centres[:,None,:]
 return xyz.reshape(-1,3),repeated_faces(6,8,42),[.55,.405,.171]

def stream_mesh(drops):
 n=len(drops)
 data=np.empty((n,9),'d')
 for row,(p,_,m,temp,_) in zip(data,drops):
  row[:3]=p;row[3:8]=m;row[8]=temp
 sphere=unit(7,10)[0]
 v=np.empty((n*len(sphere),8),'f')
 lib.droplets(addr(data),n,addr(sphere),len(sphere),addr(v))
 return v,repeated_faces(7,10,n)

def liquid(s,j):
 b=s.b[j];r=b[3]-.0009;theta=b[5];level=s.fluidlevel(j)
 if not level:return None
 t=s.t;temp=s.temp[j];g=s.liq[j]
 c=[.28,.075,.014]
 if j==1:c=[.55,.51,.276];temp=t.waterT
 elif j==0:
  if t.gravy<=0:c=[.193,.095,.013]
  else:
   c=mix([.51,.153,.024],[.205,.038,.008],np.clip((t.solids/t.gravy-.052)/.045,0,1));temp=t.sauceT
 elif g[4]>0:c=[.216,.042,.008]
 elif g[2]>0:c=[.665,.361,.066]
 elif g[1]>0:c=[.46,.017,.002]
 elif g[3]>0:return None
 else:c=[.63,.385,.059]
 u,x,y,weights,edge,grad=liquid_grid(r)
 z=np.full_like(x,level)
 if j==LAD:
  z=np.minimum(b[4],level+np.tan(theta)*x)
 elif theta>.002:
  slope=np.tan(min(1.525,theta))
  low,high=-r*slope,level
  for _ in range(13):
   mid=(low+high)/2
   if np.average(np.maximum(0,mid+slope*x),weights=weights)>level:high=mid
   else:low=mid
  z=np.clip(mid+slope*x,.00002,b[4])
 amp=min(.002,abs(level)*.33)
 activity=t.bubble if j in (0,1) and temp>94 else 0
 rip=noise(x*6,y*7,x*4+y*2,s.sec*7)+.48*np.cos(x*77+s.sec*5+y*94)
 z+=amp*(.17+min(1.,activity))*(rip+.34*np.sin(200*x+176*y+s.sec*14))+edge
 if j==0 and t.gravy>0:
  # Wet meniscus climbs the exposed perimeter, including near the sliding tool.
  ridge=np.zeros_like(z)
  lib.ridge(addr(s.p),len(s.p),C(level),addr(x),addr(y),addr(ridge),x.size)
  z+=.00185*ridge+.00057*noise(x*19,y*19,z*11,2.)
  rip=rip+.54*ridge+.33*noise(x*21,y*21,z*8,9.)
 v=np.stack([x,y,np.maximum(z,.00001)],-1).reshape(-1,3)
 f=meshgrid(*x.shape)
 if j==LAD:
  floor=s.ladle.floor_at(np.hypot(x,y),b).ravel()+.0006
  f=f[(v[:,2]-floor)[f].max(1)>.0001]
  v[:,2]=np.maximum(v[:,2],floor)
 elif theta>.002:f=f[v[f,2].max(1)>.00008]
 c=np.array(c)*(1+.071*rip.flatten()[:,None])
 tmp=temp+np.clip((s.temp[j]-temp)*.22,-3,3)*grad-.57*rip.flatten()
 return v,f,c,tmp,level


@lru_cache(8)
def bed_grid(j,mass,x0,y0,volume):
 # Quadrature and rim coordinates depend on the deposited liquid moments.
 ns,nw,nt=76,56,192
 arg=np.arange(nt)*2*pi/nt
 dx=x0/max(.0001,mass);dy=y0/max(.0001,mass)
 co=np.cos(arg);si=np.sin(arg)
 spread=np.clip((volume/.000068)**.33,.06,1.3)
 bed=.1005+.0018*np.sin(3*arg+j)+.0010*np.cos(6*arg-j)
 wet=np.minimum(bed-.004,np.maximum(.007,.075*spread+.55*(dx*co+dy*si)
         +.0023*np.sin(5*arg+.7*j)+.0013*np.cos(9*arg+1.1*j)))
 r=np.vstack([np.linspace(np.full(nt,.00001),wet,nw),np.linspace(wet,bed,ns-nw+1)[1:]])
 X=(r*co).ravel();Y=(r*si).ravel()
 def area_weights(x,y,f):
  p=np.stack([x,y],1)[f]
  ux,uy=(p[:,1]-p[:,0]).T;vx,vy=(p[:,2]-p[:,0]).T
  return np.bincount(f.ravel(),np.repeat(abs(ux*vy-uy*vx)/6.,3),minlength=len(x))
 f=np.ascontiguousarray(meshgrid(ns,nt)[:,::-1])
 area=area_weights(X,Y,f)
 surf=np.ascontiguousarray(meshgrid(nw,nt)[:,::-1])
 wet_area=area_weights(X,Y,surf)
 return ns,nw,nt,dx,dy,spread,bed,wet,r,X,Y,f,area,surf,wet_area

@lru_cache(8)
def bed_geometry(j,material,moments,volume):
 # Material coordinates, masses, species and deposited fractions are exact.
 # Temperature and platform displacement are never part of this cache.
 a=np.frombuffer(material,'d').reshape(-1,5)
 ns,nw,nt,dx,dy,spread,bed,wet,r,X,Y,f,area,surf,wet_area=bed_grid(j,*moments,volume)
 weights=[];gravy=crumbmesh=None
 def taper(d):
  u=np.clip(d,0.,1.);return u*u*(3.-2.*u)
 z=np.zeros_like(X);color=z.copy()
 for x,y,mass,kind,fraction in a:
  q=fraction*mass*1.08e-6*np.exp(-.5*((X-x)**2+(Y-y)**2)/.0012)/(2*pi*.0012)
  weights.append(q);z+=q;color+=q*(kind-4)
 weights=np.ascontiguousarray((np.array(weights)/np.maximum(z,1e-14)).T)
 color/=np.maximum(z,1e-14)
 ripple=noise(X*16,Y*16,z*17,14*j)+.29*np.sin(X*1102+Y*966)+.37*np.cos(Y*1264-z*512+X*665)
 # Soft pieces form a shared starch bed with discrete torn edges and ridges.
 rough=noise(X*36,Y*33,z*19,j+2)+.58*noise(X*12,Y*13,z*32,j)
 # Retain the measured portion positions and bound volume, replacing
 # a clipped, discontinuous edge by the natural taper of the mash.
 z*=1+np.minimum(.0034/np.maximum(z,.00001),.19)*(.63*ripple+.85*rough)
 z*=taper((bed-r)/.010).ravel()
 z*=np.sum(a[:,4]*a[:,2])*1.08e-6/max(1.e-14,area@z)
 v=np.stack((X,Y,z),1)
 c=mix([.937,.658,.204],[.965,.838,.563],color)*(.92+.106*ripple[:,None])
 mesh=v,f,c
 film=np.zeros_like(z)
 if volume>0:
  from scipy.ndimage import gaussian_filter
  d=np.hypot(X-dx,Y-dy)
  run=np.exp(-.5*(d/(.035+.040*spread))**2)*np.maximum(.38,1-.16*rough-.12*ripple)
  profile=run*(.37+.72*np.exp(-z/.015))
  film=gaussian_filter(profile.reshape(ns,nt),(.91,1.23),mode=('nearest','wrap')).ravel()
  film*=taper((wet-r)/.008).ravel()
  film*=volume/max(1.e-14,wet_area@film)
  assert abs(wet_area@film-volume)<1e-12
  sauce=v[:nw*nt].copy();sauce[:,2]+=film[:nw*nt]
  col=vec(.187,.039,.008)*np.clip(.90+.14*rough+.10*ripple,.57,1.23)[:,None]
  gravy=sauce,surf,col[:nw*nt]
 rng=np.random.default_rng(j)
 spots=np.flatnonzero(z>.005)
 if len(spots):
  ix=rng.choice(spots,470)
  pepper=ix%17==0
  # Preserve the exact random stream, including skipped draws for pepper.
  unitv,unitf=unit(5,7);n=len(unitv)
  block=3*n+2*(~pepper).astype(int)
  draws=rng.random(block.sum())
  pos=block.cumsum()-block
  size=np.where(pepper,.00055,.00065+.00395*draws[pos])
  crumb=c[ix]*(.84+.21*draws[pos+1,None])
  crumb=mix(crumb,[.235,.063,.017],np.minimum(.88,film[ix]*265))
  crumb[pepper]=char
  jitter=draws[(block.cumsum()-3*n)[:,None]+np.arange(3*n)].reshape(-1,n,3)*.54-.27
  verts=v[ix,None,:]+(unitv*[1,.86,.77]+jitter)*size[:,None,None]
  faces=unitf+n*np.arange(len(ix),dtype='i')[:,None,None]
  crumbmesh=verts.reshape(-1,3),faces.reshape(-1,3),np.repeat(crumb,n,0)
 return weights,mesh,crumbmesh,spots,gravy

def plate(s,j):
 a=s.p[(s.p[:,0]==j)&(s.p[:,29]>.00001)]
 if not len(a):return None
 geometry=bed_geometry(j,a[:,[1,2,10,11,29]].tobytes(),tuple(s.sauced[j]),s.liq[j,4]*1.e-6)
 weights,mesh,crumbmesh,spots,gravy=geometry
 return mesh,weights@a[:,13],crumbmesh,spots,gravy

def liquid_jobs(s,workers):
 # Local meshes use only the just-solved material packet. The platform
 # displacement is applied later in add(), after this tick's PhysX read.
 jobs={j:workers.submit(plate,s,j) for j in range(2,6)
       if np.any((s.p[:,0]==j)&(s.p[:,29]>.00001))}
 jobs.update({j:workers.submit(liquid,s,j) for j in (0,1,19,20,21,23)
         if j<2 or s.liq[j].any() or s.film[j].any()})
 return jobs

silver=[.52,.532,.541];wood=[.42,.186,.055];char=[.028,.020,.019]
class Maker:
 def __init__(self,workers=None):
  self.rigid={};self.last_food={};self.coating={};self.workers=workers;self.topo={}
 def food(self,s,lift,prepare):
  order={}
  if not hasattr(self,'spec'):
   self.spec=[anatomy(i,int(a[11]),round(a[28]/a[27],5),a[9] if a[11]==1 else 0.) for i,a in enumerate(s.p)]
  for i,a in enumerate(s.p):
   if a[29]>=1 and a[20]>0:continue
   g='herb' if s.kind[i] in (6,7,9) else 'tissue'
   # Keep quiet ingredients out of a moving batch's USD dirtiness,
   # and prepare large vertex/normal arrays on separate CPU workers.
   order.setdefault((g,int(s.kind[i])),[]).append(i)
  batches=[];self.outputs={}
  for (name,kind),items in order.items():
   group=name+'_food_'+str(kind)
   key=tuple(items)
   if group not in self.topo or self.topo[group][0]!=key:
    f=[];n=0;offsets=[]
    for i in items:
     a,b=self.spec[i];offsets.append(n);f.append(b+n);n+=len(a)
    self.topo[group]=(key,n,offsets,np.vstack(f))
   _,n,offsets,f=self.topo[group]
   # Each kind keeps its prim and face indices across the wetting transition.
   rows=s.p[items]
   wet=rows[:,21]>.23
   signature=(key,wet.tobytes())
   if group not in self.coating or self.coating[group][0]!=signature:
    dry=.53 if name=='herb' else .345
    rough=np.repeat(np.where(wet,.235,dry).astype('f'),np.diff([*offsets,n]))
    self.coating[group]=signature,rough
   # Deformation reads particle state, the supporting body's pose, and
   # the current load-cell deflection. Only exact matches may reuse vertices.
   supports=np.unique(rows[:,0].astype(int))
   supports=supports[supports>=0]
   signature=(key,rows.tobytes(),s.b[supports,:6].tobytes(),
              s.dz[supports[supports<6]].tobytes(),lift if 1 in supports else 0.)
   prior=self.last_food.get(group)
   if prior and prior[0]==signature:
    self.outputs[group]=prior[1],f
    continue
   v=np.empty((n,8),'f');self.outputs[group]=(v,f)
   self.last_food[group]=(signature,v)
   cmds=[];start=v.ctypes.data
   for i,h in zip(items,offsets):
    rest=self.spec[i][0]
    cmds.append((rest.ctypes.data,start+32*h,i,len(rest)))
   batches.append((n,group,np.array(cmds,'i8')))
  def solve(group,buf):
   lib.deform_many(addr(s.p),addr(s.b),addr(s.dz),C(lift),addr(buf),len(buf))
   if prepare is not None:return prepare(group,*self.outputs[group])
  # Balance by vertex work, and pack each batch as soon as it is ready.
  if self.workers:
   return {g:self.workers.submit(solve,g,buf) for _,g,buf in sorted(batches,reverse=True)}
  for _,g,buf in batches:solve(g,buf)
  return {}
 def build(self,s,prepare=None,packed=None,fluids=None):
  self.groups={}
  b=s.b;t=s.t
  lift=b[DRAIN,2]-HOME[DRAIN,2] if s.basket else 0.
  jobs=self.food(s,lift,prepare)
  if fluids is None and self.workers:fluids=liquid_jobs(s,self.workers)
  def add(g,j,id,thing,temp=None):
   v,f,c=thing[:3]
   if not len(f):return
   if temp is None:temp=thing[3] if len(thing)>3 else 21.
   if j>=0:
    # Lay each fork along the short edge of its place setting.
    if 302<=id<=305:v=turn(v,yaw(pi/2))
    if b[j,5]:v=turn(v,rot(b[j,5]))
    if j==LAD and s.sweep[1] and id==123:v=turn(v,yaw(s.sweep[1]))
    v=v+b[j,:3]
    if j<6 and not (302<=id<=305):v[:,2]+=s.dz[j]
    elif j==LID and t.lid:v[:,2]+=s.dz[0]
    elif j==LAD and s.sweep[0]>=0:v[:,2]+=s.dz[int(s.sweep[0])]
   vals=np.empty((len(v),8),'f')
   vals[:,:3]=v;vals[:,3:6]=c;vals[:,6]=temp;vals[:,7]=id
   vs,fs,num=self.groups.setdefault(g,([],[],[0]))
   vs.append(vals);fs.append(f+num[0]);num[0]+=len(v)
  # Rigid assemblies share pose, grip, load and thermal dependencies.
  # Keep the rest of the china and cutlery untouched when a jug moves.
  hardware={}
  def assembly(tag,func,rows,key):
   if tag not in self.rigid or self.rigid[tag][0]!=key:
    self.groups={}
    func(s,add,rows)
    meshes={g+'_food_'+tag:vf for g,vf in self.finish_groups().items()}
    self.rigid[tag]=key,meshes
   hardware.update(self.rigid[tag][1])
  assembly('place',self.supports,(),b[2:6,:6].tobytes())
  assembly('dishes',self.vessels,range(2,6),(b[2:6,:6].tobytes(),s.dz[2:6].tobytes()))
  assembly('prep',self.vessels,range(6,19),b[6:19,:6].tobytes())
  assembly('pour',self.vessels,range(19,23),b[19:23,:6].tobytes())
  assembly('drain',self.utensils,(DRAIN,),(b[DRAIN,:6].tobytes(),t.pot))
  assembly('tools',self.utensils,(PRESS,),(b[LID:KNIFE+1,:6].tobytes(),b[10,2],s.dz[0] if t.lid else 0.,
           t.glass,t.rim,t.knob,s.jaw if s.hold is not None or s.drive==TONG else .039))
  self.groups={}
  self.vessels(s,add,(0,1,LAD))
  for j in (0,1,19,20,21,LAD,2,3,4,5):
   obj=None
   if j in (0,1,19,20,21,23):
    if fluids is None:obj=liquid(s,j)
    elif j in fluids:obj=fluids[j].result()
   elif 2<=j<=5 and s.liq[j,4]>0 and not np.any(s.p[s.inside(j),29]>0):
    obj=liquid(s,j)
   if obj:
    mat='water' if j in (1,19,21) or (j==0 and t.gravy==0) else 'sauce'
    # A changing set of wetted faces at the lip must not invalidate another vessel.
    add(mat+'_food_level'+str(j),j,200+j,obj)
    if j in [0,1] and (t.sauceT if j==0 else t.waterT)>97 and t.bubble>0:
     add('water_food_foam'+str(j),j,200+j,bubbles(s,j,obj[4]),t.sauceT if j==0 else t.waterT)
  for j in range(2,6):
   obj=plate(s,j) if fluids is None else fluids[j].result() if j in fluids else None
   if obj is None:continue
   mesh,temps,crumbmesh,spots,gravy=obj
   group='tissue_food_bed'+str(j)
   add(group,j,600+j,mesh,temps)
   if gravy:add('sauce_food_film'+str(j),j,200+j,gravy,s.temp[j])
   if crumbmesh:add(group,j,600+j,crumbmesh,float(temps[spots].mean()))
  for group,future in jobs.items():
   result=future.result()
   if packed is not None:packed[group]=result
  color={}
  for g,(v,f) in self.outputs.items():
   for i,h in zip(self.topo[g][0],self.topo[g][2]):color[i]=v[h:h+14,3:6]
  for i in np.flatnonzero(((s.kind==4)|(s.kind==5)) & (s.p[:,29]<1)):
   i=int(i);a=s.p[i];j=int(a[0]);K=s.kind[i]
   if K in (4,5) and a[20]>.01:
    center,offset,faces=fractures(i)
    v=a[1:4]+a[7]*(center+a[20]*offset)
    if j==1:v[:,:,2]+=lift
    add('tissue',j,1000+i,(v.reshape(-1,3),faces,np.repeat(color[i],40,0)),a[13])
   if K in [4,5] and j in [1,2,3,4,5,LAD] and s.liq[j,3]>0:
    u=np.array([(.63*cos(i+q*21),.63*sin(i+q*21),.89) for q in range(3)])
    pos=a[1:4]+a[7]*u
    pepper=unit(4,6)[0]*[.00055,.0006,.00044]+pos[:,None,:]
    add('herb',j,222,(pepper.reshape(-1,3),repeated_faces(4,6,3),char),a[13])
  if s.drops:self.outputs['sauce_food_stream']=stream_mesh(s.drops)
  return self.outputs | hardware | self.finish_groups()
 def vessels(self,s,add,rows):
  b=s.b
  for j in rows:
   r,h=b[j,3:5];P=crock(j,r,h)
   add('iron' if j==0 else 'steel' if j in (1,LAD) else 'wood' if j==10 else 'china',j,100+j,P,21+(s.temp[j]-21)*(1-.35*np.clip(P[0][:,2]/h,0,1)) if j<2 else 21)
   if j in (0,1,21,LAD):
    col=char if j==0 else silver
    for sign in ([1,-1] if j in [0,1] else [-1]):
     if j in (0,1):
      for y in [-.037,.037]:add('steel',j,100+j,tube((sign*r,y,h-.031),(sign*(r+.044),y,h-.017),.007,silver),s.temp[j]*.66+7)
      add('iron' if j==0 else 'steel',j,100+j,tube((sign*(r+.044),-.041,h-.017),(sign*(r+.044),.041,h-.017),.012,col))
     if j==21:
      add('china',j,121,tube((-r,0,h-.014),(-r-.048,0,h-.014),.008,[.65,.75,.77]))
      add('china',j,121,tube((-r-.048,0,h-.014),(-r,0,.018),.007,[.65,.75,.77]))
     if j==LAD:
      add('steel',j,123,tube((-r+.002,0,h-.001),(-r-.115,0,h+.221),.006,silver,.009))
      add('iron',j,123,tube((-r-.112,0,h+.217),(-r-.158,0,h+.302),.014,char))
 def utensils(self,s,add,rows):
  b=s.b;t=s.t
  # Press lattice, slotted drainer, glass lid, withdrawing tong, paddle and cross cutter
  for j in rows:
   r=b[j,3];z=0
   add('steel',j,100+j,ring([(r-.004,z),(r,z),(r,z+.003),(r-.004,z+.003)],silver),t.pot if j==DRAIN else 21)
   pitch=.007 if j==DRAIN else .013
   for y in np.arange(-r+.003,r,pitch):
    xx=np.sqrt(r*r-y*y)
    add('steel',j,100+j,tube((-xx,y,0),(xx,y,0),pitch*.19,silver,m=7),t.pot if j==DRAIN else 21)
   for side in [-1,1]:
    add('steel',j,100+j,tube((r*side,0,0),((0 if j==PRESS else r)*side,0,.139),.0035,silver))
  if DRAIN in rows:return
  add('iron',PRESS,127,tube((0,0,.135),(0,0,.266),.016,char,.019))
  add('glass',LID,124,ring([(.157,0),(.135,.013),(.06,.023),(.005,.025)], [.46,.595,.59]),t.glass)
  add('steel',LID,124,ring([(.153,0),(.16,0),(.16,.006),(.154,.007),(.153,0)],silver),t.rim)
  add('steel',LID,124,tube((0,0,.022),(0,0,.055),.01,silver,.029),t.knob)
  gap=s.jaw if s.hold is not None or s.drive==TONG else .039
  for sign in [-1,1]:
   q=sign*gap*.5
   add('steel',TONG,125,tube((q+sign*.002,0,.019),(sign*.005,-.064,.215),.004,silver,.006))
   add('steel',TONG,125,seed((q+sign*.002,0,.007),(.0029,.013,.017),silver))
  add('iron',TONG,125,tube((0,-.06,.208),(0,-.08,.26),.012,char))
  add('wood',SPOON,126,seed((0,0,.03),(.02,.007,.033),wood))
  add('wood',SPOON,126,tube((0,0,.041),(0,-.088,.286),.007,wood,.011))
  from .cutter import EDGES,edge_z
  for dim,cross,span,extension in EDGES:
   # Full-length wedge edge with a narrow cutting land.
   dz=edge_z(s,extension)-b[KNIFE,2]
   outline=[(-.00013,dz),(.00013,dz),(.00086,dz+.005),(.00094,.049),(-.00094,.049),(-.00086,dz+.005)]
   v=np.array([(x+cross,y,z) for y in [-span,span] for x,z in outline])
   if dim:v=v[:,[1,0,2]]
   add('steel',KNIFE,128,(v,meshgrid(2,len(outline)),silver))
  for i in [-1,1]:add('steel',KNIFE,128,tube((i*.08,0,.045),(0,0,.093),.004,silver))
  add('wood',KNIFE,128,tube((-.071,0,.096),(.071,0,.096),.012,wood))
 def supports(self,s,add,rows):
  # Table forks alongside each bowl, with individual tapered tines
  for j in range(2,6):
   x=.143
   add('steel',j,300+j,tube((x,-.065,-.009),(x,.052,-.009),.0038,silver))
   add('wood',j,300+j,tube((x,-.10,-.0064),(x,-.024,-.0064),.0066,[.348,.079,.024] if j%2==0 else [.857,.75,.548]))
   for off in [-.008,-.0027,.0027,.008]:
    add('steel',j,300+j,tube((x,.045,-.009),(x+off,.058,-.009),.0017,silver))
    add('steel',j,300+j,tube((x+off,.058,-.009),(x+off,.091,-.004),.0015,silver,.00045))
  # Fixed utensil cradles with spent tools clear of the counters
  for j in [TONG,SPOON,PRESS,KNIFE]:
   x,y,z=HOME[j];floor=.952 if x<-.63 else .998 if j==PRESS else .932
   dx=.018 if j in [TONG,SPOON] else .10
   add('steel',-1,91,tube((x+dx,y,floor),(x+dx,y,z+.025),.004,silver))
   add('steel',-1,91,tube((x+dx,y,z+.024),(x,y,z+.024),.0037,silver))
 def finish_groups(self):
  return {g:(np.vstack(v),np.vstack(f).astype('i',copy=False)) for g,(v,f,_) in self.groups.items()}
 def test(self,s):
  if not hasattr(self,'tested'):self.tested=set()
  if s.mark in self.tested:return
  self.tested.add(s.mark)
  groups=self.build(s)
  for g,(v,f) in groups.items():
   assert np.isfinite(v).all() and v.shape[1]==8 and f.max()<len(v) and f.min()>=0,g
  if s.live is None:
   from .sensors import project,view
   z,t,idx=project(groups,*view(s.view))
   assert np.count_nonzero(idx)>100
