from .model import *
from functools import lru_cache
@lru_cache(None)
def grid(n,m):
 i,j=np.meshgrid(np.arange(n-1),np.arange(m),indexing='ij')
 a=i*m+j;c=i*m+(j+1)%m
 return np.stack([c,a+m,a,c,c+m,a+m],axis=-1).reshape(-1,3).astype('i')
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1).reshape(-1,3)
def sp(x,n):return np.sign(x)*abs(x)**n
def lathe(profile,m=56):
 r,h=np.array(profile).T;r=r[:,None];a=2*pi*np.arange(m)/m
 return xyz(r*np.cos(a),r*np.sin(a),h[:,None]),grid(len(r),m)
def ring(R,z,r,m=64,n=10):
 t=np.linspace(-pi/2,pi*1.5,n)
 return lathe(list(zip(R+r*np.cos(t),z+r*np.sin(t))),m)
def tube(centers,width,n=12):
 p=np.asarray(centers,float);d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]
 a=np.cross(d,[.02,1.,.003]) if np.max(abs(d[:,1]))<.9 else np.cross(d,[.01,.02,1])
 a/=np.linalg.norm(a,axis=1)[:,None];b=np.cross(d,a)
 t=2*pi*np.arange(n)/n
 v=p[:,None,:]+np.asarray(width).reshape(-1,1,1)*(a[:,None,:]*np.cos(t)[:,None]+b[:,None,:]*np.sin(t)[:,None])
 return v.reshape(-1,3),grid(len(p),n)
def oval(n,m,a=1,h=1):
 t=np.linspace(-pi/2,pi/2,n)[:,None];p=np.linspace(0,2*pi,m,endpoint=False)
 return xyz(sp(np.cos(t),h)*sp(np.cos(p),a),sp(np.cos(t),h)*sp(np.sin(p),a),sp(np.sin(t),h)),grid(n,m)
def color(v,c):return np.broadcast_to(np.asarray(c),v.shape).copy()
def joined(group):
 if not group:return np.empty((0,8),'f'),np.empty((0,3),'i')
 n=0;idx=[];a=[]
 for data,faces in group:
  a.append(data);idx.append(faces+n);n+=len(data)
 return np.ascontiguousarray(np.concatenate(a),'f'),np.ascontiguousarray(np.concatenate(idx),'i')
def pack(v,f,c,t,k):
 out=np.empty((len(v),8),'f')
 out[:,:3]=v;out[:,3:6]=c;out[:,6]=t;out[:,7]=k
 return out,f
def transform(v,p,angle):
 c,s=np.cos(angle),np.sin(angle)
 return xyz(v[:,0]*c+v[:,2]*s,v[:,1],v[:,2]*c-v[:,0]*s)+p
def combine(a,b,f):return np.array(a)+(np.array(b)-np.array(a))*np.asarray(f)[...,None]
def clip(f):return np.clip(f,0,1)

class Anatomy:
 def __init__(self,m):
  rng=np.random.default_rng(90904);data=[];attr=[]
  for i,row in enumerate(m.q):
   k=int(row[7]);ph=rng.random()*6.28
   def add(v,f,c,done,region=0,fold=0):
    n=len(v)
    if 3<=k<=5:
     # Preserve r78's random stream for the subsequent pieces. Fine tissue
     # variation follows each fillet's own material coordinates.
     rng.random((8*flakes+1)*52)
     noise=grain.uniform(.966,1.033,(n,1))
    else:noise=rng.uniform(.89,1.085,(n,1))
    noise*=.82+.18*row[22]
    data.append(pack(v,f,noise*c,0,1000+i*8+region))
    attr.append(np.column_stack((noise*done,np.full(n,i),np.broadcast_to(fold,n))))
   if k in (0,1):
    v,f=oval(11,20,.7,.58);x,y,z=v.T
    v=xyz(x*(1.08+.08*y),y*(.82+.1*x)+.26*x*x,z*(.94+.06*y))
    if k==0:
     ridge=.08*np.sin(14*y+4*x*x+ph)
     v[:,2]+=ridge*.55
     add(v,f,combine([.73,.63,.39],[.97,.92,.75],.55+ridge*4),combine([.43,.234,.085],[.83,.695,.43],.69+ridge*2))
    else:
     band=clip(.95+np.sin(4.5*y+ph+.62*np.sin(2.7*x+ph))*1.6)
     v[:,2]+=.06*band
     add(v,f,combine([.52,.068,.085],[.94,.706,.535],band),combine([.285,.067,.029],[.708,.354,.176],band),(band>.5).astype(int),band)
   if k==2:
    n=27;l=44;t=np.linspace(-pi/2,.0,17);a=np.arange(l)*2*pi/l
    rr=np.r_[np.cos(t),np.linspace(.985,.001,10)][:,None]
    zz=np.r_[1+2*np.sin(t),np.ones(10)][:,None]
    x=rr*np.cos(a);y=rr*np.sin(a)
    wav=.023*np.sin(5*a+ph)+.045*np.sin(3*a+.5*ph)
    v=xyz(x*(1.04+wav),y*(.93+wav),zz+.035*np.sin(3*x+2*y))
    cut=(np.arange(len(v))>=l*17);tuber=rng.uniform(.8,1.05)
    speck=rng.random(len(v));eyes=.40*(speck>.965)
    v[:,2]+=np.where(cut,.012*np.sin(8*v[:,0]),-.02*speck)
    skin=combine([.62,.331,.106],[.244,.103,.024],eyes+.22*np.sin(16*v[:,0]+ph))
    flesh=combine([.76,.544,.211],[1.,.818,.477],.6+.31*np.sin(9*v[:,1]+ph))
    if i%3==0:v[:,1:]*=-1
    add(v,grid(n,l),tuber*np.where(cut[:,None],flesh,skin),np.where(cut[:,None],flesh*[1,.95,.77],skin*[.9,.86,.74]),cut.astype(int))
   if 3<=k<=5:
    # A connected fillet cross section along an irregular fan of myotomes.
    # Sample each myoseptum explicitly so its crease continues down the sides.
    grain=np.random.default_rng(780900+i)
    flakes=int(rng.integers(4,8))
    knots=np.r_[0,rng.uniform(.63,1.31,flakes).cumsum()]
    knots=2*knots/knots[-1]-1
    t=np.array([0,.04,.085,.135,.21,.31,.43,.54,.65,.75,.83,.90,.954])
    u=np.r_[((1-t)*knots[:-1,None]+t*knots[1:,None]).ravel(),1][:,None]
    ang=2*pi*np.arange(144)/144
    w=sp(np.cos(ang),rng.uniform(.52,.87))
    h=sp(np.sin(ang),rng.uniform(.46,.76))
    cap=clip((1-abs(u))/(.15+.085*u*grain.uniform(-1,1)))**grain.uniform(.26,.52)
    # Rounded end cuts, a torn high edge and a thinner belly on one side
    profile=.87+.105*np.sin(4*u+ph)+rng.uniform(-.14,.14)*u
    y=w*cap*profile
    z=h*cap*(.90+.135*y+.083*np.sin(6*u+ph))
    # Fascia runs through the section. Only short arcs open into visible
    # fissures, where adhesion varies along and between muscle sheets.
    seam=np.zeros_like(y);split=np.zeros_like(y);blush=np.zeros_like(y)
    for j,center in enumerate(knots[1:-1],1):
     width=grain.uniform(.08,.23)*min(center-knots[j-1],knots[j+1]-center)
     a0=grain.uniform(-pi,pi)
     arc=np.exp((np.cos(ang-a0+.24*np.sin(6*y+ph))-1)*grain.uniform(1.,4.2))
     fascia=np.exp(-((u-center)/width)**2)*cap
     seam+=fascia*(.36+.55*arc)
     split+=fascia*arc*grain.uniform(.18,1.)**1.4
     blush+=np.exp(-((u-center+.05*y)/.22)**2)*grain.uniform(-.09,.08)
    # Bundles fan from the belly across the flake. Continue the same field
    # around both cut ends. Vary depth and spacing, with short torn fibres
    # at the separating membranes. Distances here are in fillet radii.
    axis=y+grain.uniform(-.31,.28)*z+grain.uniform(-.23,.24)*u
    arc=axis+.046*np.sin(5*z+ph+2*u)+.041*np.sin(6*axis-2*u+ph)+.082*u*z
    phase=grain.uniform(41.,55.)*arc+ph+.55*np.sin(13*axis+ph+3*z)
    width=.55+.27*np.sin(9*axis+3*z+ph)+.13*np.sin(15*u+ph+5*axis)
    groove=np.exp(-(1-np.cos(phase))*(2.5+2*width))*width
    strand=(.5+.5*np.sin(phase-.34))**2*(.74+.26*np.sin(16*arc+4*u+ph))
    torn=split*(.5+.5*np.sin(phase+.8*z+ph))
    ridge=(.015*strand-.029*groove-.033*torn-.016*split)*cap
    bevel=(grain.uniform(-.24,.26)*y+grain.uniform(-.21,.21)*z+
           grain.uniform(.07,.25)*(abs(y+grain.uniform(-.4,.4))-.4))*cap
    x=grain.uniform(1.02,1.16)*u+bevel+.026*np.sin(5*y+ph+u*4)*cap
    x+=.024*torn*np.sin(6*y+ph)
    y=y*(1+ridge)+grain.uniform(-.14,.14)*(u**2-.35)
    z=z*(1+ridge)+grain.uniform(-.13,.13)*u+.026*np.sin(8*y+ph)*cap
    v=xyz(x,y,z);f=grid(len(u),len(ang))
    raw=[[.84,.145,.061],[.62,.461,.36],[.85,.40,.054]][k-3]
    done=[[.956,.377,.226],[.966,.837,.684],[.947,.611,.192]][k-3]
    stripe=clip(.024+1.14*seam+.094*strand).ravel()
    a=combine(raw,[.99,.811,.674],stripe)*(.99-.15*groove+.04*strand).reshape(-1,1)
    if k==5:a*=.78+.22*clip(v[:,2:3]+.45)
    color_done=combine(done,[1.,.933,.814],clip(.83*stripe+.05+.075*v[:,2]+blush.ravel()))
    if k==5:color_done*=combine([.76,.61,.46],[1.,1.,1.],clip(.65+.46*v[:,2]+.24*v[:,0]))
    color_done*=(.965-.23*groove+.108*strand-.16*torn+blush).reshape(-1,1)
    add(v,f,a,color_done,(seam.ravel()>.28).astype(int),split.ravel())
   if k in (6,8):
    n,l=47,16;th=np.linspace(-2.26,2.46,n) if k==6 else np.linspace(-pi,pi,n)
    rr=.73+.034*np.sin(3*th+ph);u=np.linspace(0,1,n)
    seg=(.59-.28*u)*(1-.20*np.cos(12*pi*u)**8) if k==6 else .225+.017*np.cos(5*th+ph)
    if k==6:seg*=clip(np.sin(pi*u)*7)**.42
    path=np.stack((rr*np.cos(th),rr*np.sin(th),.11*np.sin(2*th+ph)),1)
    v,f=tube(path,seg,l);v[:,2]*=1.5 if k==6 else 2.7
    blush=clip(np.repeat(.45+.32*np.sin(12*pi*u+ph),l)+v[:,2]*.34)
    c=combine([.97,.78,.60],[.94,.229,.082],blush) if k==6 else combine([.952,.815,.643],[.755,.549,.435],.19+blush*.30)
    add(v,f,c,c*[.90,.82,.72],1)
   if k==7:
    v,f=oval(23,36,.9,.84);x,y,z=v.T;lip=clip((abs(y)+x*.22-.54)*3.9)
    v=xyz(x*1.13,y*(.70+.20*x)+.15*x*x,z*(.86-.26*x)+.09*np.sin(7*x+ph))
    c=combine([.89,.362,.066],[.09,.048,.027],lip)
    add(v,f,c,c*[.92,.85,.82],2)
   if k==9:
    # A small cut parsley sprig, branching midribs and lobed leaf margins.
    for l in range(int(rng.integers(3,6))):
     angle=ph+l*2.40+rng.uniform(-.32,.32)
     length=rng.uniform(.62,1.21);breadth=rng.uniform(.25,.48)
     u=np.linspace(0,1,22)[:,None];w=np.array([-1,-.72,-.37,-.08,0,.08,.37,.72,1])
     blade=np.sin(pi*u)**.61*(.64+.58*u)
     notch=np.maximum(0,np.cos(6*pi*u+.7*w+ph))**5
     y=w*breadth*blade*(1-.52*notch)+.07*np.sin(u*3.9+angle)*u
     x=u*length-.18*abs(w)*blade+.12*blade*w*w*np.sin(6*pi*u+ph)
     z=.385*np.sin(4*u+angle)+.24*abs(w)*blade+.28*w*np.sin(5*u+ph)+l*.09-.24
     z+=.048*(w==0)+.13*notch*abs(w)
     v=xyz(x*cos(angle)-y*sin(angle),x*sin(angle)+y*cos(angle),z)
     c=combine([.009,.055,.004],[.105,.346,.018],clip(.12+.43*u+.23*w+.24*(w==0)+.15*notch).ravel())
     add(v,grid(len(u),len(w)),c,c*.79,l)
  self.mesh,self.f=joined(data);aa=np.concatenate(attr);self.c=aa[:,:3].copy();self.i=aa[:,3].astype(int);self.fold=aa[:,4].copy()
  # The contact kernel receives this same contiguous material-space mesh.
  self.profile=np.ascontiguousarray(np.column_stack((self.mesh[:,:3],self.fold)),dtype='d')
  self.starts=np.searchsorted(self.i,np.arange(len(m.q)+1)).astype('i')
 def snapshot(self,m):
  out=self.mesh.copy();v=self.mesh[:,:3];idx=self.i;q=m.q;g=q[:,14]
  co=np.cos(q[:,11])[idx];si=np.sin(q[:,11])[idx];k=m.k
  damage=q[:,16];loss=q[:,25]/q[:,20];scale=1-loss*.33-.06*damage
  x=v[:,0]*(scale*q[:,8])[idx];y=v[:,1]*(scale*q[:,8])[idx]
  x+=(np.where(k==6,.23,0)*damage)[idx]*y
  f=(((k>=3)&(k<=5))*g)[idx]*self.fold
  z=v[:,2]*(q[:,9]*scale)[idx]*(1-.048*f)
  z+=np.where(k[idx]==1,q[idx,9]*g[idx]*(.18*np.sin(v[:,0]*4)+.14*self.fold),0)
  # Pitch is a material DOF. The kernel carries it through release and entry.
  ang=q[:,30]
  out[:,:3]=transform(xyz(x*co-y*si,x*si+y*co,z),q[idx,:3],ang[idx])
  blend=clip(.52+.45*v[:,2])
  temp=q[idx,12]*blend+q[idx,23]*(1-blend)
  out[:,6]=temp
  setting=clip(g[idx]+.002*(temp-q[idx,13])*g[idx])
  coat=(q[:,17]*((q[:,6]<=5)&((q[:,6]>=0)|((k>=3)&(k<=5)))))[idx]
  out[:,3:6]=clip(combine(self.mesh[:,3:6],self.c,setting)*(1-.105*coat[:,None]))
  return out,self.f
