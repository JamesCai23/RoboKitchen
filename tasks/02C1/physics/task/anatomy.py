"""Metric anatomy. The same material coordinates feed mechanics, USD and depth tests."""
from dataclasses import dataclass
from pathlib import Path
import json, numpy as np
from numpy import pi,sin,cos
A=np.array
AMOUNTS=json.loads((Path(__file__).resolve().parent/'amounts.json').read_text())
NAMES=list(AMOUNTS)
CH,ON,PE,SA,GA,OI,CJ,RI,TO,ST=range(10)
PAN=A([.24,-.337,.952])
RES=A([-.24,-.337,.955])
PARK=A([-.607,-.431,.891])
RIM=1.015
BOWLS=A([[x,-.88,.905] for x in [-.354,-.118,.118,.354]])
BOARD=.911
CUPS={RI:(.711,-.475,.896,.063),TO:(-.686,-.792,.897,.047),ST:(-.555,-.792,.897,.047),OI:(-.689,-.141,.896,.029),CJ:(-.585,-.141,.896,.029)}
TAU=2*pi
def rot(a,axis=2):
    r=np.eye(3)
    i,j=(axis+1)%3,(axis+2)%3
    r[i,i]=r[j,j]=cos(a)
    r[i,j]=-sin(a); r[j,i]=sin(a)
    return r
from functools import lru_cache
@lru_cache(maxsize=128)
def grid(n,m,wrap=True):
    i=np.arange((n-1)*m)
    if not wrap: i=i[i%m!=m-1]
    j=i-i%m+(i+1)%m
    return np.vstack([np.column_stack([i,j,i+m]),np.column_stack([j,j+m,i+m])]).astype('i')
def loft(rings,wrap=True):
    v=A(rings)
    return v.reshape(-1,3),grid(*v.shape[:2],wrap)
def blobs(c,r,k=9,l=6,angle=0.,rough=0.,seed=3):
    c=np.atleast_2d(c); m=len(c)
    p,t=np.meshgrid(np.linspace(-pi/2+.008,pi/2-.008,l),np.arange(k)*TAU/k,indexing='ij')
    v=np.stack([cos(p)*cos(t),cos(p)*sin(t),sin(p)],2).reshape(1,-1,3)*np.broadcast_to(r,c.shape)[:,None,:]
    if rough:
        v*=np.random.default_rng(seed).uniform(1-rough,1+rough,(*v.shape[:2],1))
    a=np.atleast_1d(angle)[:,None]
    x,y=v[:,:,0].copy(),v[:,:,1].copy()
    v[:,:,0]=x*cos(a)-y*sin(a);v[:,:,1]=x*sin(a)+y*cos(a)
    return (v+c[:,None,:]).reshape(-1,3),(grid(l,k)[None]+np.arange(m)[:,None,None]*k*l).reshape(-1,3).astype('i')
def stack(items):
    v,f,c=[],[],[]; n=0
    for (p,i),color in items:
        v.append(p);f.append(i+n);n+=len(p);c.append(np.broadcast_to(color,p.shape))
    return np.vstack(v),np.vstack(f),np.vstack(c)
def vessel(profile,n=96,squash=1.):
    r,z=np.asarray(profile).T
    t=np.arange(n)*TAU/n
    v=np.empty((len(r),n,3))
    v[:,:,0]=r[:,None]*cos(t);v[:,:,1]=r[:,None]*sin(t)*squash;v[:,:,2]=z[:,None]
    return v.reshape(-1,3),grid(len(r),n)
BREAST_N=37
BREAST_H=29
def solid(uv,fn,color,layers=10):
    # two skins and four ruled interfaces, evaluated in unsplit parent coordinates
    x,y=uv
    b,t=fn(x,y)
    shell=[]
    for a in (b[::-1],t):
        v,f=loft(a,False);shell.append(((v,f),color(*v.T,False)))
    for a,d in ((b[0],t[0]),(b[-1,::-1],t[-1,::-1]),(b[::-1,0],t[::-1,0]),(b[:,-1],t[:,-1])):
        v,f=loft(np.linspace(a,d,layers),False);shell.append(((v,f),color(*v.T,True)))
    return stack(shell)
@dataclass
class Body:
    lot:int
    parent:str
    home:np.ndarray
    mesh:tuple
    weight:float
    portion:int
    tilt:float=0.
    yaw:float=0.
    waste:bool=False
    mass:float=0.
def build():
    rng=np.random.default_rng(221)
    pieces=[]; cuts=[]
    def add(lot,name,base,mesh,w,q,tilt=0.,yaw=0.,waste=False):
        v,f,c=mesh
        o=(v.max(0)+v.min(0))*.5;o[2]=v[:,2].min()
        pieces.append(Body(lot,name,A(base)+o,((v-o).astype('f'),f.astype('i'),np.clip(c,.001,1).astype('f')),w,int(q),tilt,yaw,waste))
    def cut(name,xy,h,angle,length,tough):
        cuts.append((name,A([*xy,BOARD]),h,angle,length,tough))
    # Lobed peeled onion. Transverse growth rings continue onto the lateral cuts.
    base=A([.504,-.11,BOARD])
    def bulb(x,y):
        r=np.sqrt(x*x+y*y); a=np.arctan2(y,x)

        s=np.maximum(0,1-(r/.0345)**2)**.55
        z=.063*s*(1+.022*cos(8*a))
        return np.stack([x,y,.002*(1-s)],2),np.stack([x,y,z+.002+.004*np.exp(-r*r/.00004)],2)
    def layer(x,y,z,face):
        a=np.hypot(x,y)+.28*(z-.029)**2/.034
        return (.87+.09*sin(1560*a)+.03*cos(x*900+y*70))[:,None]*[.92,.91,.67]
    edges=np.linspace(-.0344,.0344,8)
    for i,x in enumerate(edges[:-1]):
        for j,y in enumerate(edges[:-1]):
            if np.hypot(x+.005,y+.005)>.034:continue
            def clipped(a,b):
                k=np.minimum(1.,.03448/np.maximum(np.hypot(a,b),1e-8))
                lo,hi=bulb(a*k,b*k)
                return lo+(hi-lo)*band/5.,lo+(hi-lo)*(band+1)/5.
            for band in range(5):
                mesh=solid(np.meshgrid(np.linspace(x,edges[i+1],5),np.linspace(y,edges[j+1],5)),clipped,layer)
                X,Y,Z=mesh[0].copy().T
                ring=1560*(np.hypot(X,Y)+.28*(Z-.029)**2/.034)
                mesh[0][:,0]+=.00019*sin(ring+49*Y)
                mesh[0][:,1]+=.00016*cos(ring+41*X)
                mesh[0][:,2]+=.00027*sin(ring)*np.clip(Z/.004,0,1)
                add(ON,'onion',base,mesh,np.ptp(mesh[0][:,2]),(i+2*j+band)%4)
                pieces[-1].cell=(i,j)
    for x in edges[1:-1]:
        for a in [0,pi/2]: cut('onion',base[:2]+x*A([cos(a),sin(a)]),.071,a,.084,6)
    # Pepper pericarp, hollow locules, crown, seed mass and calyx.
    base=A([.627,-.123,BOARD])
    def wall(a,u):
        l=cos(4*a+.57*u+.12*sin(5*u))
        r=(.039+.0038*l+.0015*sin(3*a+2*u))*(.82+.21*sin(pi*u*.82)-.52*np.exp(-u*28)-.53*np.exp((u-1)*24))
        z=u*(.091+.005*l)+.0018*(1-l)
        def side(r,z):return np.stack([r*cos(a)+.006*u*u,r*sin(a),z],2)
        return side(r-.0057-.0012*(1-l),z*.956+.0024),side(r,z)
    def flesh(x,y,z,face):
        a=np.arctan2(y,x); gloss=1+.09*sin(8*a+127*z)+.05*cos(20*a-z*23)
        return gloss[:,None]*([.91,.155,.036] if face else [.69,.012,.005])
    for i in range(24):
        a=TAU*i/24
        mesh=solid(np.meshgrid(np.linspace(a,a+TAU/24,7),np.linspace(0,1,26)),wall,flesh)
        v,f,c=mesh;c[:182]=[.92,.106,.026]
        add(PE,'pepper',base,mesh,1+.16*cos(4*a),i%4,pi/2,a+pi/24)
        cut('pepper',base[:2]+A([cos(a),sin(a)])*.026,.102,a-pi/2,.045,4.6)
    seeds=rng.normal([.005,0,.066],[.009,.008,.009],(38,3))
    add(PE,'pepper',base,stack([(blobs([[.005,0,.071],[.006,0,.091],[.009,.001,.105]],[[.016,.015,.018],[.014,.014,.006],[.005,.006,.016]],16,10,rough=.09),np.repeat([[.88,.67,.38],[.092,.21,.013],[.15,.25,.026]],160,0)),(blobs([[.004,0,.032]],[[.011,.012,.032]],11,10,rough=.08),[.93,.69,.43]),(blobs(seeds,[.002,.001,.002],6,4),[.92,.76,.4])]),3.2,-1,waste=True)
    # Cured sausage. Paired increasing-radius cap samples see the same inclusions.
    base=A([.541,-.251,BOARD+.01411])
    edges=np.linspace(-.072,.072,17); edges[1:-1]+=rng.uniform(-.0014,.0014,15)
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        t=np.arange(38)*TAU/38
        rr=np.r_[np.linspace(0,1,12),np.ones(5),np.linspace(1,0,12)][:,None]
        x=np.r_[np.full(12,a),np.linspace(a+(b-a)/6,b-(b-a)/6,5),np.full(12,b)][:,None]+0*t
        r=rr*.013*(1+.048*cos(5*t+49*x)+.024*sin(9*t-220*x)+.026*cos(303*x+3*t))
        v,f=loft(np.stack([x,r*cos(t)+.003*sin(31*x),r*sin(t)],2))
        x,y,z=v.T
        mar=sin(930*y+200*x+sin(431*z))+cos(1490*z-133*x)+.8*sin(1730*y+891*z+220*x)+.53*cos(2900*z-1100*y+400*x)
        # Irregular cut relief through fat lobules, continuous across both new faces.
        v[:,0]+=.00048*np.clip(1-(y*y+z*z)/.013**2,0,1)*np.tanh(mar)
        fat=np.clip((mar-1.04)*1.9,0,1)[:,None]
        c=([.44,.041,.014]*(1+.23*mar[:,None]))*(1-fat)+fat*[.96,.67,.41]
        c[456:646]=[.28,.014,.006]*(1+.16*mar[456:646,None])
        add(SA,'chorizo',base,(v,f,c),b-a,i%4,-pi/2)
        if i: cut('chorizo',base[:2]+[a,0],.03,0,.053,10.8)
    for i in range(2):
        xy=A([.679+i*.046,-.24])
        v,f=blobs([[0,0,.009]],[.014,.01,.009],16,12,rough=.065)
        v[:,1]+=.004*(v[:,0]/.014)**2
        add(GA,'garlic'+str(i),[*xy,BOARD],(v,f,np.broadcast_to([.87,.74,.46],v.shape)),1,i)
        cut('garlic'+str(i),xy,.021,0,.041,17)
    for k in range(2):
        base=A([.535,-.405-.119*k,BOARD])
        L=.084-.004*k
        def muscle(u,v):
            width=(.043-.012*u)*np.maximum(.002,1-u*u)**.53
            y=v*width+.007*sin(2.3*u+k)*v*v+.0032*u+.003*k*(1-u*u)
            x=L*u
            h=.039*(1-.32*u)*np.maximum(.001,(1-u*u)*(1-v*v))**.52
            z=(1+.086*sin(37*y+3.05*u+k)+.039*cos(4*v+3*u-2*k))*h
            b=.002*(u*u+v*v)
            return np.stack([x,y,b],2),np.stack([x,y,b+z+.0003],2)
        def tissue(x,y,z,face):
            return np.zeros((len(x),3))
        name='breast'+str(k)
        e=np.array([-1,-.68,-.36,-.018,.39,1.])+[0,.03*k,-.02*k,.03*k,-.017*k,0]
        cut(name,base[:2],.052,pi/2,.176,11.)
        for i,(a,b) in enumerate(zip(e,e[1:])):
            for j in range(2):
                from tissue import raw
                mesh=solid(np.meshgrid(np.linspace(a,b,BREAST_N),np.linspace(j-1,j,BREAST_N)),muscle,tissue,BREAST_H)
                fields=raw(mesh,k,BREAST_N)
                v,f,c=mesh
                vol=np.abs(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum())/6
                add(CH,name,base,mesh,max(vol,1e-6),(2*i+j+2*k)%4)
                pieces[-1].fields=fields
            if i:cut(name,base[:2]+[a*L,0],.055,0,.103,12.5)
    # 10,080 separate kernels in 96 transport cells; varied axis, length, husk groove and attitude.
    for lot,n in ((RI,96),(TO,48),(ST,48),(OI,16),(CJ,16)):
        x,y,z,r=CUPS[lot]
        for i in range(n):
            b=2.399963*i;rho=r*.79*np.sqrt(((i%24)+.5)/min(n,24))
            if lot==RI:
                c=rng.uniform(-1,1,(105,3))*[.009,.009,.0066]
                v,f=blobs(c,rng.uniform(.87,1.14,(105,1))*[.00355,.00108,.00096],6,5,rng.uniform(-pi,pi,105),rough=.046,seed=i)
                v[:,2]+=.00016*sin(730*v[:,0]+319*v[:,1])
                color=rng.uniform(.78,1,(105,1))*[.98,.91,.72]
                mesh=(v,f,np.repeat(color,30,0))
                h=(i//24)*.015
            elif lot==CJ:
                v,f=blobs(rng.uniform(-1,1,(42,3))*[.005,.005,.002],[.0012,.00082,.00061],5,4,rng.uniform(0,pi,42),.24,i)
                mesh=(v,f,np.repeat(rng.uniform(.32,1,(42,1))*[.58,.106,.018],20,0));h=0.
            else:
                rad={TO:[.012,.011,.013],ST:[.009,.009,.01],OI:[.004,.004,.006]}[lot]
                v,f=blobs([[0,0,0]],rad,13,9,b,.17 if lot==TO else .025,i)
                mesh=(v,f,rng.uniform(.72,1,(len(v),1))*{TO:[.67,.041,.011],ST:[.51,.22,.042],OI:[.52,.39,.041]}[lot])
                h=i//24*.026
            add(lot,NAMES[lot],A([x+rho*cos(b),y+rho*sin(b),z+h])- [0,0,mesh[0][:,2].min()],mesh,1,i%4)
    for p in pieces:
        k=int(p.parent[-1]) if p.lot in (CH,GA) else 0
        p.mass=AMOUNTS[NAMES[p.lot]][2][k]*p.weight/sum(a.weight for a in pieces if a.parent==p.parent)
    return pieces,cuts
