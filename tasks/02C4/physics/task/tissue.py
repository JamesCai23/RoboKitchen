"""Cut surfaces share a material-coordinate seed field and transverse kerf."""
import numpy as np
from scipy.spatial.transform import Rotation

def courgette(i,side):
    angle=np.linspace(0,np.pi,45)+np.pi*side
    def radius(x,a):
        return .01945*(.985+.044*np.cos(47*x+.55)+.014*np.sin(73*x))*(1+.024*np.cos(7*a+12*x)+.009*np.sin(17*a-11*x))
    def flesh(x,y,z):
        # Same longitudinal seed pockets on either side of the blade.
        ang=np.arctan2(z,y);r=np.hypot(y,z);u=r/radius(x,ang)
        core=np.clip((.72-u)*6,0,1)
        cavity=np.zeros_like(u)
        for q in range(6):
            t=np.pi*q/3+.04*np.sin(48*x)+.035
            a=.0076+.0015*np.sin(160*x+q)
            dist=((x+.0034*q+.0045)%.009)-.0045
            shape=((y-a*np.cos(t))/.0018)**2+((z-a*np.sin(t))/.00145)**2+(dist/.0036)**2
            cavity+=np.exp(-shape*1.9)
        streak=np.cos(1600*r+3*np.sin(6*ang)+82*x)*.021+np.sin(95*x+8*ang)*.023
        col=np.array([.74,.83,.44])+(streak[...,None]+core[...,None]*[.03,-.015,.031])
        col-=np.exp(-((cavity-.32)/.18)**2)[...,None]*[.17,.135,.10]
        col+=cavity[...,None]*[.19,.14,.20]
        col-=np.clip((u-.74)*3.2,0,1)[...,None]*[.25,.10,.19]
        col=np.where((u>.978)[...,None],[.063,.21,.021],col)
        return col,.00036*cavity+.000042*streak
    xs=np.linspace((i-5)*.01,(i-4)*.01,12)
    V=[];C=[];F=[]
    def patch(x,y,z,c,flip=False):
        offset=len(V)
        v=np.stack([x-xs.mean(),y,z],-1)
        a=np.arange(x.size).reshape(x.shape)+offset
        b=a[:-1,:-1];n=x.shape[1]
        tri=np.stack([b,b+1,b+n,b+1,b+n+1,b+n],-1).reshape(-1,3)
        F.extend(tri[:,::-1] if flip else tri)
        V.extend(v.reshape(-1,3));C.extend(c.reshape(-1,3))
    x,a=np.meshgrid(xs,angle,indexing='ij')
    r=radius(x,a)
    stripe=.64+.28*np.cos(8*a+np.sin(52*x))**8+.11*np.sin(17*a-6*x)+.046*np.cos(95*a+285*x)
    patch(x,r*np.cos(a),r*np.sin(a),stripe[...,None]*[.042,.178,.019],True)
    for j,x0 in enumerate(xs[::len(xs)-1]):
        u,a=np.meshgrid(np.r_[.00001,np.linspace(.07,.92,14),.965,.984,1.],angle,indexing='ij')
        r=u*radius(x0,a);y=r*np.cos(a);z=r*np.sin(a)
        c,h=flesh(x0,y,z)
        patch(x0+h*(1-u),y,z,c,j==1)
    x,u=np.meshgrid(xs,np.linspace(-1.,1.,39),indexing='ij')
    y=u*radius(x,np.where(u>0,0,np.pi))
    c,h=flesh(x,y,np.zeros_like(x))
    patch(x,y,h*(1-u*u),c,side==1)
    return np.array(V),np.array(F),np.array(C)

def granule(rng,grams):
    # Three to six compressed, meandering extrusions. Their surfaces merge
    # at the contact ridges. Fat follows the extrusion instead of a sphere.
    from shapes import rings
    v=[];c=[];f=[]
    count=int(rng.integers(3,7))
    for j in range(count):
        t=np.linspace(-1.51,1.51,19)[:,None];a=np.arange(14)[None,:]*2*np.pi/14
        p=rng.uniform(-np.pi,np.pi,5)
        x=np.sin(t)*rng.uniform(.60,1.16)+.18*np.cos(p[0])
        phi=2*np.pi*j/count+.35*x+.29*np.sin(3*x+p[1])
        rib=np.cos(3*a+4*x+p[0])+.48*np.sin(8*x-5*a+p[4])
        fold=np.sin(13*x+p[1]+.56*np.sin(3*a+p[3]))
        fleck=np.cos(7*a+17*x+p[2])*np.sin(5*a-10*x+p[4])
        r=np.cos(t)**.50*(.46 if count<5 else .365)*(1+.18*rib+.17*fold+.075*fleck)
        y=.395*np.cos(phi)+r*np.cos(a)+.16*np.sin(4*x+p[2])
        z=.395*np.sin(phi)+r*np.sin(a)+.13*np.sin(5*x+p[3])
        fat=np.clip(np.cos(2*a+p[2]+4*x)*np.cos(6*x+p[1]),0,1)**4
        col=(.82+.14*rib[...,None]+.145*fold[...,None]+.12*fleck[...,None])*[.46,.055,.042]+fat[...,None]*[.35,.46,.37]
        w,tri,h=rings(np.stack([np.broadcast_to(x,r.shape),y,z],-1),col)
        f.extend(tri+len(v));v.extend(w);c.extend(h)
    v=np.asarray(v);f=np.asarray(f);v-=v.mean(0)
    volume=abs(np.sum(v[f[:,0]]*np.cross(v[f[:,1]],v[f[:,2]]))/6)
    v*=((grams*1e-6/1.045)/volume)**(1/3)
    return v@Rotation.random(random_state=rng).as_matrix(),f,np.array(c)

def shaving(i,grams):
    """Ragged, curling grated cheese. Volume-scaled to the issued mass."""
    from shapes import rings
    rng=np.random.default_rng(3107+i)
    t=np.linspace(-1.,1.,12)[:,None]
    theta=np.arange(12)*np.pi/6
    phase=rng.uniform(-3.,3.,3)
    x=t*rng.uniform(.9,1.2)+.045*np.sin(4*theta+phase[0]+3*t)
    w=(.55+.45*(1.-abs(t))**.42)*(1+.14*np.sin(8*t+phase[1]))
    y=rng.uniform(.29,.44)*w*np.cos(theta)+.12*np.sin(3*t+phase[2])
    z=.13*w*np.sin(theta)+.19*t*t+.20*y*np.sin(2*t+phase[0])+.025*np.cos(5*theta+4*t)
    c=np.array([.99,.88,.61])*rng.uniform(.83,1.12,x.shape)[...,None]
    v,f,c=rings(np.stack([x,y,z],-1),c)
    v-=v.mean(0)
    volume=abs((v[f[:,0]]*np.cross(v[f[:,1]],v[f[:,2]])).sum()/6)
    v*=(grams*1e-6/(volume*1.14))**(1/3)
    return v,f,c
