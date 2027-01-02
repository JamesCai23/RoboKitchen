"""Persistent softened inclusions in a viscous filling, coordinates local to pie.
The particle mass is part of the filling inventory. Only free liquor is drained.
"""
import numpy as np
from functools import lru_cache
from .service import tear

@lru_cache(None)
def packing(i):
    from scipy.spatial import cKDTree
    rng=np.random.default_rng(62027+i*71)
    n=137
    angle=rng.uniform(0,np.pi*2,n)
    rad=.021*np.sqrt(rng.random(n))
    kind=rng.choice(5,n,p=[.52,.13,.19,.13,.03])
    size=rng.uniform([.00167,.00180,.00138],[.00362,.00325,.00274],(n,3))
    size[kind==4]*=[1.18,.4,.54]
    pos=np.stack((rad*np.cos(angle),rad*np.sin(angle),rng.uniform(.002,.011,n)),axis=-1)
    # Pack from a loose draw, limiting initial strain between neighbouring fruit.
    for _ in range(30):
        a,b=cKDTree(pos).query_pairs(.007,output_type='ndarray').T
        delta=pos[a]-pos[b]
        length=np.linalg.norm(delta,axis=1)
        u=delta/np.maximum(length[:,None],1e-10)
        diam=np.linalg.norm(u*(size[a]+size[b]),axis=1)
        correction=.36*np.maximum(0.,diam-length)[:,None]*u
        np.add.at(pos,a,correction)
        np.add.at(pos,b,-correction)
        pos[:,2]=np.clip(pos[:,2],size[:,2],.013-size[:,2])
        pos[:,:2]*=np.minimum(1.,(.024-size[:,:2].max(1))/np.linalg.norm(pos[:,:2],axis=1))[:,None]
    colour=np.array([[.048,.006,.003],[.208,.047,.009],[.924,.668,.299],[.605,.176,.031],[.79,.46,.091]])
    return pos,size,kind,colour[kind]*rng.uniform(.64,1.04,(n,1))

def rest(p,height):
    r=packing(p.i)[0].copy()
    r[:,2]=p.thick+.00013+height*r[:,2]/.012
    return r

def head(p,b):
    return max(0.,(p.fruit-b.heat.ev[3:,p.i].sum()-p.juice)/1.105*1.e-6/.00179)

class Filling:
    def __init__(self,p,b):
        self.ref=rest(p,head(p,b))
        self.x=self.ref.copy()
        self.v=self.x*0.
        self.strain=np.zeros(len(self.x))
        self.offset=0.
        self.radius=packing(p.i)[1]
        self.shear=np.zeros(len(self.x))
        self.melt=b.heat.structure[4,p.i]
        self.dv=0.
        self.pressure=0.
        self.compression=np.zeros(len(self.x))

    def step(self,p,b):
        from scipy.spatial import cKDTree
        from .fork import OFFSETS
        t=b.tools['fork']
        tool=t.p-p.piece.p
        gap=p.crack-self.offset
        vel=gap/.05
        target=rest(p,head(p,b))
        r=self.radius
        dt=1/240
        # Distributed attachment to jam. Relative motion stretches the jam
        # then yields it, so fruit may settle or roll at the exposed edge.
        for j in range(12):
            offset=self.offset+gap*(j+1)/12
            x=self.x
            rlip=tear(x[:,1],x[:,2])
            llip=rlip-offset
            # A fruit spanning the opening initially bears on both sides.
            reach=np.maximum(.001,r[:,0])
            left=np.clip(.5+.5*(llip-x[:,0])/reach,0.,1.)
            right=np.clip(.5+.5*(x[:,0]-rlip)/reach,0.,1.)
            weight=left+right
            track=left/np.maximum(.001,weight)
            support=np.maximum(left,right)
            free=np.clip(1.-weight,0.,1.)
            slump=np.clip(offset/.008,0.,1.)*np.exp(-np.minimum(abs(x[:,0]-llip),abs(x[:,0]-rlip))/.004)
            u=target.copy()
            u[:,0]-=track*offset
            u[:,0]+=(2*track-1)*slump*(.002+.003*self.melt)
            u[:,2]-=slump*.0024
            error=u-x
            error[:,0]=np.clip(error[:,0],-.002,.002)
            a=error*940*(weight[:,None])
            a[:,0]-=vel*track*50
            a[:,2]-=9.81*(1.-support)
            a-=self.v*(35+15*weight[:,None])
            # Four local tool indents, including motion through the loosened fruit.
            dx=x[:,0]-tool[0]
            dy=x[:,1]-tool[1]
            dy-=OFFSETS[np.clip(np.rint((dy+.006)/.004).astype(int),0,3)]
            depth=x[:,2]+r[:,2]-tool[2]
            touch=np.clip(depth/.003,0,1)*np.maximum(0,1-(dx/(r[:,0]+.0009))**2-(dy/(r[:,1]+.0009))**2)
            a[:,2]-=touch*8
            a[:,0]+=touch*dx*1800
            # Neighbour compression and viscous recovery.
            l,k=cKDTree(x).query_pairs(.0075,output_type='ndarray').T
            sep=x[l]-x[k]
            dist=np.linalg.norm(sep,axis=1)
            n=sep/np.maximum(dist[:,None],1.e-9)
            overlap=np.maximum(0,np.linalg.norm(n*(r[l]+r[k]),axis=1)-dist)
            push=1100*overlap[:,None]*n
            np.add.at(a,l,push)
            np.add.at(a,k,-push)
            compression=.22*touch
            np.maximum.at(compression,l,overlap*125)
            np.maximum.at(compression,k,overlap*125)
            self.strain+=(np.minimum(.32,compression)-self.strain)*dt*22.
            self.v+=dt*a
            x+=dt*self.v
            h0=r[:,2]*(1-self.strain)+p.thick*np.clip(weight*1.9,0.,1.)
            fixed=x[:,2]<h0
            x[fixed,2]=h0[fixed]
            self.v[fixed,2]=np.maximum(0,self.v[fixed,2])
        self.offset=p.crack
    def state(self):
        return dict(centres_m=self.x,velocity_m_s=self.v,compression=self.strain,peak_compression=self.strain.max(),
                    relative_x_m=self.x[:,0]-self.ref[:,0])
