"""Paired fracture plane, deformable rind and expressed juice. SI except g and C."""
from math import pi, sin, cos, sqrt
import numpy as np

N=224
ANG=np.arange(N)*2*pi/N
OFFSET=.0395
PAD_Z=.089
FACE_Z=.094
SIDE=.084
HUE=np.array([1.,.84,.34])
def clamp(x):return min(1.,max(0.,x))
def transform(q,x):
    c,s=cos(q[3]),sin(q[3])
    return q[:3]+[x[0]*c+x[2]*s,x[1],-x[0]*s+x[2]*c]

class Section:
    """Shared material coordinates. The equator and radial spokes meet at the
    same vertices on the rind, pith and vesicle beds of both daughters."""
    def __init__(self,i,r):
        self.r=r;self.i=i
        rng=np.random.default_rng(1503+i)
        a=ANG
        self.outer=r*(1+.014*np.sin(3*a+i)+.009*np.sin(7*a)+.011*np.cos(5*a+i))+rng.normal(0,.00009,N)
        self.inner=self.outer-.0041-.00054*np.sin(6*a+i)-.00042*np.cos(4*a+2*i)
        self.lo=min(self.outer*np.sin(a));self.hi=max(self.outer*np.sin(a))
        self.sy=np.array([max(-self.outer*np.cos(a)),max(self.outer*np.cos(a))])
        div=np.sort((rng.uniform(-.12,.12,10+i)+np.arange(10+i)*2*pi/(10+i)+.15*i)%(2*pi))
        t=np.linspace(0,1,86)[:,None]
        rad=.000005+(self.inner-.000005)*t
        w=a+.016*np.sin(5*a+3*t)+.024*t*np.cos(3*a+1.2*i)
        seam=np.min(np.abs((w[...,None]-div+pi)%(2*pi)-pi),axis=2)*rad
        p=np.clip((seam-.00019)/.00058,0,1)*np.clip((rad-.0023-.0006*np.sin(a*5+i))/.0012,0,1)*np.clip((1-t)*36,0,1)
        # Tapered, offset vesicle rows in each segment. Axial surface relief
        # grows as the cut relaxes and collapses under drainage.
        u=rad*731+2.6*np.sin(12*w)+.5*np.cos(19*w+4*t)
        b=np.cos(101*w+1.8*np.sin(6*w+4*t)+.38*np.sin(6*u))
        bead=np.clip(.45+.36*b+.24*np.cos(u)+rng.normal(0,.081,u.shape),0,1)
        col=HUE*(.73+.23*bead[...,None]+.053*np.cos(w[...,None]*11)+rng.normal(0,.024,(*p.shape,1)))
        self.color=np.clip(p[...,None]*col+(1-p[...,None])*[.998,.94,.72],0,1)
        self.wet=p
        self.sacs=np.stack([p*(.00019+.00082*bead),rad*np.cos(a),rad*np.sin(a)],-1)
        v=np.linspace(0,1,15)[:,None]
        rp=self.inner*(1-v)+v*self.outer
        self.pith=np.stack([.00028*np.sin(pi*v)*np.cos(19*a+v*4),rp*np.cos(a),rp*np.sin(a)],-1)
        self.fiber=np.clip((1.-.19*v**6+rng.normal(0,.034,rp.shape))[...,None]*[1.,.94,.69],0,1)
        self.out={}
        for d in [-1,1]:
            cost=(self.sacs[:,:,1]+.006)**2+(self.sacs[:,:,2]-.014)**2+.00025*(1-p)
            self.out[d]=np.unravel_index(np.argmin(cost),cost.shape)
        # Local cutting work in J/m² for flavedo, albedo and vesicle/membrane
        # aggregate. Integrate the resistance across each swept chord.
        self.z=np.linspace(self.lo,self.hi,301)
        y=np.linspace(-.036,.036,361)[None,:]
        radial=np.hypot(y,self.z[:,None])
        angle=np.arctan2(self.z[:,None],y)
        outer=np.interp(angle,a,self.outer,period=2*pi)
        inner=np.interp(angle,a,self.inner,period=2*pi)
        self.width=np.stack([((radial<=outer)&(radial>outer-.0013)).sum(1),
                          ((radial<=outer-.0013)&(radial>inner)).sum(1),(radial<=inner).sum(1)],1)*.0002
        self.front=self.hi
        self.work=np.zeros(3);self.bonds=0.;self.tip=None;self.edge=None
        self.load=np.zeros(2);self.strain=np.zeros((2,2));self.drained=np.zeros(2)
        self.area=0.;self.capacity=21.+2*i+np.array([-.64,.64])*(1-2*i)
        self.surftemp=np.array([21.,21.])
        self.loss=np.zeros(2)
    def fraction(self):return (self.hi-self.front)/(self.hi-self.lo)
    def root(self,k,d,q):
        x=self.sacs[self.out[d]].copy()
        return transform(q,self.deform(k,d,x,'sacs'))
    def deform(self,k,d,source,region):
        j=int(d>0);x=source.copy()
        loss=self.drained[j]/self.capacity[j]
        if region in ('sacs','pith'):
            # Complementary interior with no protruding solids before fracture.
            x[...,0]*=-d*self.bonds*(1-.85*loss)
        z=x[...,2]
        if self.edge is not None:
            # Local kerf follows the measured bevel, remaining material stays
            # closed below the foremost live edge.
            gap=np.clip((z-self.edge)/.008,0,1)*.00094
            x[...,0]+=d*gap*np.clip(1-np.abs(x[...,0])/.009,0,1)**2
        y=x[...,1]
        x[...,1]*=1-np.where(y<0,self.strain[j,0],self.strain[j,1])
        return x
    def cut(self,a,b,p,v,contact,h):
        q=p['Blade'];x=.5*(p[a]+p[b])
        dz=q[2]-x[2];dy=q[1]-x[1];dx=q[0]-x[0]
        rel=p[b][:3]-p[a][:3]
        if self.front<=self.lo:self.bonds=max(self.bonds,clamp((abs(rel[0])-.0001)/.003))
        self.edge=None
        if self.front>self.lo:
            # Cohesive traction on the uncut ligament. Opposite reactions,
            # including relative velocity damping, on the actual sub-bodies.
            fv=(rel*228+(v[b][:3]-v[a][:3])*2.1)*(1-self.fraction())
            if np.linalg.norm(fv)>1e-7:contact(a,b,fv,x[:3])
        centered=abs(dx)<.0008 and abs(dy)+self.r*1.04<.052 and abs(q[3])<.01
        if centered and abs(rel[0])<.0021 and dz<self.hi:
            self.edge=dz
        previous=self.tip
        self.tip=dz if centered else None
        if not centered or previous is None or self.front<=self.lo:return
        if previous<self.front-.000001 or dz>=self.front:return
        bottom=max(self.lo,dz)
        mid=.5*(bottom+self.front)
        span=np.array([np.interp(mid,self.z,w) for w in self.width.T])
        resist=span*[69.,36.,18.]
        force=float(sum(resist))
        dist=self.front-bottom
        if force<=0:return
        point=np.array([q[0],x[1],x[2]+mid])
        for key in (a,b):
            contact('Blade',key,np.array([0.,0.,.5*force]),point)
        self.work+=resist*dist
        self.area+=sum(span)*dist
        self.front=bottom
        self.surftemp+=force*dist*.28/(2*4.9*3.7)
    def squeeze(self,k,d,p,v,h,contact,feed):
        j=int(d>0);q=p[k]
        self.load[j]=0.
        # Persistent collapse due to lost pore volume, plus recoverable strain.
        loss=self.drained[j]/self.capacity[j]
        residual=.205*loss
        self.strain[j,:]=residual
        if self.front>self.lo or abs(q[3]+d*pi/2)>.04:return
        loads=[]
        for side,jaw in enumerate(('Near','Far')):
            s=side*2-1
            u=p[jaw]
            if abs(q[0]-u[0]-d*OFFSET)>.004 or not .0002<q[2]-u[2]<.009:return
            gap=s*(u[1]-q[1])
            depth=self.sy[side]*(1-residual)-gap
            F=min(5.,max(0.,225*depth-.84*s*(v[jaw][1]-v[k][1]))) if depth>0 else 0.
            loads.append(F)
            self.strain[j,side]=max(residual,clamp(1-gap/self.sy[side]))
            if F>0:
                pt=np.array([q[0],u[1],q[2]+.0036])
                contact(k,jaw,np.array([0.,-s*F,0.]),pt)
        load=self.load[j]=min(loads)
        strain=float(self.strain[j].mean())
        # Darcy-type relief from opened sacs. Both opposing contacts must
        # sustain the rupture pressure. Displaced volume bounds total outflow.
        displaced=2*pi*self.r**3*(1.35+.04*self.i)*1e6/3*1.035*max(0,strain-.05)
        dm=min(max(0,min(displaced,self.capacity[j])-self.drained[j]),max(0,load-.36)*16*(1+.061*d*(1-2*self.i))*h)
        if dm>0:
            self.drained[j]+=dm
            self.surftemp[j]+=load*dm*1e-6/(.0029*3.7*4.9)
            feed('press'+k,self.root(k,d,q),dm,self.surftemp[j])
    def observe(self,p):
        a,b=['L'+str(self.i)+l for l in 'ab']
        # Conservative clearance bound including the whole turning discs.
        gap=p[b][0]-p[a][0]-sum(abs(sin(p[k][3]))*max(self.outer)+abs(cos(p[k][3]))*.00105*self.bonds for k in (a,b))
        return dict(front_m=self.front,limits_m=[self.lo,self.hi],edge_m=self.tip,
            plane_m2=self.area,fracture_J=self.work,cut_fraction=self.fraction(),face_clearance_m=gap,
            pinch_N=self.load,strain=self.strain,expressed_g=self.drained,face_C=self.surftemp,
            outlet_m=[self.root(k,d,p[k]) for k,d in ((a,-1),(b,1))])
