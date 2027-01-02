"""SI control volumes. PhysX owns all translational DOFs in the live implementation.
The CPU check uses a symplectic Euler integrator with the same contact forces."""
from pathlib import Path
import json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LOTS=json.loads((ROOT/'payload/amounts.json').read_text())['lots']
GRAM={k:float(v['total_g']) for k,v in LOTS.items()}
DT=1/240
POT=np.array([-.258,-1.004,.951])
BOARD=np.array([-.272,-1.423,.934])
MIX=np.array([-.263,-1.770,.919])
SERVE=np.array([-.261,-2.136,.919])
SIDE=np.array([-.544,-2.222,.918])
RACK=np.array([-.56,-1.817,.915])
CUPS=['shallot','capers','cornichon','mayonnaise','olive_oil','white_wine_vinegar','parsley','jug']
N=32
BASKET,KNIFE,SPOON,STIR=range(N,N+4)
CUP=N+4
JUG=CUP+7
G=9.81
def norm(v):
    return np.sqrt((v*v).sum(axis=-1))
def clip(v,limit):
    return v*np.minimum(1,np.asarray(limit)/np.maximum(1e-9,norm(v)))[...,None]
def shift(p,z):
    return np.asarray(p)+[0,0,z]

class Mechanics:
    def __init__(self):
        self.seed=50227
        self.rng=np.random.default_rng(self.seed)
        m=np.array(LOTS['new_potato']['body_masses_g'])/1000
        r=(m/(1080*4*math.pi/3))**(1/3)
        a=r*self.rng.uniform(1.109,1.226,16)
        b=r*self.rng.uniform(.92,.985,16)
        self.axes=np.repeat(np.array([a,b,r**3/(a*b)]).T,2,axis=0)
        self.rad=np.repeat(r*.794,2)
        self.sign=np.tile([-1.,1.],16)
        self.offset=np.zeros((N,3))
        self.offset[:,0]=self.sign*self.axes[:,0]*.375
        # Basket-local centres (mm), fitted against each bonded pair of
        # collision spheres, the skin support and the 127 mm inner lip.
        # Index order follows the four strokes, not rows in the basket.
        xy=np.array([[-59.80,-78.80],[-6.12,-95.97],[50.66,-87.79],[86.06,-52.24],
                     [-90.11,-37.83],[-29.22,-38.26],[29.22,-47.09],[66.25,-11.06],
                     [-95.96,7.12],[-41.38,24.77],[8.58,-2.08],[92.33,30.19],
                     [-86.39,52.13],[-35.62,69.25],[4.98,104.24],[36.86,55.09]])*.001
        xy[:,1]+=self.rng.uniform(-.00018,.00018,16)
        self.raw=self.offset.copy()
        self.raw[:,:2]+=np.repeat(xy,2,axis=0)
        i,j=np.triu_indices(N,1)
        gap=norm(self.raw[i,:2]-self.raw[j,:2])-self.rad[i]-self.rad[j]
        wall=.127-norm(self.raw[:,:2])-self.rad
        if gap[i//2!=j//2].min()<.0015 or wall.min()<.0015:
            raise ValueError('basket packing outside clearance')
        self.raw[:,2]=self.axes[:,2]
        self.docks=np.array([[-.588,-1.337-.13*i,.912] for i in range(8)])
        self.docks[-1]=RACK
        self.docks[4:7,0]=-.692
        self.docks[4:7,1]-=.047
        self.docks[3,0]=-.661
        self.docks[2,0]=-.678
        self.docks[1,0]=-.624
        self.docks[0,0]=-.64
        self.orig=np.vstack([POT+self.raw+[0,0,.108],shift(POT,.108),
             BOARD+[-.141,0,.002],[-.459,-1.803,.917],[-.487,-1.55,.922],self.docks])
        self.p=self.orig.copy()
        self.v=np.zeros_like(self.p)
        self.mass=np.r_[np.repeat(m/2,2),.435,.235,.178,.09,[.118]*8]
        self.aim=self.p.copy()
        self.hold=np.zeros(len(self.p),bool)
        self.hold[N:]=True
        self.cut=np.zeros(16,bool)
        self.fracture=np.zeros(16)
        self.pen=np.zeros(16)
        self.angle=np.zeros((N,3))
        self.spin=np.zeros_like(self.angle)
        self.crush=np.zeros(N)
        self.carry=np.zeros(N,bool)
        self.anchor=np.zeros((N,3))
        self.mode='idle'
        self.negative=False
        self.ii,self.jj=np.triu_indices(N,1)
        self.last=dict()
        self.totalwork=np.zeros(len(self.p))
        self.ground=np.zeros(N)
        self.maxforce=np.zeros(len(self.p))
        self.limits=np.r_[[2.6]*N,38,44,19,8,[10]*8]
        self.tilt=0.
        self.tiltvel=0.
        self.tilt_goal=0.
        self.native=None
        self.phase=''
        self.contact=np.zeros((N,N))
        self.force=np.zeros_like(self.p)
        self.load=np.zeros_like(self.p)
        self.lastsupport=np.zeros((N,3))
        self.scoop_hits=0
        self.peakKnife=0.
        self.names=['tuber%02d_%s'%(i//2,'AB'[i%2]) for i in range(N)]+['basket','knife','spoon','stirrer']+CUPS
    def inside(self,center,r=.119):
        return (norm(self.p[:N,:2]-center[:2])<r)&(self.p[:N,2]<center[2]+.20)
    def step(self):
        p,v=self.p,self.v
        q,u=p[:N],v[:N]
        M=self.mass[:,None]
        m=M[:N]
        f=np.zeros_like(p)
        f[:,2]=-G*self.mass
        # Grips and tool carriers. Wrench-limited, critically damped translation.
        omega=np.where(np.arange(len(p))<N,74.,74.)
        desired=(self.aim-p)*omega[:,None]**2-1.55*omega[:,None]*v
        desired[:,2]+=G
        ext=clip(desired*M,self.limits)*self.hold[:,None]
        f+=ext
        self.load=ext
        self.maxforce=np.maximum(self.maxforce,norm(ext))
        self.totalwork+=(ext*v).sum(axis=1)*DT
        # Intact tubers use a cohesive axial bond and a shared compliant seam.
        connected=~self.cut
        intact=np.repeat(connected,2)
        rel=q[1::2]-q[::2]-2*self.offset[1::2]
        bond=(rel*13300+(u[1::2]-u[::2])*53)*m[::2]*connected[:,None]
        f[:N:2]+=bond
        f[1:N:2]-=bond
        # Knife edge against the actual supported cross-section. Integrate resistance
        # over *new* penetration. Opening occurs only after the lower skin ruptures.
        blade=p[KNIFE]
        mid=(q[::2]+q[1::2])*.5
        h=self.axes[::2,2]
        dz=mid[:,2]+h-blade[2]
        hit=connected&(np.abs(mid[:,0]-blade[0])<.004)&(np.abs(mid[:,1]-blade[1])<.113)&(mid[:,2]<BOARD[2]+.042)&(dz>0)
        knifeN=np.zeros(16)
        if hit.any():
            penetration=np.clip(dz,0,2*h)
            skin=(penetration<.0014)|(penetration>2*h-.0014)
            resistance=(.34+2.95*(1-self.soft[::2])+.67*skin)*(1+.17*np.minimum(1,-v[KNIFE,2]*4))
            knifeN=hit*np.maximum(.16,resistance)
            work=np.maximum(0,penetration-self.pen)*knifeN
            self.fracture+=work
            self.pen=np.maximum(self.pen,hit*penetration)
            f[KNIFE,2]+=knifeN.sum()
            f[:N,2]-=np.repeat(knifeN*.5,2)
            broken=hit&(self.pen>1.91*h)&(self.fracture>.009)&(blade[2]<BOARD[2]+.0014)
            self.cut|=broken
            if broken.any():
                self.spin[:,1]+=np.repeat(broken,2)*self.sign*2.9
            self.sfx[0]+=work.sum()
            self.peakKnife=max(self.peakKnife,knifeN.sum())
        self.lastKnife=knifeN
        if blade[2]<BOARD[2]:
            f[KNIFE,2]+=min(38,max(0,8500*(BOARD[2]-blade[2])-44*v[KNIFE,2]))
        # Contact proxies with directional cut-side support. Local twist is
        # integrated from tangential load and edge impulses in the material.
        i,j=self.ii,self.jj
        d=q[j]-q[i]
        rr=self.rad*(1-.18*self.crush)
        l2=(d*d).sum(1)
        near=(l2<(rr[i]+rr[j]+.006)**2)&((i//2!=j//2)|~intact[i])
        self.contact.fill(0)
        if near.any():
            i,j,d=i[near],j[near],d[near]
            dist=np.sqrt(l2[near]).clip(.00001)
            n=d/dist[:,None]
            radii=rr[i]+rr[j]
            # While a split is opening the opposing parallel cut faces do
            # not have the exclusion radius of two curved skin surfaces.
            facing=(i//2==j//2)&(np.abs(self.angle[i,1]-self.angle[j,1])<.6)&(n[:,0]>.82)
            radii[facing]=np.abs(self.offset[i[facing],0])*2+.00048
            dv=u[j]-u[i]
            speed=(dv*n).sum(1)
            depth=radii-dist
            press=np.where(depth>0,np.clip(depth*445-speed*.78,0,4.2),0)
            slip=dv-n*speed[:,None]
            drag=clip(slip*.34,press*.34)
            pair=n*press[:,None]-drag
            np.add.at(f,i,-pair)
            np.add.at(f,j,pair)
            self.contact[i,j]=self.contact[j,i]=press
            twist=np.cross(n,drag)*DT/(m[i]*self.rad[i,None]*.57)
            np.add.at(self.spin,i,twist)
            np.add.at(self.spin,j,twist)
            self.sfx[1]+=float(np.sum(press*np.maximum(0,-speed))*DT)
        # Cavity floors and sloping walls. Height is measured from the room datum.
        basket=p[BASKET]
        bath=norm(q[:,:2]-POT[:2])<.142
        base=np.full(N,.91)
        base[bath]=basket[2]
        board=(np.abs(q[:,0]-BOARD[0])<.18)&(np.abs(q[:,1]-BOARD[1])<.145)
        base[board]=BOARD[2]
        R=np.where(intact,self.axes[:,2],rr*(1-.39*self.crush))
        self.ground=base
        for center,r0,r1,H in [(MIX,.089,.131,.111),(SERVE,.049,.105,.055),(SIDE,.051,.092,.047)]:
            d=q[:,:2]-center[:2]
            dist=norm(d).clip(1e-7)
            over=dist<r1+.009
            base[over]=center[2]
            k=(r1-r0)/H
            inward=np.column_stack((-d/dist[:,None],np.full(N,k)))/math.sqrt(1+k*k)
            overlap=(dist-r0-(q[:,2]-center[2])*k)/math.sqrt(1+k*k)+rr
            active=over&(q[:,2]<center[2]+H+.009)&(overlap>0)
            pr=active*np.clip(430*overlap-1.34*np.sum(inward*u,1),0,4.0)
            f[:N]+=pr[:,None]*inward
        relZ=u[:,2]-v[BASKET,2]*bath
        depth=base+R-q[:,2]
        support=np.where(depth>0,np.clip(586*depth-1.82*relZ,0,6.8),0)
        friction=clip(-u[:,:2]*1.12,support*.53)
        f[:N,2]+=support
        f[:N,:2]+=friction
        self.lastsupport=np.column_stack([friction,support])
        f[BASKET,2]-=support[bath].sum()
        f[:N]-=u*np.minimum(.92,8.0*(support+ self.contact.sum(1)))[:,None]*(~self.hold[:N])[:,None]
        self.sfx[1]+=(support*np.maximum(0,-relZ-.043)).sum()*DT
        self.sfx[2]+=abs((friction*u[:,:2]).sum())*DT
        self.spin[:,0]+=friction[:,1]*DT/(m[:,0]*rr*.58)
        self.spin[:,1]-=friction[:,0]*DT/(m[:,0]*rr*.58)
        # Partial immersion removes weight and damps motion, but the tubers sink.
        f[:N,2]+=self.immersion*m[:,0]*G/1.08
        f[:N]-=self.immersion[:,None]*m*u*5
        # The steel scoop is an oval shallow shell with a compliant retaining lip.
        # Only material intercepted by an actual sweep enters the pocket.
        tool=p[SPOON]
        delta=q-tool
        dv=u-v[SPOON]
        shear=np.zeros(N)
        if self.mode=='fold':
            d=delta/[.038,.029,.016]
            dist=norm(d).clip(1.e-6)
            normal=d/dist[:,None]
            active=dist<1.55
            press=np.where(active,np.clip((1.55-dist)*(3.95 if self.negative else 2.15)-1.6*(normal*dv).sum(1),0,3.8),0.)
            shear=press*norm(dv)
            lift=(normal+[0,0,.43])*press[:,None]-clip(dv*.65,.32*press)
            f[:N]+=lift
            f[SPOON]-=lift.sum(0)
            self.sfx[2]+=shear.sum()*DT
            self.fold+=shear*DT
            self.spin+=np.cross(normal,-dv)*press[:,None]*DT/(m*rr[:,None]*1.1)
            # Yield depends on temperature and stress. Repeated overload disintegrates tissue.
            yieldN=np.clip(3.55-.042*(self.core-23)*self.soft,.6,4.2)
            self.crush=np.minimum(.94,self.crush+np.maximum(0,press-yieldN)*DT*6.5)
        self.tiltvel+=DT*(580*(self.tilt_goal-self.tilt)-44*self.tiltvel)
        self.tilt+=self.tiltvel*DT
        if self.mode=='scoop':
            ellipse=norm(delta[:,:2]/[.059,.052])
            catch=(ellipse<.96)&(delta[:,2]>.001)&(delta[:,2]<.030)&(self.tilt<.24)&(v[SPOON,2]>-.015)
            caught=catch&~self.carry
            slots=max(0,(2 if self.phase.startswith("helping") else min(5,int(self.inside(MIX,.135).sum())-2))-int(self.carry.sum()))
            caught[np.where(caught)[0][slots:]]=False
            self.carry|=caught
            self.scoop_hits+=caught.sum()
            self.anchor[caught]=delta[caught]
            self.anchor[caught,2]=rr[caught]+.009*ellipse[caught]**2
            self.anchor[caught,:2]*=.90
            self.carry&=(ellipse<1.35)&(self.tilt<.84)&(delta[:,2]<.065)
            press=clip(((self.anchor-delta)*7300-149*dv+[0,0,G])*m,1.85)
            press[~self.carry]=0.
            press[:,2]=np.maximum(0,press[:,2])
            f[:N]+=press
            f[SPOON]-=press.sum(0)
            self.sfx[2]+=abs((dv*press).sum())*DT
        self.shear=shear
        self.spin[intact]=0.
        self.spin*=np.exp(-DT*(3.8+np.minimum(65,80*(support+self.contact.sum(1)))))[:,None]
        self.spin=clip(self.spin,13.)
        self.angle+=self.spin*DT
        self.force=f
        if self.native is None:
            self.v+=f/M*DT
            self.p+=self.v*DT
        else:
            self.native.integrate(self,f)
