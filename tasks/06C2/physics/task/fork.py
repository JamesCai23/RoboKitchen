"""Coupled fork and brittle pie. Units m, kg, N, s. Contact values are estimates.
The four holes are material coordinates, never reset during a stroke.
"""
import numpy as np
from . import contact
from .service import tear, deform

OFFSETS=np.arange(-1.5,2.,1.)*.004
# radius, horizontal bend, elevation, shared by the native mesh and the solver
PROFILE=np.array([(.00016,0,0),(.00057,-.00012,.002),(.00080,-.00023,.005),
                  (.00091,-.00044,.010),(.00103,-.00088,.015),(.00113,-.0021,.019),
                  (.00124,-.0047,.022),(.00136,-.010,.025),(.00168,-.021,.028)])
DT=1/960
NSTEPS=48
def material(x,y,z):
    # Invert the mapping of the bent fracture surface on the left leaflet.
    u=x
    for _ in range(5):
        u=u+x-deform(u,y,z)
    return u

class ForkContact:
    def __init__(self,b):
        self.b=b
        self.t=b.tools['fork']
        self.p=b.pies[0]
        self.q=self.p.pos(b).copy()
        self.d=b.dish
        self.toughness=.009+.004*self.p.seal+.002*(1-b.heat.structure[2,0])
        self.peak=np.zeros(4)
        self.holes=None
        self.last_indent=None
        self.lost=np.zeros(4,bool)
        self.bearing=0.
        self.stress=0.
        self.p.probe=self
        self.torn_at=None
        self.max_stress=0.
        self.tip_advance=0.
        self.enabled=True
        self.samples=[]
        self.geocache=None

    def patch(self):
        # Probe the same crown with the same tear map as the mesh. The tip
        # must be on this piece, inside its perimeter and outside the vent.
        x,y,z=self.t.p-self.q
        x+=self.p.crack
        y=y+OFFSETS
        if self.geocache is None or abs(self.geocache[0]-x)>.000015 or abs(self.geocache[1]-y[0])>.000015:
            u=material(x,y,.028)
            heat=self.b.heat
            height=.022+contact.crown(self.p,u,y,heat.lift[0],heat.structure[2,0])
            vent=self.p.vent*np.maximum(0.,1-(y/.008)**2)*(.00087+heat.lift[0]*.34)
            hit=(np.hypot(u,y)<.034)&(u < -vent)
            self.geocache=(x,y[0],hit,height)
        hit,height=self.geocache[2:]
        return x,y,height-z,hit & self.enabled

    def observe(self):
        x,y,depth,inside=self.patch()
        return dict(tip_m=self.t.p.copy(),speed_m_s=self.t.v.copy(),inside=inside,
                    depth_m=depth,peak_depth_m=self.peak.copy(),load_N=self.t.N,
                    shear_N=self.bearing,pressure_Pa=self.stress,max_pressure_Pa=self.max_stress,
                    work_J=self.d.work,threshold_J=self.toughness,split_m=self.p.crack,
                    fracture_s=self.torn_at,holes_m=self.holes,lost=self.lost.copy())

    def react(self,j):
        from .batch import Body
        x,y,depth,hit=self.patch()
        p,t,d=self.p,self.t,self.d
        N=S=rel=0.
        self.stress=0.
        if self.holes is None:
            indentation=np.where(hit,np.maximum(0.,depth),0.)
            forces=np.minimum(3.4,810*indentation)
            N=forces.sum()
            if N>0:
                # A non-breaking stroke cannot drag its last dent through air.
                self.last_indent=(float(x),float(y[0]-OFFSETS[0]))
            radius=np.interp(indentation,PROFILE[:,2],PROFILE[:,0])
            pressure=forces/(np.pi*radius**2)
            self.stress=float(pressure.max())
            self.max_stress=max(self.max_stress,self.stress)
            # Only actual new penetration of a loaded ligament can do work.
            # Hold, lift, free travel and repeated elastic cycles contribute zero.
            advance=np.where(pressure>4e5,np.maximum(0.,indentation-self.peak),0.)
            d.work+=float(np.dot(.5*(forces+np.minimum(3.4,810*self.peak)),advance))
            self.peak=np.maximum(self.peak,indentation)
            if d.work>=self.toughness and (forces>1.).sum()>=2:
                Y=np.linspace(-.027,.027,101)
                d.part=.5+np.trapezoid(tear(Y,.013),Y)/(np.pi*.027**2)
                p.half=Body('fracture0',self.q,self.b.net(p)*d.part,8)
                self.holes=np.column_stack((np.full(4,x),y))
                self.lost=~hit
                self.torn_at=self.b.time+j*DT
                self.b.drive[0]+=np.sqrt(.46*d.work)
        else:
            # Curved shaft bears on the cut wall at mid-lid. Lose purchase if
            # withdrawn, laterally ripped clear or no longer in this fragment.
            h=np.maximum(0,depth-.00165)
            offset=np.interp(h,PROFILE[:,2],PROFILE[:,1])
            radius=np.interp(h,PROFILE[:,2],PROFILE[:,0])
            err=x+offset-self.holes[:,0]
            self.lost|=(depth<=0)|(~hit)|(abs(err)>.0028)|(abs(y-self.holes[:,1])>.0016)
            engaged=np.where(self.lost,0.,np.clip(h/.002,0,1))
            area=2*radius*engaged*.0033
            crush=np.sign(err)*np.maximum(0.,abs(err)-.00011)
            rel=t.v[0]-p.half.v[0]
            shear=np.clip(engaged*(280*crush+1.63*rel),-area*1.75e5,area*1.75e5)
            S=float(shear.sum())
            # Taper drag and soft filling displacement act only within the food.
            N=float(np.sum(engaged*(.045+32*np.maximum(0.,depth-.010))))
            self.stress=N/max(1e-8,float(area.sum()))
        if p.half:
            m=self.b.net(p)*.001*d.part
            v=p.half.v[0]+DT*S/m
            friction=.32*(9.81*m+N)
            v-=np.clip(v,-DT*friction/m,DT*friction/m)
            if p.crack-v*DT<=0:v=min(v,p.crack/DT)
            p.half.v[0]=v
            p.half.p[0]+=v*DT
            p.crack=max(0.,self.q[0]-p.half.p[0])
            d.impulse+=abs(S)*DT
            self.b.drive[1]+=abs(S*rel)/NSTEPS
            self.b.drive[1]+=abs(v)*friction/NSTEPS
        d.drag=abs(S)
        t.N=t.reaction=float(N)
        self.bearing=S
        return np.array([-S,0.,N])

    def tick(self,commands):
        t,b=self.t,self.b
        m=t.tare*.001
        peak=0.
        log=[]
        for j,goal in enumerate(commands):
            contact_force=self.react(j)
            # Bounded fixture, including weight compensation. The normal
            # reaction is solved with the tool inertia, with no stroke stop.
            f=1180*(goal-t.p)-20.8*t.v+np.array([0.,0.,9.81*m])
            f*=min(1.,16./(np.linalg.norm(f)+1e-14))
            t.F=float(np.linalg.norm(f))
            t.grip=True
            peak=max(peak,t.F)
            t.v+=DT*((f+contact_force)/m-np.array([0.,0.,9.81]))
            t.p+=DT*t.v
            t.work+=abs(float(f@t.v))*DT
            log.append([*t.p,t.N,self.bearing,self.stress,self.d.work,self.p.crack,*f])
        b.source=t.p.copy()
        b.motion=dict(actor='fork',p=t.p,v=t.v,N=t.N,f=t.F,peak_N=peak,limit_N=16.,
                      contact_work_J=self.d.work,held=t.grip,patch=self.observe())
        b.io.control(dict(tick=b.tick,dt=DT,columns='x y z normal_N shear_N pressure_Pa work_J gap_m Fx Fy Fz',samples=log))
        self.samples.extend(log)
