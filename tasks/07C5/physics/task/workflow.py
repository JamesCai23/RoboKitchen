"""Bounded external contacts and assigned fixtures.
All p are support points in world metres. No post-reset body pose targets written to USD.
"""
import numpy as np
from math import sin,cos,sqrt,pi
from material import A,M,Roast,Tuber,lots
from vessels import DECK,WX,WY,CAP
from contacts import Press,Plate
from oil import Oil

stone=.927
board=A([-1.641,.352,.949])
tray=A([-1.099,.362,stone])
rack=A([-.923,2.355,1.117])
plate=A([-.99,-.339,.934])
raw=A([.73,-.315,stone])
linen=A([-1.567,-.331,stone+.004])
tap=A([.765,.403,1.067])
pool=A([0.,-.152,.003])
prep=A([-.50,-.331,stone])
knife_rest=board+[-.13,0,0]
cup_rest=prep+[.141,0.,0]
spoon_rest=prep+[-.132,.089,0]
stop=.0115
N=13
POT=20
BLADE=21
CUP=22
SPOON=23
SALT=24
slot=A([[x,y,0.] for y,xs in [(-.097,[-.155,-.051,.055,.158]),(-.021,[-.155,-.044,.066]),(.055,[-.118,-.008,.103]),(.131,[-.161,-.053,.059])] for x in xs])
slot[:,:2]+=np.random.default_rng(701).uniform(-.003,.003,(13,2))
herbs=A([[.16,-.038,0],[.175,.073,0],[-.19,.024,0],[.132,.142,0],[.131,-.006,0],[-.18,.109,0],[.188,.018,0]])
herbs[5,:2]=[-.192,.056]
# Leaves extend along x, in the lanes separating rows
herbs[4:]=[[-.012,-.059,0],[.024,.017,0],[-.006,.094,0]]
gstart=prep+A([[(j%4-1.5)*.036,.115,0] if j<4 else [0,.061-.044*(j-4),0] for j in range(7)])
deck=np.vstack([slot,herbs])
salt_rest=prep+[.055,-.105,0.]
H=1/240
def smooth(x):
    return x*x*(3-2*x)
def kinetic(p,v,a,dt):
    v+=a*dt
    p+=v*dt
def norm(x):
    return sqrt(float(x@x))

class Batch:
    def __init__(self,negative=''):
        self.case=negative
        self.food=[Tuber(i) for i in range(13)]
        self.h=Roast(self.food)
        self.p=np.vstack([raw+slot,gstart,tray,knife_rest,cup_rest,spoon_rest,salt_rest])
        self.v=np.zeros_like(self.p)
        self.m=A([*M,*lots['garlic_clove'],*lots['rosemary_sprig'],640,191,98,67,25],float)*.001
        self.yaw=np.zeros(25)
        self.spin=self.yaw.copy()
        self.rack=np.zeros(20,bool)
        self.served=np.zeros(20,bool)
        self.washed,self.wet,self.dried=np.zeros((3,13))
        self.bruise=np.zeros(4)
        self.squeeze=np.zeros(4)
        self.oil=Oil()
        self.fixture=Press()
        self.dish=Plate(plate)
        self.pad_target=0
        self.loads=[]
        self.impacts=[]
        from geometry import Peel
        self.peels=[Peel(f) for f in self.food]
        self.rinse=self.drain=0.
        self.act=-1
        self.clock=0
        self.time=0.
        self.path=[]
        self.drops=[]
        self.audio=np.zeros(8)
        self.angles=np.zeros(3)
        self.command=np.zeros(3)
        self.fmax=self.peakvel=self.maxslip=self.peakacc=self.maxerr=0.
        self.clearance=10.
        self.maxoilerr=0.
        self.stable=0.
        self.baste_time=None
        self.mechanical=0.
        self.surfaces=np.array([f.height for f in self.food])
        self.tip=0.
        self.spinTip=0.
        self.guide_y=.036
        self.guide_speed=0.
        self.guides=[]
        self.grip=[]
        self.holding=-1
        self.stop=stop
        self.track=[]
        self.opening=None
        self.ticks={}
        self.explicit=False
        self.checks={}
        self.press=0
        self.scoop=0
    def slide_guides(self):
        # Opposed 45 g wooden handles slide on the board. Only the
        # no-stop trial pulls them clear before indexing the blade.
        u=self.phase
        pos=.036+.091*smooth(u)
        speed=.091*6*u*(1-u)/(.05*16)
        m=.045
        force=np.clip(m*(75**2*(pos-self.guide_y)+132*(speed-self.guide_speed)),-1.4,1.4)
        self.guide_speed+=force*H/m
        delta=self.guide_speed*H
        self.guide_y+=delta
        self.guides.append(dict(tick=self.clock+1,time_s=self.time,dt_s=H,each_N=force,
            each_work_J=force*delta,plus_minus_y_m=self.guide_y,limit_N=1.4))
        if self.guide_y>.125:self.stop=0.
    def grip_force(self,i,force,tilt_torque,velocity,angular):
        # Wrench transported from the measured spoon handle or opposed cup
        # walls to the translational solve point. Compensate off-centre lift.
        from geometry import rot
        a=self.tip if i==SPOON else self.oil.cup_angle
        arm=A([0,-.11,.055] if i==SPOON else [0,0,.024])@rot(y=a)
        couple=A([0.,tilt_torque,0.])-np.cross(arm,force)
        couple*=min(1.,1.1/max(norm(couple),1e-12))
        applied=couple+np.cross(arm,force)
        if abs(applied[0])+abs(applied[2])>1.e-9:raise RuntimeError("wrist roll limit")
        power=float(force@velocity+tilt_torque*angular)
        self.grip.append(dict(tick=self.clock+1,t_s=self.time,id=i,point_m=self.p[i]+arm,
            force_N=force,opposite_N=-force,wrist_Nm=couple,lever_m=arm,tilt_Nm=tilt_torque,
            tilt_rad=a,work_J=power*H,dt_s=H,force_limit_N=5. if i==SPOON else 8.,
            torque_limit_Nm=1.1,tilt_limit_Nm=.054))
        return applied[1]

    def support(self,i):
        x,y,z=self.p[i]
        if i==POT:return rack[2] if y>2.16 else stone
        if abs(x-board[0])<.186 and abs(y-board[1])<.151:return board[2]
        if abs(x-linen[0])<.24 and abs(y-linen[1])<.201:return linen[2]
        if abs(x-plate[0])<.224 and abs(y-plate[1])<.19:return plate[2]
        t=self.p[POT]
        if abs(x-t[0])<.223 and abs(y-t[1])<.181:
            r=self.p[i]-t-pool
            if i==SPOON and abs(r[0])<.005 and abs(r[1])<.004:return t[2]+pool[2]
            return t[2]+DECK
        return stone if not (.42<x<1.32 and .21<y<.598) else .729
    def mass(self,i):
        h=self.h
        m=self.m[i]
        if i<N:m+=.001*(self.wet[i]+h.film[i]+h.channel[i]+h.salt[i]-h.evap[i]-h.bulk[i])
        elif i<POT:m-=.001*h.aroma_loss[i-N]
        elif i==POT:m+=h.pool*.001+sum(self.mass(j) for j in np.flatnonzero(self.rack))
        elif i==CUP:m+=h.reserve*.001
        elif i==SPOON:m+=h.spoon*.001
        elif i==SALT:m+=h.shaker*.001
        return m
    def actuate(self,i,goal,vel,angle,cut,letgo):
        p=self.p[i]; v=self.v[i]
        mass=self.mass(i)
        gravity=A([0.,0.,-9.81])
        limit=(.4 if i>=13 and i<20 else 5.8) if i<POT else [64.,27.,8.,5.,3.][i-POT]
        if letgo:
            force=np.zeros(3)
        else:
            w=83 if i!=BLADE else 116
            force=mass*(w*w*(goal-p)+1.74*w*(vel-v)-gravity)
            force*=min(1.,limit/max(1e-12,norm(force)))
        if i in (CUP,SPOON) and not letgo:
            self.hand_force=force
        floor=self.support(i)
        impulse=0.
        before=p.copy()
        prev=v.copy()
        acc=force/mass+gravity
        if i==SPOON:
            self.oil.immerse(self,H)
            acc[2]+=self.oil.force/mass
        # knife drag from wedge width and shear strength. Integrate breakaway only on virgin tissue.
        if cut is not None:
            k,j=cut
            tub=self.food[k]
            floor=max(floor,board[2]+self.stop)
            top=tub.top[j]+self.p[k,2]
            lo=tub.bottom[j]+self.p[k,2]
            front=tub.front[j]+self.p[k,2]
            if p[2]<top+.002 and p[2]>lo and v[2]+H*acc[2]<0:
                rel=min(1,max(0,(p[2]-lo)/(top-lo)))
                resistance=(2.3+4.8*sqrt(4*rel*(1-rel)) if p[2]<front+.001 else .7)
                resistance=min(resistance,-(v[2]/H+acc[2])*mass)
                acc[2]+=resistance/mass
                self.drag=max(self.drag,resistance)
        kinetic(p,v,acc,H)
        if p[2]<=floor and v[2]<0:
            impulse=-v[2]*mass
            v[2]=0
            p[2]=floor
            if letgo:v[:2]*=max(0,1-.36*impulse/max(1e-10,norm(v[:2])*mass))
            if cut is not None:
                tub.strikes[j]+=impulse
                if prev[2]<-.02:self.audio[1]+=impulse
            elif prev[2]<-.02:self.audio[2]+=impulse
        if cut is not None and p[2]<front and p[2]<top and abs(p[0]-self.p[k,0]-tub.sites[j])<.001 and abs(p[1]-self.p[k,1])<.006:
            dz=front-max(lo,p[2])
            if dz>0:
                fracture=dz*(2.3+4.8*max(0.,1-((front-lo)/(top-lo)*2-1)**2)**.5)
                tub.work[j]+=fracture
                self.audio[0]+=fracture
                tub.front[j]-=dz
        if not letgo:
            I=mass*.00062
            tau=np.clip(I*(2100*(angle-self.yaw[i])-82*self.spin[i]),-.14,.14)
            self.spin[i]+=tau/I*H
            self.yaw[i]+=self.spin[i]*H
            self.torque=max(self.torque,abs(tau))
        if i==POT:
            ids=np.flatnonzero(self.rack)
            # static-friction tray constraint, checked against required accelerations
            self.peakacc=max(self.peakacc,norm((v-prev)[:2])/H/max(.01,9.81+(v[2]-prev[2])/H))
            self.p[ids]+=p-before
            self.v[ids]=v
            if 1.3<p[1]<2.26:
                self.clearance=min(self.clearance,p[2]-(.903+.455*cos(self.angles[0]*1.222)+.025))
        elif i<20 and p[2]<1.012:
            ids=np.flatnonzero((np.abs(self.p[:20,2]-p[2])<.043)&(np.arange(20)!=i))
            for j in ids:
                if abs(self.p[j,0]-p[0])>.115 or abs(self.p[j,1]-p[1])>.09:continue
                def radius(n):
                    if n<13:return (self.food[n].a+.005*self.h.dry[n],self.food[n].width)
                    return (.014,.011) if n<17 else (.035,.006)
                a,b=radius(i); c,d=radius(j)
                dist=norm((self.p[j,:2]-p[:2])/A([a+c,b+d]))
                self.maxslip=max(self.maxslip,1-dist)
        self.force=max(self.force,norm(force))
        self.limit=limit
        self.reaction+=impulse
        self.work+=float(force@(p-before))
        self.peakvel=max(self.peakvel,norm(v))
    def liquid(self,kind,target):
        h=self.h
        if kind=='wash' and self.angles[2]>.05:
            self.audio[3]=91*self.angles[2]
            q=self.audio[3]*H
            self.rinse+=q
            if norm(self.p[target,:2]-tap[:2])<.025:
                self.washed[target]+=q
                take=min(q,2.2-self.wet[target])
                self.wet[target]+=take
                q-=take
            self.drain+=q
        if kind=='dry' and self.p[target,2]<=linen[2]+.0001:
            self.press=2.8
            take=self.wet[target]*(1-np.exp(-self.press*H*4.8))
            self.dried[target]+=take
            self.wet[target]-=take
            self.audio[4]+=.34*H*self.press
        if kind in ('liftpad','liftram'):
            a=self.fixture.rub if kind=='liftpad' else self.fixture.ram
            if self.phase<.02:self.fixture_z=a[...,2].copy()
            a[...,2]=self.fixture_z+(1.39-self.fixture_z)*smooth(self.phase)
        if kind in ('pad','ram'):
            if kind=='pad':self.pad_target=target
            self.fixture.align(self,target,kind,smooth(self.phase))
        if kind in ('rub','bash'):
            self.fixture.solve(self,target,kind,H)
        if self.act==SPOON:
            self.oil.uptake(self,H)
        if self.act in (CUP,SPOON):
            self.oil.pour(self,kind,H)
        elif self.holding>=0:
            # Static support between dispensing and the last drops landing.
            self.grip_force(self.holding,A([0.,0.,self.mass(self.holding)*9.81]),0.,np.zeros(3),0.)
        if kind=='salt' and self.allow>0:
            g=min(self.allow,h.shaker,H*1.4)
            if g>1e-10:
                self.allow-=g
                h.shaker-=g
                self.drops.append([self.p[SALT].copy(),A([.025*sin(self.time*20),.012*cos(self.time*28),-.17]),g,21.,kind])
        if self.drops:
            flight=[]
            for d in self.drops:
                p,v,g,t,what=d
                v[2]-=9.81*H
                p+=v*H
                diff=p-self.p[:13]
                near=int(np.argmin(np.sum(diff[:,:2]**2,axis=1)))
                dx,dy,dz=diff[near]
                r=(dx/self.food[near].a)**2+(dy/self.food[near].width)**2
                hit=r<1 and dz<=self.surfaces[near]*(.5+.5*sqrt(max(0,1-r)))
                if not hit and p[2]>self.p[POT,2]+DECK:
                    flight.append(d)
                    continue
                if what=='salt':
                    assert hit
                    h.salt[near]+=g
                else:
                    h.put(near if hit else -1,g,t,what=='baste')
                    self.impacts.append(dict(tick=self.clock+1,g=g,temperature_C=t,position_m=p.copy(),
                            target=near if hit else POT,impulse_Ns=g*.001*v,source=what))
                    if what=='baste' and self.baste_time is None:self.baste_time=h.assigned
                self.audio[5]+=g*abs(v[2])
            self.drops=flight
    def result(self):
        h=self.h
        connected=[np.min(f.front-f.bottom)>.002 and np.max(f.front)<.014 and np.min(f.strikes)>0 and np.min(f.damage())>.60 for f in self.food]
        return dict(case=self.case or 'reference',tick=self.clock,sim_s=self.time,remaining_min_m=min(np.min(f.front-f.bottom) for f in self.food),
            connected=sum(connected),slits=sum(np.sum(f.work>0) for f in self.food),served=sum(self.served[:13]),aromatics=sum(self.served[13:]),
            hot_baste_at_s=self.baste_time,scooped_g=self.scoop,preheat=self.h.oven_on,roast_s=h.assigned,
            core_min_C=min(h.core),gel_min=min(h.gel),brown_min=min(h.brown),dry_min=min(h.dry),
            max_force_N=self.fmax,max_speed=self.peakvel,worst_servo_error_m=self.maxerr,tray_mu_required=self.peakacc,door_clearance_m=self.clearance,
            overlap_fraction=self.maxslip,oil_error_g=self.maxoilerr,salt_g=h.salt.sum(),oil_gaps_min_g=min(h.channel),min_basted_g=min(h.basted),
            wash_min_g=min(self.washed),wet_max_g=max(self.wet),water_error_g=self.rinse-self.drain-self.wet.sum()-self.dried.sum(),
            dwell=self.stable,free_ticks=self.dish.steps,common_free_ticks=len(self.dish.release),
            plated_basis_N=9.81*sum(self.mass(j) for j in np.flatnonzero(self.served)),
            exposed_gaps_mm=[float(np.max(f.gap(h)*(f.top-f.front)*1000*(1-.044*h.dry[f.i]))) for f in self.food],
            crush=self.bruise,rub_J=[f.shear_J.sum() for f in self.food],base_clearance_m=self.p[:20,2]-plate[2],
            released_speed_m_s=np.linalg.norm(self.v[:20],axis=1),plated_mass_g=[1000*self.mass(j) for j in np.flatnonzero(self.served)])
