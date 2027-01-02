"""Opposed beater shafts, material transport and wet pickup. SI except g and mL."""
import numpy as np
from .material import DT, CP, WPOS
from scipy.spatial import cKDTree
from .service import depth, radius, BOWL_R

OFFSETS=np.array([[-.014,0.,0.],[.014,0.,0.]])
SIGNS=np.array([-1.,1.])

class Shafts:
    """Geared shafts carry equal and opposite angular momentum in the native housing.
    Drag and motor torque are for the pair. Bearing, inertia and entrainment are estimates.
    """
    def __init__(self):
        self.omega=self.angle=0.
        self.centres=np.zeros((2,2))
        self.pull=np.zeros((2,2))
        self.stretch=self.lift=self.arc=self.motion=0.
        # Equal mass material blocks. Positions expressed relative to the free surface radius.
        j=np.arange(384)+.5
        self.blocks=np.sqrt(j[:,None]/len(j))*np.stack((np.cos(2.4*j),np.sin(2.4*j)),1)
        self.start=self.blocks.copy()
        self.u=np.zeros_like(self.blocks)
        self.reset()

    def reset(self):
        self.samples=[]
        self.shift=0.
        self.contact=0.

    def step(self,b,goal,xyz,rotation,vel,h,k):
        if not (goal or self.omega or np.linalg.norm(xyz[:2]-WPOS[:2])<.09):return np.zeros(3),0.
        v=b.v['white']
        h0=depth(v.ml,BOWL_R)
        r=radius(h0,BOWL_R)
        ends=rotation.apply(OFFSETS)+xyz-WPOS
        self.centres=ends[:,:2].copy()
        wet=np.clip((.004+h0-ends[:,2])/.041,0.,1.)*(np.linalg.norm(self.centres,axis=1)<r-.006)
        immersion=wet.mean()
        # DC motor torque-speed curve and fluid resistance, at native substep rate.
        I=1.75e-5 + b.v['wire'].g.sum()*.001*.000095
        old=self.omega
        torque=float(np.clip(.00062*(goal-old),0.,.024)) if goal else 0.
        visc=(.10+.42*v.phi)*.011**2
        brake=.000009 if goal else .000215
        self.omega=(I*old+h*torque)/(I+h*(brake+visc*immersion))
        if not goal and self.omega<.002:self.omega=0.
        mean=.5*(old+self.omega)
        self.angle+=mean*h
        drag=visc*mean*immersion
        power=drag*mean
        b.motor=self.omega
        b.spin=self.angle
        self.samples.append([k*h,old,self.omega,torque,drag,immersion,power])
        # Bearing imbalance about the housing, plus translation resisted by the whites.
        force=np.zeros(3)
        if immersion and (mean or np.any(vel[:3]) or np.any(self.u)):
            self.contact+=immersion*h/DT
            b.whip(mean,immersion,vel,h,power,drag)
            force=-np.clip(vel[:3]*(.22+.45*v.phi)*immersion,-.24,.24)
            b.load+=np.linalg.norm(force)*h/DT
            # Each beater moves the neighbouring material with its local wire velocity.
            # The transported mass lives in the white lot, never in the chocolate bowl.
            local=self.blocks*r
            d=local[:,None,:]-self.centres
            w=wet*np.exp(-np.sum(d*d,axis=2)/.00035)
            tangent=np.stack((-d[:,:,1],d[:,:,0]),2)*SIGNS[None,:,None]*mean
            target=np.sum(w[:,:,None]*(.24*tangent+.52*vel[None,None,:2]),axis=1)
            self.u+=(target-self.u)*(1.-np.exp(-h/.035))
            # Surface pressure limits crowding in the gap between the rotors.
            trial=local+h*self.u
            if k==0 and (self.arc or mean):
                # Symmetric short-range pressure correction between equal mass blocks.
                spacing=.086*r
                a,d=cKDTree(trial).query_pairs(spacing,output_type='ndarray').T
                diff=trial[a]-trial[d]
                sep=np.maximum(1.e-9,np.linalg.norm(diff,axis=1))
                correction=.24*diff*(spacing/sep-1.)[:,None]
                np.add.at(trial,a,correction)
                np.add.at(trial,d,-correction)
            trial*=np.minimum(1.,.999*r/np.maximum(1.e-9,np.linalg.norm(trial,axis=1)))[:,None]
            ds=np.linalg.norm(trial-local,axis=1)
            self.blocks=trial/r
            self.shift+=float(ds.mean())
            self.arc+=float(ds.mean())
            if mean>1.:
                self.motion=(self.motion+.16*mean*h)%(2*np.pi)
            if vel[2]>.064 and immersion>.03:
                self.pull=self.centres.copy()
                self.lift=max(self.lift,v.peak*min(1.,vel[2]/.12))
                self.stretch=max(self.stretch,1.)
            elif mean>10.:
                self.stretch*=np.exp(-h*4.)
                self.lift*=np.exp(-h*4.)
        return force,float(-visc*mean*.5*(wet@SIGNS))

    def record(self):
        return dict(shaft_rad=self.angle,omega_rad_s=self.omega,wet_fraction=self.contact,
                    columns=['offset_s','initial_rad_s','final_rad_s','motor_Nm','drag_Nm','immersion','work_rate_W'],
                    substeps=self.samples,blocks=len(self.blocks),block_step_mean_m=self.shift,
                    block_path_mean_m=self.arc,shaft_xy_m=self.centres,pull_xy_m=self.pull,lift_m=self.lift)

class Remnants:
    """Chips on the bowl floor. Soft fragments advect in the melt under the blade."""
    def __init__(self):
        i=np.arange(15)
        a=i%7*2*np.pi/7+i//7*.32
        r=np.where(i<7,.042,np.where(i<14,.025,0.))
        self.xy=r[:,None]*np.stack((np.cos(a),np.sin(a)),1)
        self.z=.012+(i//7)*.013
        self.v=np.zeros_like(self.xy)
        self.travel=np.zeros(15)
        self.force=0.
        self.yaw=(i*47%90).astype(float)
        self.wake=np.zeros(2)
        self.forward=np.zeros(2)
        self.roll=0.

    def advance(self,b,pos,vel,dip):
        solid=b.solid
        rem=(solid/10.)**(1/3)
        if b.heated_J:
            # Loss of underlying solid support and buoyancy as the pool forms.
            head=depth(b.v['mix'].ml,BOWL_R)
            self.z=.004+.008*rem+np.repeat([0.,.013,.026],[7,7,1])*rem**4
            self.z=np.maximum(self.z,.004+head-.003*rem)
        if not dip and np.max(np.abs(self.v))<1.e-7:
            self.force=0.
            return np.zeros(3)
        live=solid>.001
        if not live.any():return np.zeros(3)
        old=self.xy.copy()
        # Local viscous coupling of blade to suspended remnants. Paired force on blade/bowl.
        delta=self.xy-pos[:2]
        delta[:,0]=np.sign(delta[:,0])*np.maximum(0.,abs(delta[:,0])-.020)
        delta[:,1]=np.sign(delta[:,1])*np.maximum(0.,abs(delta[:,1])-.005)
        influence=np.exp(-np.sum(delta**2,axis=1)/.00044)*dip*live
        drive=.79*influence[:,None]*vel[:2]
        self.v+=(drive-self.v)*(1.-np.exp(-DT/.046))
        self.xy+=self.v*DT
        # Confine to the inner wall and keep residual cores apart.
        for _ in range(3):
            d=self.xy[:,None]-self.xy
            dist=np.maximum(1.e-9,np.linalg.norm(d,axis=2))
            overlap=np.maximum(0.,.013*(rem[:,None]+rem)-dist)*live[:,None]*live
            self.xy+=.5*np.sum(d*(overlap/dist)[:,:,None],axis=1)
            limit=radius(self.z-.004,BOWL_R)-.012*rem
            self.xy*=np.minimum(1.,limit/np.maximum(1.e-9,np.linalg.norm(self.xy,axis=1)))[:,None]
        self.travel+=np.linalg.norm(self.xy-old,axis=1)*live
        self.yaw+=np.degrees(DT*influence*(self.xy[:,0]*vel[1]-self.xy[:,1]*vel[0])/.0014)
        force=-np.sum(.001*solid[:,None]*drive/.046,axis=0)
        self.force=float(np.linalg.norm(force))
        return np.r_[force,0.]

    def record(self):
        return dict(xy_m=self.xy,z_m=self.z,yaw_deg=self.yaw,travel_m=self.travel,blade_N=self.force)

def coating(b,kind,head,velocity):
    """Withdraw from the finite volume on a fast pull. Re-immerse and wipe slowly.
    The liquid remains in the tool inventory until it actually intersects its source.
    """
    wire=kind=='wire'
    src=b.v['white' if wire else 'mix']
    film=b.v[kind]
    if head<=0 or src.ml<1.:return
    vertical=float(velocity[2])
    cross=float(np.linalg.norm(velocity[:2]))
    speed=max(0.,vertical-.064) if wire else max(0.,vertical-.060,cross-.049)
    if speed:
        capacity=(.9+11.*src.phi**2*(src.peak/.017)) if wire else (1.5+3.5*src.phi)
        rate=min(1.,speed/.061)*min(1.,head/.004)
        dm=max(0.,capacity-film.ml)*rate*src.g.sum()/src.ml
        if dm:
            if not wire and src.films.revision:
                src.films.withdraw(src,film,dm)
            else:src.give(film,dm)
    elif head>.004 and vertical<.055 and film.ml>0:
        # Wash off the coating on re-entry. Return its enthalpy to the contacting phase.
        q=film.g@CP
        if not wire and src.films.revision:
            layer=src.films
            layer.bulk_C=(layer.bulk_cap*layer.bulk_C+q*film.core)/(layer.bulk_cap+q)
        film.give(src,film.g.sum())
        if not wire and src.films.revision:src.films.update(src)
    if film.ml>0:
        b.wet_height[kind]=max(b.wet_height[kind],min(.048,head))
    else:b.wet_height[kind]=0.
