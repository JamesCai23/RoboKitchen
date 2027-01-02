"""Conservative liquid parcels coupled to the observed glass motion and basin."""
import math
import numpy as np
from .spec import *

def residue_patterns():
    """Material coordinates of the soluble beverage traces inside each glass."""
    from .cavity import Z,R
    rng=np.random.default_rng(5005)
    theta=rng.uniform(-pi,pi,(2,21));z=rng.uniform(.013,.074,(2,21))
    radius=np.interp(z,Z,R)-.00012
    center=np.stack((radius*np.cos(theta),radius*np.sin(theta),z),axis=-1)
    width=rng.uniform(.002,.009,(2,21));height=rng.uniform(.0011,.0040,(2,21))
    weight=width*height*rng.uniform(.72,1.25,(2,21))
    mass=np.array([.128,.139])[:,None]*weight/weight.sum(axis=1)[:,None]
    az=2*pi*np.arange(24)/24
    contour=rng.uniform(.80,1.10,(2,21,24))
    da=width[:,:,None]/radius[:,:,None]*np.cos(az)*contour
    dz=height[:,:,None]*np.sin(az)*contour
    return center,mass,theta,z,da,dz

class Liquid:
    def __init__(self,stage):
        from .sink import Basin
        from .mat_water import MatWater
        self.basin=Basin(stage);self.pad=MatWater(stage)
        self.pos=np.zeros((1400,3));self.vel=self.pos.copy();self.previous=self.pos.copy()
        self.ml=np.zeros(len(self.pos));self.C=np.zeros(len(self.pos))
        self.kind=np.zeros(len(self.pos),int);self.on_floor=np.zeros(len(self.pos),bool)
        self.on_mat=np.zeros(len(self.pos),bool)
        self.serial=np.zeros(len(self.ml),dtype=np.int64);self.issued=0;self.events=[]
        self.inside=np.full(len(self.ml),-1,dtype='i1')
        self.last_bar=np.full(len(self.ml),-1,dtype='i1')
        self.impacts={}
        self.center=np.tile([0.,0.,.005],(2,1))
        self.next=0;self.cup_C=np.full(2,ROOM);self.sink_C=ROOM
        self.soil_waste=0.;self.dissolved=np.zeros(2);self.solute=np.zeros(len(self.pos))
        self.rng=np.random.default_rng(5005)
        self.nozzle_noise=np.zeros(3)
        self.flight_age=np.zeros(len(self.ml));self.pulse=np.zeros(len(self.ml))
        self.birth=np.full(len(self.ml),-1.);self.break_age=np.zeros(len(self.ml))
        self.threaded=np.zeros(len(self.ml),bool)
        from .cavity import Cavity
        self.cavity=Cavity()
        rng=np.random.default_rng(5017)
        self.sites=[];self.coating=np.zeros((2,42))
        from .cavity import Z,R
        for i in range(2):
            z=rng.uniform(.009,.101,42);a=rng.uniform(0,2*pi,42);radius=np.interp(z,Z,R)
            self.sites.append(np.column_stack((radius*np.cos(a),radius*np.sin(a),z)))
        self.sites=np.asarray(self.sites)
        a=2*pi*(np.arange(8)+.5)/8
        self.rim_sites=np.column_stack((.0348*np.cos(a),.0348*np.sin(a),np.full(8,.1036)))
        self.sectors=np.floor(np.arctan2(self.sites[:,:,1],self.sites[:,:,0])*4/pi).astype(int)%8
        self.edge_ml=np.zeros((2,8))
        self.edge_C=np.full((2,8),ROOM)
        self.edge_soil=np.zeros((2,8))
        self.soil_sites,self.initial_soil,*_=residue_patterns()
        self.residue=self.initial_soil.copy()
    def emit(self,kind,pt,velocity,ml,T,soil=0.):
        if ml<1e-11:return
        i=self.next
        if self.ml[i]>0:
            free=np.flatnonzero(self.ml==0)
            if not len(free):raise OverflowError('liquid parcel capacity')
            i=int(free[0])
        self.next=(i+1)%len(self.ml)
        self.issued+=1;self.serial[i]=self.issued
        self.events.append(('emit',self.issued,kind,ml,T,soil,np.asarray(pt).tolist(),np.asarray(velocity).tolist()))
        self.ml[i]=ml;self.kind[i]=kind;self.C[i]=T;self.solute[i]=soil
        self.pos[i]=pt;self.previous[i]=pt;self.vel[i]=velocity;self.on_floor[i]=False
        self.on_mat[i]=False
        self.inside[i]=-1
        self.last_bar[i]=-1
        self.flight_age[i]=self.pulse[i]=0.;self.birth[i]=-1.;self.threaded[i]=False
        return i
    def step(self,L):
        self.events=[];self.impacts={}
        # The closing 0.45 degrees compress the cartridge seal before its port opens.
        L.jet=105.*float(np.clip((L.angles[0]-.45)/(66.-.45),0,1))
        q=L.jet*H;L.supply+=q
        packet_dt=H/4
        birth={}
        if q>4.e-11:
            area=pi*.00455**2
            speed=max(.44,L.jet*1.e-6/area)
            radius=math.sqrt(L.jet*1.e-6/(pi*speed))
            reynolds=2*radius*speed/8.e-7
            eddy=max(.004,3*radius/speed)
            correlation=math.exp(-packet_dt/eddy)
            for j in range(4):
                self.nozzle_noise=correlation*self.nozzle_noise+math.sqrt(1-correlation**2)*self.rng.standard_normal(3)
                fluctuation=.031*min(1.,reynolds/5500.)
                velocity=speed*(np.array([0.,0.,-1.])+fluctuation*self.nozzle_noise)
                parcel=self.emit(0,JET,velocity,q/4,SUPPLY)
                age=(4-j)*packet_dt;birth[parcel]=age
                self.pulse[parcel]=packet_dt;self.birth[parcel]=L.n*H-age
                self.break_age[parcel]=math.sqrt(997.*radius**3/.072)*math.log(1./(.085+fluctuation))/.343
        live=np.flatnonzero(self.ml>0)
        air=live[~(self.on_floor[live]|self.on_mat[live])]
        before=self.pos[air].copy();self.previous[air]=before
        dt=np.full(len(air),H)
        for parcel,flight in birth.items():dt[np.searchsorted(air,parcel)]=flight
        self.pos[air]+=self.vel[air]*dt[:,None]
        self.pos[air,2]-=.5*9.81*dt**2
        self.vel[air,2]-=9.81*dt
        self.flight_age[air]+=dt
        axes=L.axes[:,:,2]
        L.hit[:]=0.;L.dumped[:]=0.
        for i in range(2):
            up=axes[i];rim=L.p[i,:3]+HEIGHT[i]*up
            before_h=(before-rim)@up
            after_h=(self.pos[air]-rim)@up
            enter=(before_h>=0)&(after_h<=0)&(self.kind[air]==0)&(self.inside[air]<0)&(self.ml[air]>0)
            candidates=air[enter]
            if len(candidates):
                f=before_h[enter]/np.maximum(1e-10,before_h[enter]-after_h[enter])
                xy=before[enter]+f[:,None]*(self.pos[candidates]-before[enter])-rim
                inside_rim=np.sum(xy*xy,axis=1)<.034**2
                entry=candidates[inside_rim]
                self.inside[entry]=i
                for h,point in zip(entry,rim+xy[inside_rim]):
                    self.events.append(('rim_entry',int(self.serial[h]),i,self.ml[h],point.tolist()))
            inside=air[(self.inside[air]==i)&(self.ml[air]>0)]
            if len(inside):
                from .cavity import Z,R
                local=L.R[i].inv().apply(self.pos[inside]-L.p[i,:3])
                local_up=L.R[i].inv().apply([0.,0.,1.])
                outside=local[:,2]>HEIGHT[i]
                self.inside[inside[outside]]=-1
                level=self.cavity.level(local_up,L.water[i]) if L.water[i]>.0001 else -np.inf
                def touching(points):
                    z=points[:,2]
                    wall=np.sum(points[:,:2]**2,axis=1)>=np.interp(z,Z,R)**2
                    return (z<=HEIGHT[i])&((z<=Z[0])|wall|(points@local_up<=level))
                contact=touching(local)
                hit_ids=inside[contact&~outside]
                L.hit[i]=self.ml[hit_ids].sum()
                if len(hit_ids):
                    origin=before[np.searchsorted(air,hit_ids)]
                    local0=L.R[i].inv().apply(origin-L.p[i,:3])
                    delta=local[contact&~outside]-local0
                    lo=np.zeros(len(hit_ids));hi=np.ones(len(hit_ids))
                    for _ in range(13):
                        t=(lo+hi)*.5
                        struck=touching(local0+t[:,None]*delta)
                        hi=np.where(struck,t,hi);lo=np.where(struck,lo,t)
                    actual=local0+hi[:,None]*delta
                    world=L.R[i].apply(actual)+L.p[i,:3]
                    surface_v=L.v[i]+np.cross(L.w[i],world-L.p[i,:3])
                    impulse=(self.vel[hit_ids]-surface_v)*(.001*self.ml[hit_ids,None])
                    self.impacts[i]=(np.average(actual,axis=0,weights=self.ml[hit_ids]),impulse.sum(0)/H)
                    for h,pt,j,frac in zip(hit_ids,world,impulse,hi):
                        self.events.append(('glass_impact',int(self.serial[h]),i,self.ml[h],pt.tolist(),j.tolist(),float(frac)))
                    self.pos[hit_ids]=world;self.ml[hit_ids]=0.
            hit=L.hit[i];L.rinse[i]+=hit
            retained=L.water[i]+self.coating[i].sum()
            if hit>0:self.cup_C[i]=(self.cup_C[i]*retained+SUPPLY*hit)/(retained+hit)
            wet=min(hit,max(0,.52-L.film[i]))
            L.water[i]+=hit-wet;L.film[i]+=wet
            if hit>0:
                wall=self.sites[i]
                nozzle=L.R[i].inv().apply(JET-L.p[i,:3])
                facing=(wall[:,:2]@nozzle[:2])/(.033*max(np.linalg.norm(nozzle[:2]),.001))
                depth=.005+L.water[i]*1.e-6/(pi*.032**2)
                submerged=np.clip((depth-wall[:,2])/.008+.5,0,1)
                weights=.03+submerged+1.4*np.maximum(0,facing)**4
                weights/=weights.sum()
                self.coating[i]+=wet*weights
                mixing=-math.expm1(-hit*.011)
                self.coating[i]+=(self.coating[i].sum()*weights-self.coating[i])*mixing
            if hit>0:
                contact=self.impacts[i][0]
                film=self.soil_sites[i]
                vertical=L.axes[i,2]
                level=self.cavity.level(vertical,L.water[i]) if L.water[i]>.0001 else -.2
                immersion=np.clip(.5+(level-film@vertical)/.012,0.,1.)
                distance2=np.sum((film-contact)**2,axis=1)
                transfer=.013+.022*immersion+.039*np.exp(-distance2/.0008)
                removed=self.residue[i]*(-np.expm1(-hit*transfer))
                self.residue[i]-=removed;self.dissolved[i]+=removed.sum()
                L.soil[i]=self.residue[i].sum()
            mass=L.water[i]+self.coating[i].sum()
            if mass>1e-9:
                conductance=min(11.,.48*mass)*(1+.65*min(1.,hit))
                L.heat.rinse(i,self,L,mass,hit,conductance)
            cz=up[2];sz=math.sqrt(max(0.,1-cz*cz))
            hold=self.cavity.retained(cz) if L.water[i]>.00001 else 0.
            loss=max(0.,L.water[i]-hold)*(-math.expm1(-H*(6+21*sz+30*max(0.,-cz))))
            gravity_fraction=max(0.,-cz)
            migration=self.coating[i]*(-math.expm1(-H*.67*gravity_fraction))
            self.coating[i]-=migration
            arrive=np.bincount(self.sectors[i],weights=migration,minlength=8)
            mixture=self.edge_ml[i]+arrive
            self.edge_C[i]+=np.divide(arrive*(self.cup_C[i]-self.edge_C[i]),mixture,
                                      out=np.zeros(8),where=mixture>0)
            concentration=self.dissolved[i]/max(1.e-12,mass)
            self.edge_soil[i]+=concentration*arrive;self.dissolved[i]-=concentration*arrive.sum()
            self.edge_ml[i]=mixture
            L.heat.rim_beads(i,self)
            edges=L.p[i,:3]+self.rim_sites@L.axes[i].T
            # The wetted circumference pins a pendant bead until its weight
            # overcomes the contact line, or it bridges a real silicone ridge.
            pin=.072*(.0016+.00034*np.cos(3*np.arange(8)+i))*.84/.00981
            if BODIES[i] in L.machine.mat:
                h,_,valid,_,_=self.pad.surface(edges[:,:2])
                cap=(3e-6*self.edge_ml[i]/(4*pi))**(1/3)
                pin=np.where(valid&(edges[:,2]-h<cap+.00045),.00075,pin)
            shed=np.where((gravity_fraction>.15)&(self.edge_ml[i]>=pin),
                          np.maximum(0.,self.edge_ml[i]-.2*pin),0.)
            self.edge_ml[i]-=shed
            L.water[i]-=loss;L.film[i]=self.coating[i].sum()+self.edge_ml[i].sum()
            L.dumped[i]=loss+shed.sum()
            for sector in np.flatnonzero(shed):
                pos=edges[sector];ml=shed[sector]
                soil=self.edge_soil[i,sector]*ml/mixture[sector]
                self.edge_soil[i,sector]-=soil
                self.emit(i+1,pos,L.v[i]+np.cross(L.w[i],pos-L.p[i,:3]),ml,self.edge_C[i,sector],soil)
            retained=L.water[i]+L.film[i]
            if retained>.001:
                moment=self.coating[i]@self.sites[i]+self.edge_ml[i]@self.rim_sites
                if L.water[i]>.001:
                    vertical=L.R[i].inv().apply([0.,0.,1.])
                    moment+=L.water[i]*self.cavity.centroid(vertical,L.water[i])
                self.center[i]=moment/retained
            if loss>1e-10:
                # Project gravity into the actual lip plane to locate its outlet.
                down=np.array([0.,0.,-1.])+cz*up
                low=down/max(np.linalg.norm(down),.01)
                pos=rim+.0345*low
                soil=self.dissolved[i]*loss/max(1.e-12,mass-arrive.sum())
                self.dissolved[i]-=soil
                rim_velocity=L.v[i]+np.cross(L.w[i],pos-L.p[i,:3])
                head=max(0.,self.cavity.level(L.axes[i,2],L.water[i]+loss)-(cz*HEIGHT[i]-.0345*sz))
                velocity=rim_velocity+low*(.63*math.sqrt(2*9.81*head))
                for age in (H,H*.5):
                    origin=pos-age*rim_velocity
                    front=origin+age*velocity-np.array([0.,0.,.5*9.81*age**2])
                    h=self.emit(i+1,front,velocity-np.array([0.,0.,9.81*age]),loss/2,self.cup_C[i],soil/2)
                    if h is None:continue
                    self.events.append(('lip_discharge',int(self.serial[h]),i,loss/2,origin.tolist(),velocity.tolist(),head,age))
                    self.flight_age[h]=age;self.birth[h]=L.n*H-age;self.pulse[h]=H*.5
                    radius=math.sqrt(loss*1e-6/(H*pi*max(.1,np.linalg.norm(velocity-rim_velocity))))
                    self.break_age[h]=math.sqrt(997.*radius**3/.072)*math.log(1/.14)/.343
        over=self.pad.step(L,self,air,before)
        self.basin.advance(L,self,air[~over],before[~over])
        jets=np.flatnonzero((self.ml>.0001)&(self.pulse>0)&~self.on_floor&~self.on_mat)
        self.threaded[:]=False
        self.threaded[jets]=self.flight_age[jets]<self.break_age[jets]
        for kind in range(3):
            ids=jets[(self.kind[jets]==kind)&self.threaded[jets]]
            if not len(ids):continue
            ids=ids[np.argsort(self.birth[ids])]
            interval=self.pulse[ids,None]
            self.previous[ids]=self.pos[ids]-self.vel[ids]*interval
            self.previous[ids,2]-=.5*9.81*interval[:,0]**2
            adjacent=abs(np.diff(self.birth[ids])-interval[:-1,0])<.00001
            self.previous[ids[:-1][adjacent]]=self.pos[ids[1:][adjacent]]
        balance=L.supply-L.drain-L.spill-L.water.sum()-L.film.sum()-self.ml.sum()
        if abs(balance)>1.e-5:raise ArithmeticError(('fluid mass mL',balance))
        soil_error=.267-L.soil.sum()-self.dissolved.sum()-self.edge_soil.sum()-self.soil_waste-self.solute[self.ml>0].sum()
        if abs(soil_error)>1.e-8:raise ArithmeticError(('soil mass g',soil_error))

    def snapshot(self):
        take=self.ml>.0001
        # Interleaved float32 rows, with exact integer identities kept separately.
        data=np.column_stack((self.pos[take],self.vel[take],self.ml[take],self.C[take],self.solute[take])).astype('<f4')
        return dict(ids=self.serial[take].astype('<i8').tobytes(),kind=self.kind[take].astype('u1').tobytes(),
                    xyz_velocity_ml_C_soil_g=data.tobytes(),tail_xyz=self.previous[take].astype('<f4').tobytes(),
                    inside_glass=self.inside[take].tobytes(),basin_contact=self.on_floor[take].astype('u1').tobytes(),
                    mat_contact=self.on_mat[take].astype('u1').tobytes(),connected=self.threaded[take].astype('u1').tobytes())
