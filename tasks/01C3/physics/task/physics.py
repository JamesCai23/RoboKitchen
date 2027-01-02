"""A reaction/heat/transfer layer. Contacts and flows are evidence from a
host solver. This module owns no world transforms or recipe-phase controls.
Temperatures are Celsius, mass is kg, lengths m, time s, energy J.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
from collections import defaultdict
import json,math
import numpy as np
from .anatomy import IDS,SEED,N,Spec
from .sound import Ears,ExposureAudio

DT=.05
AIR=21.
LATENT=2257000.
PAN_C=1.038*610.
MELT=72000.
PAN_H=1350.
FRICTION={'hand':.46,'paper':.54,'chopsticks':.32,'pick':.27,'skillet':.24,'fork':.21}
class Ledger:
    def __init__(self,masses):
        self.initial=dict(masses)
        self.balance=defaultdict(float,{('stock',lot):mass for lot,mass in masses.items()})
        self.by_location=defaultdict(float,{'stock':sum(masses.values())})
        self.history=[]
        self.tick=0
    def move(self,lot,src,dst,kg):
        if kg<0 or not np.isfinite(kg):raise ValueError('invalid transfer')
        amount=min(float(kg),self.balance[src,lot])
        if amount>0:
            self.balance[src,lot]-=amount
            self.balance[dst,lot]+=amount
            self.by_location[src]-=amount
            self.by_location[dst]+=amount
            if src.startswith('flight_') and self.balance[src,lot]==0:
                del self.balance[src,lot]
                self.by_location.pop(src,None)
            self.history.append((self.tick,lot,src,dst,amount))
        return amount
    def resident(self,loc):
        return self.by_location[loc]
    def residual(self):
        difference=self.initial.copy()
        for (_,lot),v in self.balance.items():difference[lot]-=v
        return difference

@dataclass(frozen=True)
class Contact:
    a:str
    b:str
    xyz_m:tuple
    normal_N:float
    slip_m_s:float=0.
    approach_m_s:float=0.
    tangential_N:float=0.
    station:int=0
    face:int=0
    normal_xyz:tuple=(0.,0.,1.)
    # Measured tool displacement away from attachment along local extraction axis.
    separation_m:float=0.
    offset_s:float=0.

@dataclass(frozen=True)
class Stream:
    lot:str
    src:str
    dst:str
    kg_s:float
    velocity_m_s:float
    xyz_m:tuple
    temperature_C:float=AIR
    station:int=2
    face:int=1

@dataclass(frozen=True)
class Input:
    contacts:tuple=()
    streams:tuple=()
    # Absorbed power after burner/pan coupling in the host.
    watts:float=0.

from . import anatomy
def read_data(name):return json.loads((Path(anatomy.__file__).parent/name).read_text())

class Kitchen:
    def __init__(self,records=None,amounts=None,seed=SEED,substeps=4):
        records=records or read_data('bodies.json')
        amounts=amounts or json.loads((Path(anatomy.__file__).parent.parent/'amounts.json').read_text())
        self.tick=0
        if not 1<=substeps<=32:raise ValueError('invalid substeps')
        self.substeps=substeps
        self.ears=Ears(seed)
        self.audio_events=None
        mass={k:v['total_g']*.001 for k,v in amounts['lots'].items() if k!='shrimp'}
        mass['water']=2.0 # rinse supply budget, available amount only
        self.mass=np.array([records[k]['mass_kg'] for k in IDS])
        self.veins=np.array([records[k]['components']['vein']['mass_kg'] for k in IDS])
        self.has_vein=np.ones(14,bool)
        self.pull=np.zeros(14)
        self.fracture=np.zeros(14)
        for uid,m in zip(IDS,self.mass):mass[uid]=m
        self.ledger=Ledger(mass)
        from .garlic_bed import SolidBed
        self.solids=SolidBed()
        for uid,m in zip(IDS,self.mass):self.ledger.move(uid,'stock',uid,m)
        # 6 tapered axial stations times 5 finite volumes across the contact faces.
        # Use effective slab thickness for each segment, preserving actual volume.
        spec=[Spec(i) for i in range(14)]
        profile=np.array([.94,1,.97,.885,.739,.54])
        self.thickness=2*np.array([s.half for s in spec])[:,None]*profile
        weights=profile**2
        weights/=weights.sum()
        self.regional_mass=self.mass[:,None]*weights
        self.area=self.regional_mass/(1050*self.thickness)
        cp=np.array([records[k]['heat_capacity_J_K'] for k in IDS])
        self.capacity=np.repeat(cp[:,None,None]*weights[None,:,None]/5,5,axis=2)
        self.T=np.full((14,N,5),6.)
        self.set=np.zeros_like(self.T)
        self.exposure=np.zeros_like(self.T)
        shape=(14,N,2)
        self.brown=np.zeros(shape)
        self.press=np.zeros(shape)
        self.adhesion=np.zeros(shape)
        self.starch=np.zeros(shape)
        self.oil=np.zeros(shape)
        self.wet=np.zeros(shape)
        self.wet_vapor=np.zeros(14)
        self.condiment={s:np.zeros(shape) for s in ('garlic','olive_oil','parsley','salted_butter')}
        self.water=np.broadcast_to(.76*self.regional_mass[:,:,None]*.12,shape).copy()
        self.water0=self.water.copy()
        # Five equal thermal volumes. Surface mobile tissue water is
        # 12 percent of total water on either side. An additional 20
        # percent is available in each inner volume. The remaining 16
        # percent is bound in the outer volumes on this time scale.
        self.inner_water=np.broadcast_to(.76*self.regional_mass[:,:,None]*.2,(14,N,3)).copy()
        self.initial_inner_water=self.inner_water.copy()
        self.vented_inner=np.zeros_like(self.inner_water)
        self.pan_C=AIR
        self.pan_capacity=PAN_C
        self.fixed_C={'light_board':AIR,'plate':AIR}
        self.fixed_capacity={'light_board':2000.,'plate':620.}
        self.fixed_Q={k:0. for k in self.fixed_C}
        self.butter_C=6.
        self.butter_j=0.
        self.buffer_enthalpy=np.zeros(14)
        self.carried_butter_J=np.zeros(14)
        self.butter_loss_J=0.
        self.butter_issued=0.
        self.butter_water=0.
        self.carried_water=np.zeros(14)
        self.butter_impact_x=0.
        self.butter_hA=0.
        self.molten_area=0.
        self.absorbed_kg=np.zeros(14)
        self.wicking=[]
        self.butter_melt=0.
        self.butter_vapor=0.
        self.garlic_toast=0.
        self.garlic_xyz=np.zeros(3)
        self.garlic_cut_J=0.
        self.garlic_germ_kg=5.6840348786418704e-05
        self.germ_pull_J=0.
        self.garlic_bonds=np.zeros((4,12))
        self.heat_J=np.zeros_like(self.brown)
        self.contact_s=np.zeros_like(self.brown)
        self.first=np.full(14,-1,int)
        self.flip=np.full(14,-1,int)
        self.last=np.full(14,-1,int)
        self.initial_side=np.full(14,-1,int)
        self.reversed_streak=np.zeros(14,int)
        self.energy={'vapor_sensible_above_6':0.,'burner':0.,'environment':0.,'latent':0.,'butter':0.,'fluids':0.}
        self.sound_log=[]
        self.steam_sources={}
        self.contacts=[]
        self.acoustic_events=[]
        self.mass_ids={uid:i for i,uid in enumerate(IDS)}
        self.implement_mass={}
        self.piece_events=[]
        self.watts=0.
        self.last_force=np.zeros(shape)
        # Per-side first moments of *measured* hot support pressure in
        # station coordinates plus the normal impulse (m N s, m N s, N s).
        self.imprint=np.zeros((14,6,2,3))
        self.support=[set() for _ in IDS]
        self.sliding_m=np.zeros(14)
        self.marinated_kg=np.zeros(14)
        self.mixing_work_J=np.zeros(14)
        self.cutmask=0
        self.side_heat=np.zeros(shape)
        self.vapour_by_face_kg=np.zeros(shape)
        self.fallout=[]
        self.film_h=np.zeros(shape)
        self.film_radius=0.
        self.film_spread_speed=0.
        self.film_origin=np.zeros(2)

    def release(self,i,work,travel):
        if not self.has_vein[i] or work<=0 or not np.isfinite([work,travel]).all():
            raise ValueError('invalid attachment release')
        self.has_vein[i]=False
        self.fracture[i]=float(work)
        self.ledger.move(IDS[i],IDS[i],'pick',self.veins[i])
        proportions=self.regional_mass[i]/self.mass[i]
        self.capacity[i]-=self.veins[i]*3750.*proportions[:,None]/5
        self.piece_events.append((self.tick,IDS[i],'vein_detached',float(travel),float(work)))

    def flow(self,s):
        if (not np.isfinite([s.kg_s,s.velocity_m_s,s.temperature_C,*s.xyz_m]).all()
              or s.kg_s<0 or s.lot not in self.ledger.initial or s.lot in IDS):
            raise ValueError('invalid mass stream')
        m=self.ledger.move(s.lot,s.src,s.dst,s.kg_s*DT)
        if not m:return
        (self.audio_events or self.ears).friction(.5*m*s.velocity_m_s**2,s.lot,s.xyz_m[0])
        if s.dst=='skillet' and s.lot=='olive_oil':
            old=self.ledger.balance['skillet','olive_oil']-m
            self.film_origin=(self.film_origin*old+m*np.asarray(s.xyz_m[:2]))/(old+m)
            # Initial radius of a parcel at impact. Subsequent spreading
            # depends on actual liquid depth and gravitational wave speed.
            self.film_radius=max(self.film_radius,np.cbrt(.75*m/(np.pi*910.)))
        if s.dst=='skillet' and s.lot=='salted_butter':
            self.butter_impact_x=(self.butter_impact_x*self.butter_issued+s.xyz_m[0]*m)/(self.butter_issued+m)
            self.butter_issued+=m
            self.butter_water+=.16*m
        if s.dst=='skillet' and s.lot!='salted_butter':
            cap=m*({'olive_oil':1980,'garlic':3300}.get(s.lot,3600))
            self.pan_C=(self.pan_capacity*self.pan_C+s.temperature_C*cap)/(self.pan_capacity+cap)
            self.pan_capacity+=cap
            self.energy['fluids']+=cap*s.temperature_C
        if s.dst in IDS:
            i=IDS.index(s.dst)
            if s.lot=='parsley':
                site=(i,s.station,s.face)
                self.condiment['parsley'][site]+=m
                field=(i,s.station,s.face*4)
                self.capacity[field]+=m*3600.
                self.T[field]+=(s.temperature_C-self.T[field])*m*3600./self.capacity[field]
                self.energy['fluids']+=s.temperature_C*m*3600.
            if s.lot=='water':
                # Single-pass rinse and dissolved wash effluent, followed
                # by a thin retained water layer and independent paper uptake.
                temp=self.T[i,:,::4]
                cap=m*4180/12
                q=cap*(s.temperature_C-temp)/(1+cap/self.capacity[i,:,::4])
                temp+=q/self.capacity[i,:,::4]
                self.energy['fluids']+=float(q.sum())
                for lot in ('wash_salt','wash_potato_starch'):
                    self.ledger.move(lot,s.dst,'drain',self.ledger.balance[s.dst,lot]*(-np.expm1(-m/.002)))
                self.starch[i]*=np.exp(-m/.002)
                self.ledger.move('water',s.dst,'drain',max(0.,self.ledger.balance[s.dst,'water']-.00034))
                nextfilm=self.ledger.balance[s.dst,'water']/12
                self.capacity[i,:,::4]+=4180.*(nextfilm-self.wet[i])
                self.wet[i]=nextfilm
            if s.lot=='cake_flour':
                # A finite cloud strikes only the upward-facing side. Local
                # wetness limits retention. Bounce and excess stay on board.
                side=s.face
                weight=np.exp(-.5*((np.arange(6)-s.station)/1.93)**2)*self.area[i]
                available=(.166+.165*np.clip(self.wet[i,:,side]/.000028,0.,1.))*self.area[i]
                accepted=np.minimum(m*weight/weight.sum(),np.maximum(0.,available-self.adhesion[i,:,side]))
                self.adhesion[i,:,side]+=accepted
                rejected=self.ledger.move('cake_flour',s.dst,'light_board',max(0.,m-accepted.sum()))
                if rejected>0:self.fallout.append((self.tick,s.xyz_m,rejected,s.velocity_m_s))

    def contact(self,c,load,sfx):
        if (not all(map(math.isfinite,(*c.xyz_m,*c.normal_xyz,c.normal_N,c.slip_m_s,c.approach_m_s,
                        c.tangential_N,c.separation_m,c.offset_s)))
            or c.normal_N<0 or not 0<=c.station<N or c.face not in (0,1)
            or not 0<=c.offset_s<DT or abs(math.hypot(*c.normal_xyz)-1)>.01):
            raise ValueError('invalid contact')
        if c.normal_N==0:return
        f=min(abs(c.tangential_N),FRICTION.get(c.a,.35)*c.normal_N)
        impact=max(0,c.approach_m_s)*c.normal_N*DT*.5
        work=f*abs(c.slip_m_s)*DT
        if impact>1.e-10:
            # In sustained support the normal impulse contains gravity
            # and preload, neither of which is incident impact energy.
            # Bound the audible part by the relative translational energy
            # of the two real participants. Preserve the measured impulse
            # and work for contact, fracture, heat and motion.
            speed=max(0.,c.approach_m_s)
            inverse=0.
            for key in (c.a,c.b):
                ix=self.mass_ids.get(key)
                if ix is not None:
                    inverse+=1./(self.ledger.resident(key)+self.marinated_kg[ix])
                elif key in self.implement_mass:inverse+=1./self.implement_mass[key]
            acoustic=min(impact,.5*speed**2/inverse) if inverse else impact
            if acoustic>1.e-10:
                onset=round(c.offset_s*48000)
                self.acoustic_events.append((self.tick,c.a,c.b,onset,impact,acoustic,c.xyz_m[0]))
                (self.audio_events or self.ears).impact(acoustic,c.a,c.xyz_m[0],onset)
        if abs(c.slip_m_s)>.0005 and work>1e-10:(self.audio_events or self.ears).friction(work,c.a,c.xyz_m[0])
        self.contacts.append((self.tick,vars(c).copy(),c.normal_N*DT,f*DT,impact,work))
        if c.b=='garlic':
            if c.a=='knife':
                self.garlic_cut_J+=impact+work
                ix=min(11,max(0,int((c.xyz_m[0]-self.garlic_xyz[0]+.015)/.03*12)))
                self.garlic_bonds[c.station%4,ix]+=impact+work
            if c.a=='pick' and self.garlic_cut_J>.002:
                self.germ_pull_J+=work
                if self.germ_pull_J>.0005:
                    self.ledger.move('garlic','stock','spent_germ',max(0.,self.garlic_germ_kg-self.ledger.balance['spent_germ','garlic']))
            return
        if c.b not in IDS:return
        i=IDS.index(c.b)
        self.support[i].add(c.a)
        site=i,c.station,c.face
        self.press[site]=max(self.press[site],min(.26,c.normal_N/(self.area[i,c.station]*95000)))
        if c.a=='skillet':
            # Faces are link-local. Different links may contact different
            # sides, and one station may roll within a controller interval.
            # Preserve both measured impulses and each local thermal flux.
            load[site]+=c.normal_N
            sfx[i]=c.xyz_m[0]
            w=(1-np.exp(-DT*(.06+3*abs(c.slip_m_s))))*min(c.normal_N/.03,1)
            for lot in ('olive_oil','garlic','salted_butter','parsley'):
                avail=self.ledger.balance['skillet',lot]
                if lot=='salted_butter':avail*=self.butter_melt
                cap={'olive_oil':.00046,'salted_butter':.00043,'garlic':.00023,'parsley':.000181}[lot]
                room=max(0.,cap-self.ledger.balance[c.b,lot])
                before=self.ledger.balance['skillet',lot]
                if lot in ('garlic','parsley'):
                    kg=self.solids.collect(self,c,lot,room) if avail>1.e-12 else 0.
                else:
                    kg=self.ledger.move(lot,'skillet',c.b,min(room,avail*w/100.))
                if kg>0:
                    if lot=='salted_butter':
                        carried=min(self.butter_j,kg*(MELT+2400*(self.butter_C-6)))
                        self.butter_j-=carried
                        self.carried_butter_J[i]+=carried
                        # Emulsion leaves with the retained film. The
                        # same moisture cannot boil twice in the pan.
                        water=min(self.butter_water,self.butter_water*kg/before)
                        self.butter_water-=water
                        self.carried_water[i]+=water
                        temp=self.butter_C;cp=2400.
                    else:
                        temp=self.pan_C;cp={'olive_oil':1980.,'garlic':3300.,'parsley':3600.}[lot]
                        self.pan_capacity-=kg*cp
                    index=(i,c.station,c.face*4)
                    prior=self.capacity[index]
                    self.capacity[index]+=kg*cp
                    self.T[index]+=(temp-self.T[index])*kg*cp/self.capacity[index]
                    self.buffer_enthalpy[i]+=temp*kg*cp
                    self.oil[site]+=kg
                    self.condiment[lot][site]+=kg
            if self.pan_C>=90:
                self.contact_s[site]+=DT if load[site]==c.normal_N else 0.
                if self.first[i]<0:self.first[i]=self.tick
                self.last[i]=self.tick
        elif c.a in self.fixed_C:
            # Passive support energy budget, coupled both ways.
            k=c.a
            index=(i,c.station,c.face*4)
            # The wet glaze couples a hot portion to ceramic more strongly
            # than the dry cutting board. Both supports absorb exactly the
            # energy given up by the contact cell.
            hc=385. if k=='plate' else 145.
            conductance=hc*self.area[i,c.station]*min(c.normal_N/.018,1.)
            q=DT*conductance*(self.fixed_C[k]-self.T[index])
            self.T[index]+=q/self.capacity[index]
            self.fixed_C[k]-=q/self.fixed_capacity[k]
            self.fixed_Q[k]+=q
        elif c.a=='pick' and self.has_vein[i]:
            self.pull[i]=max(0.,c.separation_m)
            tension=min(.65,c.normal_N,28*self.pull[i])
            self.fracture[i]+=max(0,tension-.065)*abs(c.slip_m_s)*DT
            if self.fracture[i]>.0011:
                self.release(i,self.fracture[i],self.pull[i])
        elif c.a=='hand':
            self.sliding_m[i]+=DT*abs(c.slip_m_s)
            for lot in ('wash_salt','wash_potato_starch','marinade_salt','sake','black_pepper'):
                origin='wash_bowl' if lot.startswith('wash_') else 'mix_bowl'
                remaining=self.ledger.balance[origin,lot]
                kg=self.ledger.move(lot,origin,c.b,remaining*(-np.expm1(-work*3.5)))
                if kg and lot=='sake':self.mixing_work_J[i]+=work
                if lot=='wash_potato_starch':self.starch[site]+=kg
        if c.a=='paper':
            sponge=max(.006-self.ledger.balance['paper','water'],0)
            # Capillary wicking propagates along the contacted wet face.
            film=self.wet[i,:,c.face]
            local=film*np.exp(-abs(np.arange(6)-c.station)/1.8)
            take=min(float(local.sum()),sponge,c.normal_N*DT*.0039)
            if take>0:
                actual=self.ledger.move('water',c.b,'paper',take)
                removed=np.minimum(film,local*(actual/local.sum()))
                self.capacity[i,:,4*c.face]-=removed*4180.
                film-=removed
                self.absorbed_kg[i]+=actual
                if actual:self.wicking.append((c.xyz_m,actual))
        elif c.a=='sifter':
            maxfilm=self.area[i,c.station]*.32
            available=max(0,maxfilm-self.adhesion[site])
            self.adhesion[site]+=self.ledger.move('cake_flour','sifter',c.b,available*(-np.expm1(-10*DT*c.normal_N)))

    def cold_diffusion(self,h):
        # Unloaded pan at ambient, no film or butter, no burner, all
        # cells below onset. Surface, axial and lateral fluxes still
        # run every thermal substep, in the original floating order.
        # No pressure, carrier or mass exchanges are bypassed.
        if np.any(self.capacity<=0):raise ArithmeticError('exhausted surface heat capacity')
        coeff=12.*self.area[:,:,None]
        axial=(.49*self.area*5/self.thickness)[:,:,None]
        self.side_heat.fill(0.)
        for _ in range(self.substeps):
            air=coeff*(AIR-self.T[:,:,::4])*h
            energy=np.zeros_like(self.T)
            energy[:,:,::4]+=air
            conduction=np.diff(self.T,axis=2)*axial*h
            energy[:,:,:-1]+=conduction
            energy[:,:,1:]-=conduction
            lateral=np.diff(self.T,axis=1)*.00115*h
            energy[:,:-1]+=lateral
            energy[:,1:]-=lateral
            self.T+=energy/self.capacity
            if not np.all(self.T<=43.):raise ArithmeticError('unexpected cold thermal bound')
            self.energy['environment']+=air.sum()
        return np.zeros(len(IDS))

    def heat(self,load,h):
        # Explicit face/centre diffusion with equal and opposite inter-cell flux.
        edges=self.T[:,:,::4]
        fraction=np.clip(np.sqrt(load/.025),0,1)
        wet=np.clip(self.water/self.water0,0,1)
        hc=np.maximum(PAN_H*fraction,self.film_h)/(1+self.adhesion/(self.area[:,:,None]*.75))
        contact=hc*self.area[:,:,None]*(self.pan_C-edges)*h
        air=12*(1-fraction)*self.area[:,:,None]*(AIR-edges)*h
        self.heat_J+=contact
        self.side_heat=contact/h
        # Steam combines available free surface liquid and mobile tissue water.
        requested=np.maximum(edges-89.,0)*self.area[:,:,None]*.00045*h
        surface_loss=np.minimum(self.wet,requested)
        self.wet-=surface_loss
        self.wet_vapor+=surface_loss.sum((1,2))
        internal_loss=np.minimum(self.water,(requested-surface_loss)*wet)
        self.water-=internal_loss
        kg=surface_loss+internal_loss
        self.vapour_by_face_kg+=kg
        energy=np.zeros_like(self.T)
        energy[:,:,::4]+=contact+air-LATENT*kg
        axial=.49*self.area*5/self.thickness
        conduction=np.diff(self.T,axis=2)*axial[:,:,None]*h
        energy[:,:,:-1]+=conduction
        energy[:,:,1:]-=conduction
        lateral=np.diff(self.T,axis=1)*.00115*h
        energy[:,:-1]+=lateral
        energy[:,1:]-=lateral
        self.T+=energy/self.capacity
        # Each vaporized parcel carries its own sensible enthalpy in
        # addition to the latent term. Remove its thermal mass once.
        self.energy['vapor_sensible_above_6']+=float((kg*(edges-6.)*4180.).sum())
        self.capacity[:,:,::4]-=kg*4180.
        # Atmospheric phase balance in the interior, separate from
        # surface evaporation. Saturation consumes only the excess local
        # enthalpy, and cannot continue after the local water is spent.
        interior=self.T[:,:,1:-1]
        if interior.max()>100.:
            cap=self.capacity[:,:,1:-1]
            excess=np.maximum(0.,interior-100.)*cap
            steam=np.minimum(self.inner_water,excess/LATENT)
            interior-=steam*LATENT/cap
            self.inner_water-=steam
            self.vented_inner+=steam
            self.energy['vapor_sensible_above_6']+=float((steam*(interior-6.)*4180.).sum())
            cap-=steam*4180.
            # Vent to the nearer face. A centre-cell release splits
            # equally. The ledger, sound and plume each see one parcel.
            vent=steam[:,:,[0,2]]+.5*steam[:,:,1:2]
            self.vapour_by_face_kg+=vent
            kg+=vent
        if np.any(self.capacity<=0):raise ArithmeticError('exhausted surface heat capacity')
        self.exposure+=h*np.maximum(self.T-43,0)
        k=.015*np.exp(np.clip((self.T-54.)/5.45,-20.,6.))*(self.T>43)
        self.set+=(1-self.set)*(-np.expm1(-h*k))
        browning=.015*fraction*np.maximum(0.,(edges-108.)/17)**1.5*(1-.83*wet)
        self.brown+=(1-self.brown)*(-np.expm1(-h*browning))
        if self.ledger.balance['skillet','garlic']>0:
            self.garlic_toast+=(1-self.garlic_toast)*(-np.expm1(-.0031*h*(max(self.pan_C-106.,0.)/53.)**1.55))
        # Narrow butter transition at 32 C. The hot pan pays sensible,
        # latent and vapour heat. Stock butter cannot melt outside the pan.
        m=self.ledger.balance['skillet','salted_butter']
        butter=0.
        if m>1e-9:
            # The solid footprint shrinks with remaining solid volume.
            # Account separately for the area wetted by the mobile
            # fraction. Heat crosses its current oil thickness and a
            # boundary resistance estimated as 0.68 mm equivalent oil.
            # All heat input is debited from the pan below.
            solid=(m*(1.-self.butter_melt)/910.)**(2./3.)
            mobile=m*self.butter_melt
            volume=(mobile+self.ledger.balance['skillet','olive_oil'])/910.
            depth=volume/(np.pi*max(.005,self.film_radius)**2)
            self.molten_area=mobile/910./max(.00009,depth)
            self.butter_hA=1900.*solid+self.molten_area*.172/(.00068+depth)
            butter=np.clip(self.butter_hA*(self.pan_C-self.butter_C)*h,0.,m*2400*max(0,self.pan_C-self.butter_C))
            self.butter_j+=butter
            specific=self.butter_j/m
            self.butter_melt=np.clip((specific-26*2400)/MELT,0,1)
            self.butter_C=6+(specific-MELT*self.butter_melt)/2400
            boil=max(0.,self.butter_C-100.)*m*2400./LATENT
            mist=max(0.,self.butter_C-95.)*m*.006*h
            vapor=min(self.butter_water,max(boil,mist),max(0.,self.butter_j)/(LATENT+max(0.,specific)))
            if vapor:
                self.butter_vapor+=self.ledger.move('salted_butter','skillet','vapor',vapor)
                self.butter_j-=vapor*(LATENT+specific)
                self.butter_loss_J+=vapor*(LATENT+specific)
                self.butter_water-=vapor
                self.butter_C=6.+(self.butter_j/(m-vapor)-MELT*self.butter_melt)/2400.
        pan_air=(AIR-self.pan_C)*1.68*h
        self.pan_C+=(self.watts*h+pan_air-contact.sum()-butter)/self.pan_capacity
        self.energy['burner']+=self.watts*h
        self.energy['environment']+=air.sum()+pan_air
        self.energy['latent']+=kg.sum()*LATENT
        self.energy['butter']+=butter
        return kg.sum(axis=(1,2))

    def step(self,sample):
        if not np.isfinite(sample.watts) or not 0<=sample.watts<=1800:raise ValueError('burner range')
        self.tick+=1
        self.ledger.tick=self.tick
        self.watts=sample.watts
        self.support=[set() for _ in IDS]
        self.press*=np.exp(-DT/.19)
        load=np.zeros_like(self.last_force)
        x=np.zeros(14)
        for stream in sample.streams:self.flow(stream)
        for contact in sample.contacts:self.contact(contact,load,x)
        mobile=self.ledger.balance['skillet','olive_oil']+self.butter_melt*self.ledger.balance['skillet','salted_butter']
        self.film_spread_speed=0.
        if mobile>1.e-9 and self.film_radius<.1125:
            self.film_radius=max(.005,self.film_radius)
            depth=mobile/(910.*np.pi*self.film_radius**2)
            self.film_spread_speed=min((.1125-self.film_radius)/DT,.49*np.sqrt(9.81*depth))
            self.film_radius+=self.film_spread_speed*DT
        if self.pan_C>=90:
            # A reversal requires three consecutive dominant reverse loads.
            # A lightly grazing tail cannot mark the entire animal as turned.
            by_face=load.sum(axis=1)
            total=by_face.sum(axis=1)
            side=np.argmax(by_face,axis=1)
            certain=(total>.01)&(by_face.max(axis=1)>.80*total)
            establish=certain&(self.initial_side<0)
            self.initial_side[establish]=side[establish]
            reverse=certain&(side!=self.initial_side)
            self.reversed_streak=np.where(reverse,self.reversed_streak+1,0)
            self.flip[(self.flip<0)&(self.reversed_streak>=3)]=self.tick
        else:self.reversed_streak.fill(0)
        # Diffusive uptake continues only with available local liquid.
        for i,uid in enumerate(IDS):
            available=self.ledger.balance[uid,'sake']
            if available>0:
                kg=min(available,max(0,.055*self.mass[i]-self.marinated_kg[i])*(-np.expm1(-DT/225)))
                self.marinated_kg[i]+=self.ledger.move('sake',uid,uid+'_bound',kg)
        self.last_force=load
        before=self.butter_vapor
        self.wet_vapor.fill(0.)
        self.vapour_by_face_kg.fill(0.)
        if (getattr(self,'validation_gap',False) and self.pan_C==AIR and not self.watts
                and not self.ledger.balance['skillet','salted_butter'] and not self.ledger.balance['skillet','garlic']
                and not load.any() and not self.film_h.any() and self.T.max()<42.):
            lost=self.cold_diffusion(DT/self.substeps)
        else:
            lost=sum(self.heat(load,DT/self.substeps) for _ in range(self.substeps))
        self.steam_sources={}
        # Current steam flux is a physical output of this very step. Hand
        # it to the camera independently of rendering its acoustic effect.
        self.butter_steam_kg=float(self.butter_vapor-before)
        for i in np.flatnonzero(lost):
            if self.wet_vapor[i]>0:self.ledger.move('water',IDS[i],'vapor',self.wet_vapor[i])
            self.ledger.move(IDS[i],IDS[i],'vapor',max(0.,lost[i]-self.wet_vapor[i]))
            if self.audio_events is not None:
                self.audio_events.steam_inputs.append((IDS[i],lost[i],x[i]))
                continue
            event=self.ears.steam(lost[i],x[i])
            if event is not None:self.steam_sources[IDS[i]]=event
        if self.audio_events is not None:
            events,self.audio_events=self.audio_events,None
            events.steam_inputs.append(('salted_butter',self.butter_vapor-before,self.butter_impact_x))
            events.loss=float(lost.sum())
            return events
        event=self.ears.steam(self.butter_vapor-before,self.butter_impact_x)
        if event is not None:self.steam_sources['salted_butter']=event
        audio=self.ears.read()
        self.sound_log.append((self.tick,float(np.sqrt(np.mean(audio.astype(float)**2))),float(lost.sum()),float(self.butter_vapor-before)))
        return audio

    def geometry(self,i):
        return Spec(i).surfaces(self.set[i],self.brown[i],np.clip(self.oil[i]/.000048,0,1),
                              self.water[i]/self.water0[i],self.press[i],self.pull[i])

    def state(self):
        pieces=[]
        for i,uid in enumerate(IDS):
            pieces.append(dict(id=uid,mass_g=(self.ledger.resident(uid)+self.marinated_kg[i])*1000,
                core_C=float(self.T[i,:,2].min()),surface_C=float(self.T[i,:,::4].mean()),
                paper_uptake_kg=self.absorbed_kg[i],wet_kg=self.wet[i].tolist(),
                coating_g=float(self.adhesion[i].sum()*1000),cooked_fraction=float(self.set[i].mean()),
                heat_dose=float(self.exposure[i].mean()),browned_fraction=float(self.brown[i].mean()),
                opaque_centre=bool(self.set[i,:,2].min()>.88),vein=bool(self.has_vein[i]),
                first_contact_tick=int(self.first[i]),turn_tick=int(self.flip[i]),last_contact_tick=int(self.last[i]),
                reverse_contact=bool(self.flip[i]>=0),in_pan='skillet' in self.support[i],
                plated='plate' in self.support[i],support=sorted(self.support[i]),
                contact_moments=self.imprint[i].tolist(),contact_s=self.contact_s[i].tolist(),face_J=self.heat_J[i].tolist(),
                set_by_cell=self.set[i].tolist(),temperature_C=self.T[i].tolist(),
                water_kg=self.water[i].tolist(),inner_water_kg=self.inner_water[i].tolist(),vented_inner_kg=self.vented_inner[i].tolist(),vapour_by_face_kg=self.vapour_by_face_kg[i].tolist(),flour_kg=self.adhesion[i].tolist(),
                adhered_lots_kg={name:a[i].tolist() for name,a in self.condiment.items()},
                deposited_kg=self.oil[i].tolist(),starch_kg=self.starch[i].tolist(),
                fracture_J=float(self.fracture[i]),sake_bound_kg=self.marinated_kg[i]))
        return dict(tick=self.tick,pieces=pieces,solid_deposits=self.solids.state(self),pan_C=self.pan_C,watts=self.watts,steam_sources=self.steam_sources,
                    film_radius_m=self.film_radius,film_origin_xy_m=self.film_origin.tolist(),
                    spreading_m_s=self.film_spread_speed,
                    supports_C=dict(self.fixed_C),support_heat_J=dict(self.fixed_Q),
                    carried_sensible_J=self.buffer_enthalpy.tolist(),carried_butter_enthalpy_J=self.carried_butter_J.tolist(),
                    butter_enthalpy_J=self.butter_j,butter_vapor_loss_J=self.butter_loss_J,
                    butter_emulsion_water_kg=self.butter_water,butter_emulsion_carry_kg=self.carried_water.tolist(),
                    butter_emitted_water_kg=self.butter_vapor,butter_film_area_m2=self.molten_area,butter_conductance_W_K=self.butter_hA,
                    garlic_toast=self.garlic_toast,butter_melt=self.butter_melt,butter_C=self.butter_C,energy_J=dict(self.energy),
                    residual_kg=self.ledger.residual(),garlic_work_J=self.garlic_bonds.tolist())
