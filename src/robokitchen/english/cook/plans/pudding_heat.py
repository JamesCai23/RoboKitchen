"""04C1. Open heat balances for a carrier, two tins, oil and eight puddings.

All parameters are engineering estimates. Oil shares the measured tin's metal
node. A bounded amount of rim and core water can vaporise. The steam-driven
rim response is a reduced material model on a rigid contact core.
"""
from __future__ import annotations
import math
import numpy as np

from . import meter as m
from .oven import _seated,_exposure,AIR_CAP,RACK_CAP,LATENT

ALLOY_G=165.
CARRIER_G=390.
METAL_CAP=.90
CP=3.36


def rack(row,site):
    xyz,rot=m.point(row,m.CARRIER)
    touches={pair:rec for pair,rec in row['contacts'].items()
             if m.CARRIER in pair.split('/') and rec[0]>1.e-9}
    return _seated(site,xyz,rot[2,2],touches)


class Food:
    def __init__(self,grams,entrainment):
        self.grams=grams
        self.gas=entrainment
        self.C=self.core=22.
        self.dry=self.wet=self.brown=self.set_frac=0.
        self.puff=0.
        self.q=0.

    @property
    def vapor(self):
        return self.dry+self.wet

    @property
    def energy(self):
        return self.grams*CP*(.23*(self.C-22.)+.77*(self.core-22.))+LATENT*self.vapor

    def step(self,dt,hot,tin,touch):
        cap=CP*self.grams
        # Effective exposed area increases as the outer rim curls up.
        exposed=.00255+.0017*self.puff
        air=_exposure(hot,self.C,exposed)*dt
        metal=.55*(tin-self.C)*dt if touch else 0.
        link=.47*(self.C-self.core)*dt
        self.C+=(air+metal-link)/(.23*cap)
        self.core+=link/(.77*cap)
        for k,v,w,limit in [('C','dry',.23,.055),('core','wet',.77,.21)]:
            temp=getattr(self,k)
            vap=getattr(self,v)
            dv=min(max(0.,temp-100.)*w*cap/LATENT,max(0.,limit*self.grams-vap))
            setattr(self,k,temp-dv*LATENT/(w*cap))
            setattr(self,v,vap+dv)
        self.brown+=(1.-self.brown)*(-math.expm1(-.000035*dt*max(0.,self.C-126.)))
        self.set_frac+=(1.-self.set_frac)*(-math.expm1(-.0005*dt*max(0.,self.core-60.)))
        self.puff=self.gas*self.set_frac*(-math.expm1(-1.15*self.vapor))
        self.q+=air+metal
        return air,metal


class Assembly:
    def __init__(self,site):
        self.site=site
        self.batch=m.Batch()
        self.food={}
        self.tray=22.
        self.tin=np.array([22.,22.])
        self.oil=np.zeros(2)
        self.air=22.
        self.metal=22.
        self.draw=0.
        self.loss=0.
        self.seated=False
        self.both=False
        self.all_on=False
        self.on_plate=False
        self.released=[]
        self.residual=0.
        self.heated=0.
        self.support_s=np.zeros(8)
        self.prev={}
        self.longest=0.
        self.longest_run=0.

    @property
    def stored(self):
        cap=ALLOY_G*METAL_CAP+self.oil*2.
        return ((self.tray-22.)*CARRIER_G*METAL_CAP+float((cap*(self.tin-22.)).sum())
                +sum(p.energy for p in self.food.values()))

    def step(self,row):
        o=row['oven']
        dt=.05 if row['t'] else 0.
        air=o['air0_C']
        metal=o['rack0_C']
        self.seated=rack(row,self.site)
        spawn=self.batch.update(row,self.tin,self.seated)
        new=self.batch.wells[:,3].reshape(2,4).sum(1)
        # Oil starts at room temperature, mixing with the thermal metal node.
        cap=ALLOY_G*METAL_CAP+2.*new
        self.tin=22.+(self.tin-22.)*(ALLOY_G*METAL_CAP+2.*self.oil)/cap
        self.oil=new
        tray_pos,_=m.point(row,m.CARRIER)
        inside=math.dist(tray_pos,self.site['rack_xyz'])<.13
        ambient=air if inside else 22.
        qc=_exposure(ambient,self.tray,.048)*dt
        qr=3.8*(metal-self.tray)*dt if self.seated else 0.
        conduction=0.
        air_total=qc
        deltas=[]
        on=[]
        for i,tin in enumerate(m.TINS):
            coupled=m.impulse(row,m.CARRIER,tin)>1.e-9
            pos,R=m.point(row,tin)
            on.append(bool(coupled and R[2,2]>.96 and math.dist(pos,tray_pos)<.115))
            qt=7.5*(self.tray-self.tin[i])*dt if coupled else 0.
            qa=_exposure(ambient,self.tin[i],.030)*dt
            conduction+=qt
            deltas.append(qa+qt)
            air_total+=qa
        self.both=all(on)
        support=[]
        plated=[]
        speed=0.
        for i,food in self.food.items():
            j=i//4
            item=row['pieces'][2+self.batch.filled.index(i)]
            p=item['xyz']
            centre,R=m.well(row,i)
            local=R.T@(np.asarray(p)-centre)
            touching=m.impulse(row,m.name(i),m.TINS[j])>1.e-9
            contained=touching and np.linalg.norm(local[:2])<.018 and .002<local[2]<.033
            supported=bool(contained and on[j])
            support.append(supported)
            on_plate=m.impulse(row,m.name(i),m.PLATE)>1.e-9 and math.dist(p,row['plate_xyz'])<.171
            plated.append(on_plate)
            if on_plate and i not in self.released:
                self.released.append(i)
            if self.seated and supported:
                self.support_s[i]+=dt
            if i in self.prev:
                speed=max(speed,math.dist(p,self.prev[i])/.05)
            self.prev[i]=p
            qa,qt=food.step(dt,ambient,self.tin[j],touching)
            air_total+=qa
            deltas[j]-=qt
        self.tray+=(qc+qr-conduction)/(CARRIER_G*METAL_CAP)
        self.tin+=np.asarray(deltas)/cap
        air_debit=air_total if inside else 0.
        self.air=air-air_debit/AIR_CAP
        self.metal=metal-qr/RACK_CAP
        self.draw+=air_debit+qr
        if not inside:
            self.loss-=air_total
        self.residual=self.draw-self.loss-self.stored
        self.on_plate=len(plated)==8 and all(plated)
        self.all_on=len(support)==8 and all(support)
        door=abs(self.site['oven_joint']['target'])*o['door']
        if self.seated and self.all_on and door<=2. and 215.<=self.air<=245.:
            self.heated+=dt
            self.longest_run+=dt
            self.longest=max(self.longest,self.longest_run)
        else:
            self.longest_run=0.
        values=self.batch.signals(self.tin,self.seated and self.both)
        values.update(oven_effective_C=self.air,door_angle_deg=door,
            tins_in_oven_count=2 if self.seated and self.both and self.all_on else 0,
            active_power_W=max(0.,(o['oven_J']-getattr(self,'previous_J',0.))*20.),
            puffed_count=sum(int(p.puff>=.67) for p in self.food.values()),
            min_brown_frac=min((p.brown for p in self.food.values()),default=0.),
            unheld_fraction=float(not row.get('fixture')),
            support_fraction=float(sum(a or b for a,b in zip(plated,support))/8.),
            max_speed_m_s=speed,plated_count=sum(int(v) for v in plated))
        self.previous_J=o['oven_J']
        for i in spawn:
            charge=self.batch.wells[i]
            cv,lumps,_=self.batch.pre_dispense
            entrained=max(0.,1.-lumps)*math.exp(-cv)
            self.food[i]=Food(float(charge.sum()-charge[3]),entrained)
        return values,spawn

    def ledger(self):
        return dict(tin_C=self.tin.copy(),tray_C=self.tray,air_C=self.air,rack_C=self.metal,
                    tray_seated=self.seated,stored_J=self.stored,draw_J=self.draw,
                    ambient_J=self.loss,residual_J=self.residual,filled=list(self.batch.filled),
                    oil_g=self.oil.copy(),puff=[f.puff for f in self.food.values()])

    def fates(self,rules):
        plated=np.zeros(6)
        vapor=np.zeros(6)
        for i,p in self.food.items():
            lot=self.batch.wells[i]
            wet=lot*np.array([0.,1.,1.,0.,0.,0.])
            dv=wet*(p.vapor/max(1.e-10,wet.sum()))
            vapor+=dv
            if self.on_plate:
                # The oil film remains in its tin. Do not infer oil absorption.
                plated+=lot-dv
        plated[3]=0.
        inputs=[]
        outputs=[]
        for i,(lot,g) in enumerate(zip(rules['lots'],m.INPUT,strict=True)):
            inputs.append(dict(lot,mass_g=float(g)))
            outputs.append(dict(id=lot['id'],served_g=float(plated[i]),waste_g=float(self.batch.waste[i]),
                evaporated_g=float(vapor[i]),retained_g=max(0.,float(g-plated[i]-vapor[i]-self.batch.waste[i]))))
        return inputs,outputs
