"""Measured dispensing and mixing for 04C1. No commands or desired poses.

The bowl contains distinct raw sectors. A metering cap releases one charge
per inversion. The trajectory until the receiving plane uses measured nozzle
velocity and gravity. A miss stays in the waste ledger.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation

BOWL='ENFlourBowl'
JUG='ENBatterJug'
OIL='ENOilMeter'
MILK='ENMilkMeter'
WHISK='ENWireWhisk'
PICK='ENPastryPad'
TINS=('ENTinWest','ENTinEast')
CARRIER='ENMix'
PLATE='ENDish'
# g for flour, eggs, milk, oil, salt, pepper. Oil density 0.92 g/ml.
INPUT=np.array([140.,200.,200.,18.4,1.,.2])
DOSE=(INPUT.sum()-INPUT[3])/8.
WELLS=np.array([[x,y,0.] for x in (-.0335,.0335) for y in (-.0335,.0335)])
LIP={OIL:.090,MILK:.094,BOWL:.078,JUG:.107}
N=12
# Metered fraction per 50 ms. Flow rates are nominal model values. Each
# segment has its own measured launch geometry and independent receiver.
PARTS={OIL:1,MILK:15,BOWL:17,JUG:9}
SPOUT_RADIUS={OIL:.005,MILK:.006,BOWL:.020,JUG:.0095}



def point(row,n):
    rec=row['tools'][n]
    return np.asarray(rec['xyz_m']),Rotation.from_quat(rec['quat']).as_matrix()


def impulse(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)


def well(row,i):
    pos,rot=point(row,TINS[i//4])
    return pos+rot@WELLS[i%4],rot


def name(i):
    return 'ENPudding%d'%i


def flux(cells,angles,angle,travel):
    """Pairwise conservative shear transport in a polar control volume."""
    scale=.67+.33*np.cos(angles-angle)
    q=.43*(-np.expm1(-18.*scale*travel))
    moved=(np.roll(cells,-1,axis=0)-cells)*q[:,None]
    cells+=moved-np.roll(moved,1,axis=0)
    return scale


def parcel(origin,velocity,dt):
    return origin+dt*velocity-np.array([0.,0.,.5*9.81*dt*dt])


class Batch:
    def __init__(self):
        # Raw flour and four cracked eggs share the bowl, still segregated.
        self.angles=np.arange(N)*math.tau/N
        edges=np.linspace(0.,340.,N+1)
        self.cells=np.zeros((N,6))
        self.cells[:,0]=np.diff(np.minimum(edges,140.))
        self.cells[:,1]=np.diff(np.maximum(edges,140.))
        self.lumps=self.cells[:,0].copy()
        self.stock={OIL:np.array([0.,0.,0.,18.4,0.,0.]),
                    MILK:np.array([0.,0.,200.,0.,1.,.2]),JUG:np.zeros(6)}
        self.wells=np.zeros((8,6))
        self.waste=np.zeros(6)
        self.armed={k:False for k in LIP}
        self.prev={}
        self.in_air=[]
        self.events=[]
        self.chamber={}
        self.filled=[]
        self.at_fill=[]
        self.milk_charge=[]
        self.dry_before_milk=None
        self.pre_dispense=None
        self.last_tip=None
        self.travel=0.
        self.load_s=0.
        self.signature=0
        self.peak=0.
        self.oil_before_load=False
        self.first_oven=None
        self.cv=1.
        self.lump_fraction=1.

    def tracked(self):
        return (self.wells.sum(0)+self.cells.sum(0)+self.waste+sum(self.stock.values())
                +sum((item['g'] for item in self.in_air),np.zeros(6)))

    def metrics(self):
        data=self.cells[:,:3]
        frac=data/np.maximum(1.e-9,data.sum(1)[:,None])
        self.cv=float(np.max(frac.std(axis=0)/np.maximum(frac.mean(axis=0),1.e-9)))
        self.lump_fraction=float(self.lumps.sum()/140.)

    def beat(self,row,dt):
        xyz,Q=point(row,BOWL)
        tip,R=point(row,WHISK)
        rel=Q.T@(tip-xyz)
        prev=self.last_tip
        self.last_tip=rel
        # Fluid drag needs motion relative to the moving bowl as well as
        # mechanical contact of the wire foot with its base. The contact
        # impulse is observable even though the liquid itself is reduced.
        force=impulse(row,WHISK,BOWL)/dt if dt else 0.
        self.peak=max(self.peak,force)
        if (prev is None or force<.015 or not .003<rel[2]<.024 or
                np.linalg.norm(rel[:2])>.050 or (Q.T@R)[2,2]<.75 or Q[2,2]<.95):
            return
        distance=float(np.linalg.norm(rel[:2]-prev[:2]))
        if not .0002<distance<.022:
            return
        self.travel+=distance
        self.load_s+=dt
        weight=flux(self.cells,self.angles,math.atan2(rel[1],rel[0]),distance)
        self.lumps*=np.exp(-3.1*weight*distance)
        self.metrics()
        self.signature+=1

    def release(self,row,k,dt):
        pos,rot=point(row,k)
        mouth=pos+rot[:,2]*LIP[k]
        last=self.prev.get(k)
        self.prev[k]=mouth
        if rot[2,2]>.90:
            self.armed[k]=True
        if not dt or last is None:
            return
        speed=(mouth-last)/dt
        chamber=self.chamber.get(k)
        if chamber is None:
            if rot[2,2]>-.99 or not self.armed[k]:
                return
            if np.linalg.norm(speed)>.020 or math.hypot(*rot[:2,2])>.052:
                return
            self.armed[k]=False
            if k==BOWL:
                charge=self.cells.sum(axis=0)
                if charge.sum()<.01:
                    return
                self.pre_dispense=(self.cv,self.lump_fraction,float(charge[2]))
            else:
                volume=self.stock[k]
                if volume.sum()<.01:
                    return
                size={OIL:2.3,MILK:50.3,JUG:DOSE}[k]
                charge=volume*min(1.,size/volume.sum())
            chamber=dict(total=charge,launched=0,receipts=[],t=row['t'],receiver=None)
            self.chamber[k]=chamber
        count=PARTS[k]
        if chamber['launched']>=count:
            return
        # Closing or moving the meter interrupts its flow. Unreleased mass
        # remains in the actual vessel. No quota is credited on a timeout.
        if rot[2,2]>-.98 or np.linalg.norm(speed)>.10:
            return
        dose=chamber['total']/count
        left=count-chamber['launched']
        if k==BOWL:
            self.cells*=(left-1.)/left
            self.lumps*=(left-1.)/left
        else:
            self.stock[k]-=dose
            self.stock[k][abs(self.stock[k])<1.e-10]=0.
        chamber['launched']+=1
        rate=dose.sum()*1.e-6/(.92 if k==OIL else 1.)/dt
        jet=rate/(math.pi*SPOUT_RADIUS[k]**2)
        self.in_air.append(dict(sender=k,t=row['t'],g=dose,xyz=mouth,v=speed+jet*rot[:,2],
                                section=chamber['launched'],meter_speed=speed,rate=rate))
        self.signature+=1

    def sink(self,row,p,tin_C):
        """Intersect the measured trajectory with the receiver's actual opening."""
        k=p['sender']
        now=row['t']
        dt=now-p['t']
        if dt<=0.:
            return False
        if k in (MILK,BOWL):
            target=BOWL if k==MILK else JUG
            pos,rot=point(row,target)
            plane=pos+rot[:,2]*LIP[target]
            openings=[(target,plane,rot,.063 if target==BOWL else .043)]
        else:
            openings=[]
            for i in range(8):
                base,rot=well(row,i)
                openings.append((i,base+rot[:,2]*.024,rot,.028))
        candidates=[]
        for key,origin,rot,limit in openings:
            if rot[2,2]<.95:
                continue
            height=p['xyz'][2]-origin[2]
            if height<.018:
                continue
            speed=p['v']
            delay=(speed[2]+math.sqrt(speed[2]**2+2.*9.81*height))/9.81
            hit=parcel(p['xyz'],speed,delay)
            if delay<=dt+1.e-10:
                gap=np.linalg.norm((hit-origin)[:2])
                if gap<limit:
                    candidates.append((gap,key,hit,delay))
        if not candidates and dt<.4:
            return False
        destination=None
        dose=p['g']
        chamber=self.chamber.get(k)
        if candidates:
            gap,key,hit,delay=min(candidates)
            p.update(impact=hit,fall_s=delay,off_axis_m=gap)
            if key==BOWL:
                if self.dry_before_milk is None:
                    self.dry_before_milk=(self.cv,self.lump_fraction)
                self.cells[:3]+=dose[None,:]/3.
                if p.get('section',1)==1:
                    self.milk_charge.append(now)
                self.metrics()
                destination=key
            elif key==JUG:
                self.stock[JUG]+=dose
                destination=key
            elif k==OIL and self.wells[key,3]<.002 and key not in self.filled:
                self.wells[key]+=dose
                destination=key
            elif k==JUG and key not in self.filled:
                if not chamber or chamber['receiver'] in (None,key):
                    self.wells[key]+=dose
                    if self.wells[key].sum()-self.wells[key,3]>.98*DOSE:
                        self.filled.append(key)
                        self.at_fill.append(float(tin_C[key//4]) if self.wells[key,3]>2.20 else 0.)
                    destination=key
        if destination is None:
            self.waste+=dose
        receipt=dict(p,receiver=destination,contact_s=now)
        if not chamber:
            self.events.append(receipt)
        else:
            arrivals=chamber['receipts']
            arrivals.append(receipt)
            if destination is not None:
                chamber['receiver']=destination
            if len(arrivals)==PARTS[k]:
                good=all(a['receiver']==destination for a in arrivals)
                event=dict(sender=k,t=chamber['t'],g=chamber['total'],contact_s=now,
                           receiver=destination if good else None,sections=arrivals)
                if all('off_axis_m' in a for a in arrivals):
                    event['off_axis_m']=max(a['off_axis_m'] for a in arrivals)
                self.events.append(event)
                del self.chamber[k]
        self.signature+=1
        return True

    def update(self,row,tin_C,seated):
        dt=.05 if row['t'] else 0.
        if not self.pre_dispense:
            self.beat(row,dt)
        if self.first_oven is None and seated:
            self.first_oven=row['t']
            self.oil_before_load=bool(np.all(self.wells[:,3]>2.20) and not self.filled)
        if len(self.filled)==8 and not self.chamber and not self.in_air and self.stock[JUG].sum()<.001:
            return []
        before=len(self.filled)
        for key in LIP:
            self.release(row,key,dt)
        if self.in_air:
            self.in_air=[p for p in self.in_air if not self.sink(row,p,tin_C)]
        if np.max(abs(self.tracked()-INPUT))>1.e-6:
            raise ValueError('dispensing mass imbalance')
        return self.filled[before:]

    def checks(self):
        early=self.dry_before_milk
        smooth=self.pre_dispense
        return dict(oil_before_heat=self.oil_before_load,
                    wet_flour=bool(early and early[0]<.20 and early[1]<.05),
                    gradual_milk=len(self.milk_charge)==4 and min(np.diff(self.milk_charge))>=.5,
                    beaten=bool(smooth and smooth[0]<.12 and smooth[1]<=.02 and smooth[2]>=190.),
                    jug_transfer=any(e['sender']==BOWL and e['receiver']==JUG for e in self.events),
                    all_wells=len(self.filled)==8,hot_oil=min(self.at_fill,default=0.)>=90.,
                    no_spill=float(self.waste.sum())<.01 and not self.chamber and not self.in_air,
                    conserved=bool(np.max(abs(self.tracked()-INPUT))<1.e-6))

    def signals(self,tin_C,seated):
        oiled=(self.wells[:,3]>2.20)&(np.repeat(np.asarray(tin_C),2*2)>=140.)
        masses=self.wells.sum(axis=1)-self.wells[:,3]
        return dict(hot_oiled_wells_count=int(oiled.sum()) if seated else 0,
                    batter_lump_frac=float(min(1.,self.lump_fraction)),
                    milk_in_batter_ml=float(self.cells[:,2].sum()),
                    filled_wells_count=len(self.filled),
                    well_mass_cv=float(masses.std()/max(1.e-8,masses.mean())),
                    min_oil_at_fill_C=min(self.at_fill,default=0.),
                    loaded_s=self.load_s,mix_travel_m=self.travel,spilled_g=float(self.waste.sum()))
