"""Wetting and drainage on the lifted spaghetti. Mass in grams.
The thin adherent layer and larger beads leave the pot with wet rods.
"""
import numpy as np
from .strands import POT,M
from .decant import G
class Film:
    def __init__(self):
        self.grams=np.zeros((M,25))
        self.taken=np.zeros(4)
        self.in_pan=np.zeros(4)
        self.retained=np.zeros(4)
        self.returned=self.lost=self.heat=0.
        self.beads=[]
        self.hit=self.impact=0.
        self.pick=0.
        self.liquid_T=20.
    def step(self,s):
        self.hit=self.impact=self.pick=0.
        if s.action!='lift' and not self.beads and not self.grams.any():return
        x=s.p.x
        wet=(np.linalg.norm(x[:,:,:2]-POT[:2],axis=-1)<.14)&(x[:,:,2]<POT[2]+s.level())
        if s.action=='lift':
            k=s.which
            ids=np.flatnonzero(s.p.group==k)
            # Saturated film on actual submerged area. 3.2 g is the maximum
            # retained across one lot, including the mobile layer at the tips.
            if s.age==0:
                self.was_wet=wet[ids].copy()
                self.liquid_T=s.wT
            self.was_wet|=wet[ids]
            crossing=self.was_wet&~wet[ids]&(x[ids,:,2]>POT[2]+s.level())
            if s.p.band.any() and crossing.any():
                r=.00092+.00045*s.p.h
                d=np.linalg.norm(np.diff(x[ids],axis=1),axis=-1)
                area=np.pad(d,((0,0),(0,1)))+np.pad(d,((0,0),(1,0)))
                dm=crossing*area*np.pi*r*22.e-6*1.e6
                dm*=min(1.,min(s.water,max(0.,3.2-self.taken[k]))/max(1.e-15,dm.sum()))
                self.grams[ids]+=dm
                self.pick=dm.sum()
                self.taken[k]+=self.pick
                s.water-=self.pick
                self.was_wet[crossing]=False
            # Downhill drainage to local minima. A bead only separates
            # when the local excess can overcome the meniscus.
            a=self.grams[ids].copy()
            dz=np.diff(x[ids,:,2],axis=1)
            move=np.minimum(.39,abs(dz)*39)
            q=np.where(dz>0,-a[:,1:],a[:,:-1])*move
            a[:,1:]+=q
            a[:,:-1]-=q
            self.grams[ids]=a
            for i,j in zip(*np.where((a>.020)&~wet[ids])):
                rod=ids[i]
                dm=a[i,j]-.004
                self.beads.append([x[rod,j].copy(),s.p.v[rod,j].copy(),dm,k])
                self.grams[rod,j]-=dm
        # Transfer on the first bed contact of each wet strand. A released
        # strand also adds its film load through intervening strands.
        d=x-s.pan
        inside=(np.linalg.norm(d[:,:,:2],axis=-1)<.132)&(d[:,:,2]<.067)
        bed=inside&(d[:,:,2]<.012)
        enters=inside&(bed.any(1)|(s.p.loc==0))[:,None]
        for k in range(4):
            a=self.grams[k::4]
            mask=enters[k::4]
            m=a[mask].sum()
            self.retained[k]+=m
            if m>0:
                speed=np.maximum(0.,s.panv[2]-s.p.v[k::4,:,2][mask])
                self.receive(s,m,k,(a[mask]@speed)/m)
            a[mask]=0.
        free=[]
        for pos,v,m,k in self.beads:
            for _ in range(10):
                pos+=.005*(v+.0025*G)
                v+=.005*G
                if np.linalg.norm(pos[:2]-POT[:2])<.14 and pos[2]<=POT[2]+s.level():
                    s.water+=m
                    self.returned+=m
                    break
                if np.linalg.norm(pos[:2]-s.pan[:2])<.131 and pos[2]<=s.pan[2]+.003:
                    self.receive(s,m,k,abs(v[2]))
                    break
                if pos[2]<.916:
                    self.lost+=m
                    break
            else:free.append([pos,v,m,k])
        self.beads=free
    def receive(self,s,m,k,speed):
        if not m:return
        self.hit+=m
        self.impact+=m*.001*speed
        s.drop+=m
        self.in_pan[k]+=m
        # Common thermal field of hydrated strand and attached liquid.
        q=m*4.18*(self.liquid_T-s.sT)
        self.heat+=q
        s.sT+=q/((350*1.61+(s.uptake+s.drop)*4.18)*.5)
    def report(self):
        return dict(picked_g=self.taken,withdraw_g=self.pick,adhering_g=self.grams.sum(),
            aloft_g=sum(b[2] for b in self.beads),returned_g=self.returned,spill_g=self.lost,
            impact_g=self.hit,impact_Ns=self.impact,delivered_g=self.in_pan,film_g=self.retained,
            heat_J=self.heat,temperature_C=self.liquid_T)

def adjust(s,grams):
    """Small ladle outflow in 5 ms parcels until contact with pan or pasta."""
    s.water_impact=0.
    if not s.water_flight and grams<=0:return 0.
    end=s.pourEdge
    start=s.last_rim if s.last_rim is not None else end
    dt=.005
    momentum=0.
    x=s.p.x[s.p.loc==0].reshape(-1,3)
    for i in range(10):
        if grams>0:
            p=start+(end-start)*((i+.5)/10)
            s.water_flight.append([p,20*(end-start)+[.098,0.,-.08],grams*.1])
        free=[]
        for pos,v,m in s.water_flight:
            pos+=dt*(v+.5*dt*G)
            v+=dt*G
            if pos[2]>s.pan[2]+.073:
                free.append([pos,v,m])
                continue
            close=(x[:,0]-pos[0])**2+(x[:,1]-pos[1])**2<.004**2
            top=max(s.pan[2]+.001,x[close,2].max(initial=0.)+.0016)
            if pos[2]>top:free.append([pos,v,m])
            elif np.linalg.norm(pos[:2]-s.pan[:2])<.13:
                s.added+=m
                s.water_impact+=m
                s.water_xyz=pos.copy()
                momentum+=m*.001*abs(v[2])
                s.eggT+=(s.cupT-s.eggT)*m*4.18/(765.+4.18*s.added)
            else:s.film.lost+=m
        s.water_flight=free
    return momentum
