"""Per-fragment custody at pan contacts. Positions in metres and mass in kg.
Each intact piece retains its source cut, or dispensed parsley leaf, identity.
No pressure path can transfer a spatially distant piece of solid condiment.
"""
from collections import defaultdict
import math
import numpy as np
from .anatomy import IDS

class SolidBed:
    pitch=.007
    def __init__(self):
        self.particles={}
        self.cells=defaultdict(set)
        self.moves=[]
        self.launch=[]
        self.bindings={}
        self.rejects=defaultdict(int)
        self.min_missed=math.inf
        self.host=None
    def cell(self,x,y):
        return math.floor(x/self.pitch),math.floor(y/self.pitch)
    def land(self,number,lot,point,kg,tick):
        if kg<=0: return
        p=tuple(float(x) for x in point)
        if number in self.particles:raise ValueError('particle landed twice')
        radius=(kg/(1060. if lot=='garlic' else 785.))**(1/3)*.54
        self.particles[number]=dict(lot=lot,number=number,kg=kg,xyz=p,rad_m=radius,owner='skillet',land=tick)
        self.cells[lot,*self.cell(*p[:2])].add(number)
    def attach(self,host,scene):
        self.host=host
        for i,name in enumerate(IDS):
            raw,_,station,layer,*_=scene.bound[i]
            for j in range(6):
                for side in (0,1):
                    pick=np.flatnonzero((station==j)&(layer==4*side)&(raw[:,11]==10+i*4)&(abs(raw[:,5])>.48))
                    self.bindings[i,j,side]=pick,raw[pick,:3].astype(float)
    def collect(self,k,c,lot,room):
        # Hertz-like contact footprint. Limit its diameter to the
        # measured local station size and to the soft indentation range.
        if self.host is None or room<=0 or c.normal_N<=.004 or c.a!='skillet':return 0.
        i=IDS.index(c.b)
        j=c.station
        r=min(.00435,math.sqrt(k.area[i,j]/math.pi)*.86,(3.*c.normal_N*.008/(4.*7250.))**(1./3.))
        x,y,z=c.xyz_m
        if abs(z-.98)>.0024:return 0.
        a,b=self.cell(x,y)
        best=None;nearest=math.inf
        for u in range(a-1,a+2):
            for v in range(b-1,b+2):
                for ident in self.cells.get((lot,u,v),()):
                    q=self.particles[ident]
                    if q['kg']>room:continue
                    at=q['xyz']
                    d=math.hypot(x-at[0],y-at[1])
                    if d>r+q['rad_m']:
                        self.rejects[lot]+=1;self.min_missed=min(self.min_missed,d)
                        continue
                    if d<nearest:nearest=d;best=q
        if best is None:return 0.
        # The bottom contact must share a skin vertex with this station.
        # Body-relative coordinates retain the original anchor after a turn.
        index,xyz=self.bindings[i,j,c.face]
        if not len(index):return 0.
        link=self.host.ids[i,j]
        data=self.host.data
        local=(np.array(best['xyz'])-data.xpos[link])@data.xmat[link].reshape(3,3)
        gap=((xyz-local)**2).sum(axis=1)
        pin=int(gap.argmin())
        if gap[pin]>(.00165+best['rad_m'])**2:
            self.rejects['off_skin']+=1;return 0.
        amount=k.ledger.move(lot,'skillet',c.b,best['kg'])
        if abs(amount-best['kg'])>2.e-13:raise RuntimeError('unbalanced local condiment')
        ident=best['number']
        self.cells[lot,*self.cell(*best['xyz'][:2])].remove(ident)
        best.update(owner=c.b,index=i,station=j,face=c.face,vertex=int(index[pin]),touched=k.tick,
            pressure_N=c.normal_N,slip_m_s=c.slip_m_s,contact_m=c.xyz_m,
            footprint_m=r,distance_m=nearest,anchor_gap_m=math.sqrt(gap[pin]))
        self.moves.append(best.copy())
        return amount
    def state(self,k):
        totals={lot:sum(q['kg'] for q in self.particles.values() if q['lot']==lot and q['owner']=='skillet') for lot in ('garlic','parsley')}
        return dict(pan_kg=totals,pan_delta_kg={lot:totals[lot]-k.ledger.balance['skillet',lot] for lot in totals},
                rejected=dict(self.rejects),count=len(self.particles),attached=len(self.moves))
