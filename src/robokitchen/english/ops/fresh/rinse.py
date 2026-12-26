"""Portable load-triggered spray tanks in the private preparation layer."""
from __future__ import annotations
import math
import numpy as np
from . import room, visual as v
from .handling import Hold, Group, transfer, impulse

WET=('01P','07P','08P','10P')
AT=(-.619,.619)
BASKET=('PreBasket','FinishBasket')
BASIN=('FirstSink','SecondSink')
PEDESTAL=-.034
BOTTOM=.004
RATE=204.
DIRTY=(.513,.124,.025)
CLEAN=(.023,.292,.246)


def names(key):
    s=2 if key=='08P' else 1
    return BASKET[:s]+BASIN[:s]+(('KnifeRack',) if key=='01P' else ())


def build(a,stage):
    a.flow=[]
    a.spray=Spray(a.parts,a.tools,a.key)
    for i in range(2 if a.key=='08P' else 1):
        y=AT[i]
        tank=v.body(stage,BASIN[i],a.base+[0.,y,PEDESTAL-.042])
        v.box(stage,tank,(.575,.384),.085,v.SILVER)
        for k in (-1,1):
            v.rect(stage,tank,'foot'+str(k+1),(k*.24,0,-.396),(.034,.035,.794),v.SILVER)
            v.rect(stage,tank,'seat'+str(k+1),(0,k*.173,.023),(.548,.015,.038),v.SILVER)
            v.rect(stage,tank,'plenum'+str(k+1),(k*.279,0,.107),(.018,.36,.083),v.TEAL)
            for j in range(11):
                v.rect(stage,tank,f'jet{k+1}_{j}',(k*.267,.026*(j-5),.139),(.011,.008,.007),v.INK,False)
        bin=v.body(stage,BASKET[i],a.base+[0.,y,PEDESTAL+.0006],.361)
        v.box(stage,bin,(.523,.355),.078,DIRTY if i==0 and a.key=='08P' else CLEAN,perforated=True)
        # A cross-flow line reaches across the whole basket at working height.
        stream=[]
        from ..services import bodies
        for j in range(13):
            offset=.023*(j-6)
            for k in (-1,1):
                jet=bodies.shape(stage,tank,f'jetSheet{k+1}_{j}',(k*.14,offset,.113),
                                 (.254,.0027,.0027),(.317,.636,.865),contact=False,alpha=.61)
                jet.AddRotateYOp().Set(-k*12.0)
                jet.MakeInvisible()
                stream.append(jet)
        a.flow.append(stream)
    if a.key=='01P':
        rack=v.body(stage,'KnifeRack',a.base+[0.,.246,0.])
        for j in (-1,1):
            v.rect(stage,rack,'wall'+str(j+1),(0.,j*.054,.026),(.462,.012,.052),(.292,.142,.051))
            v.rect(stage,rack,'stop'+str(j+1),(j*.223,0,.026),(.012,.105,.052),(.292,.142,.051))


def publish(a):
    for stream,rate in zip(a.flow,a.spray.rate):
        for jet in stream:
            (jet.MakeVisible() if rate>0 else jet.MakeInvisible())


def reseat(a,t):
    # Re-seat the two empty colour-coded colanders without swapping their sinks.
    target={n:np.asarray(t.k.read(n)[0])+[0,0,.002] for n in BASKET}
    transfer(t,[Hold(n,.361,(.126,.089,.025),12.) for n in BASKET],target,
             a.base[2]+.049,'seat_colanders',durations=(.51,.1,.51))


def load(a,t,*,clean_rinse=True):
    from .produce import section_load
    if a.key=='08P':reseat(a,t)
    groups=[a.parts] if a.key!='10P' else [[p for p in a.parts if p.kind==kind] for kind in ('pear','cucumber')]
    for group in groups:
        origin={p.name:np.asarray(t.k.read(p.name)[0]) for p in group}
        holds=[section_load(p) for p in group]
        for i in range(2 if a.key=='08P' and clean_rinse else 1):
            a.cam='wash'+str(i)
            goals={p.name:w+[0.,AT[i],PEDESTAL+BOTTOM-room.BOARD-.0032] for p in group for w in [origin[p.name]]}
            # A bonded lot is supported by the colander throughout exposure.
            t.grip=g=Group(t.k,holds)
            high={n:[*t.k.read(n)[0][:2],a.base[2]+.223] for n in g.handles}
            above={n:[*p[:2],a.base[2]+.223] for n,p in goals.items()}
            g.route(t,'wash_pickup',high,.77)
            g.route(t,'wash_carry',above,1.72 if i==0 else 2.39)
            g.route(t,'seat_stock',goals,.91)
            t.tick('spray',40)
            t.mark('rinse_'+str(i))
            g.route(t,'lift_stock',above,.83)
            t.tick('drip',12)
        a.cam='wide'
        g.route(t,'board_approach',{n:[*p[:2],a.base[2]+.23] for n,p in origin.items()},1.61)
        g.route(t,'board_return',origin,.92)
        t.tick('board_return',4)
        t.grip=None
        t.tick('drain',10)


def wash_knife(a,t):
    from .produce import PRESS_MASS
    holds=[]
    target={}
    rack={}
    for u in a.tools:
        holds.append(Hold(u.name,PRESS_MASS,(.059,.014,.016),15.))
        target[u.name]=a.base+[u.center[0],AT[0],PEDESTAL+BOTTOM+.001]
        rack[u.name]=a.base+[*u.home,.0018]
    a.cam='wash0'
    transfer(t,holds,target,a.base[2]+.193,'clean_knife',durations=(.65,1.73,.66),settle=1.74)
    t.mark('clean_tools')
    a.cam='wide'
    transfer(t,holds,rack,a.base[2]+.183,'dock',durations=(.69,1.84,.66),settle=.48)


class Spray:
    def __init__(self,parts,tools,key):
        self.key=key
        self.parts=parts
        self.lots=sorted(set(p.lot for p in parts))
        self.family={p.lot:p.kind for p in parts}
        self.tools=tools
        self.rinsed={lot:[0.,0.] for lot in self.lots}
        self.cleaned={u.actor:0. for u in tools}
        self.totals=[0.,0.]
        self.pool=[0.,0.]
        self.drain=[0.,0.]
        self.rate=[0.,0.]
        self.carry=0.
        self.unwashed=0

    def update(self,row):
        dt=.05
        clean_g=0.
        active=[]
        for i in range(2 if self.key=='08P' else 1):
            bin=BASKET[i]
            seated=impulse(row,bin,BASIN[i])>.01
            stock=[lot for lot in self.lots if any(
                p.lot==lot and impulse(row,p.name,bin)>1.e-6 for p in self.parts)]
            tools=[name for name in self.cleaned if impulse(row,name,bin)>1.e-6]
            if i==1:
                clean_g=sum(p.g for p in self.parts if p.lot in stock)
                if impulse(row,BASKET[0],BASIN[1])>0.:self.carry+=dt
            self.rate[i]=RATE if seated and (stock or tools) else 0.
            water=self.rate[i]*dt
            per_lot=water/max(1,len(stock)+len(tools))
            for lot in stock:self.rinsed[lot][i]+=per_lot
            for n in tools:self.cleaned[n]+=per_lot
            self.totals[i]+=water
            self.pool[i]+=water
            drained=min(self.pool[i],.77*RATE*dt)
            self.pool[i]-=drained
            self.drain[i]+=drained
            active.extend(stock)
        wet={lot:sum(self.rinsed[lot]) for lot in self.lots}
        soil0=.84 if self.key=='08P' else .115
        soil=soil0*sum(math.exp(-dose/(6. if self.key=='08P' else 5.1)) for dose in wet.values())/len(wet)
        cutting=any(impulse(row,p.name,u.actor)>.0001 for p in self.parts for u in self.tools)
        if cutting and (min(wet.values())<7 or self.key=='08P' and min(q[1] for q in self.rinsed.values())<3):
            self.unwashed+=1
        return dict(wash_ml=sum(self.totals),min_rinse_ml=min(wet.values()),grit_g=soil,soil_g=soil,
            dirty_rinse_ml=self.totals[0],clean_rinse_ml=self.totals[1],clean_basket_stock_g=clean_g,
            dirty_basket_in_clean_s=self.carry,drain_ml=sum(self.drain),
            rinse_by_lot_ml={lot:q.copy() for lot,q in self.rinsed.items()},
            rinse_flow_ml_s=self.rate.copy(),in_sink_ml=self.pool.copy(),
            rinse_error_ml=abs(sum(self.totals)-sum(self.drain)-sum(self.pool)),
            knife_rinse_ml=self.cleaned.copy(),unwashed_cuts=self.unwashed,
            pear_rinse_ml=sum(amt for lot,amt in wet.items() if self.family[lot]=='pear'),
            cucumber_rinse_ml=sum(amt for lot,amt in wet.items() if self.family[lot]=='cucumber'),
            mixed_wash_g=sum(p.g for p in self.parts if p.lot in active) if len(set(self.family[n] for n in active))>1 else 0.)


def audit(key,rows,parts,tools):
    state=Spray(parts,tools,key)
    matched=True
    for row in rows:
        actual=state.update(row)
        if any(actual[k]!=row['metrics'][k] for k in actual):matched=False
    verdict=dict(wash_replay=matched,stock_wash=actual['min_rinse_ml']>=15. and actual['unwashed_cuts']==0,
                 water_balance=actual['rinse_error_ml']<.01,drained=sum(actual['in_sink_ml'])<1.)
    if key=='01P':
        verdict['knife_clean']=min(actual['knife_rinse_ml'].values())>=50.
        verdict['knife_stowed']=all(r['metrics']['block_depth_mm']>=45. for r in rows[-16:])
    if key=='08P':
        verdict['both_rinses']=all(min(q)>5 for q in actual['rinse_by_lot_ml'].values()) and actual['dirty_basket_in_clean_s']==0.
    return verdict
