"""09P. Independent load cells, removable numbered friction-fit lids and free cargo."""
from __future__ import annotations
import math
import numpy as np

from . import visual as v,cargo
REVISION="09P-grain-04"
from .handling import Hold,transfer,common,impulse,loads

LOW=.756
HIGH=.933
DIM=(.164,.164)
HEIGHT=.051
TARE=(.095,.128,.153)
LID_MASS=.047
BOX_Y=-1.903
SRC_Y=-2.147
LID_Y=-1.602
BAY_Y=-1.825
LANE=-1.28
X=(-2.338,-2.005,-1.672)
DEST=(.655,.988,1.321)
ORDERS=(120.,150.,180.)
BOX=tuple(f'Parcel{i}' for i in (1,2,3))
TOP=tuple(f'Ticket{i}' for i in (1,2,3))
PAD=tuple(f'Cell{i}' for i in (1,2,3))
BAY=tuple(f'Bay{i}' for i in (1,2,3))
TABLE=tuple(f'Platter{i}' for i in (1,2,3))
GROSS=9.81*.05/1000
SLOTS=((1,1),(-1,-1),(1,-1),(-1,1),(0,0),(1,0),(-1,0),(0,1),(0,-1))
SLOT_SIZE=.049
PIECES={f'{"Floret" if j<4 else "Rice"}{i+1}_{j+1}':(i,j,.0075 if j<4 else .03)
        for i in range(3) for j in range(i+7)}
NAMES=BOX+TOP+tuple(PIECES)
KG=dict(zip(BOX,TARE)) | dict.fromkeys(TOP,LID_MASS) | {n:m for n,(_,_,m) in PIECES.items()}


def offset(i,j):
    a,b=SLOTS[j]
    phase=i*2.93+j*1.69
    return np.array([a*SLOT_SIZE+.0022*math.sin(phase),b*SLOT_SIZE+.0027*math.cos(phase),.0])


def group(i):
    return [n for n,(a,_,_) in PIECES.items() if i==a]


def gross_g(row,i):
    return impulse(row,BOX[i],PAD[i])/GROSS


def inside(row,i,name):
    p=np.array(row['xyz_m'][BOX[i]])
    q=np.array(row['xyz_m'][name])
    d=np.array(row['rot'][BOX[i]]).T@(q-p)
    return np.max(abs(d[:2]))<.066 and .014<d[2]<.033


def seated(row,i):
    p,h=(np.array(row['xyz_m'][n]) for n in (BOX[i],TOP[i]))
    R,T=(np.array(row['rot'][n]) for n in (BOX[i],TOP[i]))
    d=R.T@(h-p)
    return (np.max(abs(d[:2]))<.006 and abs(d[2]-HEIGHT)<.0035 and
            np.trace(R.T@T)>2.992 and impulse(row,BOX[i],TOP[i])>.0002)


def station(stage,i):
    x=X[i]
    shade=v.TICKETS[i]
    cell=v.body(stage,PAD[i],(x,BOX_Y,LOW))
    lcd=v.scale(stage,cell,(.195,.184),solid_panel=False)
    supply=v.body(stage,TABLE[i],(x,SRC_Y,LOW))
    v.box(stage,supply,(.194,.194),.013,v.IVORY)
    parcel=v.body(stage,BOX[i],(x,BOX_Y,LOW+.0187),TARE[i])
    v.box(stage,parcel,DIM,HEIGHT,tuple(.54+.36*c for c in shade))
    cover=v.body(stage,TOP[i],(x,LID_Y,LOW+.0087),LID_MASS)
    v.lid(stage,cover,DIM,shade)
    v.rect(stage,cover,'ticket',(0,0,.0062),(.083,.067,.0004),v.IVORY,False)
    v.number(stage,cover,'order',(0,0,.00665),i+1,.021,shade)
    bay=v.body(stage,BAY[i],(DEST[i],BAY_Y,HIGH))
    v.rect(stage,bay,'receiver',(0,0,.0035),(.222,.225,.007),v.INK)
    v.rect(stage,bay,'ticket',(0,.138,.0025),(.084,.05,.005),shade)
    v.number(stage,bay,'order',(0,.138,.0052),i+1,.017)
    from .surfaces import packed_lunch
    packed_lunch(stage,cell,supply,parcel,cover,bay,DIM,HEIGHT,i)
    return lcd


class Action:
    complete=True
    limits=[
        'Thermal estimates use a uniform room-equilibrated 22 C initial temperature. No active thermal process.',
        'Bounded parallel force assists. No robot grasp. Food and lid are free throughout transport.',
        'The three scales measure normal-dominated contact impulse magnitude at rest. Integer LCD, net evaluated before lid.',
        'Cooked rice is portioned as twelve cohesive 30 g scoops. Floret contact hulls are trimmed boxes.',
        'Seal means all lids seated by gravity with locating skirts, with no test of liquid tightness.',
        'Numbered tickets are pre-attached to distinct lids. The extension over Pilaster0 is session equipment.',
    ]
    names=NAMES+PAD+BAY+TABLE+('ServicePost',)

    def __init__(self,spec):
        spec.update(parking_m=[-.724,-.564,0],heading_rad=math.pi/2,initial={},watch=[])
        self.tare=None
        self.camera='prep'

    def build(self,stage):
        self.display=[station(stage,i) for i in range(3)]
        post=v.body(stage,'ServicePost',(-1.123,-1.662,HIGH))
        v.rect(stage,post,'column',(0,0,.258),(.071,.092,.516),(.243,.12,.048))
        v.rect(stage,post,'shoe',(0,0,.018),(.086,.105,.036),v.SILVER)
        for s in (-1,1):
            v.rect(stage,post,'inlay'+str(s+1),(.0357,s*.033,.262),(.0006,.004,.449),v.IVORY,False)
        for k,(n,(i,j,mass)) in enumerate(PIECES.items()):
            a,b=SLOTS[j]
            item=v.body(stage,n,offset(i,j)+[X[i],SRC_Y,LOW+.0218],mass)
            dim=(.027,.028,.034) if j<4 else (.034,.034,.031)
            v.rect(stage,item,'core',(0,0,0),dim,None)
            (cargo.sprig if j<4 else cargo.rice)(stage,item,k+125,dims=dim)
        self.masses={n:float(stage.GetPrimAtPath('/World/'+n).GetAttribute('physics:mass').Get()) for n in NAMES}

    def view(self,t):
        if self.camera=='detail':
            return [X[1],BOX_Y+.034,LOW+.035],[.023,.155,.307],57.
        if self.camera=='weigh':
            return [X[1],BOX_Y+.027,LOW+.048],[.018,.245,.723],67.
        if self.camera=='carry':
            x,y,z=t.k.read(BOX[1])[0]
            return [x,y,z+.03],[-.048,.174,.905],67.
        if self.camera=='deliver':
            return [.988,BAY_Y+.05,1.00],[.09,.56,.65],73
        return [-2.,-1.877,.818],[.052,.56,.861],73.

    def measure(self,t,row):
        row['revision']=REVISION
        row['fresh_kg']=self.masses
        row['temperature_C'].update({k:22. for k in self.names})
        gross=np.array([gross_g(row,i) for i in range(3)])
        samples=[np.array(r['cell_g']) for r in t.rows[-6:] if 'cell_g' in r]
        observed=np.mean([*samples,gross],axis=0)
        net=observed-(self.tare if self.tare is not None else 0)
        row['cell_g']=gross.tolist()
        row['tare_g']=None if self.tare is None else self.tare.tolist()
        for screen,val in zip(self.display,net): screen.set(val)
        row['lcd_g']=[d.value for d in self.display]
        row['metrics']={'net_g':net.tolist() if self.tare is not None else None,
                        'box_gross_g':gross.tolist(), 'tare_g':row['tare_g'],
                        'seated':[bool(seated(row,i)) for i in range(3)],
                        'contents':{n:[food for food in PIECES if inside(row,i,food)] for i,n in enumerate(BOX)}}

        from . import protocol
        protocol.pack(self,t,row,observed)

    def execute(self,t,*,leave_on_platter=None):
        t.tick('empty',12)
        self.tare=np.mean([r['cell_g'] for r in t.rows[-10:]],axis=0)
        t.tick('tare',6)
        t.mark('zero')
        for rice in (True,False):
            holds=[]
            targets={}
            for n,(i,j,mass) in PIECES.items():
                if rice!=(j>=4) or n==leave_on_platter:continue
                holds.append(Hold(n,mass,(.007,.007),2.))
                p,R=t.k.read(BOX[i])
                a,b=SLOTS[j]
                targets[n]=p+R@(offset(i,j)+[0.,0.,.026])
            transfer(t,holds,targets,LOW+.148,'rice' if rice else 'broccoli',durations=(.48,.75,.48))
        self.camera='weigh'
        t.tick('weigh',14)
        t.mark('portioned')
        self.camera='detail'
        t.tick('readout',5)
        t.mark('grain_floret_readout')
        self.camera='prep'
        targets={TOP[i]:np.array(t.k.read(BOX[i])[0])+[0,0,HEIGHT+.002] for i in range(3)}
        transfer(t,[Hold(n,LID_MASS,(.041,.042),5.) for n in TOP],targets,LOW+.17,'label',
                 durations=(.54,.92,.75),settle=.55)
        t.mark('seated')
        self.camera='carry'
        carries=[Hold(BOX[i],kg,(.054,.054,.028),11.,LID_MASS+ORDERS[i]*.001) for i,kg in enumerate(TARE)]
        route=[({n:[x,LANE] for n,x in zip(BOX,X)},1.43),({n:[x,LANE] for n,x in zip(BOX,DEST)},5.15)]
        goals={n:[x,BAY_Y,HIGH+.010] for n,x in zip(BOX,DEST)}
        transfer(t,carries,goals,1.101,'pack',route,durations=(1.22,1.45,1.18),settle=.6)
        self.camera='deliver'
        t.mark('numbered_bays')


def evaluate(rows):
    result=common(rows,NAMES)
    if not all(result.values()): return result
    final=rows[-16:]
    result['known_stock']=all(set(r['fresh_kg'])==set(KG) and
                              all(abs(r['fresh_kg'][n]-k)<1e-6 for n,k in KG.items()) for r in rows)
    result['unobstructed']=all(not any(impulse(r,n,'ServicePost')>1e-6 for n in NAMES) for r in rows)
    for i,box in enumerate(BOX):
        def put(key,test):
            result[f'order{i+1}_{key}']=bool(test)
        stock=group(i)
        empty=next((idx for idx,r in enumerate(rows) if r.get('tare_g') is not None),None)
        put('tare_found',empty is not None and empty>=9)
        if not result[f'order{i+1}_tare_found']: continue
        before=rows[empty-9:empty]
        tare=float(np.mean([gross_g(r,i) for r in before]))
        put('tare',abs(tare-1000*TARE[i])<3 and abs(rows[empty]['tare_g'][i]-tare)<2 and
            all(impulse(r,box,PAD[i])>0 and all(impulse(r,n,TABLE[i])>0 for n in stock) for r in before))
        lift=next((j for j,r in enumerate(rows) if r['xyz_m'][box][2]>.883),len(rows))
        install=next((j for j,r in enumerate(rows[:lift]) if seated(r,i)),lift)
        readings=[]
        for j,r in enumerate(rows[empty:install],empty):
            if (impulse(r,box,PAD[i])>0 and not loads(r) and
                all(inside(r,i,n) and impulse(r,box,n)>0 for n in stock)):
                readings.append(j)
        put('weighed',len(readings)>=8 and readings[-1]-readings[-8]==7)
        if result[f'order{i+1}_weighed']:
            samples=[rows[j] for j in readings[-8:]]
            measure=np.mean([gross_g(r,i) for r in samples])-tare
            put('net',abs(measure-ORDERS[i])<=5 and abs(samples[-1]['lcd_g'][i]-measure)<2.5)
        put('label_before_carry',empty<install<lift-6 and lift<len(rows))
        put('through_lane',any(abs(r['xyz_m'][box][0]+1.123)<.06 and r['xyz_m'][box][1]>-1.472
                               and r['xyz_m'][box][2]>1.0 for r in rows[lift:]))
        put('seated',all(seated(r,i) for r in final) and all(
            math.dist(r['xyz_m'][box][:2],r['xyz_m'][TOP[i]][:2])<.012 for r in rows[lift:]))
        put('free_cargo',all(f['body'] not in stock+[TOP[i]] for r in rows[lift:] for f in loads(r)))
        put('delivered',all(impulse(r,box,BAY[i])>.001 and
                math.dist(r['xyz_m'][box],[DEST[i],BAY_Y,HIGH+.007])<.021 and
                r['rot'][box][2][2]>.99 for r in final))
        put('contents',len(stock)==7+i and sum(n.startswith('Floret') for n in stock)==4 and
            all(inside(r,i,n) and impulse(r,n,box)>0 for r in final for n in stock) and
            all(not inside(r,i,n) for r in final for n in set(PIECES)-set(stock)))
    return result
