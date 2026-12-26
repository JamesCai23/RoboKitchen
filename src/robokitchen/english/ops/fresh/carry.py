"""06P. Carry a free loaded tray to the existing rear pass."""
from __future__ import annotations
import numpy as np
import math
from . import visual as v,room,linear
from .stock import Part,Press
from .handling import Hold,transfer,impulse,loads,Group

TRAY='CarryTray'
PRIOR='ExistingLoad'
PAD='RearBay'
NAMES=(TRAY,PRIOR,PAD,'PackShelf')
WIDTH=.191
RIM=.061
DIMS=(WIDTH,.185)
MASS=.468
EXISTING=.105
SHIFT=np.array([0.,-.105,.015])
GOAL=np.array([1.035,.133,.927])
SLOT=(.105,-.105)
LOCAL=np.array([.0,-.599,.0007])
BOWL_Y=.019


def add(parts,tools):
    for k in range(2):
        names=[]
        lot='head'+str(k+1)
        x=(k-.5)*.231
        y=.064
        for j in range(9):
            n='Floret'+str(k)+'_'+str(j)
            p=(x+.029*(j%3-1),y+.029*(j//3-1),room.BOARD+.014)
            parts.append(Part(n,lot,'broccoli',9.,(.022,.022,.027),p,int(j%3==0),0.,'floret',(j,)))
            names.append(n)
        tools.append(Press('BranchKnife'+str(k),lot,(x,y),(x,.213),'branch',(.035,.035),tuple(names),.027))


def knife(stage,obj):
    for sign in (-1,1):
        v.rect(stage,obj,'x'+str(sign+1),(sign*.0145,0,.012),(.008,.094,.024),v.SILVER)
        v.rect(stage,obj,'y'+str(sign+1),(0,sign*.0145,.012),(.094,.008,.024),v.SILVER)
    v.rect(stage,obj,'cross',(0.,0.,.028),(.106,.012,.009),v.SILVER)
    for sign in (-1,1):
        v.rect(stage,obj,'handle'+str(sign+1),(sign*.05,0.,.031),(.012,.084,.022),v.TEAL)


def build(a,stage):
    table=v.body(stage,'PackShelf',a.base+[0.,-.600,0.])
    v.rect(stage,table,'slab',(0.,0.,-.019),(.562,.40,.038),(.489,.338,.209))
    for sign in (-1,1):
        v.rect(stage,table,'leg'+str(sign+1),(sign*.247,0.,-.447),(.031,.031,.848),v.SILVER)
    service=v.body(stage,PAD,GOAL-[0,0,.007])
    v.rect(stage,service,'land',(0.,0.,.0035),(.438,.262,.007),v.INK)
    for i,x in enumerate(SLOT):
        v.number(stage,service,f'bay{i}',(x,0.,.0072),i+1,.033,v.IVORY)
    tray=v.body(stage,TRAY,a.base+LOCAL,MASS)
    v.rect(stage,tray,'deck',(0,0,.0065),(.429,.254,.013),(.29,.143,.064))
    for i,s in enumerate((-1,1)):
        v.rect(stage,tray,'side'+str(i),(s*.2125,0,.021),(.004,.254,.016),v.TEAL)
        v.rect(stage,tray,'rear'+str(i),(0,s*.125,.021),(.42,.004,.016),v.TEAL)
    prior=v.body(stage,PRIOR,a.base+LOCAL+SHIFT,EXISTING)
    v.rect(stage,prior,'carton',(0,0,.019),(.121,.03,.038),v.IVORY)
    v.rect(stage,prior,'band',(0,0,.0382),(.055,.03,.0005),v.TICKETS[1],False)
    a.base_load=None


def bowl(stage,node,i):
    from .peninsula import upright,circle_wall
    from ..finishes import lathe
    shade=((.639,.788,.762),(.922,.757,.484))[i]
    # Solid glazed bottom and separate colliding rim sectors. No inner disk
    # spans the opening. The bowl rests on the scale and subsequently the tray.
    upright(stage,node,'Foot',[(.079,.0),(.088,.001),(.092,.0022),(.093,.004)],shade,'glaze')
    circle_wall(stage,node,.0921,.0038,RIM,shade,width=.0038,count=32)
    lathe(stage,node,'Inlay',0.,0.,[(.09406,RIM-.009),(.09421,RIM-.007),
          (.09406,RIM-.005)],v.TICKETS[i],'glaze',caps=False)


def layout(contents,i):
    # Each type is presented in a countable ring of 6 or 12. Keep order
    # within groups to avoid opposing motions of adjacent slices.
    dest={}
    for form in ('floret','round'):
        parts=sorted((p for p in contents if p.form==form),key=lambda p:(p.lot,p.p[1],p.p[0]))
        n=len(parts)
        assert n in (6,12)
        r=.0361 if n==6 else .07135
        coords=[(r*math.cos(math.tau*j/n+.263+.043*i),r*math.sin(math.tau*j/n+.263+.043*i)) for j in range(n)]
        coords=sorted(coords)
        k=n//2
        for start in (0,k):
            side=sorted(coords[start:start+k],key=lambda xy:(xy[1],xy[0]))
            if form=='round':
                side=[q for b in range(0,k,3) for q in sorted(side[b:b+3])]
            for item,(x,y) in zip(parts[start:start+k],side):
                size=(item.size[0] if item.form=='round' else item.size[2])*.5
                dest[item.name]=np.array([x,y,.007+size])
    return dest


def meal(a,t,*,cross_aisle=True):
    from .produce import ORDERS,section_load
    targets={}
    by_table={i:[p for p in a.parts if p.dest==i] for i in range(2)}
    for i,contents in by_table.items():
        tray=t.k.read(ORDERS[i])[0]
        targets.update({n:tray+q for n,q in layout(contents,i).items()})
    for k in range(2):
        # Move the two lots at different times to keep opposing paths clear.
        group=[p for p in a.parts if p.lot=='head'+str(k+1)]
        dest={p.name:targets[p.name] for p in group}
        transfer(t,[section_load(p) for p in group],dest,a.base[2]+.188,
                 'serve_florets',durations=(.53,1.32,.63))
    groups=[]
    for k in range(2):
        group=[p for p in a.parts if p.lot=='cucumber'+str(k+1) and p.form=='round']
        groups.extend([group[i:i+3] for i in range(0,len(group),3)])
    linear.coins(t,a,groups,targets,'portion_coins')
    t.tick('weigh',12)
    t.mark('balanced_orders')
    mass=[sum(p.g for p in g)*.001 for g in by_table.values()]
    dest={n:t.k.read(TRAY)[0]+[x,BOWL_Y,.016] for n,x in zip(ORDERS,SLOT)}
    transfer(t,[Hold(n,m,(.041,.041,.026),9.,w) for n,m,w in zip(ORDERS,room.TARE,mass)],
             dest,a.base[2]+.213,'load_tray',durations=(.94,1.67,1.02),settle=.58)
    a.cam='carry'
    t.mark('supported')
    payload=sum(mass)+sum(room.TARE)+EXISTING
    if not cross_aisle:
        transfer(t,[Hold(TRAY,MASS,(.109,.081,.008),28.,payload)],
                 {TRAY:a.base+LOCAL+[0.,0.,.0018]},a.base[2]+.118,
                 'put_tray_back',durations=(.82,.28,.96),settle=.84)
        return
    via=[({TRAY:[GOAL[0],a.base[1]-.43]},1.52)]
    transfer(t,[Hold(TRAY,MASS,(.109,.081,.008),28.,payload)],{TRAY:GOAL+[0,0,.0018]},
             1.336,'cross_aisle',via,durations=(1.65,5.78,1.85),settle=.7)
    a.cam='arrive'
    t.mark('rear_pass')


def measures(a,row):
    from .produce import ORDERS,inside
    xyz=row['xyz_m']
    rot=np.array(row['rot'][TRAY])
    tray=np.array(xyz[TRAY])
    prior=rot.T@(xyz[PRIOR]-tray)
    if a.base_load is None:a.base_load=prior.copy()
    all_mass=[(n,m) for n,m in zip(ORDERS,room.TARE)]+[(p.name,p.g*.001) for p in a.parts if p.dest>=0]+[(PRIOR,EXISTING)]
    com=sum((m*(rot.T@(xyz[n]-tray)) for n,m in all_mass),start=np.zeros(3))/(MASS+sum(m for n,m in all_mass))
    support=sum(impulse(row,n,TRAY)>.0005 for n in ORDERS)
    eaten=[p for p in a.parts if p.dest>=0]
    lifted=tray[2]-a.base[2]
    return dict(bowls_on_tray=support,com_margin_mm=min(.2145-abs(com[0]),.127-abs(com[1]))*1000.,
        tray_lift_mm=lifted*1000.,tray_tilt_deg=np.degrees(np.arccos(np.clip(rot[2,2],-1.,1.))),
        existing_shift_mm=1000.*np.linalg.norm(prior-a.base_load),
        spilled_pieces=sum(not inside(row,p) for p in eaten) if lifted>.03 else 0,
        **{f'bay_{letter}_offset_mm':1000.*np.linalg.norm(xyz[n]-GOAL-[x,BOWL_Y,.013])
           for letter,n,x in zip('ab',ORDERS,SLOT)})


def audit(rows,parts,base):
    from types import SimpleNamespace
    a=SimpleNamespace(parts=parts,base=base,base_load=None)
    replay=all(all(abs(float(r['metrics'][k])-float(v))<1.e-6 for k,v in measures(a,r).items()) for r in rows)
    passage=[r for r in rows if r['metrics']['tray_lift_mm']>230]
    return dict(carry_replay=replay,crossing=len(passage)>=60 and min(r['xyz_m'][TRAY][1] for r in passage)<-2.3 and max(
                    r['xyz_m'][TRAY][1] for r in passage)>0.,
        retained=all(r['metrics']['existing_shift_mm']<=5 and r['metrics']['tray_tilt_deg']<=10 for r in rows),
        without_assist=all(all(f['body']==TRAY for f in loads(r)) for r in passage),
        on_pass=all(impulse(r,TRAY,PAD)>.001 and all(r['metrics']['bay_'+z+'_offset_mm']<=15 for z in 'ab') for r in rows[-16:]))
