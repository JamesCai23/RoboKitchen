"""Actual room refrigerators. No door state writes, only the existing joint drives."""
from __future__ import annotations
import math
import numpy as np
from . import room,visual as v,kits
from .handling import Hold,Group,impulse,loads

DIMS=(.269,.212)
SIDES=(1.086,1.367)
# Keep the fruit and lower box above FreshDoor's projecting condiment rail.
# Upper shelf loads pass above it at their respective source elevations.
LIFT=(.176,.043)
TRANSIT=(.164,.054)
TARGETS=tuple(np.array([3.081,-3.055,z]) for z in SIDES)


# FreshDoor is modeled at its hinge. Round3 is the native cylindrical pull.
HANDLE=(-.112,.309,.164)

def measure_handle(stage,door):
    from pxr import UsdGeom as G
    origin=stage.GetPrimAtPath('/World/'+door)
    if not origin:return  # anonymous schema check has no room
    pull=origin.GetChild('Round3')
    if not pull:raise ValueError('Missing native refrigerator pull')
    local,_=G.XformCache().ComputeRelativeTransform(pull,origin)
    if not np.allclose(local.ExtractTranslation(),HANDLE,atol=1.e-7,rtol=0.):
        raise ValueError('Inspect updated FreshDoor pull before recording')


def mark_shelves(stage):
    # Painted locator strokes are directly on the two shelf lips. They have
    # no contact response and cannot support the food boxes.
    from pxr import UsdGeom as G
    from . import visual as v
    if not stage.GetPrimAtPath('/World/SideBySide'):return
    marks=G.Xform.Define(stage,'/World/ColdShelfBands').GetPrim()
    for i,q in enumerate(TARGETS):
        y=q[1]
        h=q[2]-.003
        v.rect(stage,marks,'Strip'+str(i),(2.86086,y,h),(.00017,.24,.012),v.TICKETS[i],False)
        for j in range(i+1):
            v.rect(stage,marks,'Index%d%d'%(i,j),(2.86071,y+.016*(j-i*.5),h),
                   (.00013,.009,.009),v.IVORY,False)


def start(part):
    origin=TARGETS[0 if part.kind=='pear' else 1]
    # Both pears on the lower marked shelf and both cucumbers on the shelf above.
    return origin+[part.p[0],part.p[1]-(.075 if part.kind=='pear' else -.104),part.p[2]-room.BOARD]


def door(a,t,opened):
    a.cam='fridge'
    d,pose,linear,span=t.dev.joints[a.door]
    limit=d.GetPrim().GetAttribute('physics:lowerLimit' if span<0 else 'physics:upperLimit').Get()
    if 60<abs(limit)<150:
        t.dev.joints[a.door]=(d,pose,linear,.987*limit)
    t.command(a.door,1. if opened else 0.)
    phase='open_cold_shelf' if opened else 'close_cold_shelf'
    t.tick(phase,31)
    for _ in range(28):
        if (opened and t.last['metrics']['door_deg']>=(90.2 if a.key=='10P' else 99.0)) or (not opened and t.last['metrics']['door_deg']<=1.5):break
        t.tick(phase)
    t.mark('open' if opened else 'closed')


def temperature(a,t,row):
    if not hasattr(a,'closed'):
        a.closed=np.asarray(row['rot'][a.door])
        a.temperature={p.name:4. for p in a.parts}
    D=a.closed.T@np.asarray(row['rot'][a.door])
    row['metrics']['door_deg']=math.degrees(math.acos(float(np.clip((np.trace(D)-1)*.5,-1.,1.))))
    threshold=2.8 if a.key=='10P' else 1.68
    cold=float(t.model.cold_C)
    row['metrics']['fridge_C']=cold
    for p in a.parts:
        air=cold if row['xyz_m'][p.name][0]>threshold else 22.
        a.temperature[p.name]+=float((air-a.temperature[p.name])*(1.-math.exp(-.05/345.)))
        row['temperature_C'][p.name]=a.temperature[p.name]


def retrieve(a,t):
    from .produce import section_load
    door(a,t,True)
    for kind in ('cucumber','pear'):
        items=[p for p in a.parts if p.kind==kind]
        t.grip=g=Group(t.k,[section_load(p) for p in items])
        lift=LIFT[0 if kind=='pear' else 1]
        raised={p.name:start(p)+[0.,0.,lift] for p in items}
        outside={n:q-[1.017,0.,0.] for n,q in raised.items()}
        above={p.name:a.base+p.p+[0.,0.,.313] for p in items}
        g.route(t,'retrieve_'+kind,raised,.84 if kind=='pear' else .48)
        g.route(t,'withdraw_'+kind,outside,1.99)
        a.cam='travel'
        a.follow=items[0].name
        g.route(t,'over_aisle',above,2.68)
        g.route(t,'seat_lot',{p.name:a.base+p.p for p in items},.92)
        t.tick('seat_lot',5)
        t.grip=None
        t.tick('on_board',5)
        a.cam='fridge'
    door(a,t,False)
    a.cam='wide'


def divide(a,t):
    from .produce import section_load,ORDERS
    kits.deliver_cucumber(a,t)
    for lot in ('pear0','pear1'):
        fruit=[p for p in a.parts if p.lot==lot and p.dest>=0]
        goals={}
        for p in fruit:
            group=sorted((q for q in fruit if q.dest==p.dest),key=lambda q:q.p[1])
            spot=t.k.read(ORDERS[p.dest])[0]
            x=.041 if lot=='pear0' else .093
            goals[p.name]=spot+[x,(group.index(p)-1)*.055,p.size[2]*.5+.007]
        from .handling import transfer
        transfer(t,[section_load(p) for p in fruit],goals,a.base[2]+.198,'pack_pear',durations=(.68,1.34,.77))
    t.tick('weigh',16)
    t.mark('both_net')


def return_boxes(a,t,*,return_both=True):
    from .produce import ORDERS
    door(a,t,True)
    if t.last['metrics']['door_deg']<89.8:
        t.warnings.append('Cold-door measurement below safe box clearance. Both boxes left on scales.')
        door(a,t,False)
        return
    for i in range(2 if return_both else 1):
        box=ORDERS[i]
        m=sum(p.g for p in a.parts if p.dest==i)*.001
        t.grip=g=Group(t.k,[Hold(box,room.TARE[i],(.07,.053,.029),15.,m+.093)])
        target=TARGETS[i]
        a.cam='travel'
        a.follow=box
        pos=t.k.read(box)[0]
        g.route(t,'carry_box',{box:[*pos[:2],target[2]+.103]},1.06)
        # When open, FreshDoor/Collider8 occupies z 1.173..1.241 m.
        # Pass the lower box above that lip, beneath Collider16 at z 1.350 m.
        transit=TRANSIT[i]
        g.route(t,'align_box',{box:target+[-.976,0.,transit]},3.02)
        a.cam='fridge'
        g.route(t,'insert_box',{box:target+[0.,0.,transit]},2.54)
        g.route(t,'rest_box',{box:target+[0.,0.,.002]},1.03)
        t.tick('rest_box',5)
        t.grip=None
        t.tick('release_box',11)
        t.mark('shelf_'+str(i))
    door(a,t,False)


def metrics(a,row):
    from .produce import ORDERS
    xyz=row['xyz_m']
    lots=set(p.lot for p in a.parts)
    return dict(retrieved_count=sum(all(xyz[p.name][0]<2.60 for p in a.parts if p.lot==n) for n in lots),
                pears=sum(n.startswith('pear') for n in lots),cucumbers=sum(n.startswith('cucumber') for n in lots),
                min_tare_difference_g=abs(row['mass_g'][ORDERS[0]]-row['mass_g'][ORDERS[1]]),
                **{'shelf_offset_'+letter+'_mm':1000.*math.dist(xyz[n],dest)
                   for letter,n,dest in zip('ab',ORDERS,TARGETS)})


def audit(rows):
    angle=[r['metrics']['door_deg'] for r in rows]
    retrieved=next((j for j,r in enumerate(rows) if r['metrics']['retrieved_count']==4 and angle[j]<=2.),None)
    first_rinse=next((j for j,r in enumerate(rows) if r['metrics']['wash_ml']>0.),len(rows))
    return dict(two_cycles=retrieved is not None and retrieved<first_rinse and max(angle[:retrieved])>65.
                         and max(angle[first_rinse:])>65. and max(angle[-16:])<=2.,
                separate_washes=all(r['metrics']['mixed_wash_g']==0. for r in rows)
                       and min(rows[-1]['metrics'][k+'_rinse_ml'] for k in ('pear','cucumber'))>=100.,
                shelf=all(r['metrics']['shelf_offset_'+i+'_mm']<=15. for i in 'ab' for r in rows[-16:]),
                free_delivery=all(all(f['body'].startswith('Order') for f in loads(r)) for r in rows[first_rinse:]
                         if r['metrics']['door_deg']>45.))


def validate_door(rows,actor):
    initial=np.asarray(rows[0]['rot'][actor])
    def excursion(row):
        delta=initial.T@np.asarray(row['rot'][actor])
        return math.degrees(math.acos(float(np.clip((np.trace(delta)-1.)*.5,-1.,1.))))
    flags=dict(hinge_replay=all(abs(excursion(r)-r['metrics']['door_deg'])<1.e-4 for r in rows))
    if actor=='FreshDoor':
        flags['handle_replay']=all(handle_valid(r) for r in rows)
    return flags


def handle_valid(r):
    actor='FreshDoor'
    if r['aliases'].get(actor)!='fridge_door' or r.get('alias_offset_m',{}).get(actor)!=list(HANDLE):
        return False
    pred=np.asarray(r['xyz_m'][actor])+np.asarray(r['rot'][actor])@HANDLE
    return math.dist(r['xyz_m']['fridge_door'],pred)<1.e-6
