"""07C1 B replay: derive the recipe interface from raw physical samples."""
from collections import deque
import math
import numpy as np

from robokitchen.english.recipe_policy.review import review
from ..plans.oven import _seated
from .batter import (BASE, DOSE, FILL, GARNISH, NAMES, OIL, Process, RACK, TRAY,
                     name, pulse, RULES, WEDGES, SUGAR, GARNISH_G)

MASS=[100.,110.,300.,14.,sum(GARNISH_G[:-1]),SUGAR,.40,OIL]
LOT=[0,1,2,3,6]


def inputs():
    return [dict(l,mass_g=g) for l,g in zip(RULES['lots'],MASS)]


def outputs(state):
    # Only the lot fraction actually supported in the delivered dish counts.
    b=state.batter
    served=np.zeros(8)
    evap=np.zeros(8)
    waste=np.zeros(8)
    waste[LOT]+=b.spilled
    row=state.previous
    if row:
        delivered=pulse(row,TRAY,'ENDish')>1.e-9 and math.dist(
            row['oven_xyz'],row['plate_xyz'])<.035
        if delivered:
            for i,k in enumerate(GARNISH):
                if pulse(row,TRAY,k)>1.e-9 or pulse(row,'ENDish',k)>1.e-9:
                    served[4 if i<WEDGES else 5]+=GARNISH_G[i]
        supported=set()
        for i,(lot,f) in enumerate(zip(b.lots,state.films)):
            vapor=sum(f.losses)*1000
            loss=lot*np.array([0.,.75,.88,0.,0.])
            loss*=vapor/loss.sum()
            evap[LOT]+=loss
            if delivered and (pulse(row,TRAY,name(i))>1.e-9 or
                    any(pulse(row,name(i),name(j))>1.e-9 for j in supported)):
                supported.add(i)
                served[LOT]+=lot-loss
    return [dict(id=l['id'],served_g=float(served[i]),retained_g=max(0.,float(
            MASS[i]-served[i]-waste[i]-evap[i])),waste_g=float(waste[i]),
            evaporated_g=float(evap[i])) for i,l in enumerate(RULES['lots'])]


def evidence(state,rows):
    return dict(task_id='07C1',recipe_url=RULES['source']['recipe_url'],
                inputs=inputs(),outputs=outputs(state),rows=rows)


def score(rows):
    s=Process()
    checks=dict(clock=True,contact_trace=True,tool_bounds=True,no_food_forces=True,
                cabinet=True,energy=True,batter=True,matched_signals=True,
                before_pour=True,ballistic_birth=True)
    tail=deque()
    count=0
    prev=None
    cut=None
    seq=[]
    try:
        for row in rows:
            checks['clock'] &= abs(row['t']-count*.05)<1.e-6
            count+=1
            ps=row['pieces']
            if count==1:
                checks['before_pour'] &= len(ps)==BASE and row['bowl_g']>524.
            checks['contact_trace'] &= row['contacts_Ns']=={k:v[0] for k,v in row['contacts'].items()}
            for i,p in enumerate(ps):
                if i<4:
                    checks['tool_bounds'] &= (0<=p['peak_N']<=(.092,.084,.123,.108)[i]*46.+1.e-5 and
                        math.hypot(*p['force_N'])<=p['peak_N']+1.e-5)
                else:
                    checks['no_food_forces'] &= p['peak_N']==0 and not any(p['force_N'])
            if 'fixture' in row:
                f=row['fixture']
                checks['tool_bounds'] &= (f['body'] in (*NAMES[:4],TRAY)
                    and 0<=f['peak_N']<=f['cap_N']+1.e-5 and f['cap_N']<=20.)
            o=row['oven_b']
            rack=_seated(dict(rack_xyz=RACK),row['oven_xyz'],o['tray_nz'],row['contacts'],TRAY)
            checks['cabinet'] &= rack==o['seated']
            if prev is not None:
                checks['cabinet'] &= abs(o['power_W']-max(0.,(o['oven_J']-prev['oven_b']['oven_J'])*20.))<.0001
            if cut:
                a=ps[-1]
                checks['ballistic_birth'] &= (math.dist(a['xyz'][:2],cut['xy'])<=.008
                    and abs(a['xyz'][2]-cut['pan_floor_m']-.002)<=.006)
            packet=s.advance(row)
            cut=row.get('deposit')
            if packet is not None:
                checks['ballistic_birth'] &= (cut is not None and abs(cut['g']-DOSE)<.12
                    and math.dist(cut['xy'],packet['xy'])<1.e-6 and cut['release_height_m']>.020
                    and cut['body']==name(len(s.films)-1))
            else:
                checks['ballistic_birth'] &= cut is None
            checks['energy'] &= abs(s.pan_J-row['heat_J'])<1.e-5 and abs(s.air_J-row['oven_air_J'])<1.e-5
            checks['batter'] &= (abs(s.batter.balance_g()).max()<.0001
                               and abs(s.batter.cells.sum()-row['bowl_g'])<.0001)
            checks['matched_signals'] &= all(abs(float(v)-row['food_signals'][k])<1.e-5
                                             for k,v in s.signals.items())
            seq.append(dict(time_s=row['t'],signals=s.signals))
            tail.append(row)
            if len(tail)>21:
                tail.popleft()
            prev=row
        b=s.batter
        checks.update(full_batch=len(b.lots)==12 and len(tail)==21 and len(prev['pieces'])==BASE+12,
                recipe_before_dose=all(cv<=.15 and lumps<=.02 and oil>=.1 for cv,lumps,oil in b.at_draw),
                mixed_by_whisk=b.mix_travel>.5, no_spills=b.spilled.sum()<1.e-5,
                orbital_dosing=all(a>=3.2 for a in b.swirl),
                one_turn_each=all(s.turns) and not any(s.illegal),
                two_tool_seals=all(c==2 for c in s.suction),
                measured_delivery=all(s.delivery),
                no_shortcuts=not s.failures,
                released_tray=all(pulse(r,TRAY,'ENDish')>1.e-9 and r.get('tool_seal') is None
                    and not r.get('fixture') for r in tail),
                garnish=all(sum(pulse(r,TRAY,k)>1.e-9 or pulse(r,'ENDish',k)>1.e-9 for r in tail)>=15 for k in GARNISH),
                below_tear_load=all(v<1. for v in s.damage),
                heat_balance=all(abs(f.energy_error_J())<1.e-5 for f in s.films))
        recipe=review('07C1',evidence(s,seq))
        return dict(success=bool(all(checks.values()) and recipe['passed']),
                    checks={k:bool(v) for k,v in checks.items()},recipe=recipe,
                    contact_s=[f.side_s for f in s.films],
                    pours=len(b.lots),peak_load_capacity=s.damage,seals=s.suction,oil_g=b.oil,
                    held_warm_s=s.hold,errors=sorted(s.failures))
    except (ValueError,KeyError,IndexError,TypeError,OverflowError,ZeroDivisionError) as e:
        return dict(success=False,checks=dict(trace_valid=False),error=str(e),sample=count)


def negatives(rows):
    """Run the same policy on edited measurements. No additional physics claim."""
    s=Process()
    sequence=[]
    for row in rows:
        s.advance(row)
        sequence.append(dict(time_s=row['t'],signals=s.signals))
    def check(seq):
        return review('07C1',evidence(s,seq))['passed']
    flags=dict(no_action=check(sequence[:20]),early_stop=check(sequence[:len(sequence)//2]))
    for label,k,v in (('unmixed','batter_composition_cv',.7),
            ('lumpy','batter_lump_frac',.2), ('dry_paper','pan_oil_g',0.),
            ('one_dose_repeated','distinct_pancake_count',1),
            ('no_flip','face_b_contact_frac',0.),('no_oven','holding_oven_s',0.),
            ('served_cold','min_pancake_C',23.)):
        flags[label]=check(dict(time_s=r['time_s'],signals={**r['signals'],k:v}) for r in sequence)
    return flags
