"""Independent 05C5 raw actuator replay. Strictly an appliance-stage test."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .microwave import Chamber,DOOR,DIAL,CASE,BOWL,STIR,CHUNKS,interlocks,pose
from .micro_site import rotation


def evaluate(rows):
    state=Chamber()
    changes=[]
    peak=0.
    samples=0
    dwell=0.
    best=0.
    checks={k:True for k in ('clock','contact','no_food_force','forces','power','energy','state','piece_heat')}
    try:
        for r in rows:
            checks['clock'] &= abs(r['t']-samples*.05)<1.e-5
            samples+=1
            checks['contact'] &= r['contacts_Ns']=={k:v[0] for k,v in r['contacts'].items()}
            checks['no_food_force'] &= all(p['peak_N']==0 and not any(p['force_N']) for p in r['pieces'])
            if r.get('fixture'):
                g=r['fixture']
                checks['forces'] &= (g['body'] in (STIR,BOWL) and
                   0.<=math.hypot(*g['force_N'])<=g['peak_N']+1.e-5 and g['peak_N']<=g['cap_N']+1.e-5
                   and g['cap_N']<=(1.101 if g['body']==STIR else 8.101))
            q=state.advance(r)
            checks['power'] &= (q['power_W']<=680. and
                                  (q['power_W']==0. or (q['interlocked'] and not q['fault_latched'])))
            checks['energy'] &= abs(q['balance_error_J'])<.0001 and abs(r['heat_J']-state.heat_J)<1.e-5
            checks['state'] &= all(abs(float(a)-r['micro'][k])<1.e-5 for k,a in q.items())
            checks['piece_heat'] &= all(abs(state.temp[i]-p['C'])<1.e-5 and
                 abs(state.liquid[i]-p['melt_frac'])<1.e-5 for i,p in enumerate(r['pieces'][:15]))
            peak=max(peak,q['power_W'])
            if q['door_deg'] < -85 and not changes or (
                    changes and changes[-1][0]=='closed' and q['door_deg'] < -85):
                changes.append(('open',r['t']))
            elif changes and changes[-1][0]=='open' and abs(q['door_deg'])<.75:
                changes.append(('closed',r['t']))
            dwell=dwell+.05 if (q['chocolate_C']>=40 and q['chocolate_liquid_frac']>=.95 and
                                  q['max_microwave_interval_s']<=32. and state.stirs>=1) else 0.
            best=max(best,dwell)
        checks.update(door_cycles=len(changes)>=4,applied_power=peak>0.,pulse_count=len(state.intervals)>=2,
                      pulse_limit=0.<state.peak<=32.,stirred=state.stirs>=2,melted=best>=.15,
                      off=bool(samples and q['power_W']==0.))
        return dict(stage='microwave_only',all_checks=bool(all(checks.values())),
                    checks={k:bool(v) for k,v in checks.items()},door_transitions=changes,
                    pulse_windows=state.intervals,peak_power_W=peak,energy_J=state.energy,
                    heat_J=state.absorbed,melted_s=best,stirs=state.stirs)
    except (KeyError,ValueError,TypeError,IndexError,ArithmeticError) as exc:
        return dict(all_checks=False,error=str(exc),at_sample=samples)


def counterexamples(rows):
    """Edit the powered observation itself, never the controller commands."""
    for r in rows:
        if r['micro']['power_W']<10.:
            continue
        tests={}
        def still_on(q):
            return interlocks(q)[0]['power_W']>1.e-5
        origin,R=pose(r,CASE)
        for label,key,axis in [('open_door',DOOR,rotation(-60.)),('knob_zero',DIAL,np.eye(3))]:
            tools=dict(r['tools'])
            tools[key]=dict(tools[key],quat=Rotation.from_matrix(R@axis).as_quat())
            tests[label]=still_on(dict(r,tools=tools))
        remove='/'.join(sorted((CASE,BOWL)))
        q=dict(r)
        for k in ('contacts','contacts_Ns'):
            q[k]={n:v for n,v in r[k].items() if n!=remove}
        tests['no_plate_contact']=still_on(q)
        tests['spilled_piece']=still_on(dict(r,pieces=[dict(r['pieces'][0],xyz=origin+[0.,0.,.5]),
                                                      *r['pieces'][1:]]))
        return tests
    return {}
