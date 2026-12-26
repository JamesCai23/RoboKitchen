"""Rebuild all recipe tests from impulses, positions, thermal inputs and material conservation."""
import math
import numpy as np
from robokitchen.english.recipe_policy.review import review
from .material import Material,FOOD,LOT,MASS,N,CUP,PAN,SPOON
from .scramble import parts,BUTTER_CUP


def judge(meta,replay):
    state = Material(True) if meta.get('revision',meta.get('variant')) in ('C','D','E','F') else Material()
    batch = parts()
    seq = []
    checks = dict(time=True,impulses=True,bounded_tools=True,no_food_load=True,allocation=True,
                  registered_temperature=True,actual_tilt=False,sample_count=True)
    previous = None
    from collections import deque
    stable_tools=deque(maxlen=21)
    for row in replay():
        checks['time'] &= abs(row['t']-len(seq)/20)<1.e-5
        checks['impulses'] &= row['contacts_Ns']=={p:x[0] for p,x in row['contacts'].items()}
        checks['no_food_load'] &= all(p['peak_N']==0 and not any(p['force_N']) for p in row['pieces'])
        if 'fixture' in row:
            fx = row['fixture']
            cap = {PAN:39.,SPOON:2.9,CUP:10.,BUTTER_CUP:10.}.get(fx['body'],0.)
            checks['bounded_tools'] &= cap>0 and 0<=fx['peak_N']<=cap and math.hypot(*fx['force_N'])<=fx['peak_N']+.0001
        x,y,z,w = row['tools'][CUP]['quat']
        checks['actual_tilt'] |= 1-2*(x*x+y*y)<.25 and np.linalg.norm(np.subtract(row['prep_xyz'],row['pan_xyz']))<.36
        if meta.get('revision') in ('E','F'):
            def upright(name):
                a,b,_,_=row['tools'][name]['quat']
                return 1-2*(a*a+b*b)>.95
            def supported(name,other):
                return any(set(k.split('/'))=={name,other} and imp>1.e-9
                           for k,imp in row['contacts_Ns'].items())
            stable_tools.append(not row.get('fixture') and
                all(upright(k) and supported(k,'board') for k in (CUP,BUTTER_CUP,'ENRest'))
                and supported(SPOON,'ENRest') and not supported(SPOON,CUP))
        previous = row['food_signals']
        state.step(batch,row)
        checks['registered_temperature'] &= all(abs(p.C-x['C'])<1e-5 for p,x in zip(batch,row['pieces']))
        checks['registered_temperature'] &= all(abs(row['food_signals'][k]-v)<1.e-6 for k,v in previous.items())
        if meta.get('revision')=='F':
            radius=np.linalg.norm(np.array([p['xyz'][:2] for p in row['pieces'][:-1]])-
                                  np.array(row['pan_xyz'][:2]),axis=1)
            checks['distribution']=checks.get('distribution',True) and row['pan_distribution']==dict(
                central_parcels=int(((radius<.055)&state.pan[:-1]).sum()),supported_parcels=int(state.pan[:-1].sum()))
        checks['allocation'] &= np.allclose(state.lots.sum(0),MASS,rtol=1e-9)
        seq.append(dict(time_s=row['t'],signals=row['food_signals']))
    if meta.get('revision') in ('E','F'):
        checks['returned_utensils']=len(stable_tools)==21 and all(stable_tools)
    checks['sample_count'] = len(seq)==meta['samples']+1
    def check(observed):
        return review('01C1',dict(task_id='01C1',recipe_url=meta['recipe_url'],inputs=meta['inputs'],
                                 outputs=state.outputs(),rows=observed))
    def change(**kwargs):
        return [dict(time_s=r['time_s'],signals=dict(r['signals'],**kwargs)) for r in seq]
    recipe = check(seq)
    negatives = {'no_action':check(seq[:20])['passed'],'early_stop':check(seq[:len(seq)//2])['passed']}
    for name,mut in [('unmixed',dict(egg_composition_cv=.95)),('continuous_stir',dict(spoon_contact_N=.2)),
                     ('no_folds',dict(egg_lift_mm=0.)),('overheated',dict(egg_set_frac=1.)),
                     ('missing_portion',dict(egg_plate_frac=.75)),('burner_on',dict(active_power_W=20.))]:
        negatives[name] = check(change(**mut))['passed']
    return dict(success=bool(all(checks.values()) and recipe['passed']),checks=checks,recipe=recipe),negatives
