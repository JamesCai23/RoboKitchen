"""07C4 score from raw sampled pose/contact and thermostat input, no action labels."""
import math
import numpy as np
from robokitchen.english.recipe_policy.review import review
from .model import (SaladState,NAME,TOOLS,BOWL,BOARD,CHOP,COVER,FORK,POT,VIALS,
                    W,ST,GR,I,RULE,MASK)


def judge(meta,replay):
    st=SaladState()
    checks=dict(sampled=True,contacts=True,materials=True,force_only=True,thermal=True,
                motion=True,coverage=False,vegetables=False,toss=False,garnish=False,release=False)
    previous=None
    caps={POT:38.,BOARD:14.,CHOP:16.,COVER:6.,FORK:3.1,**{k:12. for k in VIALS.values()}}
    salad=[]
    free=0
    first_stock=first_grain=None
    temp0=np.full(len(W),22.)
    for row in replay():
        checks['sampled'] &= abs(row['t']-len(salad)/20)<1.e-6
        checks['contacts'] &= row['contacts_Ns']=={name:imp[0] for name,imp in row['contacts'].items()}
        checks['contacts'] &= all(x>=0 for x in row['contacts_Ns'].values())
        checks['force_only'] &= all(p['peak_N']==0 and not any(p['force_N']) for p in row['pieces'])
        fx=row.get('fixture')
        if fx:
            checks['force_only'] &= (fx['body'] in caps and
                      math.hypot(*fx['force_N'])-.00001<=fx['peak_N']<=caps.get(fx['body'],-1))
        heat=st.reduce(row)
        xyz=st.xyz
        checks['motion'] &= all(row['xyz_m'][n]==p['xyz'] for n,p in zip(NAME,row['pieces'],strict=True))
        if previous is not None:
            checks['motion'] &= np.max(np.linalg.norm(xyz-previous,axis=1))<.145
        previous=xyz
        checks['thermal'] &= np.max(np.abs(st.temp-[p['C'] for p in row['pieces']]))<1.e-5
        checks['thermal'] &= abs(row['heat_J']-heat)<1.e-5
        checks['materials'] &= all(abs(row['food_signals'][k]-v)<1.e-5 for k,v in st.signals.items())
        checks['materials'] &= np.allclose(st.absorbed,row['absorbed_g'],rtol=1.e-6)
        checks['materials'] &= np.array_equal(st.sliced,row['blade_seams'])
        checks['materials'] &= np.array_equal(st.broken,row['broken_seams'])
        sig=st.signals
        if first_grain is None and st.bowl[GR].mean()>.9:first_grain=row['t']
        if first_stock is None and st.bowl[ST].any():first_stock=row['t']
        if sig['lid_cover_frac']>.85 and sig['stock_in_grain_ml']>=180 and first_grain is not None:
            checks['coverage']=True
        if not fx and st.bowl.all() and sig['max_speed_m_s']<=.02:
            free+=1
        else:free=0
        salad.append(dict(time_s=row['t'],signals=sig))
    checks['order']=first_stock is not None and first_grain is not None and first_grain<first_stock
    checks['vegetables']=int(st.sliced.sum())==len(I)
    checks['release']=free>=21
    checks['toss']=st.pesto_fork_s>.3
    checks['garnish']=bool((st.arrival>=0).all() and st.arrival[MASK['nuts']].min()>st.arrival[MASK['feta']].max())
    checks['sampled'] &= len(salad)==meta['samples']+1
    checks['materials'] &= meta['ingredient_piece_g']=={n:v.tolist() for n,v in st.manifest()['ingredient_piece_g'].items()}
    checks['materials'] &= meta['outputs']==st.allocation()
    heat_error=float((W*np.where(GR,1.65,np.where(ST,4.18,3.45)))@(st.temp-temp0)-st.dose_J+st.air_J)
    checks['thermal'] &= abs(heat_error)<1.e-4 and st.dose_J>0.
    def policy(rows):
        return review('07C4',dict(task_id='07C4',recipe_url=meta['recipe_url'],inputs=meta['inputs'],
                                 outputs=st.allocation(),rows=rows))
    recipe=policy(salad)
    reject=dict(no_action=policy(salad[:2])['passed'],early_stop=policy(salad[:len(salad)//2])['passed'])
    for name,change in [('cold_stock',dict(stock_C=22.)),('uncovered',dict(lid_cover_frac=0.)),
                        ('whole_cucumber',dict(cucumber_cube_count=0)),('unhydrated',dict(free_stock_ml=190.)),
                        ('no_fork',dict(fork_contact_N=0.)),('incomplete',dict(pine_nut_top_frac=0.)),
                        ('held',dict(unheld_fraction=.96))]:
        reject[name]=policy([dict(time_s=r['time_s'],signals=dict(r['signals'],**change)) for r in salad])['passed']
    return dict(success=bool(all(checks.values()) and recipe['passed']),recipe=recipe,
                checks={k:bool(v) for k,v in checks.items()},energy_residual_J=heat_error,
                blade_fractures=int(st.sliced.sum()),expected_seams=len(I),toss_contact_s=st.pesto_fork_s),reject
