"""04C1 offline replay. Operator goals and phase names are never evidence."""
from __future__ import annotations
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import math
from collections import deque
import numpy as np

from . import meter as m,pudding_audio
from .pudding_heat import Assembly
from .oven import AIR_CAP,RACK_CAP,geometry


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=2.e-7,abs_tol=2.e-6)


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,np.ndarray)):
        return isinstance(b,(list,np.ndarray)) and len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
    if isinstance(a,str) or a is None:
        return a==b
    return b is not None and close(a,b)


def native_balance(row,last):
    o=row['oven']
    if last is None:
        return close(o['air0_C'],22.) and close(o['rack0_C'],22.) and close(o['oven_J'],0.)
    p=last['oven']
    a,r=o['air0_C'],o['rack0_C']
    elec=o['oven_J']-p['oven_J']
    stored=(a-p['air_C'])*AIR_CAP+(r-p['rack_C'])*RACK_CAP
    loss=elec-stored
    lo=.05*(8.+125.*max(0.,min(p['door'],o['door'])-.055))*(min(a,p['air_C'])-22.)
    hi=.05*(8.+125.*min(1.,max(p['door'],o['door'])+.055))*(max(a,p['air_C'])-22.)
    return (lo-.5<=loss<=hi+.5 and -.0005<=elec<=145.0005
            and (max(p['dial'],o['dial'])>=.01 or elec<1.))


def judge(spec,meta,rows):
    from robokitchen.english.recipe_policy.review import review
    import json
    card=_recipe_rules()['04C1']
    site=geometry('04C1')
    proc=Assembly(site)
    b=proc.batch
    checks=dict(clock=True,raw_contacts=True,physical_births=True,force_scope=True,
                bounded_forces=True,continuous=True,thermal=True,energy=True,
                ingredients=True,joints=True,no_open_heat=True,measured=True,pad_contact=True)
    previous=None
    with_oven=meta.get('material_audio')==pudding_audio.WITH_OVEN
    acoustic=with_oven or meta.get('material_audio')==pudding_audio.VERSION
    checks['material_audio']=acoustic
    whisk_blocks=steam_blocks=0
    supported=deque(maxlen=21)
    cold_support=deque(maxlen=14)
    retained_prior_to_baking=False
    signals=[]
    gates=[]
    expected={}
    birth=[]
    exposure_max=0.
    pad_seen=set()
    assisted=set()
    last_pos={}
    count=0
    max_force=0.
    max_error=0.
    controls={k:m.Batch() for k in ('no_beat','missed_oil','no_milk','missed_jug','cold_charge')}
    for r in rows:
        o=r['oven']
        checks['clock'] &= close(r['t'],count*.05)
        checks['joints'] &= (0.<=o['door']<=1. and 0.<=o['dial']<=1. and
                             o['door_id']==site['oven'] and o['dial_id']==site['oven_dial'])
        checks['raw_contacts'] &= (set(r['contacts_Ns'])==set(r['contacts']) and
            all(close(v[0],r['contacts_Ns'].get(k,-1.)) for k,v in r['contacts'].items()))
        checks['no_open_heat'] &= o['door']<.10 or o['dial']<.04
        if len(r['pieces'])!=len(b.filled)+2:
            return dict(success=False,checks={'missing_or_prespawned_portion':False}),{}
        for i,p in enumerate(r['pieces']):
            checks['force_scope'] &= abs(p['peak_N'])<1.e-8 and math.hypot(*p['force_N'])<1.e-8
            if i>=2:
                k=b.filled[i-2]
                if k in expected:
                    checks['physical_births'] &= math.dist(p['xyz'],expected.pop(k))<.004
                if k in last_pos:
                    checks['continuous'] &= math.dist(last_pos[k],p['xyz'])<.048
                last_pos[k]=p['xyz']
        fixture=r.get('fixture')
        if fixture:
            tool=fixture['body']
            assisted.add(tool)
            high=20.*(.390+.330+.001*float(m.INPUT.sum())) if tool==m.CARRIER else 18.
            checks['force_scope'] &= tool in (*m.LIP,m.CARRIER,m.WHISK,m.PICK)
            checks['bounded_forces'] &= (math.hypot(*fixture['force_N'])<=fixture['peak_N']+.0001 and
                0.<=fixture['peak_N']<=fixture['cap_N']+.0001<=high+.001)
            max_force=max(max_force,fixture['peak_N'])
        seal=r.get('suction')
        if seal is not None:
            checks['pad_contact'] &= bool(previous and fixture and fixture['body']==m.PICK and
                (previous['suction']==seal or m.impulse(previous,m.PICK,seal)>1.e-6))
            if seal not in pad_seen:
                pad_seen.add(seal)
        if previous:
            checks['continuous'] &= math.dist(previous['oven_xyz'],r['oven_xyz'])<.047
        if len(b.filled)<8:
            for variant,c in controls.items():
                changed=r
                tin=proc.tin
                if variant=='no_beat':
                    missing='/'.join(sorted((m.WHISK,m.BOWL)))
                    changed=dict(r,contacts_Ns={k:v for k,v in r['contacts_Ns'].items() if k!=missing})
                elif variant=='cold_charge':
                    tin=[22.,22.]
                else:
                    absent={'missed_oil':m.OIL,'no_milk':m.MILK,'missed_jug':m.JUG}[variant]
                    point=r['tools'][absent]
                    shifted=dict(point,xyz_m=(np.asarray(point['xyz_m'])+[.51,.48,0.]).tolist())
                    changed=dict(r,tools={**r['tools'],absent:shifted})
                c.update(changed,tin,o['tray_seated'])
        old=proc.draw
        path_before=b.travel
        calc,arrivals=proc.step(r)
        if acoustic:
            inputs,block=pudding_audio.expected(r,previous,b.travel-path_before,site if with_oven else None)
            checks['material_audio'] &= (same(inputs,r.get('sound_inputs')) and same(block,r.get('sound_block')))
            whisk_blocks+=int('en_wet_stir' in block['sources'])
            steam_blocks+=int('en_surface_vapor' in block['sources'])
        for i in arrivals:
            xyz,R=m.well(r,i)
            expected[i]=xyz+R[:,2]*.0157
            birth.append(dict(t=r['t'],well=i,origin=expected[i]))
        for j,p in enumerate(r['pieces']):
            if j<2:
                checks['thermal'] &= close(p['C'],proc.tin[j]) and close(p['core_C'],proc.tin[j])
            else:
                node=proc.food[b.filled[j-2]]
                checks['thermal'] &= all(close(p[k],x) for k,x in [('C',node.C),('core_C',node.core),
                    ('vapor_g',node.vapor),('brown',node.brown),('set_frac',node.set_frac)])
        checks['ingredients'] &= (same(r['dispensing']['per_well_g'],b.wells.sum(1)) and
            same(r['dispensing']['cells_g'],b.cells.sum(0)) and
            same(r['dispensing']['reservoir_g'],b.stock) and
            same(r['dispensing']['spilled_g'],b.waste) and r['dispensing']['landed']==arrivals)
        max_error=max(max_error,abs(proc.residual))
        checks['energy'] &= (native_balance(r,previous) and abs(proc.residual)<1.e-4 and
                             close(r['heat_J'],proc.draw-old) and
                             all(same(value,o[k]) for k,value in proc.ledger().items()))
        checks['measured'] &= same(calc,r['signals'])
        if previous and previous['oven']['tray_seated']!=proc.seated:
            if o['door']>.90:
                gates.append((proc.seated,len(proc.food)))
        if proc.seated and proc.all_on and o['door']<=.02:
            exposure_max=max(exposure_max,proc.longest)
        signals.append(dict(time_s=r['t'],signals={k:float(v) for k,v in calc.items()}))
        cold_support.append(bool(proc.all_on and not proc.seated and not fixture and
                                 calc['max_speed_m_s']<=.02 and not proc.heated))
        if len(cold_support)==14 and sum(cold_support)>=12:
            retained_prior_to_baking=True
        supported.append(bool(proc.on_plate and seal is None and not fixture and o['dial']<.04 and
                              calc['max_speed_m_s']<=.02 and o['door']<.04))
        previous=r
        count+=1
    if not count:
        return dict(success=False,checks={'trace':False}),{}
    checks.update({k:bool(v) for k,v in b.checks().items()})
    checks['material_audio'] &= whisk_blocks>0 and (steam_blocks>0 or meta.get('smoke_only',False))
    checks['physical_births'] &= not expected and same(birth,meta.get('births',[]))
    checks['ingredients'] &= same(b.events,meta.get('dispensing_events',[]))
    inputs,outputs=proc.fates(card)
    checks['ingredients'] &= same(outputs,meta.get('outputs',[])) and same(inputs,meta.get('inputs',[]))
    # Contact chatter can occur during seating. Require the ordered sequence
    # twice, and rely on the continuous qualified dwell for persistent contact.
    sequence=iter(gates)
    checks.update(oven_cycles=all(x in sequence for x in ((True,0),(False,0),(True,8),(False,8))),
                  supported_at_fill=retained_prior_to_baking,baked=exposure_max>=1180.,
                  all_on_plate=len(supported)==21 and all(supported),
                  actual_pad_release=pad_seen=={m.name(i) for i in range(8)},
                  full_attempt=not meta.get('smoke_only',True),
                  actuated=assisted=={*m.LIP,m.WHISK,m.PICK,m.CARRIER})
    card_result=review('04C1',dict(meta,rows=signals))
    checks['recipe']=card_result['passed']
    # Each counterfactual is evaluated at its own affected gate. The absence
    # of baking in a cold diagnostic cannot make a failed mix look probative.
    negatives={
        'no_beat':controls['no_beat'].checks()['beaten'],
        'missed_oil':bool(np.all(controls['missed_oil'].wells[:,3]>2.2)),
        'no_milk':bool(controls['no_milk'].checks()['gradual_milk']),
        'missed_jug':controls['missed_jug'].checks()['jug_transfer'],
        'cold_charge':controls['cold_charge'].checks()['hot_oil']}
    for key in ('hot_oiled_wells_count','milk_in_batter_ml','filled_wells_count',
                'puffed_count','min_brown_frac','tins_in_oven_count'):
        edited=(dict(time_s=s['time_s'],signals=dict(s['signals'],**{key:0.})) for s in signals)
        negatives['missing_'+key]=review('04C1',dict(meta,rows=edited))['passed']
    negatives['prefix']=review('04C1',dict(meta,rows=signals[:20]))['passed']
    diagnostic=all(checks[k] for k in ['clock','raw_contacts','physical_births','bounded_forces',
        'continuous','measured','ingredients','material_audio','force_scope','wet_flour','gradual_milk','beaten','jug_transfer',
        'all_wells','no_spill','conserved','supported_at_fill']) and bool(np.min(proc.batch.wells[:,3])>2.2)
    return dict(success=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                recipe_review=card_result,diagnostic_filling_ok=bool(diagnostic),samples=count,
                max_balance_residual_J=max_error,max_force_N=max_force,well_order=b.filled,
                fill_oil_C=b.at_fill,exposure_s=exposure_max,spilled_g=b.waste.tolist(),
                whisk_blocks=whisk_blocks,steam_blocks=steam_blocks,
                actual_release=proc.released,puff=[f.puff for f in proc.food.values()]),negatives
