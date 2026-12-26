"""Streaming physical replay of the 04C5 appliance stage.

No operator phase label, launch tag or controller target counts as evidence.
A real adverse run still has to deliver every body, match the initial state and
retain full observations. Missing streams never count as negative evidence.
"""
from __future__ import annotations
import hashlib,json,math
from . import oven_audio,traybake_physics as b
from .oven import TRAY,geometry,_seated,_inside
from .oven_eval import _balance,_close


def _fingerprint(r):
    items={k:r[k] for k in ('t','q','tools','oven_xyz','plate_xyz','pieces','oven','contacts_Ns')}
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def status(checks,stats,readings,diagnostic):
    """Physical and thermal outcomes stay separate from whole-recipe coverage."""
    tests=dict(checks)
    valid=all(tests.values()) and not diagnostic
    tests.update(potato_roast=stats.roast>=1180.,
                 no_early_fish=not stats.early and stats.first_fish is not None and stats.minimum_extra>=1180.,
                 grill=410.05<=stats.best<=480.,salmon_set=readings['fish_opaque_count']==2,
                 potato_soft=readings['potato_soft_frac']>=.90)
    appliance=all(tests.values()) and not diagnostic
    # This is a physical rejection only if the two stages are both observed.
    raw=(valid and tests['potato_roast'] and tests['no_early_fish'] and tests['potato_soft']
         and 5.<=stats.best<410. and readings['fish_opaque_count']==0 and readings['fish_core_min_C']<55.)
    return tests,bool(appliance),bool(raw)


def short_potato(checks,stats,diagnostic):
    # This adverse case must preserve a complete measured grill, both charge
    # transfers and service. Do not read the intervention label or the target.
    return bool(not diagnostic and all(checks.values()) and stats.early
                and stats.first_fish is not None and 5.<=stats.minimum_extra<1180.
                and 5.<=stats.roast<1180. and 410.05<=stats.best<=480.)


def judge(spec,meta,rows):
    from robokitchen.english.recipe_policy.review import review
    parts=meta['parts']
    if (len(parts)!=12 or any(p['name']!=b.NAMES[i] or not _close(p['input_g'],b.G[i])
         or not _close(p['radius_m'],b.R[i]) or not _close(p['height_m'],b.H[i])
         for i,p in enumerate(parts))):
        return dict(success=False,appliance_stage=False,checks=dict(charges=False)),{}
    site=geometry('04C5')
    stats=b.Meter(site)
    audit=oven_audio.Audit(site)
    tests=dict(clock=True,raw_contacts=True,native_joints=True,off_while_open=True,
               top_input=True,energy=True,ingredient_forces=True,continuous=True,measured=True,
               bounded=True,tools=True,pad_contact=True,transport=True,cold=True)
    count=0
    previous=None
    picked=[]
    released=[]
    detached=[]
    signature=None
    pregrill=hashlib.sha256()
    run_digest=None
    potato_digest=None
    power_peak=0.
    tray_peak=0.
    last_signals={}
    def readings():
        nonlocal previous,count,signature,power_peak,last_signals,run_digest,tray_peak,potato_digest
        for r in rows:
            count+=1
            o=r['oven']
            food=r['pieces']
            if len(food)!=12:raise ValueError('changed piece count')
            dt=.05 if previous else 0.
            tests['clock'] &= _close(r['t'],(count-1)*.05) and _close(r['time_s'],r['t'])
            observed={k:w for k,w in r['contacts'].items() if TRAY in k.split('/') and w[0]>1.e-9}
            pos=r['oven_xyz']
            seated=_seated(site,pos,o['tray_nz'],observed)
            tests['raw_contacts'] &= (o['tray_contacts']==observed and o['tray_seated']==seated
                and set(r['contacts'])==set(r['contacts_Ns'])
                and all(_close(w[0],r['contacts_Ns'][k]) for k,w in r['contacts'].items()))
            tests['native_joints'] &= (o['door_id']==site['oven'] and o['dial_id']==site['oven_dial']
                and 0.<=o['door']<=1. and 0.<=o['dial']<=1. and _close(r['power_W'],0.))
            tests['off_while_open'] &= o['door']<.10 or o['dial']<.04
            tests['ingredient_forces'] &= all(f['peak_N']==0. and math.hypot(*f['force_N'])<1.e-9
                                           and math.hypot(*f['moment_Nm'])<1.e-9 for f in food)
            tests['bounded'] &= (0.<=o['tray_peak_N']<=o['tray_cap_N']+.0001<=25.681
                                   and math.hypot(*o['tray_force_N'])<=o['tray_peak_N']+.0001)
            tray_peak=max(tray_peak,o['tray_peak_N'])
            fixture=r.get('fixture')
            if fixture:
                tests['tools'] &= (fixture['body']==b.PAD and math.hypot(*fixture['force_N'])<=fixture['peak_N']+.0001
                                   and fixture['peak_N']<=fixture['cap_N']+.0001<=7.001)
            seal=r.get('suction')
            old_seal=previous.get('suction') if previous else None
            if seal:
                tests['pad_contact'] &= bool(fixture and fixture['body']==b.PAD and seal in b.NAMES[8:])
                if old_seal!=seal:
                    tests['pad_contact'] &= bool(previous and b.impulse(previous,b.PAD,seal)>1.e-6)
                    picked.append(seal)
                if seal in b.NAMES and math.dist(r['tools'][b.PAD]['xyz_m'],food[b.NAMES.index(seal)]['xyz'])>.032:
                    detached.append(r['t'])
            if old_seal and old_seal!=seal:released.append(old_seal)
            energy=o['oven_J']-previous['oven']['oven_J'] if previous else 0.
            temp=[p['C'] for p in previous['pieces']] if previous else [22.]*12
            links,support,shade=b.contact_graph([p['xyz'] for p in food],temp,r['contacts_Ns'],dt)
            top=b.radiant(r,site,energy,shade)
            tests['top_input'] &= (0.<=sum(top)<=.18*max(0.,energy)+1.e-7 and
                                   all(_close(p['top_J'],q) for q,p in zip(top,food)))
            tests['raw_contacts'] &= all(p.get('supported_by')==s for p,s in zip(food,support))
            if previous:
                tests['continuous'] &= (math.dist(pos,previous['oven_xyz'])<.047 and
                    all(math.dist(p['xyz'],q['xyz'])<.048 for p,q in zip(food,previous['pieces'])))
                tests['energy'] &= _balance(r,previous,parts,seated,site,staged=(links,shade,top))
            else:
                signature=_fingerprint(r)
                tests['cold'] &= (all(_close(o[k],22.) for k in ('air_C','tray_C','rack_C'))
                                 and all(_close(f['core_C'],22.) and _close(f['C'],22.) and f['vapor_g']==0.
                                         for f in food))
                tests['transport'] &= (all(math.dist(p['xyz'][:2],pos[:2])<.10 for p in food[:8])
                                      and all(math.dist(p['xyz'],pos)>.35 for p in food[8:]))
            if o['tray_peak_N']>0.:
                n=12 if picked else 8
                tests['transport'] &= all(abs(p['xyz'][0]-pos[0])<.108 and abs(p['xyz'][1]-pos[1])<.107
                                        and -.005<=p['xyz'][2]-pos[2]<.080 for p in food[:n])
            audit.observe(r,previous)
            signals=stats.update(r,support,top)
            last_signals=signals
            power_peak=max(power_peak,signals['top_heat_W'])
            tests['measured'] &= oven_audio.matches(signals,r['signals'])
            if run_digest is None:
                if stats.first_fish is not None and signals['top_heat_W']>=100.:
                    run_digest=pregrill.hexdigest()
                else:
                    # Physical prefix only. Metadata including launch tag never enters this digest.
                    pregrill.update(json.dumps([r['t'],r['oven_xyz'],o['door'],o['dial'],o['oven_J'],
                                     tuple((q['xyz'],q['quat'],q['C'],q['core_C']) for q in food)],
                                     separators=(',',':')).encode())
            if potato_digest is None and stats.roast>=44.90:
                potato_digest=pregrill.hexdigest()
            previous=r
            yield dict(time_s=r['t'],signals=signals)
    stream=readings()
    review_result=review('04C5',dict(meta,rows=stream))
    # review may return early for malformed input. Never claim a qualified
    # negative on an interrupted trace or a partial score.
    for _ in stream:tests['measured']=False
    if previous is None:
        return dict(success=False,appliance_stage=False,checks={'trace':False}),{}
    tests.update(complete=meta.get('complete',False) and count==meta['samples']+1,
                 two_entries=stats.rack_entries==2,preheat=stats.preheat,
                 pressure_pickup=bool(picked==released==list(b.NAMES[8:]) and not detached),
                 handoff=stats.stable>=1.05 and tray_peak>0.,thermal_input=power_peak>100.,
                 audible=audit.mismatches==0 and audit.blocks==count-1 and
                 audit.counts['en_oven_tray_air']>0 and audit.counts['en_oven_vent']>0)
    diagnostic=meta.get('diagnostic',False) or spec.get('diagnostic',False)
    checks,appliance,negative=status(tests,stats,last_signals,diagnostic)
    checks.update(recipe=review_result['passed'])
    return dict(success=bool(appliance and checks['recipe']),appliance_stage=appliance,
                scope='04C5 two-stage oven only, with a measured dial extension',
                recipe_review=review_result,checks=checks,physical_short_grill_rejection=negative,
                physical_short_potato_rejection=short_potato(tests,stats,diagnostic),
                paired_initial_sha256=signature,through_first_grill_input_sha256=run_digest,
                through_44s_potato_sha256=potato_digest,
                potato_solo_s=stats.roast,first_fish_entry_s=stats.first_fish,top_heat_peak_W=power_peak,
                top_heat_J=stats.total_J,grill_continuous_s=stats.best,oven_entries=stats.rack_entries,
                stable_s=stats.stable,pad_pickups=picked,detached_samples=len(detached),
                thermal_core_C=[p['core_C'] for p in previous['pieces']],audio_sources=audit.report(),
                diagnostic=diagnostic,physical_baseline_pair_required=True),{}
