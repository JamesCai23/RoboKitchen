"""Offline re-integration of a prepared stovetop component from contact observations."""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree
from .courses import Course,thermal_step
from .portions import manifest
from .cutting import BLADE

def judge(rows,spec,meta):
    course=Course(spec)
    if 'aperture' in meta:
        from .aperture import Aperture
        course.aperture=Aperture(meta['aperture'])
    groups=course.members
    parts=course.parts
    names=[p.name for p in parts]
    n=len(names)
    weights=np.array([p.grams for p in parts])
    peak=0.
    bad=set()
    served=np.zeros(n,bool)
    retained=served.copy()
    arrived=np.full(n,np.inf)
    gained=np.zeros(n)
    previous=None
    hold=deque(maxlen=21)
    last_signals={}
    history=[]
    count=0
    radius=meta['floor_radius_m']
    pan=meta['pan']; plate=meta['plate']
    for row in rows:
        if len(row['pieces'])!=n or abs(row['time_s']-.05*count)>1.e-6:
            bad.add('sampling gap')
            break
        dt=.05 if count else 0.
        count+=1
        peak=max(peak,float(row['power_W']))
        links={name:set() for name in names}
        if row['contacts_Ns']!={k:v[0] for k,v in row['contacts'].items()}:
            bad.add('impulse mismatch')
        for pair,imp in row['contacts_Ns'].items():
            if imp<0:bad.add('negative impulse')
            if imp<=1.e-9:continue
            a,b=pair.split('/')
            if a in links:links[a].add(b)
            if b in links:links[b].add(a)
        def reach(root):
            seen={root}
            while True:
                size=len(seen)
                seen.update(k for k in names if links[k]&seen)
                if len(seen)==size:
                    return np.array([k in seen for k in names])
        fx=row.get('fixture')
        allowed=[pan,'ENPaddle',*course.cups]
        if course.cuts:
            allowed.append(BLADE)
        if course.key=='09C1' and 'CasseroleLid' in row['tools']:
            from .pot_lid import LID,support
            allowed.append(LID)
            seated=support(row)
            if row['food_signals'].get('lid_resting')!=float(seated):bad.add('lid status inconsistent')
            if row['power_W']>1. and not seated:bad.add('heating without lid parked')
        if course.chilli:
            allowed.append('CasseroleLid')
        if course.key in ('02C1','02C2'):
            allowed.append('Lid1')
        if fx:
            if (fx['body'] not in allowed or
                    (math.hypot(*fx['force_N'])>fx['peak_N']+1.e-5) or
                    not 0<=fx['peak_N']<=fx['cap_N']<=125):
                bad.add('non-utensil or excessive force')
        x=np.array([row['xyz_m'][name] for name in names])
        if not np.allclose(x,[p['xyz'] for p in row['pieces']],rtol=1.e-8):bad.add('positions')
        speed=np.linalg.norm(x-previous,axis=1)/dt if dt else np.zeros(n)
        previous=x
        if speed.max()>3.5:bad.add('motion discontinuity')
        in_pan=reach(pan)&(np.linalg.norm(x[:,:2]-row['pan_xyz'][:2],axis=1)<radius+.005)
        served=reach(plate)&(np.linalg.norm(x[:,:2]-row['plate_xyz'][:2],axis=1)<.16)
        retained=in_pan|np.logical_or.reduce([reach(c) for c in course.cups])
        arrived[in_pan]=np.minimum(arrived[in_pan],row['time_s'])
        temp=np.array([p.C for p in parts])
        i,j=cKDTree(x).query_pairs(.036,output_type='ndarray').T
        bed=in_pan[i]&in_pan[j]
        i,j=i[bed],j[bed]
        flow=(temp[j]-temp[i])*dt*(.68 if course.wet else .19)
        dq=np.zeros(n)
        np.add.at(dq,i,flow)
        np.add.at(dq,j,-flow)
        cover=0.
        if course.chilli:
            from .chilli import geometry,convection
            geo=geometry(row)
            cover=geo[2]
            dq+=convection(temp,in_pan,np.array([p.grams-p.vapor for p in parts]),dt)
        amounts=[]
        for i,(p,item) in enumerate(zip(parts,row['pieces'])):
            if item['peak_N'] or any(item['force_N']):bad.add('direct food load')
            src=row['pan_C'] if pan in links[names[i]] and in_pan[i] else None
            p.C+=dq[i]/(.42*max(.2,(p.grams-p.vapor)*3.6))
            q=thermal_step(p,src,course.wet,dt,coverage=cover if in_pan[i] else 0.)
            amounts.append(q)
            gained[i]+=q+dq[i]
            if (abs(p.C-item['C'])>1.e-5 or abs(p.core-item['core_C'])>1.e-5 or
                abs(item['heat_J']-q)>1.e-5 or abs(dq[i]-item['internal_J'])>1.e-5 or
                abs(item['vapor_g']-p.vapor)>1.e-5 or abs(item['mass_g']+item['vapor_g']-p.grams)>1.e-5):
                bad.add('thermal or mass drift')
            if (in_pan[i]!=item['in_pan'] or served[i]!=item['in_plate']):
                bad.add('support mismatch')
        if abs(sum(amounts)-row['heat_J'])>1.e-5:bad.add('debit mismatch')
        contact=sum(v for pair,v in row['contacts_Ns'].items() if 'ENPaddle' in pair and 'ENCell' in pair)
        signals={}
        course.observations.step(x,np.array([p.C for p in parts]),np.array([p.core for p in parts]),
                             in_pan,served,contact/.05,row['pan_C'],dt,signals)
        if course.chilli:
            signals.update(course.chilli.read(row,parts,in_pan,served,dt,geo))
        if course.rice:
            signals.update(course.rice.read(pan,row,parts,in_pan,dt))
        if course.coating and pan in row['tools']:
            signals.update(course.coating.step(row,pan,in_pan,np.array([p.C for p in parts]),dt))
            film=course.coating.record()
            if 'film' not in row or set(row['film'])!=set(film) or any(
                    not np.allclose(row['film'][k],v,atol=1.e-8,rtol=1.e-8) for k,v in film.items()):
                bad.add('seasoning transfer mismatch')
        if course.cuts:
            trace=course.cuts.observe(row,names)
            if any(not np.allclose(row['prep_cut'][k],v,rtol=1e-8) for k,v in trace.items()):
                bad.add('blade trace mismatch')
            signals.update(course.cuts.signals(in_pan))
            if course.aperture:
                signals['lid_cover_frac']=course.aperture.sample(row['tools'])
            if in_pan[course.cuts.lines].any() and not course.cuts.valid.all():
                bad.add('transfer before separation')
        if any(abs(row['food_signals'][k]-v)>1.e-6 for k,v in signals.items()):bad.add('ingredient signal drift')
        # Keep a small signal stream for the official stage clock. Rebuild
        # release, support and motion from poses and impulses, even on failure.
        last_signals=signals
        observed={k:float(v) for k,v in signals.items()}
        observed.update(active_power_W=float(row['power_W']),pan_C=float(row['pan_C']),
                        spoon_contact_N=float(contact/.05),support_fraction=float(served.mean()),
                        max_speed_m_s=float(speed.max()),unheld_fraction=float(np.mean(
                            [p['peak_N']==0 and not any(p['force_N']) for p in row['pieces']])))
        if any(abs(float(row['food_signals'][k])-v)>1.e-6 for k,v in observed.items()):
            bad.add('release or pan witness mismatch')
        history.append(dict(time_s=float(row['time_s']),signals=observed))
        hold.append(bool(served.all() and speed.max()<=.02 and not fx and row['power_W']<.1))
    book=manifest(spec,course.lots,parts,served,retained)
    if course.chilli and course.chilli.record()!=meta.get('lid_simmer'):
        bad.add('lid timing mismatch')
    if course.rice and course.rice.record()!=meta.get('stock_tracer'):
        bad.add('stock ledger mismatch')
    if count!=meta['samples']+1:bad.add('sample count')
    if not np.allclose(np.array([meta['ingredient_piece_g'][k] for k in names]),np.array([book['ingredient_piece_g'][k] for k in names])):
        bad.add('ingredient allocation')
    if book['outputs']!=meta['outputs'] or book['inputs']!=meta['inputs']:bad.add('output allocation')
    if course.cuts:
        observed=meta['preparation']
        if not (np.array_equal(observed['cut'],course.cuts.valid)
              and np.array_equal(observed['seams'],course.cuts.pairs)
              and np.allclose(observed['fracture_s'],course.cuts.first)):
            bad.add('cut manifest')
    def stage(power,ts,gain,still,cuts=None):
        if course.cuts and not np.all(course.cuts.valid if cuts is None else cuts):
            return False
        if bad or power<=0 or not np.isfinite(ts).all() or not still or not (gain>0).all():
            return False
        return all(ts[a].max()<ts[b].min() for a,b in zip(groups,groups[1:]))
    ok=len(hold)==21 and all(hold)
    under=arrived.copy()
    under[0]=np.inf
    negative=dict(no_action=stage(0.,arrived,gained,ok),early_stop=stage(peak,arrived,gained,False),
                  cold=stage(peak,arrived,gained*0,ok),portion_missing=stage(peak,under,gained,ok))
    if course.cuts:
        missing=course.cuts.valid.copy()
        missing[0]=False
        negative['uncut_length']=stage(peak,arrived,gained,ok,missing)
    if len(groups)>1:
        negative['reverse_order']=stage(peak,-arrived,gained,ok)
    from robokitchen.english.recipe_policy.review import review
    def report(change=None):
        stream=history if not change else (
            dict(time_s=r['time_s'],signals=dict(r['signals'],**change)) for r in history)
        return review(course.key,dict(task_id=course.key,recipe_url=book['recipe_url'],
                                      inputs=book['inputs'],outputs=book['outputs'],rows=stream))
    verdict=report()
    if course.cuts:
        negative['lid_left_on']=report(dict(lid_cover_frac=1.))['passed']
        if course.key=='10C3':
            negative['whole_root']=report(dict(sweet_potato_chunk_count=0))['passed']
            negative['uncoated']=report(dict(paste_coated_frac=0.))['passed']
        else:
            negative['whole_thigh']=report(dict(chicken_chunk_median_mm=110.))['passed']
    return dict(success=False,recipe=verdict,scope='heated component only',physical_stage=stage(peak,arrived,gained,ok),
               errors=sorted(bad),first_group_arrival_s=[float(min(arrived[g])) if np.isfinite(arrived[g]).any() else None for g in groups],
               observed=last_signals,excluded=book['excluded'],recipe_unverified=spec['requirements'],
               final_mass_g=float(sum(v['served_g'] for v in book['outputs'])),near_miss_pending=spec['negative']),negative
