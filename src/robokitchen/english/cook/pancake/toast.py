"""Join measured bread bodies into four thermal domains after pressure seals.

World-frame records retain every slice and removed crust. Only the energy
solver works on centres of pairs. No change to body positions or ownership.
"""
import numpy as np
from . import toast_loaf as s,toast_scene as scene


def setup(plan):
    from dataclasses import replace
    from .toast_motion_check import Shake
    plan.slab=s.Prep()
    plan.shake=Shake()
    # Within the recipe's three to four minutes per face. At 202 s the
    # measured oil capacitance can keep the last side below target colour.
    plan.dish=replace(plan.dish,face_s=222.)
    plan.limits=[v.replace('No resolved splash or shaking.', 'Measured vertical shaking. No resolved splash.')
                 for v in plan.limits]
    plan.domains=plan.parts[1:]
    plan.parts=plan.parts[:1]+scene.pieces()
    plan.tools.extend([s.BLADE,s.REST,s.SPATULA])
    plan.limits=plan.limits[2:]+[
        'Compact wide loaf with 32 mm cells and a continuous baked perimeter. The scoring pattern is fixed.',
        'Measured wet contact removes mass from a four-spoon loaded spreader. Absorbed paste has fixed rigid inertia.',
        'Four pressure seals bond eight dynamic slices. The energy solver treats each pressed pair as a 176 g domain.',
        'The written recipe calls for peanut butter sandwiches. The associated clip also shows jam and extra layers.',
        'Diagnostic only. The bread geometry and reservoir assumptions still require review.']


def metadata(plan):
    m=plan._metadata()
    m['assisted_bodies']+=[s.BLADE,s.SPATULA]
    m['toast_prep']=dict(key='03C2',revision='slab-v1',loaf_g=sum(s.W),crust_g=sum(s.W[-4:]),
                       spread_g=64.,heat_origin_s=plan.slab.end,initial_bread=s.NAMES,
                       lots=['03C2.L01','03C2.L02'],topology='4 by 2 slab with outer perimeter')
    m['missing_steps']=['validate compact loaf against a physical slice',
                        'calibrate coating absorption and the four-dose spreader']
    m['toast_prep'].update(dwell_goal_s=plan.dish.face_s,shake=plan.shake.snapshot())
    m['heat_domains']=m.pop('preformed_groups')
    return m


def combine(row,i):
    a,b=row['pieces'][1+i],row['pieces'][5+i]
    # Only the two adjacent faces whose bodies were seen in the same
    # bond contribute. Never credit a face for a missing physical contact.
    out=dict(a)
    out['xyz']=((np.asarray(a['xyz'])+b['xyz'])*.5).tolist()
    low=a if a['xyz'][2]<b['xyz'][2] else b
    out['support']=low['support']
    if 'vapor_g' in a:
        out['vapor_g']=a['vapor_g']+b['vapor_g']
    if 'heat_J' in a:
        out['heat_J']=a['heat_J']+b['heat_J']
    return out


def heat_row(row,start):
    ps=[row['pieces'][0]]+[combine(row,i) for i in range(4)]
    out=dict(row,pieces=ps,xyz_m={n:p['xyz'] for n,p in zip([s.PAD,*s.NAMES[:4]],ps)},
             t=round(row['t']-start,6),time_s=round(row['time_s']-start,6))
    contacts={}
    for key,rec in row['contacts'].items():
        a,b=key.split('/')
        if a in s.NAMES[4:8]:
            a=s.NAMES[s.NAMES.index(a)-4]
        if b in s.NAMES[4:8]:
            b=s.NAMES[s.NAMES.index(b)-4]
        if a==b:
            continue
        packed='/'.join(sorted([a,b]))
        contacts[packed]=[rec[0]+contacts.get(packed,(0.,))[0],rec[1]]
    out.update(contacts=contacts,contacts_Ns={key:v[0] for key,v in contacts.items()})
    return out


def respond(plan,t,row):
    pad=row['pieces'][0]
    if pad['peak_N']:
        row['fixture']=dict(body=s.PAD,force_N=pad['force_N'],peak_N=pad['peak_N'],
                            cap_N=9.,moment_Nm=pad['moment_Nm'])
    attached=plan.parts[plan.grasp].name if plan.grasp else None
    row.update(lid_pad=attached if plan.slab.end is None else None,pad_body=attached)
    cuts,bonds=plan.slab.advance(row)
    if cuts or bonds:
        scene.apply(t,cuts,bonds)
    row.update(slab=plan.slab.snapshot() if plan.slab.end is None else plan.slab.signals(),
               slice_cuts=cuts,sandwich_bonds=bonds)
    if plan.slab.errors:
        raise RuntimeError('loaf '+str(plan.slab.errors))
    if plan.slab.end is None:
        row.update(heat_J=0.,food_signals=plan.slab.signals(),egg_wash=plan.model.wash.snapshot(),
                   seal_id=None,seal_alignment=False)
        return
    heat=heat_row(row,plan.slab.end)
    plan._respond(t,heat,plan.domains)
    plan.shake.advance(heat)
    for k in ('seal_id','seal_alignment','contact_C','oil','oil_pour','finish','heat_J','wash_xyz','egg_wash'):
        if k in heat:
            row[k]=heat[k]
    row['food_signals']=dict(**heat['food_signals'],**plan.slab.signals(),
                             shaken_faces_count=int(plan.shake.shaken.sum()))
    for i,(pair,f) in enumerate(zip(heat['pieces'][1:],plan.model.food)):
        for side,j in enumerate((1+i,5+i)):
            p=plan.parts[j]
            rec=row['pieces'][j]
            p.C,p.core=f.C[side],f.C[2]
            p.vapor,p.brown=f.vapor[side],f.pigment[side]
            rec.update(face_C=f.C[:2],face_s=f.contact,pigment=f.pigment,
                       heat_J=pair['heat_J'] if int(pair['nz']<0)==side else 0.)
