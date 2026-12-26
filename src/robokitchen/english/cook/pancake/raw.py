"""Opt-in physical negative controls. No changes to initialization, laws or scoring."""
import os

KEYS=('07C1','05C5','01C5','02C3','03C2','08C3')
# Short dwells preserve the exact same assisted tools, poses and real
# transfers. Toast still needs time for a mobile oil film to reach paper.
FRY_DWELL={'01C5':1.5,'02C3':1.5,'03C2':12.,'08C3':1.5}
FRY_TARGET={'01C5':74.,'02C3':68.,'08C3':52.}
MICRO_DIAL=8.


def enabled():
    return os.getenv('EN_NEGATIVE')=='raw'


def describe(key):
    if key=='07C1':
        return dict(action='omit only the sugar pickup during the final garnish pass',
                    omitted='ENCaster',expected_pancakes=12)
    if key=='05C5':
        return dict(action='lower generator dial only, retain load cycles, heating intervals and stirring',
                    dial_target_deg=MICRO_DIAL)
    return dict(action='shorten free heating dwells, preserve the loads, turns and service',
                pan_target_C=FRY_TARGET.get(key,'unchanged'),dwell_per_face_s=FRY_DWELL[key])


def garnish_indices(names):
    """Leave the measured sugar portion on the counter, with no pickup."""
    return tuple(i for i,key in enumerate(names) if key!='ENCaster' or not enabled())


def observed(t):
    """Expose the actual final sample. Do not infer failure from the switch."""
    if not enabled() or t is None:
        return {}
    r=t.row
    if not r:
        return {}
    out=dict(action=describe(t.key),t_s=r['t'],signals=dict(r.get('food_signals',{})),
             terminal_tag=t.frames[-1]['tag'] if t.frames else None)
    if t.key=='07C1':
        out['material']=[f.snapshot() for f in t.plan.process.films]
        out['sugar_xyz_m']=r['xyz_m']['ENCaster']
        out['plate_xyz_m']=r['plate_xyz']
        out['tray_xyz_m']=r['oven_xyz']
    elif t.key=='05C5':
        out['material']=dict(chunk_C=[p['C'] for p in r['pieces'][:15]],
                 liquid_fraction=[p['melt_frac'] for p in r['pieces'][:15]],
                 intervals_s=list(t.plan.micro.intervals))
    else:
        out['material']=[dict(face_C=f.C[:2],core_C=f.C[2],pigment=f.pigment,
                         hot_contact_s=f.contact,vapor_g=f.vapor) for f in t.plan.model.food]
    return {'physical_negative':out}
