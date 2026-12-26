"""Independent 03C2 reconstruction from dual-body poses, impulses and loads."""
import math
from . import toast_loaf as s,toast
from .fry_judge import evaluate
from .fry_dip import WHISK
from .fry_pour import BOTTLE as OIL
from .fry_finish import BOTTLE as MILK
from .fry_model import PAD


def omit(r,label):
    x=dict(r)
    for k in ('contacts','contacts_Ns'):
        x[k]={q:v for q,v in r[k].items() if label not in q.split('/')}
    return x


def score(meta,replay):
    try:
        return inspect(meta,replay)
    except (KeyError,TypeError,ValueError,IndexError,ArithmeticError) as e:
        return dict(stage_only=True,success=False,stage_success=False,error=str(e)),{}


def inspect(meta,replay):
    declared=meta['toast_prep']
    n=declared['heat_origin_s']
    tools=[PAD,WHISK,OIL,MILK]
    parts=meta['parts']
    keys=[PAD,*s.NAMES]
    if (meta['key']!='03C2' or [p['name'] for p in parts]!=keys or
            [p['input_g'] for p in parts[1:]]!=s.W or
            meta['assisted_bodies']!=tools+[s.BLADE,s.SPATULA] or
            declared['lots']!=['03C2.L01','03C2.L02'] or declared['loaf_g']!=800. or
            declared['crust_g']!=160. or declared['spread_g']!=64. or declared['revision']!='slab-v1'):
        raise ValueError('loaf inventory mismatch')
    from .toast_motion_check import Shake
    from .toast_policy import Signals,audit
    signals=Signals()
    b=s.Prep()
    shakes=Shake()
    muted={k:s.Prep() for k in (s.BLADE,s.SPATULA,PAD)}
    previous=None
    checks=dict(inventory=True,trajectory=True,loads=True,bonds=True,timing=True,heated_faces=True)
    def projected():
        nonlocal previous
        for r in replay():
            ps=r['pieces']
            checks['inventory'] &= len(ps)==len(keys) and set(r['xyz_m'])==set(keys)
            checks['timing'] &= r['time_s']==r['t']
            checks['trajectory'] &= r['contacts_Ns']=={k:v[0] for k,v in r['contacts'].items()}
            for i,(key,p) in enumerate(zip(keys,ps,strict=True)):
                x,y,z,w=p['quat']
                ok=(abs(math.hypot(x,y,z,w)-1.)<.0001 and abs(1.-2.*(x*x+y*y)-p['nz'])<.0001)
                checks['trajectory'] &= (ok and p['xyz']==r['xyz_m'][key] and
                    (previous is None or math.dist(p['xyz'],previous['pieces'][i]['xyz'])<=.09))
            grip=r.get('fixture')
            if grip:
                checks['loads'] &= (grip['body'] in meta['assisted_bodies'] and
                   math.hypot(*grip['force_N'])<=grip['peak_N']+1.e-5 and
                   0.<=grip['peak_N']<=grip['cap_N']+1.e-5 and grip['cap_N']<=9.)
            if b.end is None:
                for label,state in muted.items():
                    state.advance(omit(r,label))
            cuts,bonds=b.advance(r)
            signals.append(r,b)
            checks['bonds'] &= (r['slice_cuts']==cuts and r['sandwich_bonds']==bonds)
            checks['bonds'] &= r['slab']==(b.snapshot() if b.end is None else b.signals())
            if b.end is None:
                checks['loads'] &= r['lid_pad']==r['pad_body'] and r['seal_id'] is None
                previous=r
                continue
            active=r['seal_id']
            checks['loads'] &= (r['pad_body'] is None if active is None else
                         r['pad_body'] in (s.NAMES[active],s.NAMES[4+active]))
            if active is not None and previous and previous['pad_body']!=r['pad_body']:
                checks['loads'] &= s.hit(previous,PAD,r['pad_body'])
            for a,u in zip(ps[1:5],ps[5:9]):
                checks['heated_faces'] &= (a['face_C']==u['face_C'] and a['pigment']==u['pigment'] and
                    a['face_s']==u['face_s'] and a['core_C']==u['core_C'] and
                    a['C']==a['face_C'][0] and u['C']==a['face_C'][1])
            previous=r
            heat=toast.heat_row(r,b.end)
            shakes.advance(heat)
            checks['trajectory'] &= heat['food_signals']['shaken_faces_count']==int(shakes.shaken.sum())
            yield heat
    offset=round(n*20) if n is not None else 0
    thermal=dict(meta,assisted_bodies=tools,preformed_groups=meta['heat_domains'],
                 samples=meta['samples']-offset,parts=parts[:1]+[dict(name=k,input_g=176.) for k in s.NAMES[:4]])
    result,neg=evaluate(thermal,projected)
    checks['pressure_assembly']=b.valid()
    checks['shake']=shakes.shaken.all() and shakes.snapshot()==declared['shake']
    result['shake']=shakes.snapshot()
    checks['heat_origin']=bool(b.end is not None and b.end==n)
    checks['replay_count']=b.tick==meta['samples']+1
    checks['recipe_policy']=False
    if (b.end is not None and previous and 'checks' in result and
            all(result['checks'].get(k,False) for k in ('clock','raw_response','inventory','contact',
                  'pose','energy','hot_oil_balance','paper_and_milk_balance','wash_mass_and_pose'))):
        checks['recipe_policy']=audit(result,b,signals,toast.heat_row(previous,b.end))
    if b.end is not None:
        neg.update(no_loaf_cut=muted[s.BLADE].free,no_spreader=all(muted[s.SPATULA].filled(i) for i in range(4)),
                   no_pressure=all(muted[PAD].closed>=0.))
    result.update(success=False,stage_only=True,
                  scope='Slab, trim, spread, four pressure seals, whisk, hot oil pour, dip, fry, paper and milk.',
                  missing_steps=meta['missing_steps'],bread=b.snapshot(),bread_errors=sorted(b.errors),
                  bread_checks={k:bool(v) for k,v in checks.items()},measured_samples=b.tick,
                  stage_success=bool(result.get('stage_success') and all(checks.values()) and not any(neg.values())))
    return result,neg
