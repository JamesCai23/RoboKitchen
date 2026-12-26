"""Read an immutable worker run and replay measured recipe evidence independently."""
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from .review import _number, _rules, review
from .observed import Coverage
from .cooking_state import CookingState
from .oven import OVEN_KEYS, oven_rows
from . import stage_adapter
from .component import COMPONENT_KEYS, component_rows, blocked_rows
from .salad import salad_rows
from .micro import microwave_rows
from .pudding import yorkshire_rows
from .hot import FRY, BATH, fry_rows, bath_rows


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _link(i, pieces, parts, hits, root, label):
    visited = set()
    while i not in visited:
        visited.add(i)
        parent = pieces[i]['support']
        if type(parent) is int and 0 <= parent < len(parts):
            if pieces[parent]['xyz'][2] >= pieces[i]['xyz'][2]:
                return False
            other = parts[parent]['name']
        elif parent == label:
            other = root
        else:
            return False
        name = parts[i]['name']
        if max(hits.get(name+'/'+other, 0), hits.get(other+'/'+name, 0)) <= 1e-9:
            return False
        if parent == label:
            return True
        i = parent
    return False


def _pilot_rows(path, meta, info):
    """Reconstruct orientation, applied loads and support, excluding the controller."""
    parts = meta['parts']
    eggs = meta['key'] == '01C1'
    expected = Counter(egg=6, cream=6, butter=1) if eggs else Counter(pancake=12, lemon=1, sugar=1)
    if Counter(p['group'] for p in parts) != expected:
        raise ValueError('pilot part manifest changed, remap from measurements')
    if len({p['name'] for p in parts}) != len(parts):
        raise ValueError('duplicate piece')
    food = [i for i, p in enumerate(parts) if p['group'] in ('egg','cream','pancake')]
    side = {p['group']: i for i, p in enumerate(parts) if i not in food}
    sides = {i: [0.,0.] for i in food}
    prev = None
    seen = set()
    peak = {}
    still = lift = returned = None
    pauses, lifts = [], []
    terminal_since = None
    with gzip.open(path, 'rt') as stream:
        for tick, line in enumerate(stream):
            row = json.loads(line)
            t, items = row['time_s'], row['pieces']
            if abs(t-tick*meta['dt_s']) > 1e-5 or len(items) != len(parts):
                raise ValueError('clock or piece discontinuity')
            dt = t-prev['time_s'] if prev else None
            hits = row['contacts_Ns']
            for impulse in hits.values():
                if not _number(impulse):
                    raise ValueError('invalid impulse')
            for i, p in enumerate(items):
                if (not all(_number(x) for x in [*p['xyz'], *p['force_N'], p['peak_N'],
                                                  p['core_C'], p['nz'], p['set_frac'], p['brown']])
                        or len(p['xyz']) != 3 or not 0 <= p['set_frac'] <= 1):
                    raise ValueError('invalid sampled part')
            on_pan = [_link(i, items, parts, hits, meta['pan'], 'pan') for i in range(len(parts))]
            served = [_link(i, items, parts, hits, meta['plate'], 'plate') for i in range(len(parts))]
            delivered = food if eggs else list(range(len(parts)))
            s = dict(row.get('food_signals', {}))
            s.update(active_power_W=row['power_W'], pan_C=row['pan_C'],
                     unheld_fraction=sum(max(p['peak_N'], math.hypot(*p['force_N'])) < 0.02
                                         for p in items) / len(items),
                     support_fraction=sum(served[i] for i in delivered) / len(delivered))
            if prev:
                def speed(i):
                    return math.dist(items[i]['xyz'], prev['pieces'][i]['xyz'])/dt
                s['max_speed_m_s'] = max(map(speed, delivered))
                # Loaded motion relative to the prep dish is a kinematic witness only.
                def prep_xy(r, i):
                    return [a-b for a,b in zip(r['pieces'][i]['xyz'][:2],r['prep_xyz'][:2])]
                motion = [math.dist(prep_xy(row,i),prep_xy(prev,i))/dt
                          if (items[i]['peak_N'] > 0 and math.hypot(*prep_xy(row,i)) < .11
                              and abs(items[i]['xyz'][2]-row['prep_xyz'][2]) < .08)
                          else 0 for i in food]
                s['mix_speed_m_s'] = sum(motion)/len(motion)
            if eggs:
                b = items[side['butter']]
                ei = [i for i in food if parts[i]['group']=='egg']
                def avg(name):
                    return sum(items[i][name] for i in ei)/len(ei)
                s.update(butter_liquid_frac=b['set_frac'], butter_brown_frac=b['brown'],
                         egg_set_frac=avg('set_frac'), egg_mean_C=avg('core_C'),
                         egg_brown_frac=avg('brown'), egg_pan_frac=sum(on_pan[i] for i in ei)/len(ei),
                         egg_plate_frac=sum(served[i] for i in ei)/len(ei))
                # Height above the pan floor is observable even without a resolved spoon.
                # An external load is never a substitute for the missing spoon impulse.
                over_pan = all(math.dist(items[i]['xyz'][:2],row['pan_xyz'][:2])<.115
                               and abs(items[i]['nz'])>.95 for i in ei)
                if over_pan:
                    clearance = [(items[i]['xyz'][2]-row['pan_xyz'][2]-parts[i]['height_m']/2)*1000 for i in ei]
                    s['egg_lift_mm'] = max(0,min(clearance))
                quiet = (s['egg_pan_frac'] == 1 and s['unheld_fraction']==1
                         and s.get('max_speed_m_s', float('inf'))<=.02)
                if quiet and still is None:
                    still = t
                    if returned and t-returned[-1] <= 1:
                        lifts.append(returned)
                    returned = None
                if still is not None and not quiet:
                    if prev is not None and prev['time_s']-still>=1:
                        pauses.append(round(prev['time_s']-still,3))
                    still = None
                loaded = (pauses and over_pan and s['egg_lift_mm']>=2 and
                          all(items[i]['peak_N']>.02 for i in ei))
                if loaded and lift is None:
                    lift = t
                if not loaded and lift is not None:
                    if prev['time_s']-lift>=.1 and prev['time_s']-lift<3:
                        returned = [lift,prev['time_s']]
                    lift = None
            else:
                for i in food:
                    p = items[i]
                    if (on_pan[i] and p['support']=='pan' and abs(p['nz'])>=0.85
                            and row['pan_C'] >= 95 and dt):
                        sides[i][int(p['nz']<0)] += dt
                first = items[food[0]]
                contact = on_pan[food[0]] and first['support']=='pan'
                s.update(face_a_contact_frac=int(contact and first['nz']>=.85),
                         face_b_contact_frac=int(contact and first['nz']<=-.85),
                         min_face_contact_s=min(min(v) for v in sides.values()),
                         max_face_contact_s=max(max(v) for v in sides.values()),
                         distinct_pancake_count=sum(min(v)>0 for v in sides.values()),
                         min_pancake_C=min(items[i]['core_C'] for i in food),
                         both_faces_browned_count=sum(len(items[i]['color']) == 2 and
                              all(.07<=v<=.90 for v in items[i]['color']) for i in food),
                         lemon_plate_frac=int(served[side['lemon']]), sugar_plate_frac=int(served[side['sugar']]))
                # A fixed proxy cannot prove an intact pancake, so no inferred intact count.
            seen.update(s)
            if (s['unheld_fraction']==1 and s['support_fraction']==1
                    and s['active_power_W']==0 and s.get('max_speed_m_s',math.inf)<=.02):
                if terminal_since is None:
                    terminal_since = t
            else:
                terminal_since = None
            for key in ('pan_C','active_power_W','mix_speed_m_s','egg_mean_C','egg_set_frac',
                        'egg_plate_frac','both_faces_browned_count','distinct_pancake_count'):
                if key in s:
                    peak[key] = max(peak.get(key,s[key]),s[key])
            prev = row
            yield {'time_s': t, 'signals': s}
    if not prev or tick != meta['samples'] or abs(prev['time_s']-meta['elapsed_s'])>1e-5:
        raise ValueError('truncated worker run')
    info['peaks'] = peak
    info['last_signals'] = s
    info['released_plate_s'] = round(t-terminal_since,3) if terminal_since is not None else 0
    info['absent_channels'] = sorted({k for st in _rules()[meta['key']]['stages']
                                     for k,op,v in st['all_of']}-seen)
    if eggs:
        info['observed_quiet_pan_intervals_s'] = pauses
        info['external_lifts_above_pan_s'] = lifts
    else:
        info['measured_face_contact_s'] = {parts[i]['name']: v for i,v in sides.items()}


def _inspect(directory, controls=False):
    meta = json.loads((directory/'measurements.json').read_text())
    plan = json.loads((directory/'plan.json').read_text())
    key = meta['key']
    if key not in _rules():
        raise ValueError('unregistered recipe '+str(key))
    errors, info = [], {}
    trace = directory/'trace.jsonl.gz'
    if _digest(trace) != meta['trace_sha256'] or _digest(directory/'plan.json') != meta['plan_sha256']:
        raise ValueError('digest mismatch')
    ref = _rules()[key]['source']
    if (key!=directory.name or plan['id']!=key or plan['source']['card_sha256']!=ref['en_recipe_sha256']
            or plan['source']['notes_sha256']!=ref['note_sha256']):
        errors.append('wrong task or recipe revision')
    if meta['complete'] is not True or meta['dt_s'] not in (.05, .1):
        errors.append('incomplete or unknown sample rate')
    for field in ('inputs','outputs'):
        if not meta.get(field):
            errors.append('missing measured '+field)
    wet = key=='01C1' and meta.get('variant') in ('B','C','D','E')
    component = key in COMPONENT_KEYS | {'07C4'} and meta.get('variant')=='component'
    blocked = ((key=='05C5' and meta.get('variant')=='mousse-reset')
               or (key in OVEN_KEYS and bool(meta.get('oven_blocked'))))
    salad = key=='07C4' and meta.get('variant')=='salad'
    micro = key=='05C5' and meta.get('variant')=='mousse-microwave'
    salmon = key=='03C4' and meta.get('variant') in ('brushed-salmon-1','brushed-salmon-2','brushed-salmon-3')
    batter = key=='07C1' and meta.get('variant')=='B'
    pudding = key=='04C1' and meta.get('variant')=='yorkshire-meter-1'
    fry = key in FRY and meta.get('variant')=='fry'
    bath = key in BATH and meta.get('variant')=='steam_stage'
    oven = ((key in OVEN_KEYS and meta.get('variant') in ('preassembled-oven-load-2','oven-dish-1'))
            or (key in ('06C5','10C5') and meta.get('variant')=='tool-formed-bread-1'))
    staged=stage_adapter.matches(meta)
    oven=oven or staged
    if key=='03C4' and not salmon:
        raise ValueError('unsupported salmon fixture')
    if (batter or salmon or oven or component or blocked or salad or micro or pudding or fry or bath) and (meta['recipe_url']!=ref['recipe_url'] or meta['task_id']!=key):
        errors.append('measurement identity mismatch')
    allocation = meta.get('piece_inputs_g')
    if wet or salad or bath:
        if meta['recipe_url'] != ref['recipe_url'] or meta['task_id']!=key:
            errors.append('wet measurement identity mismatch')
        allocation = {name: dict(zip(meta['lot_ids'], values))
                      for name,values in meta['ingredient_piece_g'].items()}
    if micro:
        ids=[d['id'] for d in meta['inputs']]
        allocation={name:dict(zip(ids,v)) for name,v in meta['ingredient_piece_g'].items()}
    if salmon or batter or oven or component or blocked or pudding or fry:
        pass  # The specialized reducers read their measured films or dose vectors.
    elif not allocation:
        errors.append('missing piece_inputs_g lot attribution')
    else:
        total = Counter()
        for p in meta['parts']:
            by_lot = allocation[p['name']]
            if (not all(_number(x) and x>=-1e-8 for x in by_lot.values())
                    or not math.isclose(sum(by_lot.values()), p['input_g'], rel_tol=.015)):
                errors.append('bad attribution '+p['name'])
            total.update(by_lot)
        measured = {v['id']:v['mass_g'] for v in meta['inputs']}
        if set(total)!=set(measured) or any(not math.isclose(total[k],v,rel_tol=.015) for k,v in measured.items()):
            errors.append('lot mass mismatch across pieces')
    if fry:
        stream = fry_rows(trace,meta,info,errors)
    elif bath:
        stream = bath_rows(trace,meta,info,errors)
    elif pudding:
        stream = yorkshire_rows(trace,meta,info,errors,plan)
    elif micro:
        stream = microwave_rows(trace,meta,info,errors)
    elif blocked:
        stream = blocked_rows(trace,meta,info,errors)
    elif component:
        stream = component_rows(trace,meta,info,errors)
    elif salad:
        stream = salad_rows(trace,meta,info,errors)
    elif staged:
        stream = stage_adapter.oven_rows(trace,meta,info,errors)
    elif oven:
        stream = oven_rows(trace,meta,info,errors)
    elif salmon:
        from .salmon import salmon_rows
        stream = salmon_rows(trace,meta,info,errors)
    elif batter:
        from .crepe import crepe_rows
        stream = crepe_rows(trace,meta,info,errors)
    elif wet:
        from .wet import wet_rows
        stream = wet_rows(trace,meta,info,errors)
    elif key in ('01C1','07C1') and meta.get('variant') in (None,'A'):
        stream = _pilot_rows(trace,meta,info)
    else:
        raise ValueError('unsupported fixture variant '+str(meta.get('variant')))
    state=CookingState(key)
    stream=state.observe(stream)
    if controls:
        from .counterfactuals import Tape, attach
        tape = Tape()
        stream = tape.observe(stream)
    coverage = Coverage(_rules()[key])
    evidence = dict(task_id=key, recipe_url=plan['source']['url'],
                    inputs=meta.get('inputs',[]), outputs=meta.get('outputs',[]),
                    rows=coverage.observe(stream))
    result = review(key, evidence)
    result['errors'].extend(errors)
    result['passed'] = not result['errors']
    result['cooking_state']=state.report()
    result['capture_revision']=meta.get('capture_revision',plan.get('capture_revision'))
    result['revision']=meta.get('revision',meta.get('variant'))
    result.update(raw=info, limitations=meta.get('limitations',[]), trace_sha256=meta['trace_sha256'])
    coverage.report(result,meta)
    measured={d['id'] for d in meta.get('inputs',[])}
    result['missing_input_lots']=[dict(id=d['id'],kind=d['kind']) for d in _rules()[key]['lots']
                                  if not d['derived'] and not d['optional'] and d['id'] not in measured]
    if controls:
        attach(result, tape, evidence)
    return result


def inspect_run(directory, controls=False):
    directory = Path(directory)
    try:
        return _inspect(directory, controls=controls)
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError, IndexError, EOFError) as exc:
        result=dict(id=directory.name, passed=False, errors=[str(exc)], scope='recipe_signals_only',
                    witnesses=[],raw={})
        if directory.name in _rules():
            Coverage(_rules()[directory.name]).report(result,{})
        if controls:
            result.update(controls_passed=False,observation_mutations={},controls_skipped='invalid baseline')
        return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--controls', action='store_true', help='replay six in-memory negative controls')
    args=parser.parse_args()
    print(json.dumps(inspect_run(args.directory,controls=args.controls),indent=2,allow_nan=False))
