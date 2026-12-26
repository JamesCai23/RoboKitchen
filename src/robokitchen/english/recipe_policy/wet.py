"""Independent data reduction for the wet 01C1 pilot. Standard library only."""
import gzip
import json
import math
from collections import defaultdict
from .review import _number, _rules, _met
from .physical import local
from .wet_state import WetState
from .timing import ScrambleTiming


def _graph(row):
    if row['contacts_Ns']!={k:v[0] for k,v in row['contacts'].items()}:
        raise ValueError('bad contact impulse map')
    edges = defaultdict(dict)
    for pair, impulse in row['contacts_Ns'].items():
        if not _number(impulse) or impulse < 0 or row['contacts'][pair][0] != impulse:
            raise ValueError('bad contact impulse')
        if impulse > 1e-9:
            a,b = pair.split('/')
            edges[a][b] = edges[b][a] = impulse
    return edges


def _supported(edges, root, food):
    found = {root}
    frontier = [root]
    while frontier:
        for name in edges[frontier.pop()]:
            if name in food and name not in found:
                found.add(name)
                frontier.append(name)
    return found - {root}


def wet_rows(path, meta, info, errors):
    timing=ScrambleTiming()
    names = [p['name'] for p in meta['parts']]
    masses = [p['input_g'] for p in meta['parts']]
    ingredients = meta['lot_ids']
    expected = [v['id'] for v in _rules()['01C1']['lots']]
    if (ingredients != expected or len(names) < 3 or len(set(names))!=len(names)
            or meta['parts'][-1]['group']!='butter'
            or any(p['group']!='mixture' for p in meta['parts'][:-1])):
        raise ValueError('wet lot or piece manifest mismatch')
    food = set(names)
    liquid = names[:-1]
    pan, plate = meta['pan'], meta['plate']
    spoon, cup = 'ENSpoon','ENMix'
    loads = {'ENMix':10.,'ENMilkPan':10.,spoon:2.9,pan:39.}
    initial = [meta['ingredient_piece_g'][name] for name in names]
    if any(len(v)!=len(expected) for v in initial):
        raise ValueError('incomplete initial composition')
    revision = meta.get('revision',meta.get('variant'))
    if revision not in (None,'B','C','D','E','F'):
        raise ValueError('unsupported wet revision '+str(revision))
    state = WetState(meta, initial) if revision in ('C','D','E','F') else None
    totals = [sum(column) for column in zip(*initial)]
    previous = None
    dt = meta['dt_s']
    cv_min = math.inf
    tilted = False
    peak = {}
    last_local = None
    predicates = _rules()['01C1']['stages']
    streaks = [None]*len(predicates)
    longest = [0.]*len(streaks)
    with gzip.open(path,'rt') as stream:
        for tick,line in enumerate(stream):
            row = json.loads(line)
            t = row['time_s']
            pieces, lots = row['pieces'], row['lot_g']
            if (len(names)!=len(pieces) or len(lots)!=len(names)
                    or abs(t-tick*dt)>1e-5 or t!=row['t']):
                raise ValueError('wet sample discontinuity')
            edges = _graph(row)
            positions = {n:p['xyz'] for n,p in zip(names,pieces)}
            velocities = {}
            for n,p,m,v in zip(names,pieces,masses,lots):
                if len(v)!=len(expected) or not all(_number(g) and g>=-1e-8 for g in v):
                    raise ValueError('invalid constituent allocation')
                if not math.isclose(sum(v), m, rel_tol=.001):
                    raise ValueError('wet parcel mass mismatch')
                if p['peak_N']!=0 or any(p['force_N']):
                    raise ValueError('direct load on wet food')
                if len(p['xyz'])!=3 or row['xyz_m'][n]!=p['xyz']:
                    raise ValueError('invalid tracked position')
                velocities[n] = math.dist(positions[n],previous[n])/dt if previous else 0.
            for total, column in zip(totals,zip(*lots)):
                if not math.isclose(sum(column),total,abs_tol=1e-6):
                    raise ValueError('ingredient identity or conservation drift')
            load = row.get('fixture')
            if load and (load['body'] not in loads or not 0<=load['peak_N']<=loads[load['body']]
                         or math.hypot(*load['force_N'])>load['peak_N']+.0001):
                raise ValueError('unbounded fixture')
            qx,qy,qz,qw = row['tools'][cup]['quat']
            tilted |= 1-2*(qx*qx+qy*qy)<.25 and math.dist(row['prep_xyz'],row['pan_xyz'])<.36
            def in_radius(n, key, radius):
                return math.dist(positions[n][:2],row[key][:2])<radius
            in_pan = {n for n in _supported(edges,pan,food) if in_radius(n,'pan_xyz',.134)
                      and abs(positions[n][2]-row['pan_xyz'][2])<.09}
            on_plate = {n for n in _supported(edges,plate,food) if in_radius(n,'plate_xyz',.166)}
            in_cup = _supported(edges,cup,food)
            touched = [n for n in liquid if spoon in edges[n]]
            # Require actual contact when reporting stirring of the mixture.
            relative = velocities
            if state:
                frame = row['tools'][cup]
                xyz = {n:local(positions[n],frame['xyz_m'],frame['quat']) for n in liquid}
                relative = {n:math.dist(xyz[n],last_local[n])/dt if last_local else 0. for n in liquid}
                last_local = xyz
            stirred = [relative[n] for n in liquid if n in in_cup] if touched else []
            lifted = [1000*(positions[n][2]-row['pan_xyz'][2]-p['radius_m'])
                      for n,p in zip(liquid,meta['parts'])
                      if n in touched and in_radius(n,'pan_xyz',.132)]
            def mean(values):
                return sum(values)/len(values) if values else 0.
            def avg(key):
                return mean([p[key] for p in pieces[:-1]])
            x = [v[0]/sum(v) for v in lots[:-1]]
            mu = mean(x)
            cv = math.sqrt(mean([(v-mu)**2 for v in x]))/mu
            cv_min = min(cv_min,cv)
            b=pieces[-1]
            s = dict(
                active_power_W=row['power_W'],pan_C=row['pan_C'],
                mix_speed_m_s=mean(stirred), egg_composition_cv=cv,
                butter_liquid_frac=b['set_frac'],butter_brown_frac=b['brown'],
                egg_pan_frac=mean([n in in_pan for n in liquid]),
                spoon_contact_N=sum(edges[n][spoon] for n in touched)/dt,
                egg_lift_mm=max([0]+lifted),egg_set_frac=avg('set_frac'),
                egg_brown_frac=avg('brown'),egg_mean_C=avg('core_C'),
                egg_plate_frac=mean([n in on_plate for n in liquid]),
                unheld_fraction=int(not load or load['peak_N']<.02),
                support_fraction=len(on_plate)/len(food),max_speed_m_s=max(velocities.values()))
            s.update(food_core_C=min(p['core_C'] for p in pieces[:-1]),
                     food_surface_C=max(p.get('C',p['core_C']) for p in pieces[:-1]),
                     food_set_frac=s['egg_set_frac'],food_brown_frac=s['egg_brown_frac'],
                     food_vapor_g=sum(p['vapor_g'] for p in pieces))
            timing.observe(t,s,pan in edges[names[-1]])
            if state:
                state.check(row,edges,in_cup,in_pan,xyz,touched,s)
            for k,v in s.items():
                peak[k]=max(peak.get(k,v),v)
            for i,stage in enumerate(predicates):
                if all(_met(test,s) for test in stage['all_of']):
                    if streaks[i] is None:
                        streaks[i]=t
                    longest[i]=max(longest[i],t-streaks[i])
                else:
                    streaks[i]=None
            previous=positions
            yield dict(time_s=t,signals=s)
    if not previous or tick!=meta['samples'] or abs(t-meta['elapsed_s'])>1e-5:
        raise ValueError('truncated wet trace')
    info["source_comparison"] = timing.report()
    if state:
        state.finish(info, errors)
    if not tilted:
        errors.append('no measured mixing cup tilt over pan')
    # Cream is the only volatile constituent in the B worker's material model.
    sinks = {k:dict(served_g=0.,retained_g=0.,waste_g=0.,evaporated_g=0.) for k in ingredients}
    for name, v, piece in zip(names,lots,pieces):
        fate = 'served_g' if name in on_plate else 'retained_g' if name in in_pan|in_cup else 'waste_g'
        if not all(abs(a-b)<1e-6 for a,b in zip(v,meta['final_lot_g'][name])):
            errors.append('different final parcel composition '+name)
        for i,key in enumerate(ingredients):
            vapour=piece['vapor_g'] if i==1 else 0.
            if vapour<0 or vapour>v[i]+1e-6:
                errors.append('invalid vapour '+name)
            sinks[key][fate]+=v[i]-vapour
            sinks[key]['evaporated_g']+=vapour
    for lot in meta['outputs']:
        for field,value in sinks[lot['id']].items():
            if abs(lot[field]-value)>1e-5:
                errors.append('terminal attribution mismatch '+lot['id']+' '+field)
    info.update(peaks=peak,last_signals=s,min_egg_composition_cv=cv_min,measured_mass=sinks,
                mixing_cup_tilt=tilted,absent_channels=[],
                unordered_longest_dwell_s=[round(x,3) for x in longest],
                released_plate_s=round(t-streaks[-1],3) if streaks[-1] is not None else 0.)
