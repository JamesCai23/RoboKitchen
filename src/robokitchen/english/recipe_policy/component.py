"""Measure a component-stage probe while preserving unresolved food identities."""
from collections import defaultdict
import math
from .physical import samples
from .wet import _graph,_supported
from .ledger import Tracers
from .conduction import course_heat
from .stove_state import Braiser, Simmer, coverage

COMPONENT_KEYS = set('01C2 01C4 01C5 02C1 02C2 02C3 02C4 02C5 03C2 03C3 04C3 04C4 05C2 05C3 06C1 06C3 07C2 07C3 08C1 08C3 08C4 09C1 09C3 09C4 10C1 10C3 10C4'.split())

# A group can support only a measurement of its own contents. An inseparable
# tomato/stock group, for example, supplies neither a tomato nor a stock dose.
FRACTIONS={
    'chicken strips':'chicken_wok_frac','lemon juice':'lemon_in_pan_frac',
    'chicken pieces':'chicken_pan_frac','diced onion':'onion_pan_frac','long grain rice':'rice_pan_frac',
    'shelled eggs':'egg_pan_frac','button mushrooms':'mushroom_pan_frac',
    'cumin and chilli':'spice_pan_frac','red lentils':'lentil_pan_frac',
    'chicken chunks':'chicken_pan_frac','curry paste':'paste_pan_frac','diced beef':'beef_pan_frac',
    'shredded red cabbage':'cabbage_pan_frac','sliced onions':'onion_pan_frac',
    'rinsed rice':'rice_pan_frac','pork mince':'pork_wok_frac','hydrated noodles':'noodle_wok_frac',
    'thin steak strips':'beef_wok_frac','mixed fish':'fish_pan_frac',
    'trimmed tomato quarters':'tomato_pan_frac','spinach':'spinach_pan_frac',
    'cooked spaghetti':'spaghetti_pan_frac','garlic':'garlic_pan_frac'
}
TEMPERATURES={
    'coconut cream':'cream_C','hulled strawberries':'fruit_C','whole new potatoes':'potato_C',
    'risotto rice':'rice_C','rinsed rice':'rice_C','trimmed tomato quarters':'tomato_C',
    'fish stock':'stock_C'
}


def blocked_rows(path,meta,info,errors):
    limitation=meta.get('blocked') or meta.get('oven_blocked') or 'reset only'
    info.update(blocked=limitation)
    errors.append('unavailable process equipment')
    for _,row,_,_ in samples(path,meta):
        yield dict(time_s=row['time_s'],signals={'active_power_W':row['power_W']})


def component_rows(path,meta,info,errors):
    parts,components=meta['parts'],meta['components']
    names=[p['name'] for p in parts]
    if not parts or len(parts)!=len(components) or len(set(names))!=len(parts):
        raise ValueError('invalid component inventory')
    groups=defaultdict(list)
    masses=[p['input_g'] for p in parts]
    for i,(p,c) in enumerate(zip(parts,components)):
        if (p['group']!=c['lot'] or c['grams']<=0 or
                not math.isclose(p['input_g'],c['grams'],abs_tol=1e-6)):
            raise ValueError('component identity mismatch')
        groups[c['group']].append(i)
    summaries={}
    for j,ids in groups.items():
        c=components[ids[0]]
        g=sum(masses[i] for i in ids)
        if any(components[i]['lot']!=c['lot'] or components[i]['sources']!=c['sources'] for i in ids):
            raise ValueError('inconsistent group identity')
        if not math.isclose(g,meta['measured_group_mass_g'][j],abs_tol=1e-5):
            raise ValueError('group mass mismatch')
        summaries[j]=dict(name=c['lot'],source_lines=c['sources'],input_g=g,bodies=len(ids),
                          first_pan_s=None,direct_body_contact_s=0.,peak_pan_frac=0.,peak_core_C=None)
    dt=meta['dt_s']
    tracers=Tracers(meta) if meta.get('ingredient_piece_g') else None
    special=meta.get('stir_fry') is not None or meta.get('lid_simmer') is not None
    if special and not tracers:
        raise ValueError('missing measured ingredient vectors')
    fry=Braiser(meta,tracers) if meta.get('stir_fry') is not None else None
    pot=Simmer(meta,tracers) if meta.get('lid_simmer') is not None else None
    faults=set()
    food=set(names)
    pan,plate=meta['pan'],meta['plate']
    net_heat=total_stir=0.
    peak=-math.inf
    worst_mass=worst_exchange=worst_energy=worst_material=0.
    wet=meta['key'] not in ('01C5','02C3','03C2','08C3','08C4','09C3','10C4')
    for prev,row,_,_ in samples(path,meta):
        ps=row['pieces']
        if len(ps)!=len(parts):
            raise ValueError('component count changed')
        graph=_graph(row)
        connected=_supported(graph,pan,food)
        plated=_supported(graph,plate,food)
        radius=meta.get('floor_radius_m')
        inside=[n in connected and (math.dist(p['xyz'][:2],row['pan_xyz'][:2])<radius+.005
                                    if radius else bool(p['in_pan'])) for n,p in zip(names,ps)]
        served=[n in plated and math.dist(p['xyz'][:2],row['plate_xyz'][:2])<.16
                for n,p in zip(names,ps)]
        if any(p['peak_N']>1e-6 or any(p['force_N']) for p in ps):
            faults.add('food received external load')
        if any(p['in_pan']!=inside[i] or p['in_plate']!=served[i] for i,p in enumerate(ps)):
            faults.add('unsupported pan or plate assignment')
        if any(a and b for a,b in zip(inside,served)):
            faults.add('simultaneous pan and plate contact')
        lid=coverage(row) if pot else None
        if prev:
            speeds=[math.dist(a['xyz'],b['xyz'])/dt for a,b in zip(ps,prev['pieces'])]
            difference=course_heat(parts,ps,prev['pieces'],inside,[pan in graph[n] for n in names],
                                   row['pan_C'],dt,wet,fry.mobile if fry else None,lid[2] if pot else None,
                                   fry.core_vapor if fry else None)
            worst_material=max(worst_material,difference)
            if difference>1.e-5:
                faults.add('component thermal state inconsistent with measured contacts')
        else:
            speeds=[]
            if any(abs(p['core_C']-22.)>1.e-5 or abs(p['C']-22.)>1.e-5 or p.get('brown',0.) or
                   p.get('set_frac',0.) or p['vapor_g'] for p in ps):
                faults.add('invalid component material reset')
        impulse=sum(graph[n].get('ENPaddle',0.) for n in names)
        if impulse>.0001 and prev:
            total_stir+=sum(v*dt for v,on in zip(speeds,inside) if on)
        s=dict(active_power_W=row['power_W'],pan_C=row['pan_C'],
               spoon_contact_N=impulse/dt,max_speed_m_s=max(speeds,default=0.),
               support_fraction=sum(served)/len(ps),unheld_fraction=float(not row.get('fixture')))
        peak=max(peak,row['pan_C'])
        s['pan_peak_C']=peak
        s['pan_food_frac']=sum(inside)/len(ps)
        s['food_core_C']=min(p['core_C'] for p in ps)
        s['food_surface_C']=max(p['C'] for p in ps)
        s['food_vapor_g']=sum(p['vapor_g'] for p in ps)
        if all('brown' in p for p in ps):
            s['food_brown_frac']=max(p['brown'] for p in ps)
        for i,(p,c) in enumerate(zip(ps,components)):
            if p['source_group']!=c['group'] or p['ingredient']!=c['lot'] or row['xyz_m'][names[i]]!=p['xyz']:
                raise ValueError('component trace identity mismatch')
            worst_mass=max(worst_mass,abs(p['mass_g']+p['vapor_g']-masses[i]))
            if worst_mass>.001 or p['mass_g']<=0 or p['vapor_g']<0:
                faults.add('component mass mismatch')
            if abs(p['heat_J'])>1e-6 and (not inside[i] or pan not in graph[names[i]]):
                faults.add('heat without vessel contact')
            if prev:
                prior=prev['pieces'][i]
                if p['vapor_g']<prior['vapor_g']-1e-6:
                    faults.add('reversed vapour')
                cap=max(.2,prior['mass_g']*3.6)
                raised=prior['C']+p['internal_J']/(.42*cap)
                loss=dt*.014*(raised-22)*(parts[i]['radius_m']/.015)**2
                stored=cap*(.42*(p['C']-prior['C'])+.58*(p['core_C']-prior['core_C']))
                latent=(p['vapor_g']-prior['vapor_g'])*2257
                worst_energy=max(worst_energy,abs(stored+latent+loss-p['heat_J']-p['internal_J']))
        worst_exchange=max(worst_exchange,abs(sum(p['internal_J'] for p in ps)))
        if abs(sum(p['heat_J'] for p in ps)-row['heat_J'])>1e-5 or worst_exchange>1e-5 or worst_energy>1e-4:
            faults.add('unbalanced component heat')
        net_heat+=row['heat_J']
        for j,ids in groups.items():
            d=summaries[j]
            current=[i for i in ids if inside[i]]
            portion=sum(masses[i] for i in current)/d['input_g']
            d['peak_pan_frac']=max(d['peak_pan_frac'],portion)
            if current:
                if d['first_pan_s'] is None:
                    d['first_pan_s']=row['time_s']
                if prev:
                    d['direct_body_contact_s']+=sum(pan in graph[names[i]] for i in current)*dt
                core=sum(ps[i]['core_C']*ps[i]['mass_g'] for i in current)/sum(ps[i]['mass_g'] for i in current)
                d['peak_core_C']=max(core,d['peak_core_C']) if d['peak_core_C'] is not None else core
                if d['name'] in TEMPERATURES:
                    s[TEMPERATURES[d['name']]]=core
            if d['name'] in FRACTIONS:
                s[FRACTIONS[d['name']]]=min(1.,portion)
        if tracers:
            tracers.step(s,ps,inside,served,dt if prev else 0.,speeds,graph)
        if fry:
            fry.step(s,row,inside,served,graph,dt if prev else 0.)
        if pot:
            pot.step(s,row,inside,served,graph,dt if prev else 0.,lid)
        if meta['key']=='01C4' and prev:
            s['vapour_g_s']=max(0.,sum(p['vapor_g']-q['vapor_g'] for p,q in zip(ps,prev['pieces']))/dt)
        yield dict(time_s=row['time_s'],signals=s)
    if fry:
        fry.finish(info)
    if pot:
        pot.finish(info)
    if tracers:
        containers={x for x in meta['assisted_bodies'] if x=='ENMix' or x.startswith('ENAdd')}
        retained=set.union(set(),*(_supported(graph,k,food) for k in containers))
        tracers.finish(ps,served,[inside[i] or n in retained for i,n in enumerate(names)],meta,info,errors)
    for j,ids in groups.items():
        d=summaries[j]
        d.update(served_g=sum(ps[i]['mass_g'] for i in ids if served[i]),
                 evaporated_g=sum(ps[i]['vapor_g'] for i in ids),
                 unserved_g=sum(ps[i]['mass_g'] for i in ids if not served[i]))
    info.update(last_signals=s,component_groups=list(summaries.values()),stir_path_m=total_stir,
                net_food_heat_J=net_heat,max_energy_imbalance_J=worst_energy,max_material_residual=worst_material,
                max_mass_imbalance_g=worst_mass,max_internal_transfer_residual_J=worst_exchange)
    errors.extend(sorted(faults))
    errors.append('prepared component probe lacks upstream operations')
