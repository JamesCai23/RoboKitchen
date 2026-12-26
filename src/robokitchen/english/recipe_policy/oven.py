"""Physical replay of oven stages. Preassembled dishes provide no preparation proof."""
import math
from .physical import hit, samples, seated
from .review import _rules
from .bread import Bread
from .glaze import Glaze
from .oven_state import OvenState
from .timing import oven_timing

# Frozen geometry of current measured fixtures. Counts never stand in for observed bodies.
OVEN_KEYS = set('01C3 03C1 03C5 04C1 04C2 04C5 05C1 05C4 06C2 06C4 06C5 07C5 08C2 08C5 09C2 09C5 10C2 10C5'.split())
LOADS = {
    '01C3': ('brownie',1,.111,.111),
    '03C1': ('ridged_mash',2,.148,.127),
    '04C1': ('batter_well',8,.145,.082),
    '04C5': ('leek_bed',3,.108,.107),
    '05C1': ('chicken_stew',9,.155,.109),
    '05C4': ('wellington',1,.136,.098),
    '06C4': ('custard',4,.116,.116),
    '06C5': ('soda_loaf',1,.117,.117),
    '08C2': ('marbled_batter',1,.161,.111),
    '08C5': ('roast_bird',1,.108,.107),
    '09C5': ('meringue',1,.117,.117),
    '10C2': ('scone',8,.127,.077),
    '03C5': ('crumble',1,.111,.111),
    '04C2': ('banana_loaf',1,.126,.066),
    '06C2': ('mince_pie',16,.156,.156),
    '07C5': ('potato',8,.102,.148),
    '09C2': ('cookie',30,.166,.139),
    '10C5': ('dimpled_bread',1,.185,.135),
}
POSITION = {'crumble':'dish_in_oven_frac','banana_loaf':'loaf_oven_frac',
            'dimpled_bread':'dough_in_oven_frac','potato':'potato_oven_frac',
            'wellington':'parcel_in_oven_frac','soda_loaf':'loaf_oven_frac',
            'roast_bird':'chicken_oven_frac','meringue':'meringue_in_oven_frac'}


def _window(card):
    for stage in card['stages']:
        bands={op:v for k,op,v in stage['all_of'] if k=='oven_effective_C'}
        if '>=' in bands and '<=' in bands:
            intervals=[v for k,op,v in stage['all_of']
                       if k in ('bake_contact_s','potato_roast_s') and op=='>=']
            return bands['>='],bands['<='],max(intervals+[stage['dwell_s']])
    return None,None,None


def _cv(xs):
    mu=sum(xs)/len(xs)
    return math.sqrt(sum((x-mu)**2 for x in xs)/len(xs))/mu


def _gap(items,parts):
    # Actual collision discs have 21 mm radius. The logged thermal-area radius is separate.
    return min(math.dist(p['xyz'][:2],q['xyz'][:2]) for i,p in enumerate(items)
               for q in items[:i])*1000.-42.


def oven_rows(path,meta,info,errors):
    key,dt=meta['key'],meta['dt_s']
    state=OvenState(meta)
    parts=meta['parts']
    names=[p['name'] for p in parts]
    grams=[p['input_g'] for p in parts]
    types={p['group'] for p in parts}
    if not names or len(names)!=len(set(names)) or any(g<=0 for g in grams):
        raise ValueError('invalid oven parts')
    style=next(iter(types)) if len(types)==1 else None
    layered = key in ('04C5','05C1')
    if layered:
        base,top,n = ('leek_bed','tray_fillet',2) if key=='04C5' else ('chicken_stew','dumpling',8)
        if [p['group'] for p in parts]==[base]+[top]*n:
            style=base
        else:
            errors.append('missing distinct bed and separately supported portions')
    shaping=Bread(key) if meta.get('variant')=='tool-formed-bread-1' else None
    expected=LOADS.get(key)
    if expected and (len(names)!=expected[1] or style!=expected[0]):
        errors.append('oven geometry or yield differs from registered fixture')
    info['initial_load']=dict(bodies=len(parts),groups=sorted(types),mass_g=sum(grams))
    if meta.get('inventory_scope'):
        info['inventory_scope']=meta['inventory_scope']
    glaze=Glaze(meta) if meta.get('brush_reservoir_g') else None
    # Include both the charge on the brush and the reserve outside the oven.
    separate=glaze.separate if glaze else 0.
    if meta.get('inputs') and abs(sum(lot['mass_g'] for lot in meta['inputs'])-sum(grams)-separate)>.05:
        errors.append('declared ingredients do not balance loaded mass')
    rack=meta['native_oven']['rack_xyz']
    lo,hi,required=_window(_rules()[key])
    tray='ENMix'
    elapsed=best=rest=longest_rest=seconds=0.
    previous_in_band=prior_rest=last_loaded=False
    closed_loaded=0.
    received=0.
    peak_air=peak_core=-math.inf
    worst_balance=0.
    gap_min=initial_gap=tray_at_load=None
    placed=False
    applied=0.
    stack_contact_s=0.
    max_transfer=0.
    faults=set()
    # Route each sample through the same source-independent mass and heat audit.
    for prev,row,o,power in samples(path,meta,'oven'):
        ps=row['pieces']
        if len(ps)!=len(parts):
            raise ValueError('oven body count changed')
        if any(p['peak_N'] or any(p['force_N']) for p in ps):
            faults.add('direct food loading')
        if any(row['xyz_m'][n]!=p['xyz'] for n,p in zip(names,ps)):
            faults.add('pose mismatch')
        if o['tray_peak_N']>o['tray_cap_N']+1e-5 or math.hypot(*o['tray_force_N'])>o['tray_peak_N']+1e-5:
            faults.add('unbounded tray load')
        location=row['oven_xyz']
        in_oven=seated(row,tray,rack,o)
        state.sample(prev,row,in_oven)
        if in_oven and tray_at_load is None:
            tray_at_load=o['tray_C']
        direct=[hit(row,n,tray)>1e-9 for n in names]
        contacts=direct.copy()
        on_top=0
        if layered:
            for i in range(1,len(parts)):
                if (direct[0] and hit(row,names[0],names[i])>1e-9 and ps[0]['xyz'][2]<ps[i]['xyz'][2]):
                    on_top+=1
                    contacts[i]=True
                elif abs(ps[i].get('food_contact_J',0.))>1e-6:
                    faults.add('layer transfer missing a supporting contact')
            if prev and on_top==len(parts)-1:
                stack_contact_s+=dt
        exchange=[p.get('food_contact_J',0.) for p in ps]
        max_transfer=max(max_transfer,max(abs(v) for v in exchange))
        if abs(sum(exchange))>1e-5:
            faults.add('nonconservative inter-layer transfer')
        if expected:
            contacts=[ok and abs(p['xyz'][0]-location[0])<expected[2] and
                      abs(p['xyz'][1]-location[1])<expected[3] and -.005<p['xyz'][2]-location[2]<.123
                      for ok,p in zip(contacts,ps)]
        supported=sum(contacts)
        full=supported==len(parts) and (not layered or on_top==len(parts)-1)
        heated=in_oven and o['door']<.02
        if last_loaded and heated and full:
            closed_loaded+=dt
        last_loaded=heated and full
        landed=(not in_oven and hit(row,tray,meta['plate'])>1e-9 and
                math.dist(location,row['plate_xyz'])<.025 and o['tray_nz']>.975)
        if in_oven and full:
            placed=True
        independent=not row.get('fixture') and o['tray_peak_N']==0.
        speeds=[math.dist(a['xyz'],b['xyz'])/dt for a,b in zip(ps,prev['pieces'])] if prev else []
        peak_air=max(peak_air,o['air_C'])
        peak_core=max(peak_core,min(p['core_C'] for p in ps))
        thermal=sum(p['heat_J'] for p in ps)
        received+=thermal
        if abs(thermal-row['heat_J'])>1e-5:
            faults.add('inconsistent oven energy sum')
        for j,p in enumerate(ps):
            if not 0<=p['vapor_g']<=grams[j]:
                faults.add('invalid oven evaporation')
            if abs(p['air_J']+p['tray_J']+exchange[j]-p['heat_J'])>1e-5:
                faults.add('unbalanced heater channels')
            if not direct[j] and abs(p['tray_J'])>1e-5:
                faults.add('conductive heat without tray contact')
            if prev:
                prior=prev['pieces'][j]
                stored=grams[j]*3.32*(.4*(p['C']-prior['C'])+.6*(p['core_C']-prior['core_C']))
                vapor=p['vapor_g']-prior['vapor_g']
                worst_balance=max(worst_balance,abs(stored+2257*vapor+p['loss_J']-p['heat_J']))
                if vapor<-.000001 or worst_balance>1e-4:
                    faults.add('unbalanced food enthalpy')
        eligible=heated and full and lo is not None and lo<=o['air_C']<=hi
        elapsed=(elapsed+dt if previous_in_band else 0.) if eligible else 0.
        if eligible and previous_in_band:
            seconds+=dt
        previous_in_band=eligible
        best=max(best,elapsed)
        resting=placed and full and landed and independent and power==0
        rest=(rest+dt if prior_rest else 0.) if resting else 0.
        prior_rest=resting
        longest_rest=max(longest_rest,rest)
        s=dict(oven_effective_C=o['air_C'],active_power_W=power,oven_power_W=power,
               closed_loaded_oven_frac=supported/len(ps) if heated and full else 0.,
               food_surface_C=max(p['C'] for p in ps),food_vapor_g=sum(p['vapor_g'] for p in ps),
               food_core_C=min(p['core_C'] for p in ps),unheld_fraction=float(independent),
               support_fraction=supported/len(ps) if landed else 0.,
               max_speed_m_s=max(speeds,default=0.))
        if all('brown' in p for p in ps):
            s['food_brown_frac']=max(p['brown'] for p in ps)
        if all('set_frac' in p for p in ps):
            s['food_set_frac']=min(p['set_frac'] for p in ps)
        if key=='04C5':
            s['fish_above_leeks_count']=on_top
        if shaping:
            s.update(shaping.tick(row,names[0],in_oven,dt))
        if glaze:
            film=glaze.step(row,in_oven)
            if any(k not in row.get('food_signals',{}) or abs(v-row['food_signals'][k])>1.e-5
                   for k,v in film.items()):
                faults.add('unsupported glaze or lid signal')
            applied=film['brush_deposited_g']
            s.update(film)
        if style in POSITION:
            # The cold tray before loading is not evidence of a post-bake cooling interval.
            if heated or (placed and landed and full):
                s[POSITION[style]]=supported/len(ps) if in_oven else 0.
            if style=='banana_loaf':
                s.update(bake_contact_s=best,loaf_tin_frac=supported/len(ps))
            if style=='potato':
                s['potato_roast_s']=seconds
            if style=='meringue':
                s['shell_C']=max(p['C'] for p in ps)
        if style=='mince_pie':
            s['pie_in_oven_count']=supported if heated else 0
        if style=='cookie' and len(ps)>1:
            gap=_gap(ps,parts)
            gap_min=min(gap,gap_min) if gap_min is not None else gap
            if initial_gap is None:
                initial_gap=gap
            # Preformed blobs are countable during baking. They never prove a scooping action.
            s.update(baking_scoop_count=supported if heated else 0,
                     tray_cookie_count=supported,min_gap_mm=max(0.,gap),dough_mass_cv=_cv(grams))
            # Only claim absence from the oven once a loaded tray is physically back.
            if placed and landed and full:
                s['trays_in_oven_count']=0
        if style=='scone' and tray_at_load is not None:
            s['tray_at_load_C']=tray_at_load
        yield {'time_s':row['time_s'],'signals':s}
    vapor=sum(p['vapor_g'] for p in ps)
    if meta.get('outputs'):
        initial=sum(grams)
        declared=sum(x['evaporated_g'] for x in meta['outputs'])
        served=sum(x['served_g'] for x in meta['outputs'])
        if abs(vapor-declared)>.02:
            faults.add('unbalanced evaporated mass')
        if abs(served-(initial-vapor+applied if landed and full else 0))>.02:
            faults.add('unbalanced oven delivery')
    if not placed:
        faults.add('no loaded rack contact')
    if not (full and landed):
        faults.add('incomplete oven delivery')
    if lo is not None and best+1e-5<required:
        faults.add('short physical oven dwell')
    if gap_min is not None:
        info.update(initial_gap_mm=initial_gap,smallest_gap_mm=gap_min)
        if gap_min<-.1:
            faults.add('overlapping cookie proxies')
    if layered:
        info.update(last_supported_on_bed=on_top,all_layer_contact_s=stack_contact_s,
                    max_interlayer_transfer_J=max_transfer)
    if shaping:
        info.update(shaping_tool=shaping.tool,physical_dimples_m=shaping.centres,
                    knife_groove_mm=[[1000*x for x in line] for line in shaping.cuts])
    if glaze:
        glaze.finish(meta,info,errors)
        info.update(measured_brush_film_g=applied)
    info.update(last_signals=s,closed_loaded_s=round(closed_loaded,5),peak_air_C=peak_air,peak_min_core_C=peak_core,
                source_comparison=oven_timing(key,closed_loaded,best,seconds),
                in_band_contiguous_s=round(best,4),in_band_total_s=round(seconds,4),
                registered_window_C=[lo,hi],minimum_thermal_stage_dwell_s=required,
                released_on_counter_s=round(longest_rest,4),tray_at_first_rack_C=tray_at_load,
                tray_delivery=bool(full and landed),vapour_g=vapor,net_food_heat_J=received,
                max_energy_imbalance_J=worst_balance,
                thermal_stage_issues=sorted(faults))
    state.finish(info,errors)
    errors.extend(sorted(faults))
