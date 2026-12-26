"""Measure the brush, oven and fork interactions of four individual fillets."""
import math
from .physical import hit,local,samples,seated
from .oven_state import OvenState


def salmon_rows(path,meta,info,errors):
    dt=meta['dt_s']
    names=[p['name'] for p in meta['parts']]
    if len(names)!=4 or len(set(names))!=4:
        raise ValueError('missing individual fillets')
    rack=meta['native_oven']['rack_xyz']
    brush,fork,tray='ENBastingBrush','ENTastingFork','ENMix'
    coverage=[set() for _ in names]
    start_y=[None]*4
    seam=[0.]*4
    opacity=[0.]*4
    peak_air=elapsed=longest=0.
    state=OvenState(meta)
    loaded_start=loaded_end=None
    peaks={brush:0.,fork:0.}
    warm_last=False
    records={name:dict(brush_Ns=0.,fork_Ns=0.,peak_core_C=0.,peak_surface_C=0.) for name in names}
    closed_s=over_s=0.
    continuous=True
    previous_closed=previous_over=False
    missing=set()
    for prev,row,oven,watts in samples(path,meta,'oven'):
        pieces=row['pieces']
        if len(pieces)!=4:
            raise ValueError('partial fillet batch')
        if any(p['peak_N']!=0 or any(p['force_N']) for p in pieces):
            raise ValueError('direct food load')
        load=sum(hit(row,name,tray)>1e-9 for name in names)
        sitting=seated(row,tray,rack,oven)
        state.sample(prev,row,sitting)
        baked=load if oven['door']<.04 and sitting else 0
        closed=sitting and oven['door']<.04
        if closed and load!=4:
            continuous=False
        over=closed and oven['air_C']>195.
        closed_s+=dt if closed and previous_closed else 0.
        over_s+=dt if over and previous_over else 0.
        previous_closed,previous_over=closed,over
        if baked==4:
            if loaded_start is None:
                loaded_start=row['time_s']
            loaded_end=row['time_s']
        fx=row.get('fixture')
        if fx:
            if (fx['body'] not in peaks or not 0<=fx['peak_N']<=fx['cap_N']<=4.2 or
                    math.hypot(*fx['force_N'])>fx['peak_N']+1.e-5):
                raise ValueError('unbounded salmon utensil')
            peaks[fx['body']]=max(peaks[fx['body']],fx['peak_N'])
        peak_air=max(peak_air,oven['air_C'])
        warm_now=baked==4 and 165<=oven['air_C']<=195
        elapsed=elapsed+dt if warm_last and warm_now else 0.
        warm_last=warm_now
        longest=max(longest,elapsed)
        mx=0.
        for i,(p,name) in enumerate(zip(pieces,names)):
            event=records[name]
            event['peak_core_C']=max(event['peak_core_C'],p['core_C'])
            event['peak_surface_C']=max(event['peak_surface_C'],p.get('C',p['core_C']))
            event['brush_Ns']+=hit(row,name,brush)
            event['fork_Ns']+=hit(row,name,fork)
            if prev:
                opacity[i]=1-(1-opacity[i])*math.exp(-dt*.005*max(0,p['core_C']-46))
            for tool in (brush,fork):
                force=hit(row,name,tool)/dt
                if force<=.01:
                    if tool==fork:
                        start_y[i]=None
                    continue
                pair='/'.join(sorted((tool,name)))
                x,y,z=local(row['contacts'][pair][1],p['xyz'],p['quat'])
                if abs(x)>.021 or z<.003:
                    continue
                if tool==brush:
                    length=([.151,.144,.155,.146] if meta['variant'] in ('brushed-salmon-2','brushed-salmon-3')
                            else [.144,.151,.152,.144])[i]
                    coverage[i].update(j for j in range(12) if abs((j-5.5)*length/12-y)<.012)
                elif abs(y)<.022:
                    mx=max(mx,force)
                    tip=local(row['tools'][tool]['xyz_m'],p['xyz'],p['quat'])[1]
                    if start_y[i] is None:
                        start_y[i]=tip
                    displacement=min(abs(tip-start_y[i]),.004,max(0.,force-.075)/(32+620*(1-opacity[i])**2))
                    seam[i]=max(seam[i],opacity[i]*displacement*1000)
        supported=hit(row,tray,'ENDish')>1e-9
        speeds=[math.dist(p['xyz'],q['xyz'])/dt for p,q in zip(pieces,prev['pieces'])] if prev else []
        dressed=sum(len(cells)>=8 for cells in coverage)
        # Seasoning is a single pre-mixed oil film in this specific fixture.
        s=dict(active_power_W=watts,oven_effective_C=oven['air_C'],
               support_fraction=load/4,unheld_fraction=int(not row.get('fixture') and oven['tray_peak_N']==0),
               max_speed_m_s=max(speeds,default=0.),oil_covered_fillets_count=dressed,
               seasoned_fillets_count=dressed,salmon_in_oven_count=baked,min_core_opaque_frac=min(opacity),
               flake_displacement_mm=min(seam),fork_contact_N=mx,salmon_served_count=load if supported else 0,
               salmon_char_frac=max(p['brown'] for p in pieces),
               least_brown_frac=min(p['brown'] for p in pieces),
               min_fillet_core_C=min(p['core_C'] for p in pieces),
               max_fillet_core_C=max(p['core_C'] for p in pieces),
               food_core_C=min(p['core_C'] for p in pieces),
               food_surface_C=max(p.get('C',p['core_C']) for p in pieces),
               food_brown_frac=max(p['brown'] for p in pieces),
               food_vapor_g=sum(p['vapor_g'] for p in pieces),
               closed_loaded_oven_frac=baked/4)
        # Require geometry channels from the source. The fixture's constants require separate mesh review.
        for key in ('lid_cover_frac','skin_area_frac'):
            if key in row.get('signals',{}):
                s[key]=row['signals'][key]
            else:
                missing.add(key)
        yield dict(time_s=row['time_s'],signals=s)
    if meta.get('key'):
        state.finish(info,errors)
    info['source_comparison']=dict(scope='observed oven timing, additional to engineering threshold',
        loaded_closed_from_s=loaded_start,loaded_closed_to_s=loaded_end,
        longest_in_band_s=round(longest,4),source_range_s=[600,900],
        short_of_source_min_s=max(0.,round(600-longest,4)))
    info['closed_rack_s']=round(closed_s,4)
    info['continuous_closed_support']=continuous
    info['above_band_s']=round(over_s,4)
    info['fillet_summary']=[dict(records[names[i]],name=names[i],core_C=p['core_C'],surface_C=p.get('C'),
        opaque_frac=opacity[i],brown_frac=p['brown'],fork_seam_mm=seam[i],brush_cells=len(coverage[i]))
        for i,p in enumerate(pieces)]
    info.update(tool_peak_N=peaks,last_signals=s,brush_cells=list(map(len,coverage)),measured_seam_mm=seam,
                peak_air_C=peak_air,loaded_dwell_s=longest,absent_channels=sorted(missing),
                manual_geometry_review=['seasoned brush film','skinless mesh','open tray'])
    roster={v['kind']:v for v in meta['inputs']}
    served={v['id']:v for v in meta['outputs']}
    fish=roster['salmon_fillet']
    measured=sum(p['input_g'] for p in meta['parts'])
    if not math.isclose(fish['mass_g'],measured,rel_tol=.01):
        errors.append('fillet batch mass mismatch')
    vapour=sum(p['vapor_g'] for p in pieces)
    if abs(served[fish['id']]['evaporated_g']-vapour)>.01:
        errors.append('fillet vapour mismatch')
    if supported and load==4:
        film=sum(map(len,coverage))/48
        for name in ['olive_oil','salt','black_pepper']:
            lot=roster[name]
            if abs(served[lot['id']]['served_g']-lot['mass_g']*film)>.01:
                errors.append('seasoned brush mass mismatch '+name)
