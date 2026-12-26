"""07C4. Reduce container overlap, blade contacts, hydration and serving."""
import math
from .physical import local,samples
from .wet import _graph,_supported
from .conduction import salad_heat


def _lid(dx,dy,a=.124,b=.113):
    # Area of the intersection of the projected lid and bowl apertures.
    d=math.hypot(dx,dy)
    if d<=a-b:
        return 1.
    if d>=a+b:
        return 0.
    x=(a*a-b*b+d*d)/(2*d)
    y=d-x
    area=a*a*math.acos(x/a)+b*b*math.acos(y/b)-d*math.sqrt(max(0.,a*a-x*x))
    return max(0.,min(1.,area/(math.pi*b*b)))


def _axis(q,i):
    x,y,z,w=q
    if i==2:
        return (2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y))
    return (1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w))


def salad_rows(path,meta,info,errors):
    parts=meta['parts']
    names=[p['name'] for p in parts]
    masses=[p['input_g'] for p in parts]
    group=('grain','stock','onion','pepper','cucumber','feta','pesto','nuts')
    ids={kind:[i for i,p in enumerate(parts) if p['group']==kind] for kind in group}
    if tuple(map(len,ids.values()))!=(10,16,16,8,16,10,4,14) or len(names)!=len(set(names)):
        raise ValueError('salad parcel identity mismatch')
    cuts=[]
    for kind in ('onion','pepper','cucumber'):
        for start in range(0,len(ids[kind]),8):
            cuts.append((kind,ids[kind][start:start+8]))
    contacts,broken,sliced={},set(),set()
    dt=meta['dt_s']
    faults=set()
    energy=toss=covered=loss=worst_heat=worst_absorbed=0.
    previous_absorbed=[0.]*len(names)
    bowl,pan,lid,knife,fork,board='ENDish','Saucier','ENLid','ENBlade','ENFork','ENCuttingTray'
    food=set(names)
    for prev,row,_,_ in samples(path,meta):
        tools=row['tools']
        ps=row['pieces']
        if len(names)!=len(ps) or len(row['absorbed_g'])!=len(ps):
            raise ValueError('salad parcel count changed')
        if any(p['peak_N'] or any(p['force_N']) for p in ps):
            faults.add('food received external load')
        graph=_graph(row)
        def origin(n):
            return tools[n]['xyz_m']
        def relative(pt,n):
            return local(pt,origin(n),tools[n]['quat'])
        receiving=_supported(graph,bowl,food)
        rel=[relative(p['xyz'],bowl) for p in ps]
        dish={i for i,n in enumerate(names) if n in receiving and math.hypot(*rel[i][:2])<.119 and abs(rel[i][2])<.11}
        left=_supported(graph,pan,food)
        pot={i for i,n in enumerate(names) if n in left and math.hypot(*relative(ps[i]['xyz'],pan)[:2])<.116}
        retained=pot-dish
        liquid=dish.intersection(ids['stock'])
        grains=dish.intersection(ids['grain'])
        stock=liquid or ids['stock']
        temperature=sum(ps[i]['core_C'] for i in stock)/len(stock)
        dose=sum(masses[i] for i in liquid)
        fraction=len(grains)/len(ids['grain'])
        absorption=sum(row['absorbed_g'][i] for i in liquid)
        for i in ids['stock']:
            observed=row['absorbed_g'][i]
            if (not previous_absorbed[i]-1e-7<=observed<=masses[i]+1e-7 or
                    (observed>previous_absorbed[i]+1e-7 and (i not in liquid or not grains))):
                faults.add('unsupported stock absorption')
            rate=.0068*min(1.8,max(0.,(ps[i]['core_C']-29.)/22))*fraction if prev and i in liquid else 0.
            expected=previous_absorbed[i]-(masses[i]-previous_absorbed[i])*math.expm1(-dt*rate)
            worst_absorbed=max(worst_absorbed,abs(observed-expected))
            if worst_absorbed>1.e-6:
                faults.add('stock uptake inconsistent with temperature and grain contact')
        previous_absorbed=row['absorbed_g']
        dx,dy,dz=relative(origin(lid),bowl)
        tilt=sum(a*b for a,b in zip(_axis(tools[bowl]['quat'],2),_axis(tools[lid]['quat'],2)))
        overlap=_lid(dx,dy)*max(0,min(1,tilt)) if lid in graph[bowl] and abs(dz-.078)<.01 else 0.
        if overlap>=.85 and fraction==1 and dose>=180 and prev:
            covered+=dt
        counts=dict(onion=0,cucumber=0,pepper=0)
        blade=relative(origin(knife),board)
        for kind,seq in cuts:
            for i,j in zip(seq,seq[1:]):
                a,b=ps[i],ps[j]
                midpoint=[(x+y)/2 for x,y in zip(a['xyz'],b['xyz'])]
                mid=relative(midpoint,board)
                aligned=(abs(mid[0]-blade[0])<.01 and abs(mid[1]-blade[1])<.073
                         and abs(blade[2])<.03 and abs(mid[2])<.027)
                if i not in broken and (knife in graph[names[i]] or knife in graph[names[j]]) and aligned:
                    contacts[i]=row['time_s']
                faces=[]
                for p,sign in ((a,1),(b,-1)):
                    faces.append([x+sign*.0075*v for x,v in zip(p['xyz'],_axis(p['quat'],0))])
                if i not in broken and math.dist(*faces)>.0025:
                    broken.add(i)
                    if aligned and row['time_s']-contacts.get(i,-1.)<=.100001:
                        sliced.add(i)
            counts[kind]+=sum(i in dish and (k==0 or seq[k-1] in sliced)
                              and (k==7 or i in sliced) for k,i in enumerate(seq))
        height=sorted(rel[i][2] for i in grains|liquid)
        if height:
            q=(len(height)-1)*.6
            top=height[int(q)]+(height[math.ceil(q)]-height[int(q)])*(q-int(q))
        else:
            top=.1
        force=sum(graph[names[i]].get(fork,0) for i in dish)/dt
        if force>.05 and dish.intersection(ids['pesto']):
            toss+=dt
        if prev:
            heated={i for i in ids['stock'] if pan in graph[names[i]]}
            expected,air,error=salad_heat(ps,prev['pieces'],masses,set(ids['grain']),set(ids['stock']),
                                         dish,pot,heated,row['pan_C'],overlap,dt)
            if abs(row['heat_J']-expected)>.0001:
                faults.add('saucier heat mismatch')
            loss+=air
            worst_heat=max(worst_heat,error)
            if error>1.e-5:
                faults.add('salad thermal state inconsistent with contacts')
        elif any(abs(p['core_C']-22.)>1.e-5 for p in ps):
            faults.add('invalid salad thermal reset')
        energy+=row['heat_J']
        speeds=[math.dist(p['xyz'],q['xyz'])/dt for p,q in zip(ps,prev['pieces'])] if prev else []
        s=dict(active_power_W=row['power_W'],stock_C=temperature,
               stock_in_grain_ml=dose if fraction>.8 else 0.,grain_bowl_frac=fraction,
               lid_cover_frac=overlap,free_stock_ml=max(0.,dose-absorption),grain_hydrated_frac=min(1.,absorption/200.),
               fork_contact_N=force,cucumber_cube_count=counts['cucumber'],
               onion_ring_count=counts['onion'],pepper_slice_count=counts['pepper'],
               feta_crumb_count=len(dish.intersection(ids['feta'])),
               pine_nut_top_frac=sum(i in dish and rel[i][2]>top for i in ids['nuts'])/len(ids['nuts']),
               support_fraction=len(dish)/len(ps),unheld_fraction=float(not row.get('fixture')),
               max_speed_m_s=max(speeds,default=0.))
        yield dict(time_s=row['time_s'], signals=s)
    if toss<=0 or not sliced:
        faults.add('missing fork or blade interaction')
    if abs(energy-meta['heat_from_saucier_J'])>.001:
        faults.add('saucier energy mismatch')
    if 'air_J' in meta and abs(loss-meta['air_J'])>.001:
        faults.add('salad ambient heat mismatch')
    if any(k in meta and meta[k]!=v for k,v in [('fracture_count',len(broken)),
                                                ('blade_fracture_count',len(sliced))]):
        faults.add('inconsistent blade attribution')
    out={v['id']:v for v in meta['outputs']}
    for k,lot in zip(group,meta['lot_ids']):
        for field,mask in [('served_g',dish),('retained_g',retained)]:
            if abs(sum(masses[i] for i in ids[k] if i in mask)-out[lot][field])>.01:
                faults.add('terminal mass mismatch '+lot)
    info.update(last_signals=s,covered_with_stock_s=covered,pesto_fork_s=toss,
                air_loss_J=loss,max_temperature_error_C=worst_heat,max_uptake_error_g=worst_absorbed,
                absorbed_g=absorption,blade_fractures=len(sliced),net_food_heat_J=energy)
    errors.extend(sorted(faults))
