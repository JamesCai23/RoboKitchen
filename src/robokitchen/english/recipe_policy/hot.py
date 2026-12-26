"""Measure the prepared fry and indirect-heating probes from supported contact."""
import math
from .physical import hit,samples
from .wet import _graph,_supported
from .salad import _axis

FRY={'01C5':(4,4,.018),'02C3':(4,1,.025),'03C2':(4,1,.064),'08C3':(2,2,.025)}
BATH={'02C4','02C5'}


def fry_rows(path,meta,info,errors):
    key=meta['key']
    if key=='01C5' and meta.get('falafel_prep')=='mill-v1':
        from .falafel import falafel_rows
        yield from falafel_rows(path,meta,info,errors)
        return
    n,per_batch,h=FRY[key]
    names=[p['name'] for p in meta['parts'][1:]]
    if len(names)!=n or len(set(names))!=n:
        raise ValueError('wrong fry batch')
    times=[[0.,0.] for _ in names]
    peak=0.
    arrivals={}
    turns=set()
    faults=set()
    for prev,row,_,_ in samples(path,meta):
        dt=meta['dt_s'] if prev else 0.
        ps=row['pieces'][1:]
        if len(ps)!=n:
            raise ValueError('missing fry portion')
        heat=row['pan_C']
        peak=max(peak,heat)
        faces=[0,0]
        plated=brown=0
        for i,(p,name) in enumerate(zip(ps,names)):
            if p['peak_N'] or any(p['force_N']):
                faults.add('direct food loading')
            dz=p['xyz'][2]-row['pan_xyz'][2]
            if (abs(p['nz'])<.5 and dz>h+.025 and i in arrivals and row.get('seal_id')==i):
                turns.add(i)
            if (p['support']=='pan' and hit(row,name,meta['pan'])>1e-9 and
                    abs(p['nz'])>.92 and abs(dz-h/2)<.005 and row.get('seal_id')!=i):
                side=int(p['nz']<0)
                if side and i not in turns:
                    faults.add('reverse face without lift')
                faces[side]+=1
                if heat >= (90 if key=='01C5' else 95):
                    times[i][side]+=dt
                arrivals.setdefault(i,row['time_s'])
            if (hit(row,name,meta['plate'])>1e-9 and abs(p['nz'])>.91 and
                    math.dist(p['xyz'][:2],row['plate_xyz'][:2])<.11):
                plated+=1
            if len(p['pigment'])==2 and min(p['pigment'])>.1:
                brown+=1
        if sum(faces)>per_batch:
            faults.add('fry pan capacity exceeded')
        speed=max((math.dist(a['xyz'],b['xyz'])/dt for a,b in zip(ps,prev['pieces'][1:])),default=0.) if prev else 0.
        s=dict(active_power_W=row['power_W'],pan_C=heat,pan_peak_C=peak,support_fraction=plated/n,
               unheld_fraction=float(not row.get('fixture') and row.get('seal_id') is None),max_speed_m_s=speed,
               face_a_contact_frac=faces[0]/n,face_b_contact_frac=faces[1]/n,
               face_a_min_contact_s=min(x[0] for x in times),face_b_min_contact_s=min(x[1] for x in times),
               min_face_contact_s=min(min(x) for x in times),batch_count=len(arrivals)//per_batch,
               both_faces_browned_count=brown)
        s['pan_food_frac']=sum(faces)/n
        if all('core_C' in p for p in ps):
            s['food_core_C']=min(p['core_C'] for p in ps)
        s['food_brown_frac']=max(max(p['pigment']) for p in ps)
        if key=='08C3':
            s.update(chicken_face_a_count=faces[0],chicken_face_b_count=faces[1])
        if key=='03C2':
            s['double_browned_count']=brown
        yield dict(time_s=row['time_s'],signals=s)
    info.update(last_signals=s,hot_face_contact_s=times,flip_count=len(turns),
                first_pan_s=arrivals,stage_scope='preformed food with separate faces')
    errors.extend(sorted(faults))
    errors.append('fry probe does not establish upstream preparation or complete service')


def bath_rows(path,meta,info,errors):
    steam=meta['key']=='02C4'
    names=[p['name'] for p in meta['parts']]
    masses=[p['input_g'] for p in meta['parts']]
    group=[p['group'] for p in meta['parts']]
    solids=['dough']*18 if steam else ['lemon']*5+['sugar']*7+['butter']*4+['egg']*7
    if (group!=['bath']*19+solids or len(set(names))!=len(names)
            or min(masses)<=0 or meta['pan']!='Steamer1'):
        raise ValueError('unknown indirect heating geometry')
    food=set(names)
    pan='Steamer1'
    dishes=['ENMix','ENStack1','ENStack2'] if steam else ['ENMix']
    elapsed=energy=0.
    exposure=[0.]*len(names)
    faults=set()
    for previous,row,_,_ in samples(path,meta):
        dt=meta['dt_s'] if previous else 0.
        tools=row['tools']
        ps=row['pieces']
        if len(ps)!=len(names):
            raise ValueError('lost bath body')
        if any(x['peak_N'] or any(x['force_N']) for x in ps):
            faults.add('direct food loading')
        graph=_graph(row)
        def on_tool(name,r):
            supported=_supported(graph,name,food)
            return {i for i,n in enumerate(names) if n in supported and
                    math.dist(ps[i]['xyz'][:2],tools[name]['xyz_m'][:2])<r}
        water=on_tool(pan,.113)&set(range(19))
        loaded=set(water)
        seated=[]
        mass=sum(masses[i]-ps[i]['vapor_g'] for i in water)
        temp=(sum(ps[i]['core_C']*(masses[i]-ps[i]['vapor_g']) for i in water)/mass if mass>0 else None)
        # Heat transfer uses the pre-step state for the current water contact graph.
        prior=previous['pieces'] if previous else ps
        initial=sum(masses[i]-prior[i]['vapor_g'] for i in water)
        entry=(sum(prior[i]['core_C']*(masses[i]-prior[i]['vapor_g']) for i in water)/initial
               if initial>0 else None)
        for j,dish in enumerate(dishes):
            a,b=tools[dish]['xyz_m'],tools[pan]['xyz_m']
            near=bool(hit(row,dish,pan)>1e-9 and math.dist(a[:2],b[:2])<.017 and
                      .117<a[2]-b[2]<.137 and _axis(tools[dish]['quat'],2)[2]>.98)
            seated.append(near)
            ids=set(range(19+j*6,25+j*6)) if steam else set(range(19,len(names)))
            supported=on_tool(dish,.131)&ids
            loaded.update(supported)
            if near and entry is not None and entry>=85.:
                for i in supported:
                    exposure[i]+=dt
        energy+=row['heat_J']
        transferred=dt*1.75*sum(pan in graph[names[i]] for i in water)*(row['pan_C']-(entry or 22.))
        if abs(row['heat_J']-transferred)>.0001:
            faults.add('unsupported bath heat input')
        speeds=[math.dist(a['xyz'],b['xyz'])/dt for a,b in zip(ps,previous['pieces'])] if previous else []
        s=dict(active_power_W=row['power_W'],max_speed_m_s=max(speeds,default=0.),
               unheld_fraction=float(not row.get('fixture')),support_fraction=len(loaded)/len(ps))
        if temp is not None:
            s['bath_C']=temp
        if steam:
            # The bath temperature is a proxy only. It is not a steam probe.
            s.update(steam_batch_count=sum(min(exposure[k:k+6])>=465 for k in range(19,37,6)),
                     min_steam_contact_s=min(exposure[19:]))
        else:
            egg=[i for i,g in enumerate(group) if g=='egg']
            butter=[i for i,g in enumerate(group) if g=='butter']
            egg_frac=sum(i in loaded for i in egg)/len(egg)
            contact=sum(hit(row,'ENStir',n) for n in names)/meta['dt_s']
            if contact>.04 and seated[0] and egg_frac>=.9 and max(speeds[19:],default=0.)>.008:
                elapsed+=dt
            direct=sum(.82*max(row['pan_C']-ps[i]['core_C'],0) for i in range(19,len(ps))
                       if pan in graph[names[i]])
            s.update(egg_in_bowl_frac=egg_frac,butter_liquid_frac=sum(ps[i]['set_frac'] for i in butter)/len(butter),
                     whisk_loaded_s=elapsed,direct_heat_W=direct)
            active=loaded-set(range(19))
            if active:
                s['curd_C']=sum(ps[i]['core_C']*masses[i] for i in active)/sum(masses[i] for i in active)
        yield dict(time_s=row['time_s'],signals=s)
    if abs(energy-meta['bath_input_J'])>.001:
        faults.add('bath energy mismatch')
    info.update(last_signals=s,bath_input_J=energy,observed_exposure_s=exposure[19:])
    errors.extend(sorted(faults))
    errors.append('indirect heating probe lacks complete preparation and service')
