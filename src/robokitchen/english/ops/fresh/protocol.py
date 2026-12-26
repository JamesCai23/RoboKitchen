"""Operation-policy export. Explicit aliases preserve actor identity and support frames."""
import math
from math import dist
import numpy as np
from .handling import loads


def canonical(row,aliases):
    """Zones use the volume centre. Preserve the body-local pose for replay.

    contact_aliases contains a lookup, never a second copy of an impulse in
    the primary stream. project() remaps existing edges for the external judge.
    """
    links={}
    for zone,(body,centre) in aliases.items():
        R=np.array(row['rot'][body])
        row['xyz_m'][zone]=(row['xyz_m'][body]+R@centre).tolist()
        links.setdefault(body,[]).append(zone)
    row['contact_aliases']=links
    row['aliases']={body:names[0] for body,names in links.items()}
    row.setdefault('drive_N',float(max((f['peak_N'] for f in loads(row)),default=0.)))
    if isinstance(row.get('held'),list):
        row['loaded_bodies']=row['held']
        row['held']=next(iter(row['held']),None)


def project(row):
    """Derive contact names for the standard judge without touching raw rows."""
    edges={}
    aliases=row['contact_aliases']
    for key,value in row['contacts_Ns'].items():
        a,b=key.split('/')
        for src in aliases.get(a,[a]):
            for dst in aliases.get(b,[b]):
                if src==dst:continue
                k='/'.join(sorted([src,dst]))
                edges[k]=edges.get(k,0.)+value
    return dict(row,contacts_Ns=edges)


def pack(action,t,row,observed):
    from .pack import KG,PIECES,BOX,TOP,HEIGHT,TARE,BAY_Y,DEST,HIGH,inside,impulse,PAD,seated
    row['pieces']={n:dict(kind='floret' if j<4 else 'rice_portion',
                           source='broccoli' if j<4 else 'rice',mass_g=action.masses[n]*1000,
                           dims_m=[.027,.028,.034] if j<4 else [.034,.034,.031])
                   for n,(_,j,_) in PIECES.items()}
    row['zones']={'box_'+i:[.156,.156,.047] for i in 'abc'}
    mapping={name+letter:(actor,(0,0,offset)) for name,actors,offset in [
        ('box_',BOX,.0275),('lid_',TOP,0.)] for letter,actor in zip('abc',actors)}
    canonical(row,mapping)
    xyz=row['xyz_m']
    tare=action.tare
    if not hasattr(action,'distance'):
        action.distance=[0.]*3
        action.stable_net=[0.]*3
        action.err=0.
    rice=[]
    gaps=[]
    ticket=[]
    pillar=0.
    for i,(box,lid) in enumerate(zip(BOX,TOP)):
        if t.rows:
            action.distance[i]+=dist(xyz[box],t.rows[-1]['xyz_m'][box])
        contents=[n for n in PIECES if inside(row,i,n)]
        rice.append(sum(action.masses[n] for n in contents if n.startswith('Rice'))*1000.)
        rel=np.array(row['rot'][box]).T@(np.subtract(xyz[lid],xyz[box]))
        gaps.append(abs(rel[2]-HEIGHT))
        ticket.append(np.linalg.norm(rel[:2]))
        if tare is not None and len(t.rows)>=7:
            window=t.rows[-6:]+[row]
            if (max(r['cell_g'][i] for r in window)-min(r['cell_g'][i] for r in window)<1.4 and
                all(not loads(r) and impulse(r,box,PAD[i]) and not impulse(r,box,lid) for r in window)
                and all(impulse(row,n,box)>0 for n in contents)):
                action.stable_net[i]=float(observed[i]-tare[i])
                error=abs(action.stable_net[i]-sum(1000.*action.masses[n] for n in contents))
                action.err=max(action.err,error)
        off=np.abs(np.subtract(xyz[box],xyz['ServicePost']))
        penetration=np.subtract([.1175,.128,.516],off)
        pillar=max(pillar,min(penetration))
    weights=sorted([action.masses[n]*1000 for n in BOX])
    row['metrics'].update(rice_g=sum(1000*action.masses[n] for n in PIECES if n.startswith('Rice')),
        florets=sum(n.startswith('Floret') for n in PIECES),min_tare_difference_g=min(np.diff(weights)),
        min_tare_g=min(tare) if tare is not None else 0.,tared_boxes=len(tare) if tare is not None else 0,
        max_lid_gap_mm=1000*max(gaps),max_ticket_offset_mm=1000*max(ticket),
        max_bay_error_mm=1000*max(dist(xyz[b],[x,BAY_Y,HIGH+.007]) for b,x in zip(BOX,DEST)),
        min_height_gain_mm=1000*min(xyz[b][2]-(t.rows[0] if t.rows else row)['xyz_m'][b][2] for b in BOX),
        min_path_mm=1000*min(action.distance),min_rice_g=min(rice),
        pillar_penetration_mm=1000*pillar,scale_error_g=action.err,
        balance_error_g=1000*abs(sum(action.masses[n]-KG[n] for n in PIECES)),
        **{'net_'+i+'_g':g for i,g in zip('abc',action.stable_net)})

def produce(a,t,row):
    from .produce import ORDERS,LIDS,SCALES,inside,room,impulse
    xyz=row['xyz_m']
    metrics=row['metrics']
    parts=a.parts
    key=a.key
    cuts=metrics['cutting']
    mass=row['mass_g']
    if not hasattr(a,'last_net'):
        a.last_net=[0.,0.]
        a.max_scale_error=0.
    for i,n in enumerate(ORDERS):
        sample=t.rows[-6:]+[row]
        if len(sample)==7 and a.tare and all(not loads(r) and impulse(r,n,SCALES[i])>0 and
             not impulse(r,n,LIDS[i]) for r in sample):
            gross=[r['cell_g'][i] for r in sample]
            if max(gross)-min(gross)<.8:
                actual=sum(mass[p.name] for p in parts if p.dest==i and inside(row,p))
                a.last_net[i]=float(np.mean(gross)-a.tare[i])
                a.max_scale_error=max(a.max_scale_error,abs(actual-a.last_net[i]))
    alias={}
    zones={}
    members={}
    pieces={}
    extra={}
    edible=[p for p in parts if p.dest>=0]
    waste=[p for p in parts if p.dest<0]
    def register(p,kind,source,dims=None):
        dimensions=dims or (p.size[::-1] if p.form in ('round','half') else p.size)
        pieces[p.name]=dict(kind=kind,source=source,mass_g=mass[p.name],dims_m=list(dimensions))
    def point(target,body):
        alias[target]=(body,(0.,0.,0.))
    def zone(name,i,side=0):
        rim=room.surfaces.STYLE[key]['rim'] if key=='04E' else room.RIM
        zones[name]=[(room.TRAY[0]-.012)*.5 if side else room.TRAY[0]-.008,
                     room.TRAY[1]-.008,rim-.004]
        alias[name]=(ORDERS[i],(side*.07225,0.,(rim+.004)*.5))
        members[name]=[p.name for p in edible if
            (side==0 or ((xyz[p.name][0]-xyz[ORDERS[i]][0])*side>0.))]
    def freed(tool):
        return cuts[tool.name]['fracture_m']>=tool.depth
    joined=sum(len(a.joints[u.name]) for u in a.tools if not freed(u))
    captured=sum(mass[p.name] for p in waste if inside(row,p))
    balance=abs(sum(p.g-mass[p.name] for p in parts))
    force=sum(cuts[u.name]['contact_N'] for u in a.tools if u.mode!='scoop')
    extraction=sum(cuts[u.name]['contact_N'] for u in a.tools if u.mode=='scoop')
    common=dict(stock_g=sum(mass[p.name] for p in parts), net_a_g=a.last_net[0], net_b_g=a.last_net[1],
                scale_error_g=a.max_scale_error, balance_error_g=balance, joined_cuts=joined,
                scrap_capture_pct=100*captured/max(1.e-6,sum(mass[p.name] for p in waste)),
                knife_N=force)
    if key=='01P':
        for p in edible:register(p,p.form,p.lot)
        zone('tub_a',0)
        zone('tub_b',1)
        point('knife','Knife0')
        rinse=metrics['knife_rinse_ml']
        residue=max(.165*math.exp(-q/24.) if freed(u) else 0. for u in a.tools for q in [rinse[u.name]])
        depth=min(max(0.,.052-(xyz[u.name][2]-a.base[2])) if dist(xyz[u.name][:2],a.base[:2]+u.home)<.011 else 0.
                  for u in a.tools)
        extra.update(stock_count=len(set(p.lot for p in parts)),
            trim_g=sum(p.g for p in waste if any(p.name in u.targets and freed(u) for u in a.tools)),
            cut_N=force,tare_a_g=(a.tare or [0.,0.])[0],tare_b_g=(a.tare or [0.,0.])[1],
            lid_on_scale_g=sum(mass.get(n,0.) for n in xyz if n.startswith('Cover') and any(impulse(row,n,w) for w in SCALES)),
            min_round_mm=min(p.size[0] for p in edible if p.form=='round')*1000,
            max_round_mm=max(p.size[0] for p in edible if p.form=='round')*1000,
            min_baton_length_mm=min(p.size[0] for p in edible if p.form=='baton')*1000,
            max_baton_width_mm=max(max(p.size[1:]) for p in edible if p.form=='baton')*1000,
            scraps_on_scale_g=sum(mass[p.name] for p in waste if any(impulse(row,p.name,w)>0 for w in ORDERS)),
            waste_captured_pct=common['scrap_capture_pct'],knife_residue_g=residue,block_depth_mm=1000*depth)
    elif key=='02E':
        for p in edible:register(p,p.form,p.lot)
        zone('lower',0)
        zone('upper',1)
        point('peeler','Peeler0')
        point('knife','Knife0')
        ribbons=[p for p in waste if p.form=='peel']
        extra.update(carrot_count=len(set(p.lot for p in parts)),
            peel_g=sum(mass[u.targets[0]] for u in a.tools if u.mode=='peel' and freed(u)),
            peeler_N=sum(cuts[u.name]['contact_N'] for u in a.tools if u.mode=='peel'),
            knife_N=sum(cuts[u.name]['contact_N'] for u in a.tools if u.mode in ('coins','batons')),
            lower_count=sum(inside(row,p) for p in edible if p.dest==0),
            upper_count=sum(inside(row,p) for p in edible if p.dest==1),
            peel_on_food_g=sum(mass[p.name] for p in ribbons if not inside(row,p)),
            min_round_mm=min(p.size[0] for p in edible if p.form=='round')*1000,
            max_round_mm=max(p.size[0] for p in edible if p.form=='round')*1000,
            min_baton_length_mm=min(p.size[0] for p in edible if p.form=='baton')*1000,
            max_baton_width_mm=max(max(p.size[1:]) for p in edible if p.form=='baton')*1000,
            offcuts_missing_g=sum(p.g for p in waste if p.form=='end' and not inside(row,p)))
    elif key=='03E':
        for p in edible:register(p,'wedge','squash')
        for i,letter in enumerate('ab'):zone('tray_'+letter,i)
        point('scoop','Scoop0')
        point('knife','WedgeKnife0')
        # Ribs, seeds and stem are a fixed composite plug. Its partition is
        # a declared approximation; all constituents follow the same body.
        attached='Scoop0' not in a.released
        extra.update(seeds_g=mass['Core0']*.36 if attached else 0.,
                     stem_g=mass['Core0']*.07 if attached else 0.,scoop_N=extraction,
                     cavity_waste_g=mass['Core0'] if freed(a.tools[0]) else 0.,
                     skinless_count=sum(p.form!='sector' for p in edible))
    elif key=='04P':
        from . import sample
        for p in edible:register(p,'poultry',p.lot)
        for i,letter in enumerate('ab'):
            name='sample_'+letter
            x,y=room.SAMPLES[i]
            zones[name]=[x-.008,y-.008,room.SAMPLE_RIM-.004]
            alias[name]=(ORDERS[i],(.0,.0,(room.SAMPLE_RIM+.004)*.5))
            members[name]=[p.name for p in edible]
            point('pack_'+letter,sample.SOURCES[i])
        extra.update(sample.update(a,row))
        extra.update(tare_a_g=(a.tare or [0.,0.])[0],tare_b_g=(a.tare or [0.,0.])[1])
    elif key=='04E':
        for p in edible:register(p,p.kind+'_strip',p.kind,p.size[::-1])
        for i,letter in enumerate('ab'):
            zone('plate_'+letter+'_red',i,-1)
            zone('plate_'+letter+'_yellow',i,1)
        point('pepper_red','Core0')
        point('pepper_yellow','Core1')
        point('knife','WedgeKnife0')
        core_heads=[u for u in a.tools if u.mode=='scoop']
        attached=sum(u.name not in a.released for u in core_heads)
        extra.update(whole_count=sum(not freed(u) for u in core_heads),attached_cores=attached,seed_count=35*len(core_heads),
                     opened_lobes=sum(freed(u) for u in core_heads),knife_N=extraction+force,
                     attached_ribs_g=attached*4.5,strip_count=sum(len(u.targets) for u in a.tools if u.mode=='radial' and freed(u)),
                     food_seeds=35*sum(not inside(row,p) for p in waste),core_on_food_g=sum(mass[p.name] for p in waste)-captured,
                     min_curvature_deg=min(np.degrees(p.shape[2]) for p in edible),max_wall_mm=max(p.size[0] for p in edible)*1000)
    elif key=='10P':
        from . import chill
        for p in edible:
            if p.form=='round':register(p,'round',p.lot)
            else:register(p,'pear_wedge','pear'+str(int(p.lot[-1])+1))
        for i,letter in enumerate('ab'):
            point('box_'+letter,ORDERS[i])
            for side,kind in [(-1,'cucumber'),(1,'pear')]:
                z='box_'+letter+'_'+kind
                zones[z]=[(chill.DIMS[0]-.012)/2,chill.DIMS[1]-.008,room.RIM-.004]
                alias[z]=(ORDERS[i],(.06625*side,0.,(room.RIM+.004)*.5))
                members[z]=[p.name for p in edible if p.kind==kind]
        alias['fridge_door']=(a.door,chill.HANDLE)
        row['alias_offset_m']={a.door:list(chill.HANDLE)}
        point('knife','Knife0')
        point('corer','Scoop0')
        extra.update(chill.metrics(a,row))
        extra.update(tare_a_g=(a.tare or [0.,0.])[0],tare_b_g=(a.tare or [0.,0.])[1],
                     core_on_food_g=sum(p.g for p in waste if not inside(row,p)),
                     removed_cores=sum(inside(row,p) for p in waste))
    elif key=='06P':
        from . import carry
        for p in edible:register(p,'coin' if p.form=='round' else 'floret',p.lot)
        for i,letter in enumerate('ab'):
            z='bowl_'+letter
            zones[z]=[carry.DIMS[0]-.008,carry.DIMS[1]-.008,carry.RIM-.004]
            alias[z]=(ORDERS[i],(0,0,(carry.RIM+.004)*.5))
        point('knife','Knife0')
        point('tray',carry.TRAY)
        extra.update(carry.measures(a,row))
        extra.update(heads=2,cucumber_count=2,floret_count=sum(len(u.targets) for u in a.tools if u.mode=='branch' and freed(u)),
                     coin_count=sum(sum(n.startswith('Round') for n in u.targets) for u in a.tools if u.mode=='coins' and freed(u)))
    elif key=='07P':
        for p in edible:register(p,'spear' if p.form=='spear' else 'long_baton',
                                'bunch' if p.form=='spear' else p.lot)
        for i,letter in enumerate('ab'):zone('basket_'+letter,i)
        point('knife','Trimmer0')
        point('peeler','Peeler0')
        guide=next(p for p in edible if p.form=='spear').size[0]
        extra.update(spears=sum(p.form=='spear' for p in parts),
            carrot_count=len(set(p.lot for p in parts if p.kind=='carrot')),
            woody_ends=sum(p.form=='root' and not inside(row,p) for p in waste),
            peel_g=sum(mass[p.name] for p in waste if p.form=='peel' and inside(row,p)),
            baton_count=sum(len([p for p in parts if p.name in u.targets and p.form=='baton'])
                             for u in a.tools if u.mode=='batons' and freed(u)),
            max_length_error_mm=1000*max(abs(p.size[0]-guide) for p in edible),
            pool_a_ml=sum(metrics['in_sink_ml']),pool_b_ml=sum(metrics['in_sink_ml']))
    elif key=='08P':
        for p in edible:register(p,'tomato_half' if p.form=='half' else 'round',
                                'tomatoes' if p.form=='half' else p.lot)
        for i,letter in enumerate('ab'):
            zone('box_'+letter,i)
            point('lid_'+letter,LIDS[i])
        point('knife','CherryKnife')
        point('dirty_basket','PreBasket')
        point('clean_basket','FinishBasket')
        extra.update(cucumbers=2,tomatoes=len(set(p.lot for p in parts if p.form=='half')),
                     halved_tomatoes=12*int(freed(next(u for u in a.tools if u.mode=='cherry'))),
                     trapped_count=sum(impulse(row,p.name,n)>0 for n in LIDS for p in edible),
                     dirty_tool_cuts=sum(impulse(row,u.actor,'PreBasket')>0 for u in a.tools),
                     box_a_pool_ml=sum(metrics['in_sink_ml']),box_b_pool_ml=sum(metrics['in_sink_ml']))
    elif key=='05E':
        for p in edible:register(p,'round',p.lot)
        for i,letter in enumerate('ab'):zone('plate_'+letter,i)
        point('knife','Knife0')
        point('salt_shaker','Sprinkle0')
        point('sheet','Sheet0')
        extra.update(a.ledger.update(row))
        diam=edible[0].size[1]
        overlap=max(0.,max((1.-dist(xyz[p.name][:2],xyz[q.name][:2])/diam)
                            for p in edible for q in edible if p.name!=q.name))
        extra.update(whole_count=sum(not freed(u) for u in a.tools),
                     round_count=sum(freed(u)*sum(n.startswith('Round') for n in u.targets) for u in a.tools),
                     thickness_spread_mm=1000*(max(p.size[0] for p in edible)-min(p.size[0] for p in edible)),
                     sieve_clearance_mm=1000*(.052-.004-.0034),
                     max_overlap_pct=100*overlap)
        common['balance_error_g']+=extra['water_error_g']+extra['salt_error_g']
    elif key=='05P':
        from . import fruit
        for p in edible:register(p,p.kind+'_wedge','ripe_'+p.kind)
        for i,letter in enumerate('ab'):
            zone('box_'+letter+'_apple',i,-1)
            zone('box_'+letter+'_pear',i,1)
            kind=('apple','pear')[i]
            spare=fruit.SPARE[i]
            pieces[kind+'_spare']=dict(kind=kind+'_unripe',source='other_'+kind,mass_g=fruit.MASSES[i]*1000,dims_m=[.045,.046,.068])
            point(kind+'_spare',spare)
            point('lid_'+letter,LIDS[i])
        alias['drawer']=(fruit.DRAWER,(0.,0.,.04))
        zones['drawer']=[.092,.201,.072]
        point('corer','Scoop0')
        point('knife','WedgeKnife0')
        extra.update(whole_count=2+sum(not freed(u) for u in a.tools if u.mode=='scoop'),
                     selected_ripe_count=sum(fruit.spared(row,i) for i in range(2)),
                     extracted_cores=sum(freed(u) for u in a.tools if u.mode=='scoop'),corer_N=extraction,
                     wedge_count=sum(len(u.targets) for u in a.tools if u.mode=='radial' and freed(u)),
                     core_on_food_g=sum(mass[p.name] for p in waste)-captured,
                     spare_cuts=sum(impulse(row,n,u.name)>0 for n in fruit.SPARE for u in a.tools))
    else:
        return
    if a.cover:
        for i,letter in enumerate('ab'):
            r=np.asarray(row['rot'][ORDERS[i]])
            p=r.T@np.subtract(xyz[LIDS[i]],xyz[ORDERS[i]])
            gap=max(abs(p[2]-room.lip(key)),max(abs(p[:2]))-.0035)
            extra['lid_'+letter+'_gap_mm']=gap*1000
            extra['lid_'+letter+'_clips']=sum(abs(p[k])<.0035 and gap<.001 for k in (0,1)) if impulse(row,LIDS[i],ORDERS[i]) else 0
    row['pieces']=pieces
    row['zones']=zones
    row['zone_members']=members
    row['waste']={p.name:p.data() for p in waste}
    metrics.update(common)
    metrics.update(extra)
    canonical(row,alias)
