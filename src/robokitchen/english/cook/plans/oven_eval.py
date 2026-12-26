"""Streaming replay of energy transfers, measured support and real joint timing."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from .salmon import Treatment
from . import oven01,potato,stack,bread,oven_audio
from .brush import Brush,LOADS as BRUSH_LOADS
from .oven_stage import LOADS,Exposure,supported_inside

from .oven import (TRAY, AIR_CAP, RACK_CAP, DISH_CAP, CP, LATENT, geometry,
                   _exposure, _inside, _seated, _touching)


def _close(a,b):
    return math.isclose(a,b,abs_tol=1.e-6,rel_tol=1.e-7)


def _balance(row,last,parts,seated,site,*,staged=None):
    """Recover joules independently using measured node deltas and support."""
    o = row['oven']
    dt = row['t']-last['t']
    prev = last['oven']
    tray = prev['tray_C']
    rack,air = o['rack0_C'],o['air0_C']
    centre = site['rack_xyz']
    in_chamber = math.dist(row['oven_xyz'],centre)<.15
    air_to_dish = _exposure(air,tray,.056)*dt if in_chamber else 0.
    loss = 0. if in_chamber else _exposure(tray,22.,.056)*dt
    rack_to_dish = 3.*(rack-tray)*dt if seated else 0.
    q_air,q_tray = air_to_dish,0.
    if not (_close(air_to_dish,o['air_to_dish_J']) and _close(rack_to_dish,o['rack_to_dish_J'])):
        return False
    links,_,shade = stack.exchange(
        [p['name'] for p in parts],[p['xyz'] for p in row['pieces']],
        [p['C'] for p in last['pieces']],[p['radius_m'] for p in parts],[p['input_g'] for p in parts],
        row['contacts_Ns'],dt)
    if staged is not None:
        links,shade,top=staged
        q_air+=sum(top)
    if not _close(sum(links),0.):
        return False
    for i,(info,item,old) in enumerate(zip(parts,row['pieces'],last['pieces'],strict=True)):
        if not (_close(links[i],item.get('food_contact_J',0.)) and _close(shade[i],item.get('sheltered_m2',0.))):
            return False
        add=top[i] if staged is not None else 0.
        if staged is not None and not _close(item['top_J'],add):
            return False
        area = math.pi*info['radius_m']**2
        sides = 2.*math.pi*info['radius_m']*info['height_m']
        wet = _touching(row['contacts_Ns'],info['name'])
        inside = _inside(item['xyz'],centre)
        incoming_air = _exposure(air,old['C'],max(0.,area-shade[i])+.6*sides)*dt if inside else 0.
        incoming_tray = (tray-old['C'])*area*105.*dt if wet else 0.
        outgoing = 0. if inside else _exposure(old['C'],22.,area+sides)*dt
        q_air += incoming_air
        q_tray += incoming_tray
        cap = info['input_g']*CP
        core = (item['core_C']-old['core_C'])*.6*cap
        sensible = (item['C']-old['C'])*.4*cap+core
        latent = LATENT*(item['vapor_g']-old['vapor_g'])
        moisture=.24*info['input_g']
        if info.get('group')=='dimpled_bread' and 'crust_vapor_g' in item:
            # Crust loss and crumb loss must both match their previous local
            # reservoir. Their sum cannot exceed the dough's measured water.
            a=cap*.24
            b=cap-a
            core=(item['core_C']-old['core_C'])*b
            sensible=(item['C']-old['C'])*a+core
            moisture=375.
            exchange=1.72*dt*(old['C']-old['core_C'])
            edge=a*(old['C']-100.)+incoming_air-outgoing-exchange
            middle=b*(old['core_C']-100.)+incoming_tray+exchange
            lip=min(max(0.,edge/LATENT),max(0.,45.-old['crust_vapor_g']))
            crumb=min(max(0.,middle/LATENT),max(0.,330.-old['crumb_vapor_g']))
            if not (_close(item['crust_vapor_g'],old['crust_vapor_g']+lip)
                    and _close(item['crumb_vapor_g'],old['crumb_vapor_g']+crumb)
                    and _close(item['vapor_g'],item['crust_vapor_g']+item['crumb_vapor_g'])):
                return False
            predicted=lip+crumb
            link=incoming_tray+exchange-crumb*LATENT
        elif info.get('group')=='crumble' and 'crumb_vapor_g' in item:
            moisture=35.1+.82*575.
            cross=.85*dt*(old['C']-old['core_C'])
            dry=old['C']+(incoming_air-cross-outgoing)/(.4*cap)
            flesh=old['core_C']+(incoming_tray+cross)/(.6*cap)
            sand=min(max(0.,dry-100.)*.4*cap/LATENT,max(0.,35.1-old['crumb_vapor_g']))
            apple=min(max(0.,flesh-100.)*.6*cap/LATENT,max(0.,.82*575.-old['apple_vapor_g']))
            if not (_close(item['apple_vapor_g'],old['apple_vapor_g']+apple)
                    and _close(item['crumb_vapor_g'],old['crumb_vapor_g']+sand)
                    and _close(item['vapor_g'],item['apple_vapor_g']+item['crumb_vapor_g'])):
                return False
            predicted=apple+sand
            link=incoming_tray+cross-apple*LATENT
        else:
            link = (old['C']-old['core_C'])*2.*area*.49*dt/max(.001,.25*info['height_m'])
            # Reconstruct the surface energy above the boiling plateau and
            # moisture reservoir independently of the reported vapour signal.
            dry = old['C']+(incoming_air+incoming_tray+links[i]+add-link-outgoing)/(.4*cap)
            predicted = min(max(0.,dry-100.)*.4*cap/LATENT,
                            max(0.,.24*info['input_g']-old['vapor_g']))
        if not _close(latent,predicted*LATENT):
            return False
        for field,temperature,threshold,rate in (('set_frac','core_C',60.,.00055),('brown','C',120.,.00015)):
            if field in item and field in old:
                f = 1.-(1.-old[field])*math.exp(-dt*rate*max(0.,item[temperature]-threshold))
                if not _close(f,item[field]):
                    return False
        if not (latent>=-1.e-7 and 0<=item['vapor_g']<=moisture+1.e-6 and
                _close(link,core) and _close(item['heat_J'],incoming_air+incoming_tray+links[i]+add) and
                _close(item['heat_J'],sensible+latent+outgoing)):
            return False
    # Native oven J follows measured dial position. The air loss includes an
    # open-door term. Its substep mean need not equal the final sampled angle.
    elec = o['oven_J']-prev['oven_J']
    rack_cap = site.get('rack_capacity',RACK_CAP)
    stored = AIR_CAP*(air-prev['air_C'])+rack_cap*(rack-prev['rack_C'])
    ambient = elec-stored
    door_lo = max(0.,min(prev['door'],o['door'])-.052)
    door_hi = min(1.,max(prev['door'],o['door'])+.052)
    lo = dt*(8.+125.*door_lo)*(min(air,prev['air_C'])-22.)
    hi = dt*(8.+125.*door_hi)*(max(air,prev['air_C'])-22.)
    return (lo-.5 <= ambient <= hi+.5 and -.001<=elec<=2900*dt+.001 and
            _close((air-o['air_C'])*AIR_CAP,q_air) and
            _close((rack-o['rack_C'])*rack_cap,rack_to_dish) and
            _close((o['tray_C']-tray)*DISH_CAP,air_to_dish+rack_to_dish-q_tray-loss))


@dataclass
class _Gate:
    entered: bool = False
    left: bool = False
    preheated: bool = False
    on_s: float = 0.
    dwell_s: float = 0.
    loaded: bool = False
    entry_open: bool = False
    exit_open: bool = False
    complete_s: float = 0.

    def advance(self,dt,door,dial,air,target,seated,electric,released):
        if not self.entered and air>=target-5. and door<.04:
            self.preheated = True
        if door>.9 and not self.entered:
            self.entry_open = True
        if seated and self.entry_open and door>.9:
            self.entered = True
        if self.entered and seated and door<.04:
            self.dwell_s += dt
            self.on_s += dt if dial>.04 and electric>0 else 0.
            self.loaded = True
        if self.loaded and seated and door>.9 and dial<.04:
            self.exit_open = True
        if self.exit_open and not seated and door>.9:
            self.left = True
        if self.left and released and dial<.04 and door<.04:
            self.complete_s += dt
        else:
            self.complete_s = 0.

    def checks(self,duration):
        return dict(preheat=self.preheated,open_load=self.entered,closed_bake=self.loaded,
                    closed_dwell=self.dwell_s>=duration-.25,heater=self.on_s>=.03*duration,
                    open_unload=self.left,release=self.complete_s>=.95)


def score(spec,meta,rows):
    extended = spec['id']=='01C3' and meta.get('thermal_extension')==oven01.MODE
    site = geometry(spec['id'],extended=extended)
    if site['blocked']:
        return dict(success=False,checks={'native_oven':False},blocked=site['blocked']),{}
    acoustic=oven_audio.Audit(site) if meta.get('material_audio')==oven_audio.VERSION else None
    parts = meta['parts']
    n = len(parts)
    exp = Exposure(spec) if spec['id'] in LOADS else None
    neg_exp = {k:Exposure(spec) for k in ('low_temperature','dropped_portion')} if exp else {}
    from . import pie
    lids=pie.Lids() if spec['id']=='06C2' and meta.get('pie_lids',{}).get('version')==pie.VERSION else None
    missing_fork=pie.Lids() if lids else None
    herbs=None
    if spec['id']=='10C5' and 'focaccia' in meta:
        from .focaccia import Evidence,VERSION
        if meta['focaccia']['version']!=VERSION:
            raise ValueError('unknown bread thermal model')
        herbs=Evidence()
    rake=absent_rake=None
    if spec['id']=='03C5' and meta.get('crumb_press'):
        from .fork_crumb import Rake,VERSION
        if meta['crumb_press']['version']!=VERSION:
            raise ValueError('unknown apple topping instrument')
        rake,absent_rake=Rake(),Rake()
    brush = Brush(spec) if spec['id'] in BRUSH_LOADS and (spec['id']!='06C2' or lids) else None
    missing_brush = Brush(spec) if brush else None
    shaping = bread.Pressure(spec['id']) if spec['id'] in bread.CASES else None
    absent_tool = bread.Pressure(spec['id']) if shaping else None
    cutter = potato.Contact() if spec['id']=='07C5' else None
    if cutter:
        from types import SimpleNamespace
        labels = [SimpleNamespace(name=p['name']) for p in parts]
    fish = Treatment(2 if meta.get('variant') in ('brushed-salmon-2','brushed-salmon-3') else 1) if spec['id']=='03C4' else None
    if fish is not None and n!=4:
        return dict(success=False,checks={'four_fillets':False}),{}
    recipe_rows = []
    sensor_matches = True
    if n==0:
        return dict(success=False,checks={'food':False}),{}
    duration = spec['duration_s']/spec['batches']
    target = spec['setpoint_C']
    core_peak = [-math.inf]*n
    tray_contact_s = [0.]*n
    history = deque(maxlen=20)
    gates = {k:_Gate() for k in ('actual','closed_door','no_heater','no_rack','held_at_serve','always_on')}
    required_g = {'03C4':600.,'07C5':1500.,'05C4':1830.,'10C2':662.,'10C5':919.}.get(spec['id'],spec['mass_g'])
    if lids:
        required_g-=32.
    tests = dict(quantities=abs(sum(x['input_g'] for x in parts)-required_g)<.05,
                 native_joints=True,clock=True,energy=True,cold_start=False,
                 bound=True,continuous=True,all_carried=True,off_while_open=True,
                 raw_contacts=True,fixture_targets=True,material_state=True)
    drift_ref = None
    max_drift = 0.
    max_slip = 0.
    unsupported = 0
    if extended:
        tests.update(replayed_thermal_extension=True,full_duration_requested=not meta.get('smoke_only',False))
    samples = 0
    peak = 0.
    sheet_s = 0.
    last = None
    prefix_pass = False
    max_air = 0.
    max_joules = 0.
    for r in rows:
        o = r.get('oven',{})
        if o.get('door_id')!=site['oven'] or o.get('dial_id')!=site['oven_dial'] or len(r['pieces'])!=n:
            return dict(success=False,checks={'native_or_batch':False}),{}
        dt = r['t']-last['t'] if last else 0.
        if acoustic:
            acoustic.observe(r,last)
        if extended:
            tests['replayed_thermal_extension'] &= oven01.audit(r,last,site)
        tests['clock'] &= _close(r['t'],samples*.05)
        samples += 1
        pos = r['oven_xyz']
        contacts = o['tray_contacts']
        seated = _seated(site,pos,o['tray_nz'],contacts)
        measured = {k:v for k,v in r['contacts'].items() if TRAY in k.split('/') and v[0]>1.e-9}
        tests['raw_contacts'] &= (measured==contacts and seated==o['tray_seated'] and
            all(_close(v[0],r['contacts_Ns'].get(k,math.inf)) for k,v in r['contacts'].items()))
        tests['material_state'] &= all(0.<=v['brown']<=1. and 0.<=v['set_frac']<=1. for v in r['pieces'])
        fixture = r.get('fixture')
        if fixture:
            tests['fixture_targets'] &= (fixture['body'] in ('ENTastingFork','ENBastingBrush',potato.KNIFE,TRAY,*bread.BLADES.values())
                 and 0.<=fixture['peak_N']<=fixture['cap_N']+.0001 and
                 math.hypot(*fixture['force_N'])<=fixture['peak_N']+.0001)
        land = '/'.join(sorted([TRAY,meta['plate']]))
        landed = (land in contacts and contacts[land][0]>0 and
                  math.dist(pos,r['plate_xyz'])<.025 and o['tray_nz']>.975)
        air = o['air_C']
        door,dial = o['door'],o['dial']
        tests['native_joints'] &= 0<=door<=1 and 0<=dial<=1 and _close(r['power_W'],0.)
        if door>.1:
            tests['off_while_open'] &= dial<.04
        tests['bound'] &= (0<=o['tray_peak_N']<=o['tray_cap_N']+.0001<=112.001 and
                           all(abs(p['peak_N'])<1e-8 for p in r['pieces']))
        peak = max(peak,o['tray_peak_N'])
        max_air = max(max_air,air)
        max_joules = max(max_joules,o['oven_J'])
        if extended and seated and door<.04:
            q = r['tools'][oven01.SHEET]['xyz_m']
            d = math.dist(q,site['sheet_rest']['xyz_m'])
            if d<.03 and r['contacts_Ns'].get('oven_rack/sheet',0.)>1.e-8:
                sheet_s += dt
        if last:
            tests['continuous'] &= math.dist(last['oven_xyz'],pos)<.047
            tests['energy'] &= _balance(r,last,parts,seated,site)
            elec = o['oven_J']-last['oven']['oven_J']
        else:
            tests['cold_start'] = (air<24. and o['rack_C']<24. and o['tray_C']<24. and
                                   all(p['core_C']<24. for p in r['pieces']))
            elec = 0.
        supported = 0
        _,support,_ = stack.exchange(
            [p['name'] for p in parts],[p['xyz'] for p in r['pieces']],
            [p['C'] for p in r['pieces']],[p['radius_m'] for p in parts],[p['input_g'] for p in parts],
            r['contacts_Ns'],0.)
        for j,(p,info) in enumerate(zip(r['pieces'],parts,strict=True)):
            if not supported_inside(spec['id'],p['xyz'],pos) or not -.005<=p['xyz'][2]-pos[2]<.105:
                tests['all_carried'] = False
            if spec['id'] in stack.CASES:
                tests['raw_contacts'] &= support[j]==p.get('supported_by')
            if support[j]:
                supported += 1
                if seated and door<.04:
                    tray_contact_s[j] += dt
            if seated:
                core_peak[j] = max(core_peak[j],p['core_C'])
        unsupported += n-supported
        if seated and door<.04 and o['tray_peak_N']==0.:
            local = [[x-y for x,y in zip(v['xyz'],pos)] for v in r['pieces']]
            if drift_ref is None:
                drift_ref = (pos,local)
            max_drift = max(max_drift,math.dist(drift_ref[0],pos))
            max_slip = max(max_slip,max(math.dist(a,b) for a,b in zip(local,drift_ref[1])))
        else:
            drift_ref = None
        if rake:
            measured_rake=rake.sample(r,parts[0]['name'])
            absent_rake.sample(dict(r,contacts={}),parts[0]['name'])
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in measured_rake.items())
        if shaping is not None:
            formed = shaping.sample(r,parts[0]['name'])
            absent_tool.sample(dict(r,contacts={}),parts[0]['name'])
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in formed.items())
        if cutter is not None:
            cut_signals = cutter.sample(r,labels)
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in cut_signals.items())
        if brush is not None:
            inferred = brush.sample(r,parts)
            missing_brush.sample(dict(r,contacts={}),parts)
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in inferred.items())
        if herbs:
            herb_signals=herbs.sample(r,parts[0]['name'],shaping,brush)
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in herb_signals.items())
            p=r['pieces'][0]
            sensor_matches &= 'crust_vapor_g' in p and 'crumb_vapor_g' in p
        if lids:
            counts=lids.sample(r,parts,brush.covered.mean(axis=1))
            missing_fork.sample(dict(r,contacts={}),parts,brush.covered.mean(axis=1))
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in counts.items())
        if exp is not None:
            regenerated = exp.sample(r,seated,supported,landed)
            neg_exp['low_temperature'].sample(dict(r,oven=dict(o,air_C=22.)),seated,supported,landed)
            neg_exp['dropped_portion'].sample(r,seated,max(0,supported-1),landed)
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in regenerated.items())
        if fish is not None:
            rebuilt = fish.signals(r,parts)
            speed = max((math.dist(x['xyz'],y['xyz'])*20.
                         for x,y in zip(r['pieces'],last['pieces'])),default=0.) if last else 0.
            rebuilt.update(oven_effective_C=air,active_power_W=max(0.,elec*20.),
                           support_fraction=supported/n,
                           unheld_fraction=float(not r.get('fixture') and o['tray_peak_N']==0.),
                           max_speed_m_s=speed)
            sensor_matches &= all(_close(v,r['signals'].get(k,math.inf)) for k,v in rebuilt.items())
            recipe_rows.append(dict(time_s=r['t'],signals=rebuilt))
        history.append((pos,supported,landed,dial,door))
        released = landed and o['tray_peak_N']<1e-8
        for name,gate in gates.items():
            gate.advance(dt,0. if name=='closed_door' else door,
                         0. if name=='no_heater' else (1. if name=='always_on' else dial),
                         air,target,seated and name!='no_rack',elec,released and name!='held_at_serve')
        if samples==20:
            prefix_pass = all(gates['actual'].checks(duration).values())
        last = r
    if not history:
        return dict(success=False,checks={'trace':False}),{}
    tests.update(gates['actual'].checks(duration))
    tests.update(
        loaded_tray=peak>0.,
        contact=min(tray_contact_s)>=duration*.90,
        core=min(core_peak)>=spec['target_C']-5.,
        delivered=sum(v[1]==n for v in history)>=15 and
                  len(history)==20 and all(v[2] and v[3]<.04 and v[4]<.04 for v in history),
        stable=all(math.dist(v[0],history[-1][0])<.007 for v in history),
        all_loads=spec['batches']==1,
    )
    neg = {k:all(v.checks(duration).values()) for k,v in gates.items() if k!='actual'}
    neg['no_action_prefix'] = prefix_pass
    review_result = None
    if fish is not None:
        from robokitchen.english.recipe_policy.review import review
        review_result = review(spec['id'],dict(meta,rows=recipe_rows))
        tests.update(reconstructed=sensor_matches,recipe=review_result['passed'])
        for signal in ('fork_contact_N','oil_covered_fillets_count','min_core_opaque_frac'):
            edited = (dict(time_s=r['time_s'],signals=dict(r['signals'],**{signal:0.}))
                      for r in recipe_rows)
            neg['missing_'+signal] = review(spec['id'],dict(meta,rows=edited))['passed']
    if exp is not None:
        tests.update(exp.checks())
        tests.update(correct_portion_count=exp.load.count==n,reconstructed=sensor_matches)
        neg.update({k:all(v.checks().values()) for k,v in neg_exp.items()})
    if shaping is not None:
        tests.update(measured_dough_surface=bool(shaping.before and shaping.formed()))
        neg['no_shaping_tool']=bool(absent_tool.formed())
    if rake:
        tests['loaded_after_levelling']=bool(rake.loaded and rake.formed())
        neg['no_topping_fork']=bool(absent_rake.formed())
    if lids:
        tests.update(loaded_after_crimp_vent=bool(lids.loaded and lids.formed()))
        neg['no_pie_fork']=bool(missing_fork.formed())
    if brush is not None:
        tests.update(tool_deposition=bool((brush.covered.mean(axis=1)>=.50).all()))
        neg['no_brush_contact'] = bool((missing_brush.covered.mean(axis=1)>=.50).all())
    if herbs:
        from .focaccia import HERBS
        p=last['pieces'][0]
        tests.update(contact_only_pickup=bool(herbs.transit and herbs.complete),
                     brined_wells=bool(brush.covered.mean()>=.8),
                     rosemary_at_load=bool(herbs.before and len(herbs.before)>=4),
                     rosemary_when_served=bool(herbs.before and len(herbs.before&herbs.still)>=4),
                     hot_crumb=bool(p['set_frac']>=.9 and p['brown']>=.25),
                     independent_crust_replay=bool(sensor_matches and p.get('crust_vapor_g',0.)>0.))
    smoke_result = None
    if extended:
        tests['native_sheet_supported'] = sheet_s>=gates['actual'].dwell_s*.90 and sheet_s>0.
        mechanical = ('energy','native_joints','replayed_thermal_extension','native_sheet_supported',
                      'clock','bound','continuous','all_carried','off_while_open',
                      'open_load','closed_bake','open_unload','release','loaded_tray','delivered','stable')
        smoke_result = dict(mechanical_cycle_ok=all(tests[k] for k in mechanical)
                            and max_joules>100. and gates['actual'].on_s>=5.,
                            dial_driven_s=gates['actual'].on_s,sheet_support_s=sheet_s)
    if acoustic:
        tests['material_audio']=acoustic.mismatches==0 and acoustic.blocks>0
        if fish and not meta.get('transfer_probe'):
            tests['measured_tool_sound']=all(acoustic.counts[k]>0 for k in ('en_oven_brush','en_oven_fork'))
    elif meta.get('capture_revision')=='E' or meta.get('material_audio') is not None:
        tests['material_audio']=False
    appliance = all(v for k,v in tests.items() if k!='recipe')
    if fish is None:
        from .baked_shapes import PENDING
        pending=PENDING[spec['id']] if not herbs else 'Mixing and proofing, finishing oil, slicing and twelve individual servings remain unverified.'
        review_result = {'passed':False,'errors':[pending]}
        tests.update(recipe=False)
    stage = 'loaded oven and measured food process' if fish else 'oven stage only'
    return dict(success=all(tests.values()),checks=tests,recipe_review=review_result,
                scope=stage,extension_diagnostic=smoke_result,appliance_stage=appliance,oven_air_peak_C=max_air,element_J=max_joules,
                audio_sources=acoustic.report() if acoustic else None,
                loaded_closed_s=gates['actual'].dwell_s,
                max_seated_tray_drift_mm=1000.*max_drift,max_seated_food_shift_mm=1000.*max_slip,
                unsupported_piece_samples=unsupported,
                exposure_s=exp.best if exp is not None else None,rest_s=exp.rest if exp is not None else None,
                tray_load_peak_N=peak,contact_s=tray_contact_s,
                peak_core_C=[v if math.isfinite(v) else None for v in core_peak]),neg
