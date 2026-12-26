"""Reconstruct the split oven charge and the rosemary bread fixture."""
import math
from .physical import hit,local,samples,seated
from .bread import Bread
from .glaze import Glaze
from .timing import oven_timing


def matches(meta):
    return ((meta.get('key')=='04C5' and meta.get('variant')=='staged-traybake-1') or
            (meta.get('key')=='10C5' and meta.get('variant')=='tool-formed-bread-1'
             and (meta.get('focaccia') or {}).get('version')=='focaccia-2'))


def _inside(xyz,rack):
    x,y,z=(a-b for a,b in zip(xyz,rack))
    return abs(x)<.17 and abs(y)<.17 and -.003<z<.123


def _equal(a,b):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1.e-4:
        raise ValueError('inconsistent staged oven energy or geometry')


def _exchange(a,b,area):
    return area*(11.*(a-b)+.87*5.67e-8*((a+273.15)**4-(b+273.15)**4))


def _layers(row,prior,parts,dt):
    ps=row['pieces']
    names=[p['name'] for p in parts]
    areas=[math.pi*p['radius_m']**2 for p in parts]
    support=[-1 if hit(row,n,'ENMix')>1.e-9 else None for n in names]
    energy=[0.]*len(ps)
    covered=[0.]*len(ps)
    if len(ps)==12:
        for i in range(8,12):
            patches=[]
            for j in (range(8) if i<10 else range(8,10)):
                pressure=hit(row,names[i],names[j])
                a,b=ps[i]['xyz'],ps[j]['xyz']
                if (pressure>1.e-9 and a[2]-b[2]>.003 and abs(a[0]-b[0])<.063
                        and abs(a[1]-b[1])<.129):
                    patches.append((pressure,j))
            carried=[q for q in patches if support[q[1]] is not None]
            if carried and support[i] is None:support[i]=max(carried)[1]
            total=sum(c for c,_ in patches)
            force=math.sqrt(min(1.,total/max(.00001,parts[i]['input_g']*.00981*dt)))
            for pulse,j in patches:
                area=min(areas[i]*.90*force*pulse/total,max(0.,areas[j]*.95-covered[j]))
                flow=area*130.*dt*(prior[j]['C']-prior[i]['C'])
                energy[i]+=flow
                energy[j]-=flow
                covered[j]+=area
    return support,energy,covered


def _energy(row,prev,meta,rack,seat,power):
    ps=row['pieces']
    parts=meta['parts']
    bread=meta['key']=='10C5'
    prior=prev['pieces'] if prev else [dict(C=22.,core_C=22.,vapor_g=0.) for p in ps]
    dt=.05 if prev else 0.
    support,links,cover=_layers(row,prior,parts,dt)
    o=row['oven']
    air,rack_C=o['air0_C'],o['rack0_C']
    tray=prev['oven']['tray_C'] if prev else 22.
    near=math.dist(row['oven_xyz'],rack)<.15
    top=not bread and seat and o['door']<=.04 and abs(o['dial']-.74)<=.029
    weights=[]
    for p,part,d in zip(ps,parts,cover):
        x,y,z=p['xyz']
        angle=max(0.,1.-8.*((x-rack[0])**2+(y-rack[1])**2))*max(0.,min(1.,p['nz']))
        a=max(0.,math.pi*part['radius_m']**2-d)
        weights.append(a*angle if top and _inside(p['xyz'],rack) else 0.)
    radiant=[.18*power*dt*a/max(.04,sum(weights)) for a in weights]
    air_dish=_exchange(air,tray,.056)*dt if near else 0.
    room=0. if near else _exchange(tray,22.,.056)*dt
    rack_dish=3.*(rack_C-tray)*dt if seat else 0.
    air_draw=air_dish
    tray_draw=0.
    heat=0.
    for i,(p,q,part) in enumerate(zip(ps,prior,parts)):
        if any(p['force_N']) or p['peak_N'] or any(p['moment_Nm']):
            raise ValueError('direct force on food')
        if row['xyz_m'][part['name']]!=p['xyz']:raise ValueError('food pose mismatch')
        if prev and math.dist(p['xyz'],q['xyz'])>.048:raise ValueError('discontinuous ingredient')
        r,h=part['radius_m'],part['height_m']
        a=math.pi*r*r
        side=2.*math.pi*r*h
        inside=_inside(p['xyz'],rack)
        qa=_exchange(air,q['C'],max(0.,a-cover[i])+.60*side)*dt if inside else 0.
        qt=105.*a*(tray-q['C'])*dt if hit(row,part['name'],'ENMix')>1.e-9 else 0.
        loss=0. if inside else _exchange(q['C'],22.,a+side)*dt
        inj=qa+qt+links[i]+radiant[i]
        cap=part['input_g']*3.32
        f=.24 if bread else .40
        mid=(p['core_C']-q['core_C'])*cap*(1.-f)
        latent=(p['vapor_g']-q['vapor_g'])*2257.
        if latent<-.00001:raise ValueError('reversed evaporation')
        if bread:
            for k,max_g in [('crust_vapor_g',45.),('crumb_vapor_g',330.)]:
                if not q.get(k,0.)-.000001<=p[k]<=max_g+.000001:raise ValueError('bad crust reservoir')
            _equal(p['crust_vapor_g']+p['crumb_vapor_g'],p['vapor_g'])
            exchange=1.72*dt*(q['C']-q['core_C'])
            vap=(p['crumb_vapor_g']-q.get('crumb_vapor_g',0.))*2257.
            _equal(mid,qt+exchange-vap)
            for k,initial,net,capacity,maximum in [
                    ('crust_vapor_g',q['C'],qa-loss-exchange,cap*f,45.),
                    ('crumb_vapor_g',q['core_C'],qt+exchange,cap*(1.-f),330.)]:
                expected=min(maximum,q.get(k,0.)+max(0.,(initial-100.)*capacity+net)/2257.)
                _equal(p[k],expected)
        else:
            _equal(p['top_J'],radiant[i])
            _equal(p['vapor_g'],min(.24*part['input_g'],q['vapor_g']+
                   max(0.,(q['C']-100.)*cap*f+inj-loss-mid)/2257.))
            _equal(mid,2.*a*.49*dt*(q['C']-q['core_C'])/max(.001,h*.25))
        for k,predicted in [('air_J',qa),('tray_J',qt),('loss_J',loss),('food_contact_J',links[i]),
                            ('heat_J',inj),('sheltered_m2',cover[i])]:
            _equal(p[k],predicted)
        _equal(cap*f*(p['C']-q['C'])+mid+latent+loss,inj)
        for k,T,base,rate in [('brown','C',120.,.00015),('set_frac','core_C',60.,.00055)]:
            _equal(p[k],1.-(1.-q.get(k,0.))*math.exp(-dt*rate*max(0.,p[T]-base)))
        air_draw+=qa+radiant[i]
        tray_draw+=qt
        heat+=inj
    _equal(row['heat_J'],heat)
    _equal(o['air_to_dish_J'],air_dish)
    _equal(o['rack_to_dish_J'],rack_dish)
    _equal(3100.*(air-o['air_C']),air_draw)
    _equal(640.*(rack_C-o['rack_C']),rack_dish)
    _equal(331.5*(o['tray_C']-tray),air_dish+rack_dish-room-tray_draw)
    return support,sum(radiant)*20.


class _Carrier:
    """Separate oven access, tool-supported transfers and the final release."""
    def __init__(self,site,names,bread):
        if (site['room']!=('10' if bread else '04') or site.get('blocked')
                or site['rack_path']!=('/World/DropIn/Round46' if bread else '/World/DualFuel/Pin_424')):
            raise ValueError('unknown staged oven rack')
        self.site=site
        self.names=names
        self.bread=bread
        self.pad='ENPastryPad'
        self.limit=26.18 if bread else 25.68
        self.picked=[]
        self.released=[]
        self.peak=self.stable=self.power_peak=self.energy=0.
        self.first_rack=self.fish_s=self.potato_before_fish=None
        self.entries=0
        self.away=self.preheat=False

    def step(self,row,prev,oven,power):
        rack=self.site['rack_xyz']
        pos=row['oven_xyz']
        if (oven['door_id']!=self.site['oven'] or oven['dial_id']!=self.site['oven_dial']
                or not 0.<=oven['door']<=1. or not 0.<=oven['dial']<=1.
                or abs(row['power_W'])>1.e-6 or (oven['door']>=.10 and oven['dial']>=.04)):
            raise ValueError('invalid oven joints or power while open')
        contacts={key:v for key,v in row['contacts'].items() if 'ENMix' in key.split('/') and v[0]>1.e-9}
        resting=(seated(row,'ENMix',rack,oven) and any(
            p and abs(p[2]-rack[2])<.0038 and max(abs(x-y) for x,y in zip(p[:2],rack[:2]))<.17
            for value,p in contacts.values()))
        if oven['tray_contacts']!=contacts or oven['tray_seated']!=resting:
            raise ValueError('rack support mismatch')
        if (not 0.<=oven['tray_cap_N']<=self.limit+.0001 or
                not 0.<=oven['tray_peak_N']<=oven['tray_cap_N']+.0001 or
                math.hypot(*oven['tray_force_N'])>oven['tray_peak_N']+.0001):
            raise ValueError('unbounded carrier')
        if prev and math.dist(pos,prev['oven_xyz'])>=.047:
            raise ValueError('tray position jump')
        if not prev:
            for name in ('air_C','rack_C','tray_C'):
                _equal(oven[name],22.)
            _equal(oven['oven_J'],0.)
            if not self.bread and (any(math.dist(p['xyz'][:2],pos[:2])>=.10 for p in row['pieces'][:8])
                or any(math.dist(p['xyz'],pos)<=.35 for p in row['pieces'][8:])):
                raise ValueError('wrong initial tray load')
        if oven['door']<.04 and oven['air_C']>=195. and not self.entries:
            self.preheat=True
        if resting:
            if self.first_rack is None:
                self.first_rack=row['time_s']
            if self.away and oven['door']>.9:
                self.entries+=1
                self.away=False
        elif math.dist(pos,rack)>.45:
            self.away=True
        self.peak=max(self.peak,oven['tray_peak_N'])
        if not self.bread:
            self._charge(row,prev)
        return resting

    def _charge(self,row,prev):
        grip=row.get('fixture') or {}
        if grip and (grip['body']!=self.pad or not 0.<=grip['cap_N']<=7.0001 or
                     not 0.<=grip['peak_N']<=grip['cap_N']+.0001 or
                     math.hypot(*grip['force_N'])>grip['peak_N']+.0001):
            raise ValueError('unbounded pickup pad')
        seal=row.get('suction')
        old=prev.get('suction') if prev else None
        if seal:
            if seal not in self.names[8:] or not grip:
                raise ValueError('invalid pad attachment')
            if old!=seal:
                if not prev or hit(prev,self.pad,seal)<=1.e-6:
                    raise ValueError('pickup without pad impulse')
                self.picked.append(seal)
            if math.dist(row['tools'][self.pad]['xyz_m'],row['pieces'][self.names.index(seal)]['xyz'])>.032:
                raise ValueError('pad detached during transfer')
        if old and old!=seal:
            self.released.append(old)
        if row['oven']['tray_peak_N']>0.:
            for p in row['pieces'][:12 if self.picked else 8]:
                u,v,w=(x-y for x,y in zip(p['xyz'],row['oven_xyz']))
                if not (abs(u)<.108 and abs(v)<.107 and -.005<=w<.080):
                    raise ValueError('food lost in transit')

    def finish(self,info,errors):
        measurements=dict(peak_tray_force_N=self.peak,tray_force_limit_N=self.limit,
                          first_rack_s=self.first_rack,open_rack_entries=self.entries,preheated=self.preheat,
                          stable_service_s=self.stable,pad_pickups=self.picked,pad_releases=self.released,
                          overhead_J=self.energy,peak_overhead_W=self.power_peak,
                          first_fish_s=self.fish_s,potato_before_fish_s=self.potato_before_fish)
        info['oven_material']=measurements
        if self.peak<=0. or self.first_rack is None:
            errors.append('no measured tray transport')
        if self.stable<1.-1.e-6:
            errors.append('insufficient released service')
        if not self.bread:
            if self.entries!=2 or not self.preheat:
                errors.append('missing preheat or separate rack entries')
            if self.picked!=self.names[8:] or self.released!=self.names[8:]:
                errors.append('missing separate transfers of leeks or fish')
            if self.power_peak<=100. or self.fish_s is None:
                errors.append('missing overhead heat or loaded grill')


class _Sprigs:
    def __init__(self):
        self.plate=set()
        self.touched=set()
        self.lifted=set()
        self.load={}
        self.seated={}
        self.entered=False

    def count(self,row,form,brush,seat):
        self.entered |= seat
        p=row['pieces'][0]
        tip=row['tools'][form.tool]['xyz_m']
        wells=[xy for xy,d in zip(form.centres,form.depth) if d>=.0035]
        accepted=0
        for i in range(6):
            n='ENRosemary'+str(i)
            at=row['tools'][n]['xyz_m']
            if hit(row,n,'ENRosemaryPlate')>1.e-7:self.plate.add(n)
            if n in self.plate and hit(row,n,form.tool)>1.e-6:self.touched.add(n)
            close=math.dist(at,tip)<.008
            if n in self.touched and close and at[2]>.955:self.lifted.add(n)
            impulse=hit(row,n,'ENDimpledBread0')
            xy=local(at,p['xyz'],p['quat'])
            if impulse<=1.e-9 or not .005<=xy[2]<=.024:continue
            if n not in self.seated and not self.entered and close and n in self.lifted and len(wells)>=12 and brush.covered[0]>=.8:
                pt=min(wells,key=lambda a:math.dist(a,xy[:2]))
                if math.dist(pt,xy[:2])<.012 and all(math.dist(pt,q)>=.02 for q in self.seated.values()):
                    self.load[n]=self.load.get(n,0.)+max(0.,impulse-.005/6*9.81*.05)
                    if self.load[n]>=.003:self.seated[n]=pt
            if n in self.seated and math.dist(self.seated[n],xy[:2])<=.015:accepted+=1
        return accepted


def oven_rows(path,meta,info,errors):
    """Yield one set of measured readings per 20 Hz sample."""
    if not matches(meta) or meta['dt_s']!=.05:raise ValueError('wrong staged oven variant')
    key=meta['key']
    bread=key=='10C5'
    parts=meta['parts']
    names=[p['name'] for p in parts]
    expected=(['ENDimpledBread0'] if bread else
              ['ENPotatoSlice'+str(i) for i in range(8)]+['ENCreamLeek0','ENCreamLeek1','ENGrillSalmon0','ENGrillSalmon1'])
    if names!=expected:raise ValueError('staged oven food identities changed')
    weights=[919.] if bread else [263.5/8]*8+[165.25]*2+[150.]*2
    for p,mass in zip(parts,weights):_equal(p['input_g'],mass)
    _equal(sum(d['mass_g'] for d in meta['inputs']),963. if bread else 894.)
    rack=meta['native_oven']['rack_xyz']
    station=_Carrier(meta['native_oven'],names,bread)
    if not bread:
        for p,a,h in zip(parts,[.00222]*8+[.0129]*2+[.00632]*2,[.014]*8+[.012]*2+[.030]*2):
            _equal(p['radius_m'],math.sqrt(a/math.pi))
            _equal(p['height_m'],h)
    if bread:
        form=Bread(key)
        glaze=Glaze(meta)
        herbs=_Sprigs()
    before=best=run=grill=best_grill=closed=0.
    peak_air=peak_core=0.
    last_hot=last_grill=False
    early=False
    for prev,row,o,power in samples(path,meta,'oven'):
        ps=row['pieces']
        if len(ps)!=len(parts):raise ValueError('unexpected food count')
        seat=station.step(row,prev,o,power)
        support,top=_energy(row,prev,meta,rack,seat,power)
        all_on=all(x is not None for x in support)
        if not bread:
            reported=[None if i is None else 'ENMix' if i==-1 else names[i] for i in support]
            if [p.get('supported_by') for p in ps]!=reported:
                raise ValueError('layer support differs from contact graph')
        heated=seat and o['door']<.04
        landed=all_on and hit(row,'ENMix','ENDish')>1.e-9 and math.dist(row['oven_xyz'],row['plate_xyz'])<.025
        if not bread:
            landed=(landed and hit(row,'ENMix','ENDish')>1.e-8 and o['tray_nz']>.975 and
                    all(support[j] is not None and support[j]>=0 and support[j+2]==j for j in (8,9)))
        peak_air=max(peak_air,o['air_C'])
        peak_core=max(peak_core,min(p['core_C'] for p in ps))
        speed=max(math.dist(p['xyz'],q['xyz'])*20. for p,q in zip(ps,prev['pieces'])) if prev else 0.
        s=dict(active_power_W=power,oven_power_W=power,oven_effective_C=o['air_C'],
               closed_loaded_oven_frac=float(heated and all_on),food_core_C=min(p['core_C'] for p in ps),
               food_vapor_g=sum(p['vapor_g'] for p in ps),food_surface_C=max(p['C'] for p in ps),
               food_brown_frac=max(p['brown'] for p in ps),food_set_frac=min(p['set_frac'] for p in ps),
               support_fraction=float(landed),unheld_fraction=float(not row.get('fixture') and not row.get('suction') and not o['tray_peak_N']),
               max_speed_m_s=speed)
        settled=(landed and s['unheld_fraction']==1. and speed<=.02 and
                 power<1.e-6 and o['dial']<.01 and o['door']<.04)
        station.stable=station.stable+.05 if settled and prev else 0.
        if bread:
            s.update(form.tick(row,names[0],seat,.05))
            s.update(glaze.step(row,seat))
            s.update(rosemary_in_dimple_count=herbs.count(row,form,glaze,seat),
                     crumb_set_frac=ps[0]['set_frac'],loaf_brown_frac=ps[0]['brown'],
                     dough_in_oven_frac=float(heated and all_on))
            hot=heated and all_on and 205.<=o['air_C']<=235.
        else:
            inside=[_inside(p['xyz'],rack) for p in ps]
            solo=(all(inside[:8]) and not any(inside[8:]) and support[:8]==[-1]*8
                  and all(hit(row,n,'ENLeekSaucer')>1.e-9 for n in names[8:10])
                  and all(hit(row,n,'ENRawFishBoard')>1.e-9 for n in names[10:]))
            hot=heated and solo and 185.<=o['air_C']<=215.
            if any(inside[10:]) and station.fish_s is None:
                station.fish_s=row['time_s']
                station.potato_before_fish=before
                early=before<1180.
            station.energy+=top*.05
            station.power_peak=max(station.power_peak,top)
            fish=sum(inside[j] and support[j]==j-2 and support[j-2] is not None and support[j-2]>=0 for j in (10,11))
            valid=heated and top>=100. and fish==2
            grill=(grill+.05 if last_grill else 0.) if valid else 0.
            best_grill=max(best_grill,grill)
            last_grill=valid
            s.update(fish_core_min_C=min(p['core_C'] for p in ps[10:]),top_heat_W=top,fish_above_leeks_count=fish,slice_count=8.,
                     fish_opaque_count=sum(p['core_C']>=63. and p['set_frac']>=.4 for p in ps[10:]),
                     potato_soft_frac=sum(p['set_frac'] for p in ps[:8])/8.)
        if heated and (all_on or (not bread and solo)):closed+=.05
        if hot and last_hot:before+=.05
        run=(run+.05 if last_hot else 0.) if hot else 0.
        best=max(run,best)
        last_hot=hot
        if not bread:s['potato_roast_s']=before
        yield dict(time_s=row['time_s'],signals=s)
    faults=[]
    if not landed:faults.append('incomplete oven delivery')
    if bread:
        glaze.finish(meta,info,errors)
        if best<1175.:faults.append('short physical oven dwell')
        if s['rosemary_in_dimple_count']<4:faults.append('insufficient retained rosemary')
    else:
        if before<1180.:faults.append('short potato roast')
        if early:faults.append('fish added before potato roast finished')
        if best_grill+1.e-6<410.05:faults.append('short overhead grill')
        if best_grill>480.+1.e-6:faults.append('long overhead grill')
    _equal(sum(d['evaporated_g'] for d in meta['outputs']),s['food_vapor_g'])
    info.update(last_signals=s,tray_delivery=bool(landed),closed_loaded_s=closed,
                in_band_total_s=before,in_band_contiguous_s=best,grill_continuous_s=best_grill,
                peak_air_C=peak_air,peak_min_core_C=peak_core,thermal_stage_issues=faults,
                minimum_thermal_stage_dwell_s=1175. if bread else 1180.,
                registered_window_C=[205.,235.] if bread else [185.,215.])
    station.finish(info,errors)
    info['timing']=oven_timing(key,closed,best,before)
    if not bread:
        physical=(not errors and landed and not meta.get('diagnostic') and not meta.get('transfer_probe'))
        info['short_potato_observed']=bool(physical and early and 5.<=before<1180. and
              station.potato_before_fish is not None and station.potato_before_fish>=5. and
              410.05-1.e-6<=best_grill<=480.+1.e-6)
        info['short_grill_observed']=bool(physical and not early and before>=1180. and 5.<=best_grill<410.
              and s['fish_opaque_count']==0 and s['fish_core_min_C']<55. and s['potato_soft_frac']>=.90)
        info['timing'].update(observed_grill_s=best_grill,observed_potato_s=before,
                              note='Separate supported potato and two-fillet overhead heat intervals.')
    errors.extend(faults)
