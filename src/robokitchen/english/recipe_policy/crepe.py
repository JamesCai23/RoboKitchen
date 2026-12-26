"""Pilot B dose and contact replay, independent from the worker's controller."""
import math
from .physical import hit,samples,seated
from .pour import Portions
from .crepe_state import Pancakes


def crepe_rows(path,meta,info,errors):
    dt=meta['dt_s']
    tray='ENWarmer'
    rack=(-.923,2.355,1.117)
    sectors=meta['initial_sector_g']
    source=[sum(column) for column in zip(*sectors)]
    ingredients={v['kind']:v for v in meta['inputs']}
    for name,grams in zip(['plain_flour','egg','milk','sunflower_oil','salt'],source):
        if abs(ingredients[name]['mass_g']-grams)>.01:
            raise ValueError('initial lot mismatch '+name)
    if meta['diagnostic']:
        errors.append('diagnostic portion limit')
    if len(source)!=5 or len(sectors)!=12:
        raise ValueError('unregistered batter sectors')
    dates=[]
    sides=[]
    consumed=[0.]*5
    oil=travel=hold=peak_force=0.
    flip=set()
    prior_cut=None
    b2=Portions(meta) if meta.get('revision')=='B2' else None
    measured=Pancakes(meta) if b2 else None
    if b2 is None:
        errors.append('legacy B trace lacks revision B2 metering measurements')
    def relative(r,i,origin):
        return [x-y for x,y in zip(r['pieces'][i]['xyz'],r[origin])]
    for prev,row,oven,watts in samples(path,meta,'oven_b'):
        ps=row['pieces']
        rounds=ps[10:]
        if len(ps)<10 or len(rounds)!=len(dates):
            raise ValueError('preformed or missing round')
        if b2:
            b2.step(prev,row)
        if prior_cut:
            if math.dist(rounds[-1]['xyz'][:2],prior_cut['xy'])>.008:
                raise ValueError('landed dose moved before creation')
        if any(p['peak_N']>1e-6 or math.hypot(*p['force_N'])>1e-6 for p in ps[4:]):
            raise ValueError('external load on a food body')
        speed=0.
        w=relative(row,0,'prep_xyz')
        p=relative(row,1,'pan_xyz')
        force=hit(row,'ENPaper','Crepe')/dt
        peak_force=max(peak_force,force)
        if prev:
            if (math.hypot(*w[:2])<.069 and ps[0]['nz']>.75 and math.hypot(*ps[0]['force_N'])>.005
                    and w[2]>.008):
                depth=row['bowl_g']*.001/(math.pi*.088**2*1030.)
                flow=min(1.,max(0.,(depth+.012-w[2])/.012))
                speed=flow*math.dist(w[:2],relative(prev,0,'prep_xyz')[:2])/dt
                travel+=speed*dt
            if force>0 and math.hypot(*p[:2])<.080 and abs(p[2])<.012:
                distance=math.dist(p[:2],relative(prev,1,'pan_xyz')[:2])
                oil+=(ingredients['frying_oil']['mass_g']-oil)*(1-math.exp(-min(2.,force)*(3.5*distance+.2*dt)))
        # The original sensors are comparison values only for the B2 meter.
        observed=row['food_signals']
        cv,lumps=observed['batter_composition_cv'],observed['batter_lump_frac']
        tray_loaded=seated(row,tray,rack,oven)
        name=lambda j:'ENRound%02d'%j
        contact=[hit(row,name(i),'Crepe')>1e-9 and abs(item['nz'])>=.91 and
                    math.dist(item['xyz'][:2],row['pan_xyz'][:2])<.032 and
                    -.001<item['xyz'][2]-row['pan_xyz'][2]<=.007 and item['support']=='pan'
                 for i,item in enumerate(rounds)]
        if measured:
            speed,supported=measured.step(prev,row,oven,watts,tray_loaded,contact)
            cv,lumps=measured.bowl.cv,measured.bowl.lump
            travel=measured.bowl.travel
            hold=measured.hold
        prior_cut=row.get('deposit')
        if prior_cut:
            lot=prior_cut['lots_g']
            if (len(lot)!=5 or any(x<0 for x in lot) or abs(sum(lot)-prior_cut['g'])>.01
                    or abs(sum(lot)-sum(source)/12)>.12 or prior_cut['release_height_m']<=.02
                    or prior_cut['body']!='ENRound%02d'%len(dates)):
                raise ValueError('invalid measured pour')
            if oil<.1 or travel<=.5 or cv>.15 or lumps>.02:
                errors.append('premature pour')
            consumed=[x+y for x,y in zip(consumed,lot)]
            dates.append(row['time_s'])
            sides.append([0.,0.])
        partial=sum(row[k] for k in ('bowl_g','cup_load_g','airborne_g','spill_g'))
        if abs(sum(consumed)+partial-sum(source))>.02:
            raise ValueError('unbalanced partial batch')
        if not measured:
            supported=set()
            for i in sorted(range(len(rounds)),key=lambda j: rounds[j]['xyz'][2]):
                if (hit(row,name(i),tray)>1e-9 or
                        any(hit(row,name(i),name(j))>1e-9 and rounds[j]['xyz'][2]<rounds[i]['xyz'][2]-.001
                            for j in supported)):
                    supported.add(i)
        face=[0.,0.]
        intact=golden=0
        for i,item in enumerate(rounds):
            nz=item['nz']
            in_pan=contact[i] and row['pan_C']>=95.
            if (abs(nz)<.6 and item['xyz'][2]-row['pan_xyz'][2]>.065
                    and row['tool_seal']==name(i) and sides[i][0]>=45.):
                flip.add(i)
            if in_pan:
                index=int(nz<0)
                sides[i][index]+=dt
                if not i:
                    face[index]=min(1.,item['spread_frac']*abs(nz))
            if (i in supported and abs(nz)>.94 and math.dist(item['xyz'][:2],row['oven_xyz'][:2])<.048
                    and item['set_frac']>=.84 and b2 and b2.seals[i]>=2 and b2.damage[i]<1.):
                intact+=1
            if (i in flip and len(item['color'])==2 and all(.07<=x<=.9 for x in item['color'])):
                golden+=1
        if (not measured and supported and tray_loaded and oven['door']<.04
                and oven['air_C']>=40 and observed['tray_C']>35):
            hold+=dt
        landed=hit(row,tray,'ENDish')>1e-9 and math.dist(row['oven_xyz'],row['plate_xyz'])<.035
        def garnish(n):
            return landed and max(hit(row,n,t) for t in (tray,'ENDish'))>1e-9
        speeds=[math.dist(a['xyz'],b['xyz'])/dt for a,b in zip(ps[5:],prev['pieces'][5:])] if prev else []
        durations=[x for pair in sides for x in pair]
        s=dict(
            active_power_W=watts+row['power_W'],pan_C=row['pan_C'],mix_speed_m_s=speed,
            batter_composition_cv=cv,batter_lump_frac=lumps,pan_oil_g=oil,paper_contact_N=force,
            face_a_contact_frac=face[0],face_b_contact_frac=face[1],holding_oven_s=hold,
            distinct_pancake_count=len(rounds),min_face_contact_s=min(durations,default=0.),
            max_face_contact_s=max(durations,default=0.),both_faces_browned_count=golden,
            intact_pancake_count=intact,min_pancake_C=min((a['core_C'] for a in rounds),default=22.),
            unheld_fraction=int(not row.get('fixture') and not row['tool_seal']),
            support_fraction=len(supported)/12 if landed else 0.,max_speed_m_s=max(speeds,default=0.),
            lemon_plate_frac=sum(garnish('ENWedge%d'%i) for i in range(4))/4,
            sugar_plate_frac=int(garnish('ENCaster')))
        if rounds:
            s.update(min_crepe_set_frac=min(p['set_frac'] for p in rounds),
                     max_face_brown_frac=max(max(p['color']) for p in rounds),
                     min_face_brown_frac=min(min(p['color']) for p in rounds),
                     food_core_C=s['min_pancake_C'],food_vapor_g=sum(p['vapor_g'] for p in rounds),
                     food_surface_C=max(max(p['faces_C']) for p in rounds))
        yield dict(time_s=row['time_s'],signals=s)
    info.update(last_signals=s,pours_s=dates,whisk_path_m=travel,oil_film_g=oil,
                face_contact_s=sides,press_peak_N=peak_force,flips_observed=len(flip),absent_channels=[],
                solver_channels=[] if measured else ['batter_composition_cv','batter_lump_frac','tray_C'])
    if len(dates)!=12 or len(rounds)!=12 or any(abs(a-b)>.01 for a,b in zip(consumed,source)):
        errors.append('incomplete dozen or residual batter')
    if b2:
        measured.finish(info,errors)
        b2.finish(rounds,supported,landed,row,info,errors)
