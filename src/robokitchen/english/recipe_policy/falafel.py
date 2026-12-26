"""Reconstruct pressure-mill preparation, release, frying and final service."""
import math
from statistics import pstdev
from .physical import samples


def _product(q,p):
    x,y,z,w=q
    a,b,c,d=p
    return (w*a+d*x+y*c-z*b,w*b+d*y+z*a-x*c,w*c+d*z+x*b-y*a,w*d-x*a-y*b-z*c)


def _inv(q):
    return (-q[0],-q[1],-q[2],q[3])


def _local(point,tool):
    q=tool['quat']
    delta=tuple(a-b for a,b in zip(point,tool['xyz_m']))
    return _product(_product(_inv(q),(*delta,0.)),q)[:3]


def _nz(q):
    if abs(math.hypot(*q)-1.)>1.e-5:
        raise ValueError('bad rotation')
    return 1.-2.*(q[0]*q[0]+q[1]*q[1])


def _impulse(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)


def _near(a,b):
    return math.isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-6)


def _die():
    return dict(request=14.,liquid=40.,brine=40.,binder=0.,angle=0.,fine_s=0.,press=0.)


class Reader:
    """Measure the four screen strokes independently from rigid tool poses."""
    pattern=((-1,-1),(1,-1),(1,1),(-1,1))
    names=tuple('ENFry%02d'%i for i in range(4))
    breads=tuple('ENPitta%02d'%i for i in range(4))

    def __init__(self):
        self.dies=[_die() for _ in range(4)]
        self.prev=self.q=None
        self.tick=0
        self.release=None
        self.docked=set()
        self.pan={}
        self.lift=set()
        self.reverse=set()
        self.salsa_lift=False
        self.peaks=[0.,0.]
        self.face_time=[[0.,0.] for _ in self.names]
        self.exposure=[[0.,0.] for _ in self.names]
        self.peak_c=0.
        self.seals=[0]*4
        self.faults=set()
        self.spin_ticks=self.water_ticks=0
        self.last={}

    def prep(self,r,dt):
        tray,head=r['tools']['ENMix'],r['tools']['ENPulseMill']
        x,y,z=_local(head['xyz_m'],tray)
        dist=[math.hypot(x-a*.046,y-b*.046) for a,b in self.pattern]
        j=dist.index(min(dist))
        q=_product(_inv(tray['quat']),head['quat'])
        speed=pressure=0.
        used=r.get('fixture') or {}
        if self.q and _nz(q)>.985 and dist[j]<=.005 and abs(z-.018)<.0025 and used.get('body')=='ENPulseMill':
            pressure=_impulse(r,'ENMix','ENPulseMill')/dt
            if pressure>.045 and .01<used['peak_N']<=7.000001:
                a,b,c,w=_product(q,_inv(self.q))
                n=math.hypot(a,b,c)
                step=abs(2.*math.atan2(n,abs(w))*c/n) if n else 0.
                speed=step*30./math.pi/dt
                if pressure>50. or speed>185.:
                    self.faults.add('mill out of range')
                self.peaks[0]=max(self.peaks[0],pressure)
                self.peaks[1]=max(self.peaks[1],speed)
                d=self.dies[j]
                if d['press']<.19:
                    stroke=min(1.,pressure/.27)*dt
                    flush=min(d['request'],21.*stroke)
                    d['request']-=flush
                    d['liquid']+=flush
                    if d['liquid']:
                        left=max(0.,d['liquid']-36.*stroke)
                        d['brine']*=left/d['liquid']
                        d['liquid']=left
                        self.water_ticks+=1
                    if d['request']<1.e-9 and d['liquid']<=1.e-9:
                        if speed>=30.:
                            d['binder']=min(27.75,d['binder']+step*3.)
                            d['angle']+=step
                            self.spin_ticks+=1
                        if (speed>=50. and d['binder']>=27.75 and
                                d['angle']>=math.log(10.45/3.45)/.095):
                            d['fine_s']+=dt
                        elif d['fine_s']<.32:
                            d['fine_s']=0.
                        if d['fine_s']>=.32 and speed<10. and pressure>=.19:
                            d['press']+=pressure*dt
        self.q=q
        if self.release is None and z>.051 and all(a['press']>=.19 for a in self.dies):
            self.release=r['time_s']
        masses=[60.+a['binder']+a['liquid'] for a in self.dies]
        return dict(blade_rpm=speed,press_normal_N=pressure,
                    surface_water_g=sum(a['liquid'] for a in self.dies),
                    brine_removed_g=160.-sum(a['brine'] for a in self.dies),
                    pulse_particle_mm=1.55+10.45*math.exp(-.095*min(a['angle'] for a in self.dies)),
                    patty_mass_cv=pstdev(masses)*4./sum(masses))

    def add(self,r):
        prev=self.prev
        t=r['time_s']
        if not _near(t,.05*self.tick) or r['t']!=t:
            raise ValueError('discontinuous 20 Hz trace')
        if r['contacts_Ns']!={k:c[0] for k,c in r['contacts'].items()}:
            raise ValueError('inconsistent contact record')
        if any(v<0 or not math.isfinite(v) for v in r['contacts_Ns'].values()):
            raise ValueError('invalid preparation impulse')
        self.tick+=1
        dt=t-prev['time_s'] if prev else 0.
        tools=r['tools']
        for x in tools.values():
            _nz(x['quat'])
            if not all(map(math.isfinite,x['xyz_m'])):
                raise ValueError('non-finite position')
        fixture=r.get('fixture') or {}
        if fixture:
            cap={'ENPulseMill':7.,'ENTurner':9.,'ENSalsaCup':6.}.get(fixture['body'])
            if (cap is None or not _near(cap,fixture['cap_N']) or
                not math.hypot(*fixture['force_N'])<=fixture['peak_N']+1.e-5<=cap+2.e-5):
                self.faults.add('bad assistance')
        s=self.prep(r,dt)
        pieces=r['pieces'][1:]
        if len(pieces)!=(4 if self.release is not None and t>self.release else 0):
            raise ValueError('wrong four-die release time')
        if set(r['xyz_m'])!={'ENTurner',*self.names[:len(pieces)]}:
            raise ValueError('wrong 01C5 inventory')
        speed=0.
        if prev:
            speed=max(math.dist(tools[k]['xyz_m'],prev['tools'][k]['xyz_m'])/dt
                      for k in ('ENSalsaCup','ENSideDish','ENDish',*self.breads))
            if speed>1.60:
                self.faults.add('discontinuous service')
        cup=tools['ENSalsaCup']
        if fixture.get('body')=='ENSalsaCup' and cup['xyz_m'][2]>.985 and fixture['peak_N']>.02:
            self.salsa_lift=True
        salsa=bool(self.salsa_lift and fixture.get('body')!='ENSalsaCup' and
                   _impulse(r,'ENSalsaCup','ENSideDish')>1.e-9 and _nz(cup['quat'])>.98 and
                   math.dist(cup['xyz_m'],tools['ENSideDish']['xyz_m'])<.012)
        faces=[0,0]
        plated=brown=intact=0
        seal=r.get('seal_id')
        self.peak_c=max(self.peak_c,r['pan_C'])
        first=bool(pieces and prev and len(prev['pieces'])==1)
        for i,p in enumerate(pieces):
            name=self.names[i]
            q=p['quat']
            if (p['peak_N'] or any(p['force_N']) or any(p['moment_Nm']) or
                    p['xyz']!=r['xyz_m'][name] or not _near(p['nz'],_nz(q))):
                self.faults.add('invalid food loading or pose')
            xyz=p['xyz']
            at=_local(xyz,tools['ENMix'])
            a,b=self.pattern[i]
            gap=math.dist(at,(a*.046,b*.046,.0094))
            if first and gap>.0045:
                self.faults.add('release location')
            if gap<.006 and _impulse(r,name,'ENMix')>1.e-9:
                self.docked.add(i)
            if not first:
                v=math.dist(prev['pieces'][i+1]['xyz'],xyz)/dt
                if v>1.65:
                    self.faults.add('food pose jump')
                speed=max(speed,v)
            if seal==i:
                if prev['seal_id']!=i:
                    if max(_impulse(r,name,'ENTurner'),_impulse(prev,name,'ENTurner'))<=1.e-9:
                        self.faults.add('seal without pad contact')
                    self.seals[i]+=1
                if math.dist(_local(xyz,tools['ENTurner']),(0.,0.,-.0115))>=.004:
                    self.faults.add('detached patty')
            dz=xyz[2]-r['pan_xyz'][2]
            if abs(p['nz'])<.5 and dz>.043 and seal==i and i in self.pan:
                self.lift.add(i)
            if (p['support']=='pan' and _impulse(r,name,'skillet')>1.e-9 and
                    abs(p['nz'])>.92 and abs(dz-.009)<.005 and seal!=i):
                side=int(p['nz']<0.)
                if side:
                    if i not in self.lift:
                        self.faults.add('unsupported inversion')
                    self.reverse.add(i)
                elif i in self.reverse:
                    self.faults.add('second inversion')
                faces[side]+=1
                self.pan.setdefault(i,t)
                if r['pan_C']>=90.:
                    self.face_time[i][side]+=dt
            bread=self.breads[i]
            rel=_local(xyz,tools[bread])
            if (abs(p['nz'])>.92 and _nz(tools[bread]['quat'])>.97 and seal!=i
                and _impulse(r,name,bread)>1.e-9 and _impulse(r,bread,'ENDish')>1.e-9 and
                math.dist(tools[bread]['xyz_m'][:2],r['plate_xyz'][:2])<.104 and
                math.hypot(*rel[:2])<.012 and abs(rel[2]-.023)<.004):
                plated+=1
            intact+=int(abs(p['nz'])>.91)
            for side,c in enumerate(p['face_C']):
                if not 0.<=c<350.:
                    raise ValueError('bad face temperature')
                self.exposure[i][side]+=.0045*(max(0.,c-111.)/37.)**1.4*dt
                if not _near(-math.expm1(-self.exposure[i][side]),p['pigment'][side]):
                    self.faults.add('pigment does not follow measured surface heating')
            brown+=int(min(self.exposure[i])>-math.log(.90))
        s.update(active_power_W=r['power_W'],pan_C=r['pan_C'],pan_peak_C=self.peak_c,
            support_fraction=plated/4,unheld_fraction=float(not fixture and seal is None),max_speed_m_s=speed,
            patty_count=len(self.docked),intact_patty_count=intact,filled_pitta_count=plated,
            face_a_contact_frac=faces[0]/4,face_b_contact_frac=faces[1]/4,pan_food_frac=sum(faces)/4,
            both_faces_browned_count=brown,sides_served_frac=(200*int(salsa)+25*plated)/300)
        if pieces:
            s.update(face_a_min_contact_s=min(x[0] for x in self.face_time),
                     face_b_min_contact_s=min(x[1] for x in self.face_time))
            s.update(food_core_C=min(p['core_C'] for p in pieces),
                     food_surface_C=max(max(p['face_C']) for p in pieces),
                     food_brown_frac=max(-math.expm1(-max(x)) for x in self.exposure),
                     food_vapor_g=sum(p['vapor_g'] for p in pieces))
        self.prev=r
        self.last=s
        return dict(time_s=t,signals=s)

    def info(self):
        return dict(last_signals=self.last,hot_face_contact_s=self.face_time,flip_count=len(self.reverse),
                    first_pan_s=self.pan,stage_scope='pressure mill, contact frying, four pitta supports and salsa',
                    release_s=self.release,seal_counts=self.seals,peak_load_N=self.peaks[0],
                    peak_rpm=self.peaks[1],draining_samples=self.water_ticks,grinding_samples=self.spin_ticks,
                    samples=self.tick)


def falafel_rows(path,meta,info,errors):
    if (meta['key']!='01C5' or meta['falafel_prep']!='mill-v1' or meta['dt_s']!=.05
            or meta['variant']!='fry' or meta['pan']!='skillet' or meta['plate']!='ENDish'):
        raise ValueError('unknown pressure-mill recording')
    reader=Reader()
    parts=meta['parts']
    if ([p['name'] for p in parts]!=['ENTurner',*reader.names] or
            not all(_near(p['input_g'],87.75) for p in parts[1:])):
        raise ValueError('unrecognized pressed lots')
    for _,r,_,_ in samples(path,meta):
        yield reader.add(r)
    if reader.tick!=meta['samples']+1 or not _near(r['time_s'],meta['elapsed_s']):
        raise ValueError('truncated pressure-mill run')
    info.update(reader.info())
    if not (reader.release is not None and _near(reader.release,meta['formation_s']) and
            len(reader.docked)==len(reader.reverse)==len(reader.pan)==4 and reader.seals==[3]*4):
        errors.append('missing four free bodies or assisted turns')
    if reader.last['sides_served_frac']<.999 or reader.last['filled_pitta_count']!=4:
        errors.append('missing loaded pitta or salsa side')
    errors.extend(sorted(reader.faults))
