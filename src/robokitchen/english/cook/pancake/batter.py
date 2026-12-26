"""07C1 B. Conserved, order-independent material laws on measured state.

The bowl is a shallow circular control volume. Twelve sectors communicate by
shear-driven exchange. The separate frying-oil reservoir belongs to the paper.
A spring-valve portion cup charges with batter as its lip presses the bowl and
empties by gravity on inversion. One released fluid charge becomes one new
dynamic body on first impingement, without a hidden pool of pancake bodies.
"""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
from functools import lru_cache
from math import atan2, dist, exp, hypot, pi, sqrt

import json

import numpy as np
from .physics import Film, face, on_pan, N, A

NAMES = ('ENWhisk','ENPaper','ENMeasure','ENTurner','ENMix')
TRAY = 'ENWarmer'
FILL = np.array([100.,110.,300.,14.,.4])  # g, salt included
OIL = 6.*.92
DOSE = float(sum(FILL))/12
DENSITY = 1030.  # kg/m^3
AREA = pi*.088**2
RACK = np.array([-.923, 2.355, 1.117])
MIX_RADIUS = .088
RULES=_recipe_rules()['07C1']
WEDGES=int(RULES['lots'][4]['quantity'])
SUGAR=float(RULES['lots'][5]['quantity'])
if (RULES['lots'][4]['kind']!='lemon_wedge' or RULES['lots'][5]['kind']!='caster_sugar'
        or WEDGES not in (1,4) or RULES['lots'][5]['unit']!='g'):
    raise ValueError('unreviewed 07C1 garnish policy')
GARNISH=tuple('ENWedge%d'%i for i in range(WEDGES))+('ENCaster',)
GARNISH_G=[12.]*WEDGES+[SUGAR]
BASE = len(NAMES)+len(GARNISH)


@lru_cache(maxsize=12)
def name(i):
    return 'ENRound%02d'%i


@lru_cache(maxsize=512)
def _pair(a,b):
    return a+'/'+b if a<=b else b+'/'+a


def pulse(row,a,b):
    return row['contacts_Ns'].get(_pair(a,b),0.)


def _magnitude(p):
    return hypot(*p['force_N'])


class Batter:
    def __init__(self):
        # Start from single-ingredient sectors, equal mass. Salt and oil share
        # the last sector with milk. No manufactured pre-homogenized portions.
        edges = np.linspace(0.,FILL.sum(),N+1)
        bounds = np.r_[0.,FILL.cumsum()]
        self.cells = np.maximum(0.,np.minimum(edges[1:,None],bounds[None,1:])
                              -np.maximum(edges[:-1,None],bounds[None,:-1]))
        self.lumps = self.cells[:,0].copy()  # dry flour mass above lump cutoff
        self.cup = np.zeros_like(FILL)
        self.oil = 0.
        self.flight = None
        self.spilled = np.zeros_like(FILL)
        self.lots = []
        self.last = None
        self.speed = self.force = self.fill_force = 0.
        self.cv, self.lump_frac = self.uniformity()
        self.at_draw = []
        self.swirl = []
        self.angle = 0.
        self.mix_travel = 0.
        self.last_dose_time = -1.

    def uniformity(self):
        y = self.cells / np.maximum(1.e-12,self.cells.sum(axis=1,keepdims=True))
        return (float((y.std(axis=0)/np.maximum(1.e-12,y.mean(axis=0))).max()),
                float(min(1.,self.lumps.sum()/max(1.e-10,self.cells[:,0].sum()))))

    def depth(self):
        return float(self.cells.sum()*.001/(AREA*DENSITY))

    def advance(self,row,dt):
        """Returns a newly landed packet or None. SI except measured food g."""
        ps = row['pieces']
        w,p,c = ps[:3]
        bowl = np.asarray(row['prep_xyz'])
        pan = np.asarray(row['pan_xyz'])
        wp = np.asarray(w['xyz'])-bowl
        cp = np.asarray(c['xyz'])-bowl
        pp = np.asarray(p['xyz'])-pan
        spout = np.asarray(c['xyz'])-pan
        current = (wp,pp,cp,spout)
        if not dt:
            self.last=current
            return None
        self.speed = self.force = self.fill_force = 0.
        prev = self.last
        self.last = current
        depth = self.depth()
        # Only measured tool displacement in the liquid footprint mixes it.
        submerged = min(1.,max(0.,(depth+.012-wp[2])/.012))
        if (submerged and hypot(*wp[:2]) < .069 and w['nz']>.75
                and _magnitude(w)>.005 and wp[2]>.008):
            self.speed = float(dist(wp[:2],prev[0][:2])/dt*submerged)
            travel = self.speed*dt
            self.mix_travel += travel
            # Conservative neighbour exchange on a periodic angular grid.
            # The viscosity damps circulation away from the actual whisk.
            theta = atan2(wp[1],wp[0])
            weight = .7+.3*np.cos(np.arange(N)*(2*pi/N)-theta)
            fraction = .42*(-np.expm1(-14.*travel*weight))
            flux = (np.roll(self.cells,-1,axis=0)-self.cells)*fraction[:,None]
            self.cells += flux - np.roll(flux,1,axis=0)
            self.lumps *= np.exp(-3.4*weight*travel)
            self.cv,self.lump_frac = self.uniformity()
        self.force = pulse(row,'ENPaper','Crepe')/dt
        if self.force>0 and hypot(*pp[:2])<.080 and abs(pp[2])<.012:
            slide = dist(pp[:2],prev[1][:2])
            self.oil += (OIL-self.oil)*(1-exp(-min(self.force,2.)*(3.5*slide+.2*dt)))
        self.fill_force = pulse(row,'ENMeasure','ENMix')/dt
        available = float(self.cells.sum())
        if (self.fill_force>.02 and c['nz']>.92 and cp[2]<.021 and hypot(*cp[:2])<.052
                and available>1.e-8 and self.cup.sum()<DOSE-1.e-8):
            # Intake driven by measured compression pressure and head.
            head = depth+self.fill_force/(DENSITY*9.81*.0013)
            rate = .64*.00034*sqrt(2*9.81*head)*DENSITY*1000.
            amount = min(DOSE-float(self.cup.sum()), available, rate*dt)
            portion = self.cells*(amount/available)
            self.cup += portion.sum(axis=0)
            self.cells -= portion
            self.lumps *= max(0.,1-amount/available)
        if (self.cup.sum()>.1 and spout[2]<.14 and .003<hypot(*spout[:2])<.032 and
                hypot(*prev[3][:2])>.003):
            u,v=prev[3][:2]
            x,y=spout[:2]
            da=atan2(u*y-v*x,u*x+v*y)
            if abs(da)<.7:
                self.angle += da
        if c['nz']<-.55 and self.cup.sum()>.01 and self.flight is None:
            # The metering cup dumps a cohesive charge. Its horizontal landing
            # point follows the *measured* cup velocity and gravity.
            v = (spout-prev[3])/dt
            fall = max(0.,spout[2]-.010)
            duration = (v[2]+sqrt(v[2]**2+2*9.81*fall))/9.81
            landing = np.asarray(c['xyz'])[:2]+duration*v[:2]
            self.flight = dict(t=row['t']+duration, xy=landing, g=self.cup.copy(),
                               height=fall, speed=float(hypot(*v[:2])),
                               origin=list(c['xyz']),v=v.copy(),release_s=row['t'])
            self.cup *= 0.
        packet = self.flight
        if packet is None or row['t']<packet['t']:
            return None
        self.flight = None
        lot = packet['g']
        if (dist(packet['xy'],pan[:2])>.022 or packet['height']<.02
                or abs(lot.sum()-DOSE)>.12 or len(self.lots)>=N):
            self.spilled += lot
            return None
        self.at_draw.append((self.cv,self.lump_frac,self.oil))
        self.lots.append(lot)
        self.swirl.append(abs(self.angle))
        self.angle = 0.
        self.last_dose_time = row['t']
        return packet

    def balance_g(self):
        airborne = 0. if self.flight is None else self.flight['g']
        return self.cells.sum(axis=0)+self.cup+sum(self.lots)+self.spilled+airborne-FILL


class Process:
    """Shared causal model. Offline replay uses raw tool poses and impulses."""
    def __init__(self):
        self.batter=Batter()
        self.films=[]
        self.previous=None
        self.tray_C=22.
        self.hold=0.
        self.side_ok=[]
        self.turns=[]
        self.illegal=[]
        self.suction=[]
        self.delivery=[]
        self.held=None
        self.damage=[]
        self.speed_xyz=[]
        self.signals={}
        self.pan_J=self.dish_J=self.air_J=0.
        self.current_packet=None
        self.failures=set()

    def advance(self,row):
        prev=self.previous
        dt=row['t']-prev['t'] if prev else 0.
        if prev and abs(dt-.05)>1.e-5:
            raise ValueError('20Hz samples needed')
        self.previous=row
        p=row['pieces']
        if len(p)-BASE != len(self.films):
            raise ValueError('missing dynamic body or unexplained portion')
        old=prev['pieces'] if prev else p
        oven=row['oven_b']
        tray=row['oven_xyz']
        air=oven['air_C']
        rack=oven['rack_C']
        seated=oven['seated']
        pan=row['pan_xyz']
        ps=p[BASE:]
        q=[[0.,0.,0.] for _ in ps]
        g=self.batter
        packet=g.advance(row,dt)
        self.current_packet=packet
        self.pan_J=self.air_J=self.rack_J=0.
        within=dist(RACK,tray)<.12
        qdish=0.
        if within:
            self.air_J += dt*.94*(air-self.tray_C)
            self.rack_J = dt*3.0*(rack-self.tray_C) if seated else 0.
            qdish = self.air_J+self.rack_J
        else:
            qdish = dt*.94*(22.-self.tray_C)
        if row.get('cup_load_g') is not None and abs(row['cup_load_g']-g.cup.sum())>.01:
            self.failures.add('bad_cup_inventory')
        active=row.get('grasp_index')
        if active is not None and active!=self.held:
            if pulse(row,'ENTurner',name(active))<=1.e-9 and (
                    prev is None or pulse(prev,'ENTurner',name(active))<=1.e-9):
                self.failures.add('seal_before_contact')
            self.suction[active]+=1
        self.held=active
        supports=[]
        count_open=0
        for i,a in enumerate(ps):
            lower=[j for j,b in enumerate(ps) if b['xyz'][2]<a['xyz'][2]-.001 and
                   pulse(row,name(i),name(j))>1.e-9]
            s=TRAY if pulse(row,name(i),TRAY)>1.e-9 else (
                max(lower,key=lambda j:ps[j]['xyz'][2]) if lower else None)
            supports.append(s)
        supported=set()
        for i in sorted(range(len(ps)),key=lambda i:ps[i]['xyz'][2]):
            if supports[i]==TRAY or supports[i] in supported:
                supported.add(i)
                self.delivery[i]=True
        covering=set(supports)
        if seated and supported and oven['door']<.04 and air>=40. and self.tray_C>35.:
            self.hold+=dt
        speeds=[]
        faces=[0.,0.]
        for i,(f,a) in enumerate(zip(self.films,ps)):
            prev_p=old[BASE+i] if BASE+i<len(old) else a
            speed=dist(a['xyz'],prev_p['xyz'])/dt
            speeds.append(speed)
            # A thin circular sheet can tear at the suction pad perimeter.
            # Infer tensile load from actual acceleration while sealed. The
            # estimated shear strength grows with coagulation. No fragments
            # are resolved, a failed seal permanently invalidates that piece.
            vel=tuple((a0-b0)/dt for a0,b0 in zip(a['xyz'],prev_p['xyz']))
            if active==i:
                accel=[(v-v0)/dt for v,v0 in zip(vel,self.speed_xyz[i])]
                accel[2]+=9.81
                load=f.mass*hypot(*accel)
                area=2*pi*.014*f.height
                strength=50.+12000.*f.set_frac**3
                self.damage[i]=max(self.damage[i],load/(area*strength))
            self.speed_xyz[i]=vel
            if speed>2.4:
                self.failures.add('jump')
            if _magnitude(a)>1.e-7 or a['peak_N']>1.e-7:
                self.failures.add('direct_food_force')
            nz=a['nz']
            j=face(a)
            other=1-j
            if abs(nz)<.60 and a['xyz'][2]>pan[2]+.065 and active==i:
                self.side_ok[i]=True
            if nz<-.85 and not self.turns[i]:
                if not self.side_ok[i] or f.set_frac<.84 or not f.done(0):
                    self.illegal[i]=True
                self.turns[i]=1
            if self.turns[i] and nz>.85:
                self.illegal[i]=True
            contact=on_pan(a,pan) and pulse(row,name(i),'Crepe')>1.e-9
            if contact:
                count_open+=1
                if self.delivery[i]:
                    self.failures.add('reused_portion')
                # Gravity, material mobility and orbital discharge determine wetting.
                mobility=(1-f.set_frac)**2
                f.wet+=(1-f.wet)*(1-exp(-mobility*(.75+.07*min(12.,g.swirl[i]))*dt))
                qpan=400.*A*f.wet*(row['pan_C']-f.temp[j])*dt
                q[i][j]+=qpan
                self.pan_J+=qpan
                f.pan_J+=qpan
                f.side_s[j]+=dt
                if i==0:
                    faces[j]=min(1.,f.wet*abs(nz))
            elif supports[i]==TRAY:
                qplate=dt*.87*(self.tray_C-f.temp[j])
                qdish-=qplate
                q[i][j]+=qplate
                f.plate_J+=qplate
            elif type(supports[i]) is int:
                h=supports[i]
                k=1-face(ps[h])
                dq=dt*.83*(self.films[h].temp[k]-f.temp[j])
                q[i][j]+=dq
                q[h][k]-=dq
                f.stack_J+=dq
                self.films[h].stack_J-=dq
            in_oven=dist(a['xyz'],RACK)<.14
            for side in (j,other):
                if (side==j and (contact or supports[i] is not None)) or (side==other and i in covering):
                    continue
                qa=dt*18.*A*((air if in_oven else 22.)-f.temp[side])
                if in_oven:
                    self.air_J+=qa
                f.air_J+=qa
                q[i][side]+=qa
        self.tray_C+=qdish/(390*.85)
        if count_open>1:
            self.failures.add('multiple_portions_on_pan')
        for f,dq in zip(self.films,q):
            f.integrate(dq,dt)
        self.dish_J=qdish
        if packet is not None:
            # Salt is a separate nonvolatile solute, adding .033 g per portion
            # to the existing 524 g thermal inventory. Temperature impact ignored.
            self.films.append(Film())
            self.turns.append(0)
            self.side_ok.append(False)
            self.illegal.append(False)
            self.suction.append(0)
            self.delivery.append(False)
            self.damage.append(0.)
            self.speed_xyz.append((0.,0.,0.))
        count=len(ps)
        side_s=[s for f in self.films for s in f.side_s]
        coldest=min((f.temp[2] for f in self.films),default=22.)
        intact=sum(1 for i in supported if self.damage[i]<1. and self.suction[i]>=2 and abs(ps[i]['nz'])>.94 and dist(ps[i]['xyz'][:2],tray[:2])<.048)
        hot_count=sum(f.done(0) and f.done(1) for f in self.films)
        served=pulse(row,TRAY,'ENDish')>1.e-9 and dist(row['plate_xyz'],tray)<.035
        garnish=[float(served and (pulse(row,n,TRAY)>1.e-9 or pulse(row,n,'ENDish')>1.e-9)) for n in GARNISH]
        self.signals=dict(lemon_plate_frac=sum(garnish[:-1])/WEDGES,sugar_plate_frac=garnish[-1],mix_speed_m_s=g.speed, batter_composition_cv=g.cv, batter_lump_frac=g.lump_frac,
                          pan_C=row['pan_C'], paper_contact_N=g.force,pan_oil_g=float(g.oil),
                          face_a_contact_frac=faces[0],face_b_contact_frac=faces[1],
                          distinct_pancake_count=count,min_face_contact_s=min(side_s,default=0.),
                          max_face_contact_s=max(side_s,default=0.),holding_oven_s=self.hold,
                          both_faces_browned_count=int(hot_count),intact_pancake_count=intact,
                          min_pancake_C=coldest,active_power_W=row['power_W']+oven['power_W'],
                          unheld_fraction=1.-float(active is not None)/N,support_fraction=len(supported)/N,
                          max_speed_m_s=max(speeds,default=0.),oven_C=air,tray_C=self.tray_C)
        return packet
