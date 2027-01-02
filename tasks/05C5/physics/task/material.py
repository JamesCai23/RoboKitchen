"""Conservative finite volumes for the bowl, transfer spoon and four tumblers.
Mass is g, temperature Celsius, air is entrained volume at ambient pressure (mL).
"""
import math
import numpy as np

ROOM = 21.0
DT = .05
WHITE, SUGAR, CACAO, CREAM, FLAKE = range(5)
DENSITY = np.array([1.035, 1.59, 1.28, 1.00, 1.28])
SPECIFIC_ML = 1/DENSITY
CP = np.array([3.8, 1.25, 1.8, 3.45, 1.8])
ISSUE = np.array([198., 25., 150., 60., 8.])
A = np.array
WPOS = A([1.86, -.19, .954])
BPOS = A([1.85, .085, .954])
MW = A([1.85, .495, .970])
# Sliding panel outside the 145 mm front edge, clear of the roof and controls.
GATE_OPEN = MW + [0., -.154, .265]
GATE_CLOSED = MW + [0., -.154, .112]
TRAY = A([1.92, -.515, .961])
COLD = A([1.10, 2.076, 1.612])
SUG = A([1.69, -.215, .955])
CRM = A([2.105, -.30, .955])
FLK = A([2.105, -.52, .955])
OFF = A([[-.051,-.050,.007],[.051,-.050,.007],[-.051,.050,.007],[.051,.050,.007]])
PARK = {'Whisk': A([2.08,-.10,.981]), 'Blade': A([2.09,.045,.978]),
        'Spoon': A([2.08,.18,.970]), 'Grater': A([2.045,-.725,.957])}
NAMES = ('white','mix','wire','smear','sugar','cream','spoon','glass0','glass1','glass2','glass3') + tuple(f'{prefix}{i}' for prefix in ('cap','curls') for i in range(4))
# Inner spoon section has elliptical semiaxes X,Y times (height/H)^P.
SX,SY,SH,SP,SB=.037,.026,.032,.40,.0015
LIP=A([0.,-SY,SB+SH])
BRIM_ML=math.pi*SX*SY*SH*1.e6/(1.+2.*SP)
SPOON_ML=.93*BRIM_ML


class Volume:
    def __init__(self):
        self.g = np.zeros(5,dtype=np.float64)
        self.footprint=None
        self.films=None
        self.drops=[]
        self.sag=0.
        self.air = self.peak = self.drag = self.indent = self.set = 0.
        self.core = self.skin = self.wall = ROOM
        self.ripple = self.mixed = 0.
        self.chill = self.material_s = self.rejected_J = 0.

    @property
    def ml(self):
        if self.g[SUGAR] and self.g[SUGAR]==self.g.sum():
            return self.g[SUGAR]*30./25.  # dry bulk before dissolving
        return self.air + float(self.g @ SPECIFIC_ML)

    @property
    def phi(self):
        return self.air/max(.001,self.ml)

    @property
    def eta(self):
        return self.viscosity(self.phi,self.g.sum())

    def viscosity(self,phi,mass):
        # Effective low-shear viscosity, Pa s. Foam films, crystal network and fat.
        fat = self.g[CACAO]/max(.001,mass)
        return .012 + 1.5*fat + 5*phi**3 + 18*self.set**2 + 2*self.g[CREAM]/max(.01,mass)

    def give(self, dest, grams, draw_C=None):
        mass = self.g.sum()
        if mass < 1.e-8 or grams <= 0:
            return 0.
        frac = min(1.,grams/mass)
        dm = self.g*frac
        cap = float(dm @ CP)
        prev = float(dest.g @ CP)
        if cap:
            dest.core = (dest.core*prev+(self.core if draw_C is None else draw_C)*cap)/(prev+cap)
            dest.skin = (dest.skin*prev+(self.skin if draw_C is None else draw_C)*cap)/(prev+cap)
            dest.peak = (dest.peak*prev+self.peak*cap)/(prev+cap)
            dest.mixed = (dest.mixed*prev+self.mixed*cap)/(prev+cap)
        da = self.air*frac
        self.g -= dm
        self.air -= da
        dest.g += dm
        dest.air += da
        return float(dm.sum())

    def cool(self, cold, dt, rate=1.):
        if self.g.sum()<.001:
            return
        # 3 nodes: air to glass, glass to skin, skin to centre. Capacity in J/K.
        cap = self.g@CP
        h = dt*rate
        q_amb = (.20 if cold else .095)*((4. if cold else ROOM)-self.wall)*h
        q_wall = .53*(self.wall-self.skin)*h
        q_core = .42*(self.skin-self.core)*h
        self.wall += (q_amb-q_wall)/97.
        self.skin += (q_wall-q_core)/max(1.,.32*cap)
        self.core += q_core/max(1.,.68*cap)
        self.rejected_J -= q_amb
        self.chill += dt if cold else 0.
        self.material_s += h if cold else 0.
        eq = min(1.,max(0.,(22.-self.core)/13.))*min(1.,self.g[CACAO]/max(.01,.30*self.g.sum()))
        self.set += (eq-self.set)*(-math.expm1(-h/520.))
        self.air *= math.exp(-h*(1.-self.set)*1.7e-5)

    def record(self):
        # Resolve the same measured volume once for all four recorded
        # quantities. Never cache it across a transfer or physics step.
        ml=self.ml
        phi=self.air/max(.001,ml)
        eta=self.viscosity(phi,self.g.sum())
        return dict(g=self.g,air_ml=self.air,air_fraction=phi,volume_ml=ml,
                    core_C=self.core,surface_C=self.skin,glass_C=self.wall,
                    viscosity_Pa_s=eta,structure=self.set,peak_m=self.peak,
                    spoon_indent_m=self.indent,chill_s=self.chill,material_s=self.material_s,
                    spoon_deposits=self.drops,heat_to_ambient_J=self.rejected_J,mixed=self.mixed)


class Batch:
    def __init__(self):
        self.v = {n:Volume() for n in NAMES}
        self.v['white'].g[WHITE] = ISSUE[WHITE]
        self.v['sugar'].g[SUGAR] = ISSUE[SUGAR]
        self.v['cream'].g[CREAM] = ISSUE[CREAM]
        from .layers import Films
        self.v['mix'].films=Films()
        from .drag import Shafts,Remnants
        self.shafts=Shafts()
        self.chips=Remnants()
        self.wet_height=dict(wire=0.,smear=0.)
        self.solid = np.full(15,10.)
        self.block_C = np.full(15,ROOM)
        self.weights = np.linspace(.90,1.1,15)
        from .service import Topping
        self.tops=[Topping(i) for i in range(4)]
        self.shaving = float(ISSUE[FLAKE])
        self.max_load_ml=0.
        self.max_error=0.
        self.impact=0.
        self.chip_load=np.zeros(4)
        self.spoon_tip=None
        self.parcels=[]
        self.rasp={}
        self.contact={}
        self.handoffs=[]
        self.heated_J = self.beat_J = self.fold_J = self.gentle_J = 0.
        self.vapor = 0.
        self.clock = 0.
        self.dense = [Volume() for _ in range(4)]
        self.flow = self.load = self.motor = self.power = self.grate = 0.
        self.flow_target = None
        self.stir_m = self.spin = self.first_g = self.fold_g = 0.
        self.stir_intervals = []
        self.events = {}

    def balance(self):
        total = np.asarray([v.g for v in self.v.values()]).sum(0)
        total[CACAO] += self.solid.sum()
        total[FLAKE] += self.shaving+sum(t.air_g for t in self.tops)
        for parcel in self.parcels:total+=parcel['vol'].g
        total[WHITE] += self.vapor
        return total-ISSUE

    def heat(self,watt,dt):
        self.power = watt
        self.heated_J += watt*.49*dt
        mix = self.v['mix']
        # Each 10 g cell receives microwave absorption, with 32 J/g latent heat.
        for i in range(15):
            mass = self.solid[i]
            q = watt*.49*dt*self.weights[i]/15
            if mass <= 1.e-8:
                mix.skin += q/max(.1,mix.g@CP)
                continue
            q -= .018*(self.block_C[i]-ROOM)*dt
            sensible = max(0.,(32.-self.block_C[i])*1.8*mass)
            use = min(q,sensible)
            self.block_C[i] += use/(1.8*mass)
            q -= use
            dm = min(mass,max(0.,q/32.))
            if dm:
                old = mix.g@CP
                mix.skin = (mix.skin*old+32.*dm*1.8)/(old+dm*1.8)
                mix.g[CACAO] += dm
                self.solid[i] -= dm
                q -= dm*32.
            if q > 0:
                mix.skin += q/max(.1,mix.g@CP)
        if mix.g[WHITE]>1.e-8:
            mix.films.exchange(mix,dt)
        elif mix.g[CACAO]>1.e-8:
            cap=max(1.,mix.g@CP)
            exchange=.45*(mix.skin-mix.wall)*dt
            mix.skin-=exchange/cap
            mix.wall+=(exchange-.095*(mix.wall-ROOM)*dt)/180.
            mix.core=mix.skin

    def whip(self,omega,dip,vel,dt,power,torque):
        v = self.v['white']
        drag = torque/.011
        self.load += drag*dt/DT
        self.beat_J += power*dt
        v.skin+=power*dt/(v.g@CP)
        v.core=v.skin
        if power<=0:return
        sugar = min(1.,v.g[SUGAR]/24.5)
        v.air += max(0.,(530.+100.*sugar)-v.air)*(-math.expm1(-2.8*power*dt))
        v.peak += (.003+.030*v.phi**2*(.44+.56*sugar)-v.peak)*min(1.,dt*(.8+power)*dip)
        v.ripple = min(1.,v.ripple+drag*dt*9.)

    def stir(self,vol,speed,dip,dt,xy,velocity):
        drag = min(1.5,(.35+vol.eta*.22)*speed)*dip
        self.load += drag
        power = drag*speed
        if vol is self.v['mix']:
            self.stir_m += speed*dt*dip
            if vol.g[WHITE]>.01:
                self.fold_J += power*dt
                if speed < .29:
                    self.gentle_J += power*dt
                vol.films.shear(vol,xy,velocity,dip,power*dt,dt)
        vol.ripple = min(1.,vol.ripple+speed*dip*dt*3)
        vol.drag = speed*dip
        return drag

    def transfer(self,source,target,grams):
        src=self.v[source]
        if target=='spoon':
            space=max(0.,SPOON_ML-self.v[target].ml)
            grams=min(grams,space*src.g.sum()/max(1.e-12,src.ml))
        if source=='mix' and src.films.revision and grams>0 and src.g.sum()>1.e-8:
            dm=src.films.withdraw(src,self.v[target],float(grams))
        else:
            dm=src.give(self.v[target],float(grams))
        self.max_load_ml=max(self.max_load_ml,self.v['spoon'].ml)
        if self.max_load_ml>SPOON_ML+1.e-8:raise ArithmeticError('spoon overfill')
        self.flow += dm/DT
        self.flow_target = target if dm>0 else self.flow_target
        return dm

    def pour(self,dest,tip,grams):
        vol=Volume()
        dm=self.v['spoon'].give(vol,float(grams))
        if dm>0:
            self.flow+=dm/DT
            self.flow_target=dest
            self.parcels.append(dict(vol=vol,xyz=tip.copy(),dest=dest,vz=-.12))
        return dm

    def tick(self):
        self.shafts.reset()
        self.impact=0.
        self.chip_load=np.zeros(4)
        self.rasp={}
        self.contact={}
        self.flow = self.load = self.motor = self.power = self.grate = 0.
        self.flow_target = None
        for v in self.v.values():
            v.ripple *= .93
            v.drag = 0.
            v.indent *= math.exp(-DT/(.7+15*v.set))

    def record(self):
        return dict(rotors=self.shafts.record(),block_motion=self.chips.record(),wetted_m=self.wet_height,films=self.v['mix'].films.record(),interfaces=[t.record() for t in self.tops],spoon_limit_ml=SPOON_ML,
                    max_spoon_ml=self.max_load_ml,spoon_contact=self.contact,grater_contact=self.rasp,
                    in_flight=[dict(xyz=o['xyz'],g=o['vol'].g,dest=o['dest'],vz=o['vz']) for o in self.parcels],
                    impact_N=self.impact,volumes={n:v.record() for n,v in self.v.items()},solid_g=self.solid,
                    chocolate_C=self.block_C,shaving_stock_g=self.shaving,
                    absorbed_J=self.heated_J,whisk_work_J=self.beat_J,
                    fold_work_J=self.fold_J,gentle_work_J=self.gentle_J,
                    stir_travel_m=self.stir_m,microwave_intervals=self.stir_intervals,
                    first_foam_g=self.first_g,remaining_fold_g=self.fold_g,
                    flow_g_s=self.flow,material_drag_N=self.load,motor_rad_s=self.motor,
                    microwave_W=self.power,grating_g_s=self.grate,
                    moisture_in_white_g=ISSUE[WHITE]*.88-self.vapor,
                    evaporated_g=self.vapor,balance_g=self.balance())
