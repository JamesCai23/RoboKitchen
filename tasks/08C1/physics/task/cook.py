"""08C1. SI mechanics, grams for material accounting, Celsius for conduction."""
import time, math, json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import msgspec.json
from math import pi,sin,cos,sqrt,exp
G=9.81
DT=1/240
A=np.array
LOTS=json.loads((Path(__file__).resolve().parent.parent/'amounts.json').read_text())['lots']
def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(f'Unsupported observation type {type(x)!r}')

def pack(value):
    # Both halves of a tick and the standalone metadata use the same codec.
    return msgspec.json.encode(value,enc_hook=encode)

def save(file,x):
    data=pack(x)
    if Path(file).write_bytes(data)!=len(data):raise IOError(f'short write: {file}')
def radial(n,r,phase=0):
    i=np.arange(n)
    return np.array([np.cos(i*2.4+phase),np.sin(i*2.4+phase)]).T*(r*np.sqrt((i+.5)/n))[:,None]

# Centre of interior floor, available radius, depth and tare kg. Six guided load cells.
stations={
 'rice':(-.235,.179,.967,.119,.105,1.19),'poach':(.235,.179,.967,.108,.046,.87),
 'boil':(-.887,.125,.923,.069,.09,.57),'bath':(1.233,.109,.923,.071,.09,.32),
 'dish':(.66,.195,.924,.139,.037,.78),'board':(.987,.159,.932,.151,.0,.77),
 'lidrack':(-.62,.173,.916,.127,0,0),'eggs':(-1.064,.13,.921,.08,.024,0),
 'waste':(1.213,.309,.921,.094,.071,0),'jug':(.142,.411,.919,.055,.00451,0),
 'herbs':(-.87,.327,.921,.085,.05,0),'finish':(-1.04,.321,.921,.059,.034,0),
 'bay':(.323,.408,.927,.06,.018,0),
 'oil':(-1.268,.084,.922,.036,.042,0),'mince':(-1.183,.233,.922,.057,.068,0),
 'spice':(-1.28,.343,.922,.05,.03,0),'grain':(-1.418,.104,.922,.074,.079,0),
 'water':(-1.475,.287,.922,.061,.103,0),'kettle':(-1.649,.159,.922,.066,.098,0),
 'dairy':(-1.153,.361,.922,.047,.078,0)}
BEAMS=list(stations)[:6]
class Scales:
    def __init__(self):
        self.rest=A([stations[k][:3] for k in BEAMS])
        self.x=self.rest.copy()
        self.v=np.zeros_like(self.x)
        self.m=A([stations[k][5] for k in BEAMS])[:,None]
        self.stiffness=142**2*self.m
        self.damping=255*self.m
        self.weight=self.m[:,0]*G
        self.live=None
        self.mover=None
        self.support=np.zeros(6)
        self.peak=0
        self.work=0
    def advance(self,loads,schedule=None):
        # Kelvin-Voigt pads. Loaded deflection and velocity feed back into food contacts.
        # Two-axis guide takes moments. Lift carriage uses force control on a free beam.
        m=self.m
        for i in range(12):
            if schedule is not None:loads=schedule[i]
            f=(self.rest-self.x)*self.stiffness-self.v*self.damping
            f[:,2]+=self.weight
            if self.mover is not None:
                j,target=self.mover
                q=(target-self.x[j])*2200-79*self.v[j]
                f[j]=m[j,0]*q
                f[j,2]+=G*m[j,0]+loads[j]
                f[j]=np.clip(f[j],-45,45)
                self.peak=max(self.peak,float(abs(f[j]).max()))
                self.work+=float(f[j]@self.v[j])*DT
            if i==11:self.support=f[:,2].copy()
            f[:,2]-=loads
            if self.live is None:
                a=f/m
                a[:,2]-=G
                self.v+=DT*a
                self.x+=DT*self.v
            else:
                self.live.integrate(f,self.x,self.v)
    def snap(self):
        return dict(floor=self.x.copy(),velocity=self.v.copy(),support_N=self.support.copy(),
                    lift_peak_N=self.peak,lift_net_J=self.work)

class Heat:
    def __init__(self):
        self.pan=self.bed=self.core=21.
        self.milk=8.
        # Stainless dipper, shank, wooden grip and the liquor it actually holds.
        self.jug=self.shank=self.grip=self.reserve=21.
        self.bath_to_jug_W=self.reserve_to_jug_W=self.shank_W=0.
        self.bath_to_jug_J=self.reserve_to_jug_J=0.
        self.cracker=self.knife=self.fork=self.paddle=21.
        self.fish=9.
        self.mid=8.
        self.water=20.
        self.bath=6.
        self.shell=15.
        self.white=14.
        self.yolk=13.
        self.sauce=21.
        self.power=[0.,0.,0.]
        self.gel=self.hyd=self.soft=self.brown=self.flake=self.albumen=self.set_yolk=0.
        self.mixed=self.condensate=self.pressure=self.uncovered=self.simmer=self.poached=self.boiled=0.
        self.standing=self.steamed=self.air=self.plunge=0.
        self.fry=self.bloom=self.dryout=self.egg_hot=0.
        self.loss=Counter()
        self.energy=np.zeros(3)
        self.time=0.
        self.egg_on=self.fish_on=self.stand=False
        self.rinsed=0.
        self.coating=0.
        self.reheat=0.
        self.service=21.
        self.poured=0.
        self.last_g=0.
    def dipper(self,s,h):
        # Estimated 56 g stainless bowl, 19 g steel stem and 9 g wood.
        # Heat capacities in J/K. Each exchange removes the same J it adds.
        def flux(a,b,ca,cb,K):
            return (a-b)*K/(1+h*K*(1/ca+1/cb))
        r,H=stations['jug'][3:5]
        A0=pi*r*r
        pool=s.mass['poach']
        cup=s.mass['jug']
        cm=420+3.93*pool['milk']+4.18*pool['exudate']
        cr=3.93*cup['milk']+4.18*cup['exudate']
        wet=0.
        if s.dip:
            depth=s.dip['free_m']-(s.hand[2]-.00065)
            if depth>0:
                wet=pi*(r+.00075)**2+2*pi*(r+.00075)*min(depth,H+.00065)
        # Pool convection outside, held milk inside, still air on dry faces.
        self.bath_to_jug_W=flux(self.milk,self.jug,cm,28.,620.*wet)
        self.milk-=h*self.bath_to_jug_W/cm
        self.bath_to_jug_J+=h*self.bath_to_jug_W
        self.reserve_to_jug_W=0.
        inside=0.
        if cr>1.e-7:
            inside=A0
            if s.motion and s.motion[0]=='jug' and s.angle>.01:
                from .liquid import depths
                c,d=depths(r,H,s.angle,cup['milk']/1.03+cup['exudate'])
                x=np.clip(-c/(r*d),-1.,1.)
                inside=r*r*(math.acos(x)-x*sqrt(1-x*x))
            self.reserve_to_jug_W=flux(self.reserve,self.jug,cr,28.,320.*inside)
            self.reserve-=h*self.reserve_to_jug_W/cr
            self.reserve_to_jug_J+=h*self.reserve_to_jug_W
            self.reserve-=h*flux(self.reserve,21.,cr,1.e9,21.*inside)/cr
        # Axial conductance k A / L with k ~16 W/(m K), diameter 6.2 mm.
        self.shank_W=flux(self.jug,self.shank,28.,9.5,16*pi*.0031**2/.042)
        wood_W=flux(self.shank,self.grip,9.5,15.,.003)
        air_W=10*max(0.,2*A0+4*pi*r*H-wet-inside)*(self.jug-21.)
        self.jug+=h*(self.bath_to_jug_W+self.reserve_to_jug_W-self.shank_W-air_W)/28.
        self.shank+=h*(self.shank_W-wood_W-.016*(self.shank-21.))/9.5
        self.grip+=h*(wood_W-.032*(self.grip-21.))/15.
    def step(self,s,h=.05):
        self.time+=h
        d=s.mass['dish']
        grams=sum(d.values())
        if grams>0:
            if grams>self.last_g:
                self.service+=(self.bed-self.service)*(grams-self.last_g)/grams
            self.last_g=grams
            self.service-=(self.service-21)*h*.0011
            for key,l,c in [('fish','smoked_haddock',.006),('white','egg',.013)]:
                if d[l]:
                    q=(self.service-getattr(self,key))*c*h
                    setattr(self,key,getattr(self,key)+q)
                    self.service-=q*d[l]/grams
        m=s.mass
        if s.dip or self.bath_to_jug_J or m['jug']['milk']:
            self.dipper(s,h)
        r=m['rice']
        a=r['onion']
        grain=r['long_grain_rice']
        wet=r['rice_water']
        covered=s.lid
        self.energy+=A(self.power)*h
        # Pan, bed surface and interior, finite bath and fish muscle, egg radial shells.
        if self.power[0] or self.pan>21.1 or a:
            C=50+3.6*a+grain*1.5+wet*4.18+3.8*r['milk']
            q=(self.pan-self.bed)*(28 if wet<100 else 95)
            Q=(self.bed-self.core)*(12 if wet<80 else 42)
            self.pan+=h*(self.power[0]-q-1.52*(self.pan-21))/575
            vap=0.
            if a>0 and not grain:
                vap=min(a*.005,max(0,self.bed-82)*.0028)
                s.evap('rice','onion',vap*h)
                self.soft+=(1-self.soft)*max(0,self.bed-65)*h/3450
                self.fry+=h*(self.bed>82)
                if r['turmeric']>1:
                    self.brown+=(1-self.brown)*max(0,self.bed-106)*h/7000
                    self.bloom+=h*(self.bed>90)
            if wet>0:
                vapor=max(0,self.bed-86)*.003
                self.pressure+=(vapor*1200-(1.8 if covered else 45)*self.pressure)*h/(1+45*h)
                if covered:
                    self.condensate+=vapor*.85*h
                vap=min(wet/h,vapor*(.15 if covered else 1))
                s.evap('rice','rice_water',vap*h)
                if grain:
                    rate=max(0,min(1,(self.core-56)/34))
                    gain=min(max(0,wet-self.hyd)*.006,rate*max(0,grain*1.91-self.hyd)*.005)
                    self.hyd+=gain*h
                    self.gel+=h*rate*min(1,self.hyd/440)*(1-self.gel)/95
                if covered and self.bed>93 and self.power[0]: self.simmer+=h
                if self.stand:
                    self.standing+=h
                    if not covered:self.uncovered+=h
            self.bed+=h*(q-Q-(.44 if covered else 3.1)*(self.bed-21)-vap*2250)/(.59*C)
            self.core+=h*Q/(.41*C)
            if wet>0 and self.bed>100.:
                s.evap('rice','rice_water',(self.bed-100)*.59*C/2250)
                self.bed=100.
            if s.mass['rice']['smoked_haddock']>0:
                d=(self.bed-self.fish)*h*.007
                self.fish+=d
                self.bed-=d*840/(.59*C)
            if s.mass['rice']['egg']>0:
                d=(self.bed-self.white)*h*.011
                self.white+=d
                self.bed-=d*610/(.59*C)
        if m['poach']['milk']>0:
            q=(self.milk-self.fish)*12 if m['poach']['smoked_haddock']>0 else 0.
            vap=max(0,self.milk-70)*.002
            s.evap('poach','milk',vap*h)
            self.milk+=h*(min(self.power[1],max(0,250+(88-self.milk)*90))-q-2.8*(self.milk-21)-2250*vap)/(420+3.93*m['poach']['milk'])
            if self.fish_on and self.milk>=78:self.poached+=h
        else:q=0.
        if s.fishMoved:
            b=(self.fish-self.mid)*5.5
            self.fish+=h*(q-b-(0 if q else .82*(self.fish-21)))/410
            self.mid+=h*b/610
            self.flake+=h*(1-self.flake)*max(0,self.mid-48)/1720
            if q and self.fish_on:
                s.evap('poach','smoked_haddock',max(0,self.fish-62)*.00065*h,liquid=True)
        if m['boil']['egg_water']>0:
            f=(self.water-self.shell)*18 if m['boil']['egg'] else 0.
            self.water+=h*(self.power[2]-f-2.6*(self.water-21))/(290+4.18*m['boil']['egg_water'])
            if self.water>100:
                s.evap('boil','egg_water',(self.water-100)*(290+4.18*m['boil']['egg_water'])/2250)
                self.water=100.
            if self.egg_on and self.water>=94:self.boiled+=h
        else:f=0.
        if m['bath']['egg']:
            f=(self.bath-self.shell)*33
            self.bath-=h*f/(750*4.18)
            self.plunge+=h
        if s.eggsMoved:
            q=(self.shell-self.white)*8
            b=(self.white-self.yolk)*1.04
            self.shell+=h*(f-q-(0 if f else .46*(self.shell-21)))/80
            self.white+=h*(q-b)/445
            self.yolk+=h*b/216
            self.albumen+=h*(1-self.albumen)*max(0,self.white-60)/1070
            self.set_yolk+=h*(1-self.set_yolk)*max(0,self.yolk-63)/540
        self.bath+=(21-self.bath)*h*.000045

from . import support
from .transfer import Transfer
from .separate import Separate
from .liquid import Pour

class Cook(Transfer,Separate,Pour):
    beams=BEAMS
    stations=stations
    def __init__(self,case,full,folder):
        # Import SciPy during initialization, never during the live fold.
        from .grains import Columns,library
        library()
        self.column_type=Columns
        self.case,self.full,self.folder=case,full,folder
        self.rng=np.random.default_rng(801)
        self.t=0
        self.heat=Heat()
        self.s=Scales()
        self.mass=defaultdict(Counter)
        self.loss=Counter()
        self.transfer=[]
        self.on=defaultdict(list)
        self.pos={}
        self.vel={}
        self.kind={}
        self.lot={}
        self.grams={}
        self.yaw={}
        self.lean={}
        self.fishMoved=self.eggsMoved=False
        self.lid=False
        self.held=[]
        self.tool=None
        self.frc=np.zeros(3)
        self.motion=None
        self.press=0.
        self.work=self.peak=self.scrape=self.shock=self.flow=self.force=self.impact=0.
        self.action='reset'
        self.cut=np.zeros((4,2))
        self.skin=np.zeros(3)
        self.bend=np.zeros((3,4))
        self.dip=None
        self.jet=[]
        self.strike=None
        self.peel=np.zeros(4)
        self.split=np.zeros(3)
        self.log=[]
        self.clock=[]
        self.drops=[]
        self.feedback=np.zeros(6)
        self.mix_s=self.reserve=self.drain=0.
        self.o=None
        self.retake=None
        self.check=None
        self.current=None
        self.inputs={k:v['total_g'] for k,v in LOTS.items()}
        # Touch the partition workspace at reset, before control begins.
        # This is empty storage only. Actual kernel geometry is solved at
        # handoff using the final hydration, height and stirring phase.
        self.partition_buf=np.empty((max(2,int(self.inputs['long_grain_rice']*31.8)),5,6,3),'d')
        self.partition_buf.fill(0.)
        for k,w in zip(['oil','mince','grain','water','kettle','dairy','bath'],['vegetable_oil','onion','long_grain_rice','rice_water','egg_water','milk','cold_bath_water']):
            self.mass[k][w]=self.inputs[w]
        for k in ['turmeric','ground_coriander','curry_powder','salt']:self.mass['spice'][k]=self.inputs[k]
        for k in ['parsley','fresh_coriander']:
            self.mass['herbs'][k]=10.
            self.mass['finish'][k]=2.
        for i,g in enumerate(LOTS['egg']['body_masses_g']):
            x,y=(i%2-.5)*.054,(i//2-.5)*.054
            self.add('E'+str(i),'eggs','shell','egg',6.4,[x,y,0])
            for j in range(4):self.add(f'W{i}{j}','eggs','wedge','egg',(g-6.4)/4,[x,y,0])
        for i,g in enumerate(LOTS['smoked_haddock']['body_masses_g']):
            y=(i-1)*.053
            self.add('S'+str(i),'board','skin','smoked_haddock',6.3,[0,y,0])
            self.add('B'+str(i),'board','bones','smoked_haddock',.7,[0,y,.001])
            for j in range(7): self.add(f'F{i}{j}','board','flake','smoked_haddock',(g-7)/7,[(j-3)*.019,y,.0016])
        for i,g in enumerate([.24,.29]):self.add(f'L{i}','bay','bay','bay_leaf',g,[(i-.5)*.035,0,.001])
        self.add('lid','lidrack','lid','steel',410,[0,0,0])
        self.vessel='rice'
        self.maxerr=0.
        self.boot=time.monotonic()
        self.home()
        self.angle=0.
        self.turn=defaultdict(float)
        self.turnvel=defaultdict(float)
        self.strip_J=np.zeros(3)
        self.cut_J=np.zeros((4,2))
        self.separated=set()
        self.lateral={}
        self.skin_view=False
        self.wash_in=self.wash_out=self.jaw=self.omega=self.moment=0.
        self.lip=None
        self.target=None
        self.hit_sub=0
        self.crack=np.zeros(4)
        self.pad_contact=None
        self.griplog=[]
        self.captured=[]
    def home(self):
        load=self.load()
        self.s.x[:,2]=self.s.rest[:,2]-load/(142**2*self.s.m[:,0])
        self.s.support=self.s.m[:,0]*G+load
        self.dynamic=[]
        self.caught=None
        self.bin={}
        self.spill=Counter()
        self.anchor=None
    def center(self,k):
        if k in BEAMS:return self.s.x[BEAMS.index(k)]
        if self.motion and k==self.motion[0]:return self.hand
        if k=='hand':return self.hand
        if k=='flight':return self.center(self.target)
        return A(stations[k][:3],float)
    def add(self,n,k,kind,lot,g,p):
        self.on[k].append(n)
        self.kind[n]=kind
        self.pos[n]=A(p,float)
        self.vel[n]=np.zeros(3)
        self.lot[n]=lot
        self.grams[n]=g
        self.yaw[n]=self.lean[n]=0.
        self.mass[k][lot]+=g
    def evap(self,k,l,g,liquid=False):
        g=min(g,self.mass[k][l])
        self.mass[k][l]-=g
        if liquid:self.mass[k]['exudate']+=g
        else:self.loss[l]+=g
    def move_mass(self,a,b,l,g):
        assert self.mass[a][l]+1e-6>=g,(a,b,l,g,self.mass[a][l])
        self.mass[a][l]-=g
        if abs(self.mass[a][l])<1.e-8:self.mass[a][l]=0.
        self.mass[b][l]+=g
    def ledger(self):
        total=Counter()
        for k,c in self.mass.items():total.update(c)
        total.update(self.loss)
        for l,g in self.drops:total[l]+=g
        total['smoked_haddock']+=total['exudate']
        err=max(abs(g-total[l])for l,g in self.inputs.items())
        self.maxerr=max(err,self.maxerr)
        assert err<1e-4,(err,total)
        return dict(locations={k:dict(c)for k,c in self.mass.items()if sum(c.values())>.00001},evaporated_g=dict(self.loss),max_error_g=self.maxerr)
    def load(self):
        return A([sum(self.mass[k].values())*.00981 for k in BEAMS])+self.feedback
    def obs(self,defer_contacts=False):
        return dict(tick=self.t,material_s=self.heat.time,action=self.action,beam=self.s.snap(),loads_N=self.load(),
              heat=vars(self.heat),mobile=self.motion,tool=self.tool,grip=self.held,force_N=self.frc,
              contact=self.pad_contact,pressure_Pa=self.press,work_J=self.work,peak_N=self.peak,impact_Ns=self.shock,scrape_W=self.scrape,flow_g_s=self.flow,
              cut_depth_m=self.cut,cut_J=self.cut_J,strip_J=self.strip_J,turn=dict(self.turn),lean=self.lean,yaw=self.yaw,
              pour_rad=self.angle,lip_m=self.lip,moment_Nm=self.moment,wash_g_s=[self.wash_in,self.wash_out],
              jets=[dict(point_m=p,velocity_m_s=v,grams=dict(lot),C=t) for p,v,lot,t in self.jet],
              strike_m=self.strike,
              jaw_closure=self.jaw,flight_receiver=self.target,detached=sorted(self.separated),
              lateral_compression_m=self.lateral,dish_contacts=None if defer_contacts else support.check_support(self,'dish'),dip=self.dip,bend=self.bend,peel=self.peel,skin=self.skin,bonds_broken=self.split,lid_contact=self.lid,
              positions={k:{n:self.pos[n] for n in v} for k,v in self.on.items() if v},
              velocities={n:v for n,v in self.vel.items() if v.any()},ledger=self.ledger())
    def tick(self,n=1,factor=1,schedule=None):
        for _ in range(n):
            requested=time.monotonic()
            if self.o:
                owner=self.o.owner
                solve_start,support_end=owner.submit(owner.advance,self.s,self.load(),schedule).result()
            else:
                solve_start=requested
                self.s.advance(self.load(),schedule)
                support_end=time.monotonic()
            for i in range(factor):self.heat.step(self)
            self.t+=1
            if self.check:self.check.tick(self)
            if self.o:self.o.tick(self,requested,solve_start,support_end)
            self.feedback*=0
            self.shock=self.scrape=self.flow=0.
            self.hit_sub=0
            self.pad_contact=None
            if self.retake:self.retake.after(self)
    def switch(self,n,a,b,p):
        self.on[a].remove(n)
        self.on[b].append(n)
        self.move_mass(a,b,self.lot[n],self.grams[n])
        if n.startswith('R'):
            for l,g in self.bin[n].items(): self.move_mass(a,b,l,g)
        self.pos[n]=p.copy()

    def height(self,k):
        # Continuum packing for swelling grain bed. No bed mass assigned to garnish.
        dry=self.mass[k]['long_grain_rice']
        if k=='dish' or self.bin:
            wet=self.mass[k]['rice_water']
        else:wet=self.heat.hyd
        return (dry*1.30+wet*1.22+self.mass[k]['onion']*.91)*1e-6/(pi*(stations[k][3]-.009)**2)


stations['rack2']=(-.025,.382,.926,.119,0,0)
