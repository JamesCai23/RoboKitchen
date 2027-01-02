"""06C2. SI mechanics, inventories in g, lumped finite volumes in J/K and C."""
from pathlib import Path
from math import pi, sin, cos, sqrt, exp, hypot, ceil, radians
from time import monotonic
import json
import numpy as np
from . import contact
from .service import Plate

Z=1.035
G=9.81
H=1/240
B=0.003
RHO=1150
SEED=62027
# Continuous validation intervals in the original 20 Hz control stream.
# Each key is a real control index, end exclusive. No motion is inserted.
# View changes stay in the same clock, file sequence and stereo stream.
WINDOWS={
    14095: (14177,'oven_2',     'inside'),    # baked surfaces, opening and removal
    15705: (15803,'twelve',     'rack'),      # final dust, strainer return
    15803: (15886,'seat_plate', 'service'),   # pickup, landing, fork approach
    15886: (15979,'split',      'section'),   # press, draw, lift, release and fork return
}
VIEWS={14133:'oven',14159:'aisle',15829:'plate',15930:'service'}
def V(x,y,z=Z):
    return np.array([x,y,z],float)
def up(h):
    return V(0,0,h)
def clip(a,b=0.,c=1.):
    return max(b,min(a,c))
def norm(x):
    return sqrt(float(x@x))
def rotate(x,a):
    c,s=cos(a),sin(a)
    return np.array([x[0]*c+x[2]*s,x[1],x[2]*c-x[0]*s])
def scalar(a):
    return a.tolist() if isinstance(a,np.ndarray) else a.item()
def js(x):
    return json.dumps(x,default=scalar,allow_nan=False)
BOARD=V(-.44,-1.37)
TRAY=V(.078,-1.334)
RACK=V(.773,-1.347,.0+Z+.029)
OVEN=V(0,.311,.482)
def grid(i,pitch):
    return V((i%4-1.5)*pitch,(i//4-1)*pitch,0)
def well(i):
    return grid(i,.105)+up(.002)
def home(i):
    return RACK+grid(i,.123)
def size(name):
    return {'mix':(.116,.095),'fruit':(.093,.079),'apple':(.048,.055),
        'satsuma':(.048,.055),'lemon':(.034,.036),'egg':(.035,.041),
        'glazing_egg':(.035,.041),'caster_sugar':(.048,.051)}[name]
def lip(name):
    r,h=size(name)
    return V(r,0,h)
def poolheight(name,mass):
    r,h=size(name)
    rho={'mix':.68,'fruit':1.105,'apple':.61,'satsuma':.71,'lemon':.3,
        'caster_sugar':.82}.get(name,1.03)
    return .005+mass*1e-6/(pi*(r-.006)**2*rho)
def load_lots():
    return {k:v['total_g'] for k,v in json.loads((Path(__file__).parents[1]/'amounts.json').read_text())['lots'].items()}
class Body:
    """Translational point of application at the bottom or working edge.
    Indexed fixtures constrain unactuated rotations. N, N m, J."""
    def __init__(self,name,p,g,limit=32):
        self.name,self.p,self.tare,self.limit=name,p.copy(),g,limit
        self.v=np.zeros(3)
        self.a=self.w=self.N=self.F=self.work=self.torque=self.impact=0.
        self.reaction=g*G/1000
        self.grip=False
    def substep(self,q,a,floor,m,held,effort):
        v=self.v
        old=self.p.copy()
        f=(48**2*(q-self.p)-92*v+up(G-effort/m))*m if held else np.zeros(3)
        f*=min(1.,self.limit/(norm(f)+1e-15))
        self.F=norm(f)
        self.grip=held
        v+=H*(f/m-up(G))
        dp=v*H
        self.p+=dp
        self.N=0.
        if self.p[2]<=floor and v[2]<=0:
            self.N=-m*v[2]/H
            self.impact=max(self.impact,m*max(0.,-v[2]-G*H-effort/m*H))
            self.p[2]=floor
            v[2]=0
            s=hypot(*v[:2])
            v[:2]*=max(0.,1-.42*self.N*H/(m*(s+1e-12)))
        self.slip=norm((self.p-old)[:2])/H
        self.reaction=self.N
        J=max(.00015,m*.004)
        self.torque=clip((31**2*(a-self.a)-60*self.w)*J,-1.8,1.8) if held else 0
        self.w+=self.torque*H/J
        self.a+=H*self.w
        self.work+=abs(float(dp@f))+abs(self.torque*self.w*H)
    def off(self):
        self.F=self.torque=0.
        self.grip=False

class Pie:
    def __init__(self,i):
        self.i=i
        self.shell=self.lid=self.fruit=self.edge=self.glaze=self.grains=self.snow=0.
        self.seal=self.vent=self.draw=self.depth=self.capdepth=0.
        self.slot='sheet'
        self.cap='sheet'
        self.thick=self.top=0.
        self.skin=self.filltemp=21.
        self.juice=self.crack=self.crumb=0.
        contact.reset(self)
        self.half=self.inclusions=None
        self.piece=self.cover=None
        self.bondwork=self.ventwork=0.
        self.sprays=[]
    def mass(self):
        return self.shell+self.lid+self.fruit+self.edge+self.glaze+self.grains+self.snow
    def pos(self,b):
        if self.slot=='tin':return b.tin.p+well(self.i)
        return self.piece.p
    def cap_pos(self,b):
        if self.cap in ('joined','seated'):return self.pos(b)+up(.022)
        return self.cover.p
    def volume(self):
        return self.fruit/1.105
    def centre(self,b):
        return self.pos(b)+up(.02)

class Heat:
    """Each well has conductive bottom, crimp, crown, fruit skin and core.
    Volumes share a steel bath coupled to a thermostat and to room air."""
    def __init__(self):
        self.air=self.metal=21.
        self.setpoint=21.
        self.chill=np.array([21.,21.])
        self.T=np.full((5,12),21.)
        self.water=np.zeros((5,12))
        self.ev=np.zeros((5,12))
        self.brown=np.zeros((3,12))
        self.structure=np.zeros((5,12))
        self.pressure=np.zeros(12)
        self.lift=np.zeros(12)
        self.loaded=False
        self.steam=self.input=self.loss=self.bake=self.chilltime=0.
        self.power=0.
    def load(self,b):
        shell,lid,fruit=np.array([(p.shell,p.lid+p.edge+p.glaze+p.grains,p.fruit) for p in b.pies]).T
        self.mass=np.array([.49*shell,.51*shell,lid,.38*fruit,.62*fruit])
        self.water=self.mass*np.array([.14,.13,.166,.44,.5])[:,None]
        self.gloss=np.array([p.glaze for p in b.pies])
        self.vents=np.array([p.vent for p in b.pies])
        self.seals=np.array([p.seal for p in b.pies])
        self.edges=np.array([1.06 if i%4 in (0,3) or i//4!=1 else .95 for i in range(12)])
        self.loaded=True
    def step(self,b,dt=.05):
        if b.wrapped:
            surface,core=self.chill
            j=2.1*(core-surface)
            self.chill+=dt*np.array([(j+2.8*(3-surface))/370,-j/970])
            self.chilltime+=dt
        elif b.sheet or self.chilltime:
            self.chill+=(21-self.chill)*(.0028*dt)
        door=clip(b.door/67)
        self.power=clip((self.setpoint-self.air)*380,0.,3400.)
        heatout=(self.air-21)*(3.4+115*door)
        self.input+=self.power*dt
        self.loss+=heatout*dt
        self.air+=(self.power-heatout)*dt/3500
        if not self.loaded:
            self.T[:3]+=(21-self.T[:3])*dt*.004
            return
        inside=(b.tin.p[1]>.13 and b.tin.p[2]<.69)
        air=self.air if inside else 21.
        if inside:self.bake+=dt
        bath=(air-self.metal)*(2.35 if inside else 2.8)
        T=self.T
        on=np.array([p.slot=='tin' for p in b.pies])
        k=np.array([.084,.12,.16,.009,0.])[:,None]*(1 if inside else .61)*self.edges
        k[0:2]*=np.where(on,.3,1.)
        q=(air-T)*k
        plate=(self.metal-T[:2])*np.array([.17,.132])[:,None]*on
        q[:2]+=plate
        self.metal+=dt*(bath-plate.sum())/346.
        if inside:self.air-=dt*(bath+((air-T)*k).sum())/3500
        for i,j,u in ((0,1,.043),(1,2,.039),(2,3,.080),(0,4,.102),(1,3,.082),(3,4,.179)):
            flow=u*(T[i]-T[j])
            q[i]-=flow
            q[j]+=flow
        # Concentrated syrup boils above pure water. Evaporation is energy limited.
        evap=np.minimum(self.water/dt,np.maximum(0,T-np.array([83,83,80,103,104])[:,None])*
                        np.array([.000112,.000125,.000161,.006,.005])[:,None])
        self.ev+=dt*evap
        self.water-=dt*evap
        self.steam=float(evap.sum())
        latent=evap*2257.
        cp=np.maximum(1.5,1.58*(self.mass-self.ev-self.water)+4.18*self.water)
        cp[:3]+=self.mass[:3]*np.maximum(0,1-abs(T[:3]-32)/7)*1.8
        T+=dt*(q-latent)/cp
        self.structure+=dt*(1-self.structure)*np.maximum(0,T-66)*.00032
        rate=.000023*np.maximum(0,T[:3]-119)*np.exp(-2*self.water[:3]/np.maximum(self.mass[:3],1))
        rate[2]*=1+.27*self.gloss
        self.brown+=dt*rate*(1-self.brown)
        self.pressure+=dt*(evap[3:].sum(axis=0)*3900-(.10+.68*self.vents+2*(1-self.seals))*self.pressure)
        self.lift=np.maximum(self.lift,(.0019+.000022*self.pressure)*self.structure[2])
        self.lift=np.minimum(self.lift,.005)
    def summary(self):
        return dict(air_C=self.air,metal_C=self.metal,wrap_C=self.chill,regions_C=self.T,
          loss_g=self.ev,free_water_g=self.water,set=self.structure,maillard=self.brown,
          rise_m=self.lift,steam_Pa=self.pressure,gas_J=self.input,room_J=self.loss,
          seconds_in_oven=self.bake,chill_s=self.chilltime)

class Sound:
    """Friction, damped resonances, turbulent flow and evaporative crackle."""
    def __init__(self):
        self.rng=np.random.default_rng(SEED)
        self.t=np.arange(2400)/48000.
        self.ring=0.
        self.buf=np.zeros(26)
        self.freq=960
    def sample(self,b):
        t=self.t
        rng=self.rng
        x=b.source[0]
        impact,slide,drop=b.drive
        if impact>.0001:
            self.freq=1800 if b.tool in ('big','small','fork','blade','spoon') else 510
        self.ring+=min(.52,impact*3.6)
        noise=rng.standard_normal(2400)
        src=self.ring*np.exp(-t*75)*(np.sin(2*pi*self.freq*t)+.35*np.sin(2*pi*self.freq*1.73*t)+noise*.24)
        self.ring*=exp(-.05*75)
        src+=noise*min(.13,.021*sqrt(slide)+.016*sqrt(drop))
        src+=.004*sqrt(b.heat.steam)*rng.standard_normal(2400)*(rng.random(2400)<.065)
        src+=.0009*sqrt(b.heat.power/3400)*rng.standard_normal(2400)
        pan=clip((x-.15)*.7,-.89,.89)
        buf=np.concatenate((self.buf,src))
        self.buf=buf[-26:]
        stereo=np.column_stack([buf[26-delay:2426-delay]*sqrt(1+side*pan)
                for side,delay in [(-1,max(0,int(23*pan))),(1,max(0,int(-23*pan)))]])
        return np.int16(np.clip(stereo*23500,-32767,32767))


class Batch:
    def __init__(self,io,case='good',validation=True):
        self.io=io
        self.case,self.validation=case,validation
        self.issue=load_lots()
        self.stock=self.issue.copy()
        self.mix=self.stock.pop('plain_flour')+self.stock.pop('unsalted_butter')
        self.fruit=self.stock.pop('fruit_mincemeat')
        self.pies=[Pie(i) for i in range(12)]
        self.heat=Heat()
        self.dish=Plate(V(.405,-1.586,Z+.007))
        self.sound=Sound()
        self.tick=0
        self.time=self.door=self.dial=self.wantdoor=self.wantdial=0.
        self.dough=self.crumb=self.hydrate=self.folds=self.blend=self.flour=0.
        self.thick=self.rest=self.scrap=self.pickup=self.wash=0.
        self.sheet=self.wrapped=self.reroll=False
        self.film=self.flakes=self.flour_left=0.
        self.cups={'mix':V(-.647,-1.785),'fruit':V(.147,-1.73),
             'glazing_egg':V(.328,-1.706),'caster_sugar':V(-.435,-1.808),'egg':V(-.321,-1.808),
             'apple':V(-.185,-1.808),'satsuma':V(-.067,-1.808),'lemon':V(.018,-1.914)}
        self.tools={n:Body(n,p,340 if n in ('fruit','mix') else 67) for n,p in self.cups.items()}
        self.tin=Body('tin',TRAY,510,62)
        self.tools['tin']=self.tin
        self.dock={}
        for j,n in enumerate(('big','small','brush','spoon','fork','blade','palm','sifter','caster','flour','film')):
            self.dock[n]=V(.386+j*.086+(.009 if j else 0),-1.90,Z)
            self.tools[n]=Body(n,self.dock[n],95)
        self.dock['press']=V(1.19,-1.717)
        self.tools['press']=Body('press',self.dock['press'],122,19)
        self.dock['pin']=V(.822,-1.653,Z)
        self.tools['pin']=Body('pin',self.dock['pin'],510,62)
        self.flights=[]
        self.stock['board_flour']=0.
        self.stock['fallen']=0.
        self.abrasion=0.
        self.tool=None
        self.source=BOARD.copy()
        self.drive=np.zeros(3)
        self.log=[]
        self.name='reset'
        self.motion={}
        self.landing=None
        self.window=None
        self.first=False
        self.oven_attached=False
        self.focus=0
        self.miss=0
        self.washstock=0.
        self.total=sum(self.issue.values())
        self.fruit_inputs={}
        self.trace={}
        self.err=0.
        self.min_gap=1.
        self.rng=np.random.default_rng(SEED)
        self.split=0.
        self.shape_roll=0.
        self.spill=0.
        self.turn=self.fork_contact=None
    def net(self,p):
        return p.mass()-self.heat.ev[:,p.i].sum()-p.juice-p.crumb
    def ontray(self):
        return sum(self.net(p)-(p.lid if p.cap not in ('seated','joined') else 0.) for p in self.pies if p.slot=='tin')
    def bowlmass(self,n):
        return self.mix if n=='mix' else self.fruit if n=='fruit' else self.stock[n]
    def load(self,n):
        if n in self.cups:return self.bowlmass(n)
        if n=='tin':return self.ontray()
        if n=='brush':return self.wash
        if n=='spoon':return self.pickup
        if n in ('sifter','caster','flour'):return self.stock[{'sifter':'icing_sugar','caster':'sprinkling_sugar','flour':'dusting_flour'}[n]]
        return 0.
    def support(self):
        loads={n:(self.tools[n].tare+self.load(n))*G/1000 for n in (*self.cups,'tin','spoon','brush','sifter','caster','flour')}
        if self.tool in loads and self.tools[self.tool].grip:
            loads[self.tool]=self.tools[self.tool].reaction
        loads['rack']=(440+sum(self.net(p) for p in self.pies if p.slot=='rack'))*G/1000
        loads['plate']=(self.dish.tare+self.dish.mass()+sum(self.net(p) for p in self.pies if p.slot=='plate'))*G/1000
        if self.tool in ('palm','press','brush','blade') and self.tools[self.tool].grip and self.tools[self.tool].N>0:
            tool=self.tools[self.tool]
            if norm((tool.p-self.tin.p)[:2])<.26:loads['tin']+=tool.N
            for cup in self.cups:
                if norm((tool.p-self.tools[cup].p)[:2])<size(cup)[0]:loads[cup]+=tool.N
        if self.tool=='fork' and self.tools['fork'].grip and self.pies[0].slot=='plate':
            if norm((self.tools['fork'].p-self.dish.center)[:2])<.071:
                loads['plate']+=self.tools['fork'].N
        if self.pies[0].slot=='carry':
            moving=self.pies[0].piece
            if norm((moving.p-self.dish.center)[:2])<.04:loads['plate']+=moving.N
        return loads
    def balance(self):
        return self.mix+self.fruit+self.pickup+self.wash+self.dough+sum(self.stock.values())+sum(f['m'] for f in self.flights)+sum(self.net(p) for p in self.pies)+self.heat.ev.sum()+self.dish.mass()+self.dish.air-self.total
    def snap(self):
        return dict(tick=self.tick,recipe_s=self.time,action=self.name,reserve=self.stock.copy(),mix_g=self.mix,fruit_g=self.fruit,
            fruit_motion=self.pies[0].inclusions.state() if self.pies[0].inclusions else None,turn=self.turn.state() if self.turn else None,fork=self.fork_contact.observe() if self.fork_contact else None,sheet_g=self.dough,crumb=self.crumb,binding=self.hydrate,fold_work_J=self.folds,fruit_mix=self.blend,
            thickness_m=self.thick,film=self.film,transit_g=sum(f['m'] for f in self.flights),
            brush_g=self.wash,spoon_g=self.pickup,loads_N=self.support(),door_deg=self.door,dial_deg=self.dial,
            tin=self.tin.p.copy(),plate=self.dish.state(),heat=self.heat.summary(),balance_g=self.balance(),
            pies=[dict(id=p.i,base_g=p.shell,cap_g=p.lid,location=p.slot,cap=p.cap,fill_ml=p.volume(),
              raw_mm=np.array([p.thick,p.top])*1000,wall_draw=p.draw,rim_g=p.edge,wash_g=p.glaze,
              seal=p.seal,vent=p.vent,crystal_g=p.grains,icing_g=p.snow,section_m=p.crack,
              juice_g=p.juice,loose_crumb_g=p.crumb,half_m=p.half.p if p.half else None,
              filling_remaining_g=p.fruit-self.heat.ev[3:,p.i].sum()-p.juice,
              surface=contact.stats(p),served_g=self.net(p),base_m=p.pos(self) if p.piece else None) for p in self.pies])
    def record(self,name):
        self.err=max(self.err,abs(self.balance()))
        assert self.err<1e-6,(name,self.balance())
        self.io.event(name,self.snap())
    def launch(self,kind,dest,m,pos,vel,level,i=-1):
        if m<=1e-10:return
        self.flights.append(dict(kind=kind,dest=dest,m=m,x=pos.copy(),v=vel.copy(),level=level,i=i))
    def fly(self):
        for f in self.flights[:]:
            x,v=f['x'],f['v']
            v[2]-=H*G
            x+=v*H
            if x[2]>f['level']:continue
            d,m,i=f['dest'],f['m'],f['i']
            self.drive[0]+=m*abs(v[2])*.001
            self.drive[2]+=m
            self.flights.remove(f)
            if d in ('mix','fruit'):
                if norm((x-self.tools[d].p)[:2])>size(d)[0]-.003:
                    raise ValueError(('missed bowl',x,d))
                if d=='mix':self.mix+=m
                else:self.fruit+=m
            elif d=='board':
                self.dough+=m
            elif d=='board_flour':
                self.stock[d]+=m
            elif d=='pie':
                p=self.pies[i]
                r=x[:2]-p.pos(self)[:2]
                if norm(r)>(.027 if f['kind']=='filling' else .034):
                    self.stock['fallen']+=m
                    self.spill+=m
                elif f['kind']=='filling':
                    p.fruit+=m
                    self.heat.T[3:,i]=21.
                else:
                    if f['kind']=='icing_sugar':p.snow+=m
                    else:p.grains+=m
                    p.sprays.append((f['kind'],*r,m))
    def mechanics(self,work):
        # Coupled tool, food, free flights and support solver. No Kit calls.
        if work:work()
        if self.pies[0].half:self.dish.drain(self.pies[0],self)
        if self.pies[0].inclusions:self.pies[0].inclusions.step(self.pies[0],self)
        if self.name=='released':
            for p in self.pies:
                floor=self.dish.center[2] if p.slot=='plate' else RACK[2]
                for piece in [p.piece,p.half]:
                    if piece is None:continue
                    for _ in range(12):
                        fraction=(self.dish.part if piece==p.half else 1-self.dish.part) if p.half else 1.
                        piece.substep(piece.p,0.,floor,fraction*self.net(p)*.001,False,0)
                    if norm(piece.v)>.001 or abs(piece.p[2]-floor)>1.e-6:raise RuntimeError('unstable release')
                if p.half:p.crack=p.piece.p[0]-p.half.p[0]
        if not work and self.flights:
            for _ in range(12):self.fly()
    def tick_once(self,scale=1,work=None,oven_preview=False):
        critical=getattr(self.io,'critical',False)
        if critical:
            if self.tick in WINDOWS and (not getattr(self.io,'oven_only',False)
                                         or WINDOWS[self.tick][1]=='oven_2'):
                assert self.window is None
                self.until,self.window,view=WINDOWS[self.tick]
                self.io.start(self,self.window,view)
            if self.window and self.tick in VIEWS:
                self.io.point(self,VIEWS[self.tick])
        self.drive[:]=0
        self.motion={}
        # Native starts the mechanical solve only after freezing the full
        # observation. Join before using the result for heat or sound.
        solve=self.io.begin(self,work)
        if solve is None:self.mechanics(work)
        else:solve.result()
        self.io.advance(self)
        self.heat.setpoint=21+199*clip(self.dial/71.)
        for step in range(scale):
            self.heat.step(self)
            if oven_preview and step==scale-5:
                # Live material state, still four thermal substeps before the
                # end of this wait. No camera product is read or queued.
                self.io.preview_oven(self,(step+1)/20)
        self.time+=scale/20
        pcm=self.sound.sample(self)
        self.tick+=1
        self.io.finish(self,pcm)
        if critical and self.window and self.tick==self.until:
            self.io.stop(self)
            self.window=None
