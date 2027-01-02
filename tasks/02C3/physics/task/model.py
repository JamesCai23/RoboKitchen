"""SI mechanics and calorimetry. Ledger uses grams. Coordinates are kitchen_02 world metres."""
import math as m, json, time
from pathlib import Path
import numpy as np
from .vessel import Bowl, Reserve, height as cream_height

A=lambda *p:np.array(p,dtype=float)
Z=A(0,0,1)
def clip(x):return max(0.,min(1.,float(x)))
def unitcap(v,limit):
    return v*min(1.,limit/(float(v@v)**.5+1e-12))
def scalar(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if hasattr(v,"item"):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(str(type(v)))
def js(v):return json.dumps(v,default=scalar,separators=(',',':'),allow_nan=False)
def save(p,v):Path(p).write_text(js(v))

PAN=A(-.24,-.337,.952)
POT=A(.24,-.337,.952)
RAW=A(.599,-.451,.907)
ROOT=A(.609,-.208,.907)
SAUCE=A(.013,-.788,.900)
COLD=A(-.53,-.79,.9)
DRAIN=A(.51,-.78,.929)
BOARD=A(.272,-.79,.909)
EGG=A(-.17,-.79,.90)
CRUMB=A(-.329,-.79,.90)
PLATE=A(-.608,-.44,.898)
# Separate the original garnish dish, plate and bowl foot from the hob
# (left edge x=-.4395). The quartz surface is at z=.89015007.
GREEN=A(-.667,-.150,.897)
CUP=A(-.505,-.207,.90015007)
LID=A(-.3,-1.10,.894)
PARK=A(.38,-.65,1.12)
def offset(i,d):return A(d*(2*(i%2)-1),d*(2*(i//2)-1),0)
def place(i):return PLATE+offset(i,.056)+A([.001,.003,-.003,.002][i],0,0)
def hot(i):return PAN+offset(i,.057)
def lot():
    return json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
SALS=['mayonnaise','capers','horseradish','dijon_mustard','shallot','sauce_parsley']
HERBS=['lemon_zest','mash_parsley','chives']
BREAD=['flour','egg','breadcrumbs']
# Three independent sets of angular sectors, fixed in the cake material frame.
NS=24
ARC=2*m.pi/NS
RADIUS=.049
ROLL=.0095
HALF=.020
PHI=(np.arange(NS)+.5)*ARC
NORMALS=np.stack([np.cos(PHI),np.sin(PHI)],axis=1)
# Estimated pore capacities (g) from two faces and cylindrical edge areas.
CAP=np.outer([3.1,10.6,17.9],[.33,.33,.34])/NS
def rim_radius(i,a):
    x=RADIUS*np.cos(a)
    y=RADIUS*np.sin(a)
    return RADIUS*(1+.026*np.sin(64*x+2*i)*np.cos(87*y)+.017*np.cos(182*x+245*y+i)+.009*np.sin(440*x-233*y))
def bed_height(k,g):
    return [.00048,.0047,.017][k]*g/[15.,54.,85.][k]
def station(i):return BOARD+offset(i,.061)
def insert(i):return POT+offset(i,.041)
def tongue(i):return COLD+A((i-1)*.059,0,0)
def root_radius(i,x,theta):
    # Elliptical section of the tuber around the rotary pin (x).
    return np.sqrt(np.maximum(0.,1-(x/.027)**2))/np.sqrt((np.sin(theta)/.031)**2+(np.cos(theta)/.026)**2)*(
        1+.022*np.sin(179*x+i)+.011*np.sin(4*theta+75*x+i)+.007*np.cos(8*theta-400*x))
LANES=np.linspace(-.0225,.0225,6)
PEEL_TH=.0015
def root_lane(x):return np.clip(np.floor((x+.027)/.009).astype(int),0,5)
def root_sector(a):return np.floor(a*24/(2*m.pi)).astype(int)%24
def seams(i,centers=False):
    # Shared, irregular myosepta, including the fork's measurement sites.
    edges=np.linspace(-.077,.077,13)
    edges[1:-1]+=np.random.default_rng(837+i).uniform(-.0033,.0033,11)
    return .5*(edges[1:]+edges[:-1]) if centers else edges[1:-1]


def pile_height(x,y):
    """Unpressed free surface in the original common pot coordinates."""
    r2=(x/.071)**2+(y/.071)**2
    return (.047-.008*r2+.0031*np.sin(102*x+48*y)*np.cos(145*y-17*x)
            +.00165*np.cos(256*x-301*y)+.0014*np.sin(433*y+173*x)*np.cos(390*x-229*y)
            +.00086*np.sin(813*x-667*y)*np.sin(486*x+511*y))

class Load:
    def __init__(self,p,g,h):
        self.p=p+Z*h
        self.v=A(0,0,0)
        self.g=g
        self.floor=p[2]
        self.h=h
        self.angle=self.w=self.damage=0.
        self.lift=self.normal=self.hit=self.shear=self.torque=self.work=0.
        self.f=A(0,0,0)
        self.attached=False
        self.landed=True
        self.halfwidth=.027
        self.jaw_N=0.
        self.gap=self.halfwidth+.005
    def integrate(self,driver,end,theta,dt,strength,close=1.):
        # Spring jaw across the two faces, saturation includes the guide at the opposite edge.
        mass=self.g*.001
        p=self.p
        dx=driver.p-p
        # Compliant opposing jaws. Both pads must overlap the load in the
        # tangential plane. Opening the jaws leaves no potential to relatch.
        self.gap=self.halfwidth+.005-.009*close
        overlap=self.halfwidth-self.gap-abs(dx[0])
        self.jaw_N=min(9.,max(0.,overlap*2400)) if abs(dx[1])<.020 and abs(dx[2])<self.h+.004 else 0.
        self.attached=self.jaw_N>0
        traction=min(12.,1.55*self.jaw_N)
        couple=min(.065,.021*self.jaw_N)
        r=self.h*abs(m.cos(self.angle))+.051*abs(m.sin(self.angle))
        self.f=unitcap(mass*(1850*dx+61*(driver.v-self.v)+9.81*Z),traction) if self.attached else 0.*Z
        I=mass*(.051**2/4+self.h**2/3)
        self.torque=max(-couple,min(couple,I*(1300*(theta-self.angle)-54*self.w))) if self.attached else 0.
        self.w+=dt*self.torque/I
        self.angle+=dt*self.w
        self.work+=(self.f@self.v+self.torque*self.w)*dt
        stress=abs(self.torque)/.038+float(self.f@self.f)**.5
        self.damage+=max(0.,stress-strength)*dt*.8
        self.v+=(self.f/mass-9.81*Z)*dt
        p+=self.v*dt
        if (p[:2]-end[:2])@(p[:2]-end[:2])<.035**2:self.floor=end[2]
        self.normal=self.hit=self.shear=0.
        self.landed=p[2]<=self.floor+r
        if self.landed:
            self.hit=max(0.,-self.v[2]*mass)
            self.normal=self.hit/dt
            self.shear=min(float(self.v[:2]@self.v[:2])**.5*mass,.44*self.hit)
            self.v[:2]*=max(0,1-.44*self.hit/(mass*float(self.v[:2]@self.v[:2])**.5+1e-10))
            self.v[2]=0.
            p[2]=self.floor+r
        return -self.f
    def obs(self):
        return dict(x=self.p,v=self.v,g=self.g,angle=self.angle,omega=self.w,N=self.f,normal=self.normal,
                    friction_Ns=self.shear,impulse_Ns=self.hit,torque=self.torque,work_J=self.work,pad_N=self.jaw_N,jaw_half_gap_m=self.gap,damage=self.damage,held=self.attached,supported=self.landed)

class Guide:
    """Bench counterpart of the counterbalanced .35 kg tool carriage."""
    mass=.35
    def __init__(self):
        self.p=PARK.copy()
        self.v=Z*0.
        self.work=0.
        self.F=Z*0.
        self.reaction=Z*0.
    def drive(self,target,reaction,dt):
        self.reaction=reaction
        self.F=unitcap(self.mass*(1880*(target-self.p)-70*self.v)-reaction,35.)
        self.work+=float(self.F@self.v)*dt
        self.advance(self.F+reaction,dt)
    def advance(self,F,dt):
        self.v+=dt*F/self.mass
        self.p+=dt*self.v

class Piece:
    def __init__(self,i,g):
        self.i=i
        self.b=Load(ROOT+offset(i,.042)+Z*.0065,g,.027)
        self.peel=self.cut=self.mash=self.fold=self.press=0.
        self.rind=np.zeros((6,24))
        self.pin_rad=self.spin=0.
        self.planes=np.zeros(3)
        self.fracture=np.zeros(3)
        self.peak_shear_N=0.
        self.peak_lift_N=0.
        self.coat=np.zeros(3)
        self.patch=np.zeros((3,3,NS))
        self.edge_impulse=np.zeros((3,NS))
        self.edge_travel=np.zeros((3,NS))
        self.opening=np.zeros(2)
        self.flakes=[]
        self.fish_C=np.empty(0)
        self.fish_g=np.empty(0)
        self.binding_N=np.zeros((3,NS))
        self.core=19.
        self.skin=19.
        self.gel=0.
        self.flake=0.
        self.T=[19.,19.]
        self.water=[0.,0.]
        self.moisture=np.zeros((2,2)) # face, egg / crumb
        self.steam_g=np.zeros(2)
        self.brown=[0.,0.]
        self.contact=[0.,0.]
        self.oil=self.lost=self.shed=self.vapor=self.shed_water=0.
    def strength(self):
        return .6+5*self.mash*self.gel*self.press*clip(self.fold*1.5)+min(self.brown)*2.
    def obs(self):
        return {**{k:v for k,v in vars(self).items() if k not in ('b','bed')},**self.b.obs(),'strength_N':self.strength()}

class Batch:
    def __init__(self,drive,case='positive'):
        self.d=drive
        self.case=case
        self.tick=0
        self.lots=lot()
        self.stock={k:{'stock':v['total_g']} for k,v in self.lots.items()}
        self.parts=[Piece(i,g) for i,g in enumerate(self.lots['potato']['body_masses_g'])]
        from .bed import Bed
        self.bed=Bed()
        for p in self.parts:p.bed=self.bed
        self.fish=[Load(RAW+A((i-1)*.067,0,0),g,.0115) for i,g in enumerate(self.lots['cod']['body_masses_g'])]
        self.lid=Load(LID,535,.006)
        self.liner=Load(POT,236.,.090)
        self.liner.halfwidth=.062
        self.side=Load(GREEN,35+69.5,.015)
        self.cream=Reserve(SAUCE)
        self.bowl=Bowl(self.cream)
        self.shoe_motion=None
        self.spoonful=None
        self.in_binder=False
        self.muscle=None
        self.leaves=[insert(i) for i in range(4)]
        self.tongues=[tongue(i) for i in range(3)]
        self.lifter=None
        self.drops=[None]*3
        self.root_axis=None
        self.peeler_tilt=0.
        self.food=[p.b for p in self.parts]
        self.cod=[[6.,6.,0.,0.] for _ in self.fish] # skin, core, set, expressed liquor
        self.temp=dict(plate=21.,pan=21.,pot=21.,oil=21.,lid=21.,test=21.,tartare=9.,bowl=21.)
        self.mode=self.rootmode=self.frymode='off'
        self.film=self.potfilm=0.
        self.fluid=self.potwater=self.boil=self.oil=self.probe=self.bubble=self.testbrown=0.
        self.mix=self.egg=self.flour=self.crumb=self.split=self.flaked=self.flake_damage=0.
        self.simmer=self.stand=self.tender=self.dry=self.air=0.
        self.watts=[0.,0.]
        self.energy=[0.,0.]
        self.frying=False
        self.active=None
        self.tool='park'
        self.step='reset'
        self.drive_N=self.scrape=self.impact=self.flow=0.
        self.feed=None
        self.events=[]
        self.windows=[]
        self.failures=[]
        self.wet_pan=True
        self.lid.halfwidth=.020
        self.side.halfwidth=.092
        self.sprig=Z*0.
        self.sprig_rate=Z*0.
        self.fish_source=['stock']*3
        self.plate_s=np.zeros(3)
        self.joints=np.zeros((3,11))
        self.knife_axis=None
        self.tool_contact={}
        self.kerf=np.zeros((2,2,16))
        self.seam_height=self.bed.seams()
        self.cut_J=np.zeros((2,2,16))
        self.pad=None
        self.roller=None
        self.roller_w=0.
        self.roller_a=0.
        self.support_reaction={}
        self.pour_angle=0.
        self.cup_g=0.
    def total(self,k):return self.lots[k]['total_g']
    def qty(self,k,source='stock'):return self.stock[k].get(source,0.)
    def move(self,k,where,g=None,source='stock'):
        a=self.stock[k]
        have=a.get(source,0.)
        n=have if g is None else min(have,max(0.,g))
        a[source]=have-n
        a[where]=a.get(where,0.)+n
        return n
    def check(self,x,why):
        if not x and why not in self.failures:self.failures.append(why)
    def water_depth(self):
        # Wet area inside the saucepan. Incremental displacement from the
        # supported, peeled root pieces (estimated 1.06 g/ml).
        volume=self.potwater
        if volume<=0:return 0.
        from .water import AREA
        area=AREA*1e6
        submerged=sum(p.b.g/1.06 for p in self.parts if p.b.landed and m.dist(p.b.p[:2],POT[:2])<.098)
        return min((volume+submerged)/area, volume/(area-submerged/.054))
    def support(self):
        # Net load above tare. A lifted body's force goes through the jaws
        # until the destination normal impulse takes over.
        g={k:sum(a.get(k,0.) for a in self.stock.values()) for k in ('dish','pad','roller')}
        g['pan']=self.fluid+self.oil+self.probe+self.qty('bay_leaf','pan')+self.qty('cod','liquor')
        g['pot']=self.potwater+self.qty('salt','pot')
        if self.liner.landed:
            key='pot' if self.liner.p[1]>-.65 else 'trolley'
            g[key]=g.get(key,0.)+(self.liner.normal/.00981 if self.active is self.liner else self.liner.g)
        if self.muscle is not None and self.muscle.owner is None:
            g['pot']+=self.muscle.source_g+self.pepper_fish.sum()
        if not self.in_binder:
            g['pot']+=sum(self.qty(k,'food') for k in SALS+HERBS+['salt','black_pepper'])+self.qty('salt','root')
        g['cool']=self.qty('cod','drips')
        if self.qty('black_pepper','fish'):
            for i,b in enumerate(self.fish):
                if b.landed:
                    g['cool' if b.p[0]<0 else 'pot']+=self.pepper_fish[12*i:12*i+12].sum()
        g['board']=g['egg']=g['sheet']=g['plate']=g['sauce']=g['cup']=0.
        for k,n in zip(BREAD,('board','egg','sheet')):
            g[n]+=self.qty(k,'dish')
        del g['dish']
        if self.bowl.landed:
            key='sauce' if self.bowl.p[1]<-.6355 else 'cup'
            g[key]+=self.cream.normal/.00981
        for b in self.food+self.fish+[self.lid,self.side]:
            if not b.landed or b.g<=0:continue
            for n,x,r in [('pan',PAN,.155),('pot',POT,.115),('cool',COLD,.108),
                         ('board',BOARD,.126),('egg',EGG,.071),('sheet',CRUMB,.077),
                         ('plate',PLATE,.166),('sauce',SAUCE,.086),('cup',CUP,.06),
                         ('drain',DRAIN,.109),('greens',GREEN,.107),('raw',RAW,.128),('root',ROOT,.13)]:
                if m.dist(x[:2],b.p[:2])<r:
                    g[n]=g.get(n,0.)+(b.normal/.00981 if b is self.active else b.g)
                    break
        return {k:g.get(k,0.)*.00981+self.support_reaction.get(k,0.) for k in g.keys()|self.support_reaction.keys()}
    def observe(self):
        return dict(liner=self.liner.obs(),seasoning=self.seasoning_obs(),muscle=self.muscle.obs() if self.muscle else None,support_N=self.support(),contact=self.tool_contact,plate_s=self.plate_s,
              membrane_work_J=self.joints,cut_depth_m=self.kerf,cut_work_J=self.cut_J,
              roller_angle=self.roller_a,roller_rad_s=self.roller_w,pour_rad=self.pour_angle,source_g=self.cup_g,
              tick=self.tick,operation=self.step,case=self.case,tool=self.tool,tip=self.d.p,velocity=self.d.v,
              drive_N=self.d.F,reaction_N=self.d.reaction,drive_work_J=self.d.work,normal_N=self.drive_N,
              scraper_W=self.scrape,impulse_Ns=self.impact,flow_g_s=self.flow,bubbles=self.bubble,
              bath_C=self.temp,gas_W=self.watts,input_J=self.energy,fish_skin_core_set_drip=self.cod,
              fillets=[f.obs() for f in self.fish],portions=[p.obs() for p in self.parts],lid=self.lid.obs(),
              greens=self.side.obs(),sprig_m=self.sprig,sprig_m_s=self.sprig_rate,reserve=self.cream.obs(),bowl=self.bowl.obs(),spoonful=self.spoonful,
              mix=self.mix,beaten=self.egg,flaked=self.flaked,split=self.split,
              crumb_test_brown=self.testbrown,clocks=[self.simmer,self.stand,self.tender,self.air,self.dry])
    def heat(self,dt):
        t=self.temp
        x=t['pan']
        y=t['pot']
        self.bubble=0.
        self.watts=[0.,0.]
        lid=self.lid.landed and m.dist(self.lid.p,PAN+Z*.054)<.018
        t['lid']+=dt*((x if lid else 21)-t['lid'])/(38 if lid else 120)
        # Room exchange and a finite ceramic heat sink. Estimated heat
        # capacities in J/(g K). The food keeps its own energy on pickup.
        qwall=.53*(t['bowl']-t['tartare']) if self.cream.g else 0.
        t['bowl']+=dt*(.31*(21-t['bowl'])-qwall)/(.84*184)
        if self.cream.g:
            t['tartare']+=dt*((21-t['tartare'])/600.+qwall/max(.1,3*self.cream.g))
        # Decanting switches off the wet pan, never the fish integrator.
        q=plate_flux=0.
        for i,(b,s) in enumerate(zip(self.fish,self.cod)):
            if b.g<=0:continue  # heat capacity now carried by the 12 daughter flakes
            contact=self.wet_pan and b.landed and m.dist(b.p[:2],PAN[:2])<.11 and self.fluid>100
            on_plate=b.landed and m.dist(b.p[:2],COLD[:2])<.095
            conduct=(s[0]-s[1])*2.25
            flux=(x-s[0])*10 if contact else (21-s[0])*.95
            if contact:q+=flux
            if on_plate:
                self.plate_s[i]+=dt
                h=(t['plate']-s[0])*1.4
                flux+=h
                plate_flux-=h
            s[0]+=dt*(flux-conduct)/(b.g*.93)
            s[1]+=dt*conduct/(b.g*2.63)
            s[2]+=dt*(1-s[2])*min(.035,max(0.,(s[1]-47)*.0016))
            loss=min(12.-s[3],max(s[0]-50,0)*.00055*dt)
            loss=self.move('cod','liquor' if contact else 'drips',loss,self.fish_source[i])
            s[3]+=loss
            b.g-=loss
        t['plate']+=dt*(plate_flux-1.1*(t['plate']-21))/398
        if self.wet_pan:
            W={'boil':1910.,'simmer':max(0.,min(1200.,q+145+150*(97.5-x))),'off':0.}[self.mode]
            self.watts[0]=W
            x+=dt*(W-q-(1.8 if lid else 5.5)*(x-21))/(460+self.fluid*4.)
            if x>=99.8:
                dm=(x-99.8)*(460+self.fluid*4)/2256
                self.fluid-=self.move('poach_water','steam',dm,'pan')
                x=99.8
            t['pan']=x
            self.bubble+=clip((x-94)/6)*clip(W/300)
            if self.mode=='simmer' and lid and x>92:self.simmer+=dt
            if self.mode=='off' and lid and self.simmer>235 and self.stand<599.999:self.stand+=dt
        q=0.
        for p in self.parts:
            if p.fold>0 or p.flake>0:continue
            here=m.dist(p.b.p[:2],POT[:2])<.098 and p.b.landed
            bath=here and self.potwater>100
            g=(p.skin-p.core)*1.8*(.4+.6*p.cut)
            flux=((y-p.skin)*(6.8 if bath else 1.25) if here else .49*(21-p.skin))
            if here:q+=flux
            evap=min(max(0.,(p.skin-54))*.001*dt,self.qty('potato','root')) if self.rootmode=='dry' and here else 0.
            p.b.g-=self.move('potato','steam',evap,'root')
            p.skin+=dt*(flux-g-2256*evap)/87
            p.core+=dt*g/220
            p.gel+=dt*(1-p.gel)*.020*clip((p.core-65)/17.)
        W={'boil':2260.,'low':max(0,min(1500.,q+245+200*(98.8-y))),'dry':310.,'off':0.}[self.rootmode]
        self.watts[1]=W
        y+=dt*(W-q-3.1*(y-21))/(390+4.18*self.potwater)
        if y>100 and self.potwater>0:
            self.potwater-=self.move('potato_water','steam',(y-100)*(390+4.18*self.potwater)/2256,'pot')
            y=100.
        t['pot']=y
        if self.rootmode=='low' and y>95:
            self.tender+=dt
            if self.tender>=599.999:self.rootmode='off'
        if self.rootmode=='dry':self.dry+=dt
        if self.potwater>0:self.bubble+=clip((y-95)/5)*clip(W/300.)
        if self.frying:
            self.fry(dt)
        elif not self.wet_pan:t['pan']+=dt*(21-x)/160.
        for i in (0,1):self.energy[i]+=dt*self.watts[i]
        if self.muscle is not None and self.muscle.owner is None:
            self.muscle.exchange(self,dt)
        for p in self.parts:
            if len(p.flakes):
                # Each myotome remains a finite heat capacity in the mash.
                h=.52*(p.core-p.fish_C)
                p.fish_C+=dt*h/(3.56*p.fish_g)
                p.core-=dt*h.sum()/294.
                p.skin=sum(p.T)*.5
            if p.flake and not self.frying:
                p.core+=dt*(21-p.core)/335
                for j in (0,1):p.T[j]+=dt*((p.core-p.T[j])/18+(21-p.T[j])/85)
    def fry(self,dt):
        # Three finite thermal volumes per quarter. Finite pore water, latent sink, surface kinetics.
        t=self.temp
        oil=t['oil']
        draw=0.
        self.boil=0.
        if self.probe>0:
            h=(oil-t['test'])*.28
            draw+=h
            t['test']+=dt*h/.41
            self.testbrown+=dt*(1-self.testbrown)*max(0.,t['test']-113)*.014
            self.bubble+=max(0,h)*.1
        for i,p in enumerate(self.parts):
            b=p.b
            co=m.cos(b.angle)
            on=b.landed and m.dist(b.p[:2],hot(i)[:2])<.018 and abs(co)>.95
            core=p.core
            for j in (0,1):
                touch=on and (j==int(co<0))
                T=p.T[j]
                h=(oil-T)*1.82 if touch else (21-T)*.35
                if touch:
                    draw+=h
                    p.contact[j]+=dt
                inward=(T-core)*.68
                evap=min(p.water[j],dt*max(0,T-94)*.0021)
                soak=min(self.oil,evap*.44)
                self.oil-=soak
                if evap>0:
                    # The evaporating film draws from this face only. Neither
                    # the opposite face nor dry solids supply pore water.
                    dm=p.moisture[j]*(evap/p.water[j])
                    p.moisture[j]-=dm
                    p.water[j]=max(0.,float(p.moisture[j].sum()))
                    p.steam_g+=dm
                    p.vapor+=evap
                    p.oil+=soak
                    p.b.g+=soak-evap
                    self.move('sunflower_oil','food',soak,'pan')
                    for k,n in zip(BREAD[1:],dm):
                        if abs(self.move(k,'steam',n,'food')-n)>1e-8:
                            raise RuntimeError('unavailable coating water')
                p.T[j]+=((h-inward)*dt-2256*evap)/38.
                p.core+=dt*inward/294.
                p.brown[j]+=dt*(1-p.brown[j])*max(0,T-112)*.000245*clip(1-p.water[j]/5.5)
                if touch:self.boil+=evap/dt
        self.bubble+=self.boil*4.
        W=max(0.,min(1630.,draw+390+62*(176-oil))) if self.frymode=='heat' else 0.
        self.watts[0]=W
        t['oil']+=dt*(W-draw-2.5*(oil-21))/555.
        t['pan']=t['oil']



    def retention(self,p,dt):
        b=p.b
        if p.coat[2]<=0 or not b.attached:return
        # Local pull from gravity, angular motion and tool torque versus
        # the actual bridges in each sector. A dry spot cannot borrow egg.
        cure=A(*p.brown,min(p.brown))[:,None]
        p.binding_N=.0004+.14*p.patch[1]+.003*cure
        pull=p.patch[2]*.001*(9.81+abs(b.w)*.8+2*abs(b.torque)/.038)
        loss=np.minimum(p.patch[2],dt*np.maximum(0.,pull-p.binding_N)*105.)
        n=loss.sum()
        if n:
            # Carry pore water out WITH a shed grain. Each rim sector
            # contributes half to each face, as in Contacts.deposit.
            by_zone=p.patch[2].sum(axis=1)
            detached=loss.sum(axis=1)
            for face in (0,1):
                share=by_zone[face]+.5*by_zone[2]
                if share>0:
                    ratio=min(1.,(detached[face]+.5*detached[2])/share)
                    water=ratio*p.moisture[face,1]
                    p.moisture[face,1]-=water
                    p.shed_water+=water
                    p.water[face]=float(p.moisture[face].sum())
            p.patch[2]-=loss
            p.coat[2]-=n
            p.shed+=n
            p.b.g-=n
            self.move('breadcrumbs','loose',n,'food')
