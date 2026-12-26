"""Chunky soup. Submerged strainer channels and a deep reservoir on a single ladle.

Solids have no path constraint. The dipper physically lifts its contents. The
broth is a conservative depth model projected against the moving cup opening.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from . import soup_skin,counter,skimmer,broth,meniscus,emptying
from .stock_heat import StockHeat
from .shape import body,solid,material,mesh
from .common import hit,forces

L='SoupLadle'; P='ChowderPot'; R='SpoonRest'; W='WashBasin'
B=['Serving%d'%i for i in range(3)]
F=['Carrot%02d'%i if i%2 else 'Potato%02d'%i for i in range(24)]
M=np.array([.0048 if i%2 else .00565 for i in range(24)])
D='CounterCloth'
DC=np.array([-.59,counter.LANE,.923])
Z=.915
X=-1.251
XX=[X-.089,X,X+.089]
Y=.217
BX=[-.968,-.790,-.612]
BY=.149
POT=np.array([X,.157,Z])
RINSE=np.array([-1.565,.11,Z])
REST=np.array([-1.719,.096,Z])
CUP=np.array([0.,-.066,.023])
POT_R=.184
AREA=math.pi*POT_R**2
VOLUME=AREA*.072*1e6
MOUTH=math.pi*.029**2
DEPTH=.046
RIM=.0015+DEPTH
CAPACITY=MOUTH*DEPTH*1.e6
BRASS=(.435,.201,.081)
GLAZE=(.695,.761,.722)
DARK=(.033,.059,.075)
STEEL=(.495,.529,.533)
BLUE=(.024,.136,.195)
RADIUS=.076

def vessel(stage,n,p,half,base,top,color):
    root=body(stage,n,p)
    a,b=half
    solid(stage,root,'base',(0,0,base/2),(2*a+.008,2*b+.008,base),color)
    for k in [-1,1]:
        solid(stage,root,'side%d'%(k+1),(k*(a+.002),0,(top+base)/2),(.004,2*b,top-base),color)
        solid(stage,root,'end%d'%(k+1),(0,k*(b+.002),(top+base)/2),(2*a+.008,.004,top-base),color)
    return root

def bowls(stage):
    for n,x in zip(B,BX):
        root=body(stage,n,(x,BY,Z))
        solid(stage,root,'foot',(0,0,.003),(.058,.006),BLUE)
        solid(stage,root,'well',(0,0,.009),(.079,.006),GLAZE)
        for i in range(32):
            a=i*math.pi/16
            for j,r,h,z,c in [(0,.078,.055,.0395,GLAZE),(1,.078,.004,.068,BLUE)]:
                solid(stage,root,'band%d_%d'%(i,j),(r*math.cos(a),r*math.sin(a),z),(.004,.01545,h),c,a,contact=j==0)

def diced(stage,n,i,p):
    obj=body(stage,n,p,float(M[i]))
    carrot=i%2
    r=.009
    h=.016 if carrot else .017
    solid(stage,obj,'core',(0,0,0),(.009,h) if carrot else (.018,.018,h),None)
    points=[];colors=[];faces=[]
    rng=np.random.default_rng(i+55)
    # Softened corners, core and cortex, staggered knife marks.
    tone=rng.uniform(.84,1.05)
    edge=rng.uniform(.70,.86)
    for k,(s,z) in enumerate([(0,-.5),(edge,-.5),(.965,-.38),(1.,.27),(.94,.41),(edge,.47),(.53,.50),(.43,.50),(.28,.495),(0.,.5)]):
        for j in range(24):
            a=math.pi*j/12
            cs=np.array([math.cos(a),math.sin(a)])
            if not carrot:cs=cs/(sum(cs**6)**(1./6))
            points.append((*cs*r*s*rng.uniform(.90,1.012),h*(z+.014*math.sin(3*a+i)*s)))
            c=np.array([.85,.176,.013] if carrot else [.902,.707,.358])
            colour=c*rng.uniform(.855,1.043)*tone
            if carrot and k>=6:colour=colour*[.98,1.32,.81] if k==6 else colour*[.818,.605,.891]
            if not carrot and k>=5:colour*=1.04
            colors.append(tuple(colour))
            if k:
                a=(k-1)*24+j;b=(k-1)*24+(j+1)%24
                faces.append((a,b,b+24,a+24))
    mesh(stage,obj,'Cut',points,faces,colors)

def basin(stage):
    pot=body(stage,P,POT)
    soup_skin.stock(stage,pot,POT,POT_R)
    skimmer.rails(stage,pot,np.subtract(XX,X),Y-POT[1])
    vessel(stage,W,RINSE,(.064,.123),.009,.095,BLUE)
    rest=vessel(stage,R,REST,(.055,.117),.008,.016,GLAZE)
    for i in range(3):
        solid(stage,rest,'line%d'%i,(-.04+i*.04,-.01,.0082),(.008,.133,.0004),BLUE,contact=False)

def update_fluid(stage):
    # The animated free surface is optical only. No collision feedback is inferred.
    from pxr import UsdGeom
    from .services.liquid import material as liquid_material
    from pxr import UsdShade
    clean=liquid_material(stage,'Rinse',(.42,.68,.75),.23)
    part=UsdGeom.Cube.Define(stage,'/World/Broth_'+W)
    part.CreateSizeAttr(1.)
    UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(clean)
    part.AddTranslateOp().Set((*RINSE[:2],Z+.041))
    part.AddScaleOp().Set((.127,.245,.064))
    return meniscus.receivers(stage,B,[(x,BY) for x in BX],Z+.012,RADIUS)

def bounds():
    theta=np.arange(64)*math.pi/32
    vec=np.stack([.029*np.cos(theta),.029*np.sin(theta),np.full(64,RIM)],axis=1)
    xy=np.array([(i*.029,j*.029,.0015) for i in np.linspace(-.95,.95,20) for j in np.linspace(-.95,.95,20) if i*i+j*j<=1])
    return vec,xy
LIPS,GRID=bounds()

class Fluid:
    """Read-only replay of the legacy cylindrical cup used through trial d."""
    def __init__(self):
        self.init=VOLUME
        self.pot=self.init
        self.ladle=0.
        self.spill=0.
        self.bowls=dict.fromkeys(B,0.)
        self.rinse=0.
        self.soil=0.
        self.film=0.
    def step(self,p,r,dt):
        # Lowest lip, gravity capacity from a 20x20 footprint quadrature.
        c=p+r@[0,-.078,0]
        lip=LIPS[r[2]@LIPS.T==min(r[2]@LIPS.T)][0]
        outlet=c+r@lip
        cap=np.clip((lip@r[2]-GRID@r[2])/max(r[2,2],1e-9),0,DEPTH).mean()*MOUTH*1.e6 if r[2,2]>.001 else 0.
        out=max(0.,self.ladle-cap)
        self.ladle-=out
        into=None
        for n,x in zip(B,BX):
            if math.dist(outlet[:2],[x,BY])<RADIUS and outlet[2]>Z+.03:
                into=n;self.bowls[n]+=out;break
        if into is None:
            if np.linalg.norm(outlet[:2]-POT[:2])<POT_R:self.pot+=out
            else:self.spill+=out
        head=Z+.01+self.pot*1.e-6/AREA-outlet[2]
        if np.linalg.norm(c[:2]-POT[:2])<POT_R and head>0 and r[2,2]>.8:
            take=min(cap-self.ladle,self.pot,dt*1.e6*.0012*math.sqrt(19.62*head))
            self.ladle+=take;self.pot-=take
            self.soil=1.
        if np.all(abs(p[:2]-RINSE[:2])<[.056,.087]) and p[2]<Z+.060 and r[2,2]>.86:
            self.rinse+=dt
            self.soil*=math.exp(-dt/.25)
        return dict(pot=self.pot,cup=self.ladle,bowls=self.bowls.copy(),spill=self.spill,rinse_s=self.rinse,
                    remaining_soil=self.soil,outlet_m=outlet.tolist(),pour_ml=out,receiver=into)

class Soup:
    substeps=4
    complete=True
    names=[*F,*B,P,W,R,L,D]
    limits=['Wetted ladle side-wall friction 0.128 static and 0.092 dynamic, minimum combine. Uncalibrated.',
            'A fixed stockpot insert supports three groups above two stainless beams each. A special slotted rim guides them into the shared deep spoon. No grabs on food.',
            'Conservative stock model. Orientation-dependent submerged volume approximation, vertical hydrostatic force and mobile cup reaction. No particle drag, foam or slosh torque. Measured immersion models rinsing. A folded rigid pad absorbs eight model splash spots during local slip under verified worktop contact. Uptake coefficient is uncalibrated. Missed pours count as unrecovered spill.',
            'Thermal proxies use contact conduction and cooling. Stirring measures immersed path, wash water is displaced volume capped by the wash bath.']
    def __init__(self):
        self.fluid=broth.Stock(VOLUME,B)
        self.environment_force=broth.Hydrostatic()
        self.last=None;self.stir=0.;self.wash=0.;self.wet=0.
        self.film=counter.Film()
        self.film_ml=counter.INITIAL
        self.heat=StockHeat(VOLUME,F,M,B,P,L,W,R,D)
    def build(self,stage):
        for n in ('Turner','Ladle'):
            stage.GetPrimAtPath('/World/'+n).SetActive(False)
        basin(stage);bowls(stage);skimmer.tool(stage,L,REST)
        # Six real strainer rails. Interleave colours and vary clearances, never
        # perturb a moving piece or a solver pose after scene attachment.
        packing=((0,3,5,1,2,7,6,4),(6,4,1,2,0,3,7,5),(3,5,0,2,1,7,6,4))
        rng=np.random.default_rng(211)
        for i,n in enumerate(F):
            slot=packing[i//8][i%8]
            x=XX[i//8]+(skimmer.RAIL if slot%2 else -skimmer.RAIL)+rng.uniform(-.0004,.0004)
            y=Y+(slot//2-1.5)*.022+rng.uniform(-.00135,.00135)
            diced(stage,n,i,(x,y,Z+skimmer.RAIL_TOP+.00885))
        soup_skin.vessels(stage,B,P,W,R)
        self.geom=update_fluid(stage)
        self.nodes=soup_skin.dynamics(stage)
        self.waves=soup_skin.broth(stage,POT_R,POT)
        self.amplitude=0.
        towel=body(stage,D,DC,.14)
        solid(stage,towel,'linen',(0,0,0),counter.SIZE,None)
        self.film.build(stage,towel)
    def measure(self,t,row):
        dt=.05 if t.rows else 0.
        p=np.array(row['xyz_m'][L]);rot=np.array(row['rot'][L])
        row['hydrostatics']=self.environment_force.sample()
        f=self.fluid.step(row,dt)
        if t.grip and t.grip.name==L:t.grip.payload_kg=f['cup']*.001
        row['liquid_ml']=f
        self.heat.step(row,f,dt,math.dist(p[:2],POT[:2])<POT_R and p[2]<Z+.01+f['pot']*1.e-6/AREA,
                     np.all(abs(p[:2]-RINSE[:2])<[.056,.087]) and p[2]<Z+.060)
        xyz=row['xyz_m']
        c=np.array(xyz[D])
        if self.last is not None:
            dp=p-self.last[0]
            if np.all(abs(p[:2]-POT[:2])<[.143,.135]) and p[2]<Z+.061:
                self.stir+=float(np.linalg.norm(dp[:2]))
                self.amplitude=min(.003,self.amplitude+.02*float(np.linalg.norm(dp)))
            if np.all(abs(p[:2]-RINSE[:2])<[.054,.085]) and p[2]<Z+.058:
                self.wash=min(1520.,self.wash+abs(dp[2])*skimmer.AREA*1.e6)
        self.film_ml=self.film.step(row)
        self.amplitude*=math.exp(-dt/.75)
        row["fluid_agitation"]=self.amplitude
        self.last=p,c
        row['pieces']={n:dict(kind='carrot' if i%2 else 'potato',source='pot',mass_g=float(M[i]*1000),dims_m=[.018,.018,.016 if i%2 else .017]) for i,n in enumerate(F)}
        row['aliases']={L:'ladle',D:'cloth',P:'pot',**{n:'bowl_'+v for n,v in zip(B,'abc')}}
        row['zones']={'pot':[.321,.322,.095]}
        xyz['pot']=list(POT+[0,0,.0575])
        for n,x in zip(B,BX):
            row['zones'][row['aliases'][n]]=[.152,.152,.055]
            xyz[row['aliases'][n]]=[x,BY,Z+.0395]
        row['metrics']=dict(pot_ml=f['pot'],ladle_ml=f['cup'],spill_ml=f['spill'],counter_ml=self.film_ml+f['spill'],
             wash_ml=self.wash,stir_path_mm=self.stir*1000,ladle_soil_g=f['remaining_soil']*.25,cloth_uptake_ml=.82-self.film_ml,
             rest_gap_mm=1000*math.dist(p,REST+[0,0,.0095]),pot_tilt_deg=math.degrees(math.acos(np.clip(row['rot'][P][2][2],-1,1))),
             hand_food_N=sum(v for k,v in row['contacts_Ns'].items() if ('Potato' in k or 'Carrot' in k) and 'robot_' in k)/.05,ladle_pitch_deg=math.degrees(math.acos(np.clip(rot[2,2],-1,1))),
             **{v+'_ml':f['bowls'][n] for n,v in zip(B,'abc')})
        if row['phase'] in ('drain','tip','swing','recover','pour'):
            row['delivery_check']=emptying.inspect(row,int(np.argmin(abs(p[0]-np.array(BX)))))
    def publish(self,t):
        self.film.publish()
        soup_skin.update(self.nodes,t.last)
        self.waves(t.last,self.fluid.surface[P])
        self.geom(t.last)
    def execute(self,t):
        t.grasp(L,.255,[[x,-.032,z] for x in (-.033,.033) for z in (-.008,.126)],14.,1540.,64.)
        def move(label,x,y,h,d=.5,angle=0.):
            t.move(label,(x,y,Z+h),d,Rotation.from_rotvec([-angle,0,0]).as_matrix())
        def wait(s,n=4):t.tick(s,n)
        move('unpark',*REST[:2],.175,.6)
        move('mix_lower',X,.106,.175,.88)
        move('mix_dip',X,.106,.028,.71)
        for x in (X+.053,X-.053,X):
            move('stir',x,.106,.028,.56)
        move('raise',X,.106,.175,.63)
        for i,x in enumerate(XX):
            if i==2 and getattr(self,"mistake",None)=="09E":break
            r=BX[i]
            move('over_pot',x,.106,.181,.85+abs(t.grip.p[0]-x))
            move('dip',x,.106,skimmer.PICKUP,.75)
            wait('submerged',6)
            move('skim',x,Y,skimmer.PICKUP,.91)
            wait('under',5)
            move('lift',x,Y,.121,1.12)
            wait('load_bowl',6)
            move('lift',x,Y,.181,.53)
            wait('lifted')
            # Tip back over the stockpot using actual retained liquid and
            # submerged solid volume. No target is written to the ledger.
            displacement=t.last['liquid_ml']['cup_displacement_ml']
            target=108.
            degrees=math.atan(max(0.,(skimmer.CAPACITY-displacement-target)/(skimmer.AREA*1.e6*skimmer.Y)))
            move('decant_excess',x,Y,.181,.60,min(.275,degrees))
            wait('return_stock',4)
            move('steady_load',x,Y,.181,.39)
            wait('settle',4)
            t.mark('scoop_'+str(i))
            move('transfer',r,BY-.044,.181,1.+2.3*abs(r-x))
            move('over_bowl',r,BY-.044,.14,.39)
            wait('steady')
            move('pour',r,BY-.044,.151,1.36,1.94)
            if not emptying.finish(t,i):
                # Do not carry a jam into the next portion or the wash bath.
                # Preserve the measured failed trial and release to the bowl.
                t.mark('unresolved_'+str(i))
                t.grip=None
                return
            t.mark('served_'+str(i))
            move('right',r,BY-.044,.181,.82)
        move('return',*RINSE[:2],.181,2.2)
        move('wash',*RINSE[:2],.021,.78)
        for _ in range(2):
            move('wash',*RINSE[:2],.051,.3)
            move('wash',*RINSE[:2],.024,.3)
        move('dry',*RINSE[:2],.14,.69)
        move('rack',*REST[:2],.14,.64)
        move('park',*REST[:2],.011,.62)
        wait('rest',6)
        t.grip=None
        wait('released',6)
        t.grasp(D,.14,[[x,y,0.] for x in [-.023,.023] for y in [-.021,.021]],6.,1080.,58.)
        for x in [-.831,-.588]:
            move('wipe',x,DC[1],.005,1.48)
        wait('leave_cloth',6)
        t.grip=None
    def view(self,t):
        if t.last['phase']=='free_hold':return [-1.15,.146,1.0],[.02,-.337,.781],81.
        if t.last['phase'] in ('wipe','leave_cloth'):return [-.79,.209,.958],[.0,-.215,.568],53.
        if t.last['phase'] in ('lifted','skim','lift','under','pour','drain','tip','recover','swing','over_bowl','transfer'):
            center=np.add(t.last['xyz_m'][L],[0,0,.009])
            # The right pantry upright intersects the legacy eye at x=-0.48.
            # Pan to the open aisle as the ladle approaches the third bowl.
            w=float(np.clip((center[0]+1.00)/.37,0.,1.))
            w=w*w*(3.-2.*w)
            return center,[.19-.36*w,.054-.189*w,.34-.039*w],57.+w*7.
        p=t.last['xyz_m'][L]
        x=np.clip(p[0],-1.53,-.79)
        return [x,.156,.988],[.042,-.294,.543],59.

def make(key,b,spec):
    spec['parking_m']=[.145,-.66,0.]
    return Soup()

def score(key,rows):
    end=rows[-1]
    checks={}
    seen=set()
    for i,n in enumerate(F):
        served=[]
        for b,x in zip(B,BX):
            if all(math.dist(r['xyz_m'][n][:2],[x,BY])<RADIUS and Z+.012<r['xyz_m'][n][2]<Z+.068 for r in rows[-10:]):
                served.append(b)
        checks[n+'_via_ladle']=any(hit(r,n,P)>0 for r in rows[:11]) and any(hit(r,n,L)>0 and r['xyz_m'][n][2]>Z+.119 for r in rows)
        if len(served)==1:seen.add((served[0],n))
    for b in B:
        for kind in ('Carrot','Potato'):
            checks[b+'_'+kind]=len([1 for a,n in seen if a==b and n.startswith(kind)])==4
    checks['no_food_grip']=all(f['body'] in (L,D) for r in rows for f in forces(r))
    active='hydrostatics' in rows[0]
    fluid=broth.Stock(VOLUME,B) if active else Fluid()
    impulses=True
    last_force={}
    drift=0.
    for i,r in enumerate(rows):
        if active:
            f=fluid.step(r,.05 if i else 0.)
            measured=r['hydrostatics']
            impulses &= (measured['count']==(12 if i else 0) and last_force.keys()==measured['upward_Ns'].keys()
                          and all(abs(.05*v-measured['upward_Ns'][n])<1.e-7 for n,v in last_force.items()))
            last_force=f['buoyancy_N']
            previous=r['liquid_ml']
            drift=max(drift,*(abs(previous[k]-f[k]) for k in ['pot','cup','spill','pour_ml','cup_displacement_ml']))
        else:
            f=fluid.step(np.array(r['xyz_m'][L]),np.array(r['rot'][L]),.05 if i else 0.)
        drift=max(drift,abs(VOLUME-f['spill']-f['pot']-f['cup']-sum(f['bowls'].values())),
          max(abs(f['bowls'][b]-r['liquid_ml']['bowls'][b]) for b in B))
    if active:
        checks['hydrostatic_replay']=impulses and bool(last_force)
        checks['displaced_by_solids']=max(r['liquid_ml']['cup_displacement_ml'] for r in rows)>5.
    amounts=list(fluid.bowls.values())
    from .measure_replay import soup
    checks['stir_wash_wipe']=soup(rows,VOLUME)
    checks['conservative_replay']=drift<.001
    checks['enthalpy_balance']=all('heat' in r and abs(r['heat']['initial_J']-r['heat']['ambient_J']-
                      r['heat']['stored_J']-r['heat']['spilled_J'])<.01 for r in rows)
    checks['broth']=min(amounts)>85 and max(amounts)-min(amounts)<=10
    checks['wash']=fluid.rinse>1. and fluid.soil<.02
    checks['dry']=fluid.spill<1. and end['metrics'].get('cloth_uptake_ml',0.)>.6 and end['metrics'].get('stir_path_mm',0.)>65
    checks['supported_park']=sum(hit(r,L,R)>0 and math.dist(r['xyz_m'][L],REST+[0,0,.0095])<.015 for r in rows[-10:])>=6
    return checks
