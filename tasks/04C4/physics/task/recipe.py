"""04C4. World metres, kg in dynamics, g in food balance, C and joules.
The same controller drives the analytical paddle test and the live PhysX paddle.
"""
import numpy as np, math, json, time, os
from pathlib import Path
from math import sin, cos, pi, sqrt, exp
A=np.array
Z=A([0.,0.,1.])
PAN=A([1.784,-.853,.992])
POT=A([1.784,-1.457,.993])
BOARD=A([1.746,-.476,.945])
TRAY=A([2.023,-.474,.941])
BOWLS=A([[x,y,.7786] for x,y in [(.305,-2.02),(.306,-2.314),(-.009,-2.309),(-.015,-2.021)]])
SIDE=A([.594,-2.18,.777])
LEAVES=A([1.83,-1.98,.938])
PARK=PAN+A([-.173,.105,.166])
RT=Path(os.environ.get('EN26_TRIAL_ROOT',Path(__file__).resolve().parents[1])).parent
names='olive_oil butter onion salt garlic_clove dry_white_wine double_cream lemon parmesan black_pepper parsley'.split()
def grams():
 return {k:float(v['total_g']) for k,v in json.loads((Path(__file__).resolve().parent.parent/'amounts.json').read_text())['lots'].items()}
def ramp(x):
 x=max(0.,min(1.,x))
 return x*x*(3-2*x)
def bound(v,f):
 return v*min(1.,f/max(1e-10,sqrt(v@v)))
def enc(x):
 if isinstance(x,np.ndarray):return x.tolist()
 return x.item()
def save(p,x):
 Path(p).write_text(json.dumps(x,default=enc,allow_nan=False,indent=1))
def flight(a,b,q,height=1.255):
 up=a.copy();up[2]=height
 down=b.copy();down[2]=height
 return a+(up-a)*ramp(q*4)+(down-up)*ramp((q-.25)*2)+(b-down)*ramp((q-.75)*4)
class Paddle:
 def __init__(self):
  self.p=PARK.copy(); self.v=Z*0
 def step(self,goal,reaction):
  fmax=w=0.
  for _ in range(6):
   f=bound(.088*(1500*(goal-self.p)-71*self.v+9.81*Z),7.)
   self.v+=((f+reaction)/.088-9.81*Z)/120
   self.p+=self.v/120
   fmax=max(fmax,sqrt(f@f));w+=f@self.v/120
  return fmax,w
class Cook:
 """Finite-volume evaporator and two-compartment food transport."""
 def __init__(s):
  s.issued=grams()
  s.stock={k:s.issued[k] for k in names}
  s.stock.update(reserve=0.,tap=0.)
  s.pan={k:0. for k in s.stock}
  s.vapor={k:0. for k in s.issued}
  s.M=A(json.loads((Path(__file__).resolve().parent.parent/'amounts.json').read_text())['lots']['chestnut_mushroom']['body_masses_g'])
  s.m0=(s.M[:,None]*A([.105,.236,.318,.236,.105])).ravel()
  s.m=s.m0.copy()
  s.ts=np.full(60,21.);s.tc=s.ts.copy();s.brown=s.ts*0;s.soft=s.ts*0
  s.onion=s.garlic=s.butter=s.cheese=s.bind=s.juice=s.starch=s.drain=s.waterloss=s.absorb=0.
  s.metal=s.sauce=s.water=s.noodle=s.jug=21.
  s.aqua=2000.;s.heating=0.;s.power=0.;s.evap=s.bubble=s.wet=s.energy=s.boiltime=s.cooktime=0.
  s.simmer=False;s.mush=False;s.soaking=False;s.immersed=False;s.inpan=False
  s.reduction=None;s.drawn=s.discharge=s.toss=s.cover=s.wetted=s.drainedStarch=s.drawStarch=0.
  s.cold={'double_cream':7.,'butter':9.,'dry_white_wine':15.,'parmesan':12.}
  s.air=[];s.fresh={};s.pouring=None;s.nid=0
  s.sources={k:A([1.666+(i%6)*.106,-.168-(i//6)*.119,.933]) for i,k in enumerate(names)}
  s.sources.update(reserve=A([1.69,-1.174,1.00]),tap=A([1.385,-.134,.933]))
  s.density=dict(olive_oil=.91,butter=.94,onion=.70,dry_white_wine=.99,double_cream=.99,parmesan=.62,parsley=.21)
 def liquid(s):
  p=s.pan
  return (s.juice+p['olive_oil']+s.butter*p['butter']+p['dry_white_wine']+p['double_cream']+
          p['reserve']+p['tap']+p['parmesan']*s.cheese)
 def arrive(s,k,g,t):
  p=s.pan
  c=3.3*sum(p.values())+s.juice*4+1
  if k=='dry_white_wine':s.wet+=g
  if k=='parmesan':s.cheese*=p[k]/(p[k]+g)
  if k=='butter':s.butter*=p[k]/(p[k]+g)
  s.sauce+=(t-s.sauce)*(3.3*g)/(c+3.3*g)
  p[k]+=g
 def thermal(s,h):
  p=s.pan
  # Lumped wrought pan, stirred liquid, mushroom surface and core.
  mass=sum(p.values())+s.juice
  C=max(1.,mass*3.3)
  k=min(26.,C*.63)
  heat=k*(s.metal-s.sauce)
  drive=max(0.,min(s.power,36*(s.setpoint-s.metal)))
  s.energy+=drive*h
  contact=0.
  if s.mush:
   kx=.16+.08*(1-s.m/s.m0)
   q=kx*(s.metal-s.ts)
   q2=.19*(s.sauce-s.ts)
   core=.138*(s.ts-s.tc)
   contact=q.sum();heat-=q2.sum()
   s.tc+=h*core/(s.m*2.1)
   s.ts+=h*(q+q2-core)/(s.m*1.52)
   s.soft+=h*(1-s.soft)*np.maximum(s.tc-59,0)*.00018
   leak=np.minimum(np.maximum(0,s.m-.49*s.m0),s.m0*h*.000055*np.maximum(s.tc-66,0)*(1.05-s.soft*.7))
   s.juice+=leak.sum();s.m-=leak
   s.brown+=(1-s.brown)*np.maximum(0,s.ts-91)*h*.000145/(1+s.juice/18)
  s.metal+=h*(drive-contact-k*(s.metal-s.sauce)-2.3*(s.metal-21))/680
  s.sauce+=h*(heat-min(1.7,C*.07)*(s.sauce-21))/C
  if p['butter']>0:s.butter+=h*(1-s.butter)*max(0.,s.sauce-30)*.006
  if p['parmesan']>0:s.cheese+=h*(1-s.cheese)*max(0.,s.sauce-50)*(.0026+s.shear*.001)
  if p['onion']>0:s.onion+=h*(1-s.onion)*max(0.,s.sauce-60)*.00015
  if p['garlic_clove']>0:s.garlic+=h*(1-s.garlic)*max(0.,s.sauce-58)*.00043
  ex=min(max(0,p['onion']-s.issued['onion']*.74),max(0,s.sauce-70)*.002*h)
  if s.food is not None:ex=s.food.exude(s,ex)
  p['onion']-=ex;s.juice+=ex
  # Moisture cannot leave without latent heat. In a dry pan only exudate boils.
  s.evap=0.
  for key,available,boil,L in [('dry_white_wine',p['dry_white_wine'],91.+6.0*min(1.,p['double_cream']/160),2040.),
                ('exudate',s.juice,98.,2256.),('double_cream',max(0.,p['double_cream']-161),97.,2256.)]:
   loss=min(available,max(0.,s.sauce-boil)*min(h*.115,C/L),h*.82)
   if loss>0:
    s.sauce-=L*loss/C
    if key=='exudate':
     s.juice-=loss
     # Exudate source balance resolved at readout.
    else:p[key]-=loss
    s.evap+=loss/h
  if p['double_cream']>180 and s.sauce>=93:s.simmer=True
  if s.heating or s.water>21:
   cp=490+4.18*s.aqua
   flux=0.
   if s.immersed:
    flux=(s.water-s.noodle)*36
    s.noodle+=flux*h/(510+4.18*s.absorb)
    d=min(s.aqua,(409-s.absorb)*h*.000205*max(0.,s.noodle-73))
    s.absorb+=d;s.aqua-=d
    s.starch+=h*(10-s.starch)*max(0.,s.noodle-70)*.00015
    s.cooktime+=h*(s.noodle>88)
   s.water+=h*(s.heating-2.45*(s.water-21)-flux)/cp
   dv=min(s.aqua,max(0.,s.water-99.8)*cp/2256.)
   s.bubble=dv/h;s.water-=dv*2256/cp;s.aqua-=dv;s.waterloss+=dv
   s.boiltime+=h*(s.water>=98.)
  if s.stock['reserve']>0:s.jug+=(21-s.jug)*h*.0032
  if s.inpan and s.carry<0 and not s.filled.any():
   q=(s.noodle-s.sauce)*12
   s.noodle-=h*q/(510+4.18*s.absorb)
   s.sauce+=h*q/C
   starch=s.drawStarch*p['reserve']/100
   viscosity=(.30+1.45*starch)*s.cheese*(470/max(250,s.liquid()))**1.75
   s.bind+=h*(1-s.bind)*viscosity*s.shear*1.2
   uptake=min(max(0.,s.liquid()-s.cover),h*(.04+.97*s.shear)*s.bind*(s.liquid()-s.cover))
   s.cover+=uptake
  if s.fixedFilm is not None:s.cover=s.fixedFilm-s.pan['parmesan']*(1-s.cheese)
 def stats(s):
  return dict(pan_C=s.metal,liquid_C=s.sauce,water_C=s.water,ribbon_C=s.noodle,
   mushroom_surface_C=[min(s.ts),max(s.ts)],mushroom_core_C=[min(s.tc),max(s.tc)],
   mushroom_g=s.m.sum(),brown=s.brown.mean(),soft=s.soft.mean(),exudate_g=s.juice,evap_g_s=s.evap,
   wine_g=s.pan['dry_white_wine'],wine_at_cream_g=s.reduction,cream_simmer=s.simmer,melt=s.cheese,
   onion=s.onion,garlic=s.garlic,butter=s.butter,reserved_ml=s.drawn,jug_remaining_g=s.stock['reserve'],
   starch_leached_g=s.starch+s.drawStarch,starch_returned_in_film_g=s.starch_film(),
   net_pasta_solids_g=s.issued['tagliatelle']-s.starch-s.drawStarch+s.starch_film(),
   starch_dose_g=s.drawStarch*s.pan['reserve']/100,drained_g=s.drain,water_vapour_g=s.waterloss,
   hydration_g=s.absorb,hot_pasta_s=s.cooktime,emulsified=s.bind,coating_g=s.cover,pool_g=s.liquid()-s.cover,
   pan=s.pan.copy(),reservoirs=s.stock.copy(),flight_g=sum(e[1] for e in s.air))
class Task(Cook):
 def __init__(s,driver=None,miss='',full=False):
  super().__init__()
  s.driver=driver or Paddle();s.full=full;s.miss=miss;s.setpoint=21.;s.shear=0.
  s.rng=np.random.default_rng(404)
  s.label='initial';s.tick=s.sec=s.t=0;s.map=[];s.events={};s.peak={};s.work={};s.impact=s.flow=0.
  # Artist builds the first native mesh before run() enters a control interval.
  s.u=s.time=0.;s.local=0;s.window=None
  s.tool='';s.grip='';s.hand=Z*0;s.hv=Z*0;s.home=Z*0
  s.cuts=np.zeros((12,4));s.slide=-.317;s.slide_v=0.;s.knife=.069;s.kv=0.;s.knife_work=0.
  from .contact import PanContact
  s.bed=PanContact()
  # Different cap aspect ratios at the measured masses. Keep the
  # outer edge within the same board and knife envelope.
  s.r=np.cbrt(s.M/21)*.0212*(1+.083*np.sin(2.41*np.arange(12)+.64))
  s.parents=BOARD+A([[.058*(i%4-1.5),.061*(i//4-1),0.] for i in range(12)])
  s.yoff=(s.r[:,None]*np.arange(-2,3)*.4).ravel()
  s.mp=np.repeat(s.parents,5,axis=0);s.mp[:,1]+=s.yoff;s.mp[:,2]+=.020
  s.mv=s.mp*0;s.rot=np.zeros(60);s.omega=s.rot.copy()
  s.yaw=np.zeros(60);s.group=np.arange(60)%4
  s.fall=np.where(s.rng.uniform(size=60)>.47,1.,-1.)
  s.yawGoal=s.rng.uniform(0,2*pi,60)
  s.np=TRAY+A([[-.052,-.052,0],[.052,-.052,0],[.052,.052,0],[-.052,.052,0]])
  s.nv=s.np*0;s.flex=s.np*0
  s.adhesion=np.zeros(4);s.food=None
  s.n0=s.np.copy()
  s.leaf=LEAVES.copy();s.lv=Z*0;s.col=POT.copy()+.004*Z;s.cv=Z*0
  s.bowl=np.zeros(4);s.filled=np.zeros(4,dtype=bool);s.portions=[]
  s.debris=[];s.spice=[];s.pulse=0.;s.splash=0.;s.act=0.;s.contact=0.
  s.half=None;s.pmax=0.;s.impulse=0.;s.torque=0.;s.workPress=0.;s.fixedFilm=None
  s.spots=A([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*.050
  s.carry=-1;s.tools_at_rest=False;s.outlet=Z*0
  s.gripErrors=[];s.curve=[];s.heights=[];s.split=False;s.plateTemps=np.ones(4)*21
  s.force={};s.hits=0;s.peak_m=0.;s.probe=[]
  from .strand import Strands
  s.rods=Strands(s);s.rods.loose[:]=10
  s.fork=s.rods.park[3].copy();s.fork_v=Z*0;s.fork_C=21.
  s.fork_N=Z*0;s.fork_slip=0.
  s.tilt=s.spin=s.fill_level=0.
 def push(s,k,f,w):
  s.force[k]=max(s.force.get(k,0),f);s.peak[k]=max(s.peak.get(k,0),f);s.work[k]=s.work.get(k,0.)+w
 def servo(s,x,v,goal,mass,limit,base=-5.,key='fixture',h=.0125):
  f=0*Z if goal is None else bound(mass*((goal-x)*1500-v*68+9.81*Z),limit)
  v+=h*(f/mass-9.81*Z);x+=h*v
  if x[2]<base:
   if v[2]<-9.81*h-.015:s.impact+=mass*(-v[2]-9.81*h)
   x[2]=base;v[2]=0.;v[:2]*=.46
  s.push(key,sqrt(f@f),f@v*h)
 def note(s,key):
  s.events[key]=s.record()
  s.events[key]['mushroom_xyz']=s.mp.copy()
  s.events[key]['mushroom_mass']=s.m.copy()
  s.events[key]['mushroom_core']=s.tc.copy()
  s.events[key]['mushroom_surface']=s.ts.copy()
 def record(s):
  return dict(pan_contact=s.bed.report(s) if s.food is None else None,seating=s.food.report(s) if s.food is not None else None,tick=s.tick,recipe_s=s.sec,**s.stats(),filled=s.filled.copy(),served_g=s.bowl.copy(),
              blade_J=s.knife_work,cuts=s.cuts.copy(),torque=s.torque,paddle=s.driver.p.copy(),
              load_N=s.force.copy(),shear=s.shear,flex=s.flex.copy(),nests=s.np.copy(),
              leaf=s.leaf.copy(),speed=np.linalg.norm(s.nv,axis=1),flow_g_s=s.flow,
              press_work_J=s.workPress,lift_m=s.pmax,impulse_Ns=s.impact,
              bowl_C=s.plateTemps.copy(),fork_xyz=s.fork.copy(),fork_v=s.fork_v.copy(),
              fork_C=s.fork_C,fork_on_nest_N=s.fork_N.copy(),fork_slip_m_s=s.fork_slip,
              fork_contact=s.rods.report(),tilt_rad=s.tilt,free_surface_m=s.fill_level,
              lip_xyz=s.outlet.copy(),jug_C=s.jug)
 def finish_drive(s):
  goal,reaction=s.pending_drive
  f,w=s.driver.step(goal,reaction)
  s.push('paddle',f,w)
  s.pending_drive=None
 def paddle(s,goal):
  d=s.driver;p=d.p
  delta=p-PAN
  depth=max(.003,s.liquid()/49000+.006*(s.pan['onion']>0)+.013*s.mush+.043*s.inpan)
  dist=np.linalg.norm(delta[:2])
  speed=np.linalg.norm(d.v[:2])
  a=min(1.,max(0.,(depth+.011-delta[2])/.014))*(dist<.125)
  r=bound(-a*.85*d.v,.68)
  # Measure drag from the incoming paddle velocity, as in the original
  # integrator. The paddle can finalize at the tick join if no rod
  # or force calculation reads its outgoing state during this interval.
  assert getattr(s,'pending_drive',None) is None
  s.pending_drive=(goal.copy(),r+bound(s.rods.reaction,.45))
  if not getattr(s,'defer_drive',False):s.finish_drive()
  s.contact=np.linalg.norm(r)
  s.shear=a*min(1.5,speed/.24)
  s.toss+=s.shear*.05
  if s.shear>.01:
   s.hits+=1;s.impulse+=s.contact*.05
   # Rotational entrainment from measured torque, below static wall friction at rim.
   s.torque=np.cross(delta,-r)[2]
   da=np.clip(s.torque*.69,-.028,.028)
   if not s.inpan:s.bed.twist+=da
   if s.mush and not s.inpan:
    xy=s.mp[:,:2]-PAN[:2];s.mp[:,:2]=PAN[:2]+xy@A([[cos(da),sin(da)],[-sin(da),cos(da)]])
    s.yaw+=da
   for g in (() if s.food is not None else s.debris):
    x,y=g[0][:2]-PAN[:2];g[0][:2]=PAN[:2]+[cos(da)*x-sin(da)*y,cos(da)*y+sin(da)*x]

 def drops(s):
  # Gravity from the lip or tool exit. Resolve fractional emission times.
  pending=[]
  for k,g,t,p,v,j in s.air:
   dt=s.fresh.pop(j,.05)
   p+=v*dt-4.905*Z*dt*dt;v[2]-=9.81*dt
   h=.001+s.liquid()/53000+(.046 if s.inpan else 0)
   if p[2]<=PAN[2]+h:
    if np.linalg.norm(p[:2]-PAN[:2])>.141:raise RuntimeError(('spill',k,p))
    if k not in ('dry_white_wine','double_cream','reserve','olive_oil','tap'):s.impact+=abs(v[2])*g*.001
    s.flow+=20*g;s.splash+=g
    if k=='double_cream' and s.reduction is None:s.reduction=s.pan['dry_white_wine']
    s.arrive(k,g,t)
    s.debris.append([p.copy(),k,j,g])
   else:pending.append((k,g,t,p,v,j))
  s.air=pending
 def starch_film(s):
  return s.drawStarch*s.pan['reserve']/100*s.cover/max(s.liquid(),1e-9)
 def load_g(s,i):
  if s.filled[i]:return s.bowl[i]
  # Starch in the bath and jug has left the dough. Only the part in the
  # adhered reserve returns as load. The reserve itself counts water alone.
  pasta=s.issued['tagliatelle']-s.starch-s.drawStarch+s.starch_film()+s.absorb
  return pasta*.25+(s.adhesion[i] if s.carry==i else s.portion(i))
 def portion(s,i):
  extras=0. if s.food is None else s.food.carried[i]
  return (s.cover+s.pan['parmesan']*(1-s.cheese)*s.inpan+s.pan['salt']*s.inpan)/4+extras
 def balance(s):
  # source-specific evaporation of stirred exudate by relative released amounts
  p=s.pan;dry=s.m0.sum()-s.m.sum();on=126.-p['onion'];total=dry+on
  ret=s.juice/max(.00001,total)
  frac=s.cover/s.liquid()
  edible={k:v for k,v in p.items() if k not in ('tap','reserve')}
  edible['chestnut_mushroom']=s.m.sum()+dry*ret*frac
  edible['onion']+=on*ret*frac
  for k in ('olive_oil','butter','dry_white_wine','double_cream','parmesan'):edible[k]*=frac
  edible['parmesan']+=p['parmesan']*(1-s.cheese)*(1-frac)
  edible['mixed_leaf_salad']=100.*(np.linalg.norm(s.leaf-SIDE)<.012)
  edible['tagliatelle']=300.-s.starch-s.drawStarch*(1-p['reserve']*frac/100)
  edible['pasta_water']=s.absorb+p['reserve']*frac
  # Unentrained solids are pan residue, not served food.
  retained={}
  if s.food is not None:
   free=s.food.site<0
   for code in np.unique(s.food.lot[free]):
    k=names[code-120] if code else 'chestnut_mushroom'
    retained[k]=s.food.g[free&(s.food.lot==code)].sum()
    edible[k]-=retained[k]
  leftover={k:0. for k in s.issued}
  leftover.update(chestnut_mushroom=dry*ret*(1-frac),onion=on*ret*(1-frac),
    pasta_water=s.aqua+s.stock['reserve']+p['reserve']*(1-frac),
    tagliatelle=300.-edible['tagliatelle'])
  for k in ('olive_oil','butter','dry_white_wine','double_cream','parmesan'):leftover[k]=p[k]*(1-frac)
  leftover['parmesan']*=s.cheese
  for k,v in retained.items():leftover[k]+=v
  vapor=dict(chestnut_mushroom=dry*(1-ret),onion=on*(1-ret),pasta_water=s.waterloss,
    double_cream=198.-p['double_cream'],dry_white_wine=99.-p['dry_white_wine'])
  ledger={}
  for k,g in s.issued.items():
   residue=s.stock.get(k,0.)+leftover[k]
   ledger[k]=dict(input=g,served=edible[k],remaining=residue,vapor=vapor.get(k,0.),
     drift=g-edible[k]-residue-vapor.get(k,0.))
  return ledger
