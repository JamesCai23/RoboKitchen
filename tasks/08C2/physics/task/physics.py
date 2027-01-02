"""Coupled bench solver. SI dynamics, inventories in g, temperatures in deg C."""
import math, time, json
from .contact import Pinch
from .wetting import Wetting
from . import teaspoon
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
V=np.array
G=9.81
dt=1/240
TOP=.914
HOB=.958
TIN=V([.54,-2.53,TOP])
BOARD=V([1.035,-2.54,TOP])
RACK=V([0,.32,.445])
MICRO=V([2.62,-1.89,.973])
X,Y=np.meshgrid(np.linspace(-.148,.148,61),np.linspace(-.098,.098,41))
def unit(x):return max(0.,min(1.,float(x)))
def norm(x):return math.sqrt(x@x)
def rot(a):
 c,s=math.cos(a),math.sin(a)
 return V([[c,0,s],[0,1,0],[-s,0,c]])
def jsoncast(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,Path):return str(v)
 raise ValueError(type(v))
def dump(file,data):
 file.write_text(json.dumps(data,default=jsoncast,indent=1,allow_nan=False))
# tsp = 5 ml. Assumed densities g/ml .8 powder, 1.04 custard, .96 vanilla.
issue=dict(plain_flour=150.,baking_powder=2.,egg=49.+52.+51.,white_chocolate_chips=250.,rhubarb=200.,custard=62.4,fruit_water=30.,tin_butter=5.,salted_butter=225.,custard_powder=50.,brown_sugar=200.,batter_caster_sugar=100.,vanilla_extract=9.6,fruit_caster_sugar=75.,pink_colouring=.15)
def plus(a,b):
 for k,x in b.items():a[k]=a.get(k,0.)+x
def take(a,m):
 f=min(1.,m/max(1e-15,sum(a.values())))
 b={k:f*x for k,x in a.items()}
 for k,x in b.items():a[k]-=x
 return b
class Carrier:
 """A translating clamp and one tilting journal. Position is the underside centre."""
 def __init__(self,name,pos,r,h,kg,contents=None,kind='cup'):
  self.name=name;self.p=V(pos,float);self.home=self.p.copy();self.floor=self.p[2]
  self.r=r;self.h=h;self.kg=kg;self.lot=contents or {};self.kind=kind
  self.v=np.zeros(3);self.a=self.w=0.;self.held=False;self.impact=0.
  self.T=21.;self.core=21.;self.work=0.;self.turn=0.;self.contact=0.;self.effort=0.
  self.support=self.mass*G
 @property
 def grams(self):return sum(self.lot.values())
 @property
 def mass(self):return self.kg+.001*self.grams
 @property
 def lip(self):return self.p+rot(self.a)@V([self.r,0.,self.h])
 @property
 def depth(self):
  rho=1.26 if self.name in ('reserve','icing') else .62 if self.name in ('sieve','dry','flour','boost','powder') else 1.07
  return .004+self.grams*1e-6/(math.pi*(self.r-.004)**2*rho)
 def step(self,goal,angle=0.,load=0.,zmin=None,resist=0.,bias=0.):
  m=self.mass+load;f=np.zeros(3);tau=0.;inertia=m*max(.0003,.45*self.r**2+.4*self.h**2)
  if self.held:
   f=m*(2100*(goal-self.p)-83*self.v);f[2]+=m*G-resist+bias
   f*=min(1.,min(48.,m*(135. if self.name in ("knife","cross","brush") else 35.))/max(1e-10,norm(f)))
   tau=max(-3.5,min(3.5,inertia*(1350*(angle-self.a)-66*self.w)))
  self.effort=norm(f);self.w+=dt*tau/inertia;self.a+=dt*self.w
  self.v+=dt*f/m;self.v[2]+=dt*(resist/m-G)
  before=self.p.copy();self.p+=dt*self.v
  self.support=0.
  z=self.floor if zmin is None else zmin
  if self.p[2]<=z:
   self.support=max(0.,-m*self.v[2]/dt);self.v[2]=max(self.v[2],0.);self.p[2]=z
   v=norm(self.v[:2]);self.v[:2]*=max(0.,1.-.48*self.support*dt/(m*max(1e-10,v)))
  self.work+=float(f@(self.p-before))+tau*self.w*dt
  self.contact=resist+self.support
  return f,tau

class Slab(Wetting):
 """Impacts deposit finite masses. SK material traces move with flow, then freeze at set."""
 def __init__(self):
  self.base=X*0;self.init_wet(X,Y);self.chips=[]
  self.film=X*0;self.T=np.zeros((3,*X.shape))+21.;self.set=self.T*0
  self.water=self.T*0;self.brown=X*0;self.ev=0.;self.q=0.;self.started=False
  self.edge=np.exp(-np.minimum(.148-abs(X),.098-abs(Y))/.010)
  self.cut=np.zeros((5,80));self.press=np.zeros_like(self.cut)
  self.gap=np.zeros(5);self.portions=[];self.loss=0.
  self.rng=np.random.default_rng(821)
 def spread(self,xy,m,g,s):
  x,y=xy;d=np.exp(-((X-x)**2+(Y-y)**2)/(2*s*s));g+=d*(m/d.sum())
 def hit(self,kind,xy,m,T,lot,idx):
  x,y=xy
  if kind=='mix':
   self.pour_hit(xy,m,T)
   if lot.get('white_chocolate_chips',0)>0:
    self.chips.append([x,y,self.rng.uniform(.1,.95),lot['white_chocolate_chips']])

  elif kind=='icing':
   self.icing.append([x,y,m,T,idx,self.charge])
  else:
   dst=self.pending[kind]
   for _ in range(4):
    dx,dy=self.rng.normal(0,.006 if kind=='jam' else .004,2)
    dst.append([x+dx,y+dy,m/4,T,self.rng.uniform(.075,.25)])
 def stir(self,p,dp,depth):
  if depth<=0:return
  for seq in (self.fruit,self.cust):
   if not len(seq):continue
   t=seq;d=t[:,:2]-p
   g=np.exp(-(d*d).sum(1)/.00092)*min(depth/.012,1.)
   # entrained wake of a submerged skewer, including tangential roll
   t[:,:2]+=g[:,None]*(dp*1.08+norm(dp)*np.column_stack((-d[:,1],d[:,0]))*56)
   t[:,4]+=g*norm(dp)*4*(.92-t[:,4])
   t[:,:2]=np.clip(t[:,:2],[-.145,-.095],[.145,.095])
 def init_heat(self):
  self.started=True
  F,C,ft,ct=self.fields(temperature=True)
  self.cover=F+C;self.volume=self.base+F+C
  self.water[:]=self.base*.21/3+(F*.46+C*.64)*V([.15,.35,.50])[:,None,None]
  self.cp=2.5*(.35*self.volume+.65*gaussian_filter(self.volume,5))/3
  # Use deposited temperatures and conserve sensible heat across initialization.
  mixed=(self.T[2]*self.base+ft*F+ct*C)/self.volume
  self.T[:]=mixed
  self.depth_map=self.m_to_z*self.base+.0034*np.tanh(3.6*self.cover)
  self.water0=self.water.copy()
 def heat(self,h,air,scale,on_tin):
  # Finite volume bottom, centre and top. Assigned bake models 37.5 recipe min.
  t=self.T;w=self.water;cp=self.cp
  k=((.00138 if air>90 else .0038)/(.85+.15*self.volume/self.volume.mean()))
  ds=h*scale;H=air-t
  flux=H*(.000105*self.edge)
  flux[0]+=self.bottom_flux(t[0],air,ds,on_tin)
  flux[2]+=H[2]*(.00061 if air>90 else .00195)
  self.q+=ds*flux.sum()
  lateral=.00089*np.diff(t,axis=2)
  flux[:,:,:-1]+=lateral;flux[:,:,1:]-=lateral
  lateral=.00089*np.diff(t,axis=1)
  flux[:,:-1]+=lateral;flux[:,1:]-=lateral
  flux[:-1]+=k*(t[1:]-t[:-1]);flux[1:]+=k*(t[:-1]-t[1:])
  transfer=.002*(w[:-1]-w[1:])*ds
  w[1:]+=transfer;w[:-1]-=transfer
  evap=np.minimum(w*.08,np.maximum(0,t-68)**1.5*ds*V([1.65e-8,3.9e-8,8.8e-8])[:,None,None]*(1+.45*self.edge)*np.minimum(1,w/.012))
  self.ev+=evap.sum();w-=evap
  self.T+=(flux*ds-evap*2250)/cp
  self.set+=np.maximum(0,t-69)*.00020*ds*(1-self.set)
  self.brown+=np.maximum(t[2]-92+8*self.edge,0)*.000028*ds*(1-self.brown)
  if len(self.white):
   self.exchange(self.white,self.icing_index,self.T[2],self.cp,h,31.,2.)
 @property
 def ready(self):return self.started and self.set[1].min()>.87 and self.ev>25.
 @property
 def shrink(self):return 1.-.016*self.set.mean()-.006*min(self.ev/85,1.)
 def height(self):
  mean=self.base.sum()*1e-6/.058/.99
  if not mean:return 0.
  return mean*(1+.42*self.set.mean())+.002*(bool(len(self.fruit))+bool(len(self.cust)))*.5
 def knife(self,i,z,h,force):
  # blade heel and point bow up slightly. Damage only on a loaded advancing edge
  u=np.linspace(-1,1,80);top=self.height()*(1+.033*np.sin(u*16+i))+.004
  depth=np.clip((top-z-.00017*u**6)/top,0,1)
  old=self.cut[i].copy()
  if force>2.5 and self.ready and self.T[1].max()<55:
   self.cut[i]=np.maximum(old,depth);self.press[i]=np.maximum(self.press[i],force*(.6+.4*np.sqrt(1-u*u))/.00034)
  self.gap[i]=.0014*self.cut[i].min()
  return np.mean(self.cut[i]-old)*force*self.height()
 def portions_mass(self,grams):
  assert self.cut.min()>.999 and self.ready
  result=np.zeros((3,4))
  def add(x,y,m):
   np.add.at(result,(np.clip(((y+.098)*3/.196).astype(int),0,2),np.clip(((x+.148)*4/.296).astype(int),0,3)),m)
  add(X,Y,self.volume-(self.water0-self.water).sum(0))
  result+=self.white_mass.reshape(3,4)
  assert abs(result.sum()-grams)<1e-5,(result.sum(),grams)
  return result.ravel()

class Bench:
 def __init__(self,rec):
  self.rec=rec;self.b={};self.t=0;self.material_s=0.;self.phase='raw';self.slab=Slab()
  self.drops=[];self.lost={};self.waste={};self.stats=[];self.clock=[]
  self.soft=self.melt=self.cocoa=self.diss=self.mixed=self.egg_shear=0.
  self.stirring=0.;self.fq=self.bq=self.mq=0.;self.air=21.;self.fev=0.;self.ev=0.;self.burst=False
  self.dials=[0.,0.,0.,0.];self.joints=[0.,0.,0.,0.];self.microdoor=0.;self.mtarget=0.;self.mv=0.
  self.contact=None;self.jet=None;self.force=None;self.heat='';self.focus=None;self.peak=0.;self.spill=0.
  self.noise=V([0.]*7);self.flowed={};self.chop=np.zeros(10);self.fold=0.;self.bake_s=0.;self.bcool=0.
  self.strokes=0.;self.colour=0.;self.route='';self.negative=None;self.window=None;self.path=[];self.angle=0
  def add(n,x,y,r,h,kg,k=None,kind='cup',z=TOP):
   self.b[n]=Carrier(n,[x,y,z],r,h,kg,{k:issue[k]} if k else {},kind)
  add('fruit',-.235,.179,.101,.071,.56,None,'pan',HOB)
  add('butter',.235,.179,.108,.095,.63,None,'pan',HOB)
  add('sticks',-.64,.135,.091,.051,.21,'rhubarb')
  add('sugar',-.85,.11,.044,.043,.12,'fruit_caster_sugar')
  add('water',-.966,.104,.033,.041,.08,'fruit_water')
  add('dye',-1.064,.12,.013,.023,.023,'pink_colouring')
  add('cubes',.628,.143,.096,.055,.28,'salted_butter')
  add('brown',.824,.132,.07,.064,.13,'brown_sugar')
  add('caster',1.,.115,.051,.046,.12,'batter_caster_sugar')
  add('eggs',1.166,.157,.066,.057,.15,'egg')
  add('mix',.105,-2.232,.126,.103,.36,None,'bowl')
  add('flour',.34,-2.063,.069,.069,.17,'plain_flour')
  add('powder',.495,-2.061,.05,.048,.12,'custard_powder')
  add('boost',.60,-2.061,.024,.024,.04,'baking_powder')
  add('vanilla',.68,-2.06,.026,.032,.04,'vanilla_extract')
  add('sieve',.10,-2.562,.103,.047,.13,None,'sieve')
  add('tin',*TIN[:2],.15,.041,.39,None,'tin')
  add('paper',*BOARD[:2],.15,.039,.009,None,'paper',TOP+.017)
  add('board',*BOARD[:2],.23,.017,.71,None,'board')
  add('chop',.982,-2.119,.116,.014,.22,None,'paddle')
  add('reserve',1.207,-2.177,.068,.05,.18,None,'bowl')
  self.b['chop'].lot={'white_chocolate_chips':150.};self.b['reserve'].lot={'white_chocolate_chips':100.}
  add('custard',.781,-2.254,.044,.041,.09,'custard')
  add('brush',.69,-2.205,.017,.013,.046,'tin_butter','brush')
  for i,n in enumerate(['wood','whisk','spatula','jam','cream','pin','icing','knife','cross','grip']):
   scoop=n in ('jam','cream','icing')
   add(n,-1.15+.086*i,.258,(.012 if n=='cream' else .021) if scoop else .009,.014 if scoop else .005,.082,None,'spoon' if scoop else 'tool',TOP+.001)
  for n,x,y in [('knife',-1.685,.157),('cross',-1.37,.192),('grip',-1.561,.305)]:
   o=self.b[n];o.p[:2]=[x,y];o.home=o.p.copy()
  add('teaspoon',-1.484,.017,teaspoon.R,teaspoon.H,.032,None,'spoon',TOP+.001)
  self.spoon_tick=None;self.spoon_strokes=[]
  self.pinch=Pinch(self.b['grip']);self.trace_cream=False
  self.tool=None;self.backlog=0.;self.hotgas=0.;self.chip_used=0.
  self.carry=None;self.pieces=[];self.blade_i=-1;self.mask=0
  self.frame='raw';self.force_peak=0.;self.work=0.;self.contacts={};self.drop_id=0
 @property
 def paper(self):return self.b['paper']
 def balance(self):
  total={}
  for obj in list(self.b.values())+self.pieces:plus(total,obj.lot)
  for p,v,k,lot,t,s,idx in self.drops:plus(total,lot)
  plus(total,self.lost);plus(total,self.waste)
  err={k:total.get(k,0)-q for k,q in issue.items()}
  assert max(map(abs,err.values()))<1e-6,err
  return err
 def state(self):
  f,b,m=self.b['fruit'],self.b['butter'],self.b['reserve'];s=self.slab
  return dict(white_balance_g=dict(folded=self.chip_used,melted=getattr(self,'melted_g',m.grams*self.cocoa),in_bowl=m.grams,on_spoon=self.b['icing'].grams,in_flight=sum(sum(q[3].values()) for q in self.drops if q[5]=='icing'),deposited=s.white[:,2].sum(),bowl_support_N=m.support),phase=self.phase,tick=self.t,wet=s.report(),pinch=self.pinch.report(self.pieces[0]) if self.pieces else None,material_s=self.material_s,inventory_g={k:o.lot.copy() for k,o in self.b.items() if o.grams>1e-7},evap_g=self.lost.copy(),flight_g=sum(sum(d[3].values()) for d in self.drops),spilled=self.spill,
   fruit=[f.T,f.core,self.soft,self.fev,self.colour,self.fq],butter=[b.T,b.core,self.melt,self.diss,self.bq,self.bcool],
   mix=[self.egg_shear,self.mixed,self.fold,self.chip_used],chocolate=[m.T,m.core,self.cocoa,self.mq],chop=self.chop.copy(),
   oven=[self.air,self.bake_s,s.q],crumb=[s.T.min(),s.T[1].mean(),s.T.max(),s.set[1].min(),s.brown.mean(),s.ev,s.shrink],blade=s.cut.min(1),through=int((s.cut.min(1)>.999).sum()),portions=[(o.name,o.grams,o.p.copy(),o.support,norm(o.v)) for o in self.pieces],peak=self.peak,loads=self.loads(),dial_deg=self.joints.copy(),residual=self.balance())
 def loads(self):
  paper=self.paper;tin=self.b['tin'];board=self.b['board']
  up=paper.support if not paper.held else 0.
  return [self.b['fruit'].support,self.b['butter'].support,tin.support+(up if norm(paper.p-tin.p)<.01 else 0.),board.support+(up if norm(paper.p-board.p)<.04 else 0.)+sum(o.support for o in self.pieces)]
 def mark(self,name):
  self.phase=name;r=self.state();r["monotonic_s"]=time.monotonic();self.stats.append(r);self.rec.note(r)
 def window_at(self,name,view,n=6):
  if self.rec.verify:
   if self.negative=='cold':
    n={'reset':6,'marbled':6,'unbaked':16}.get(name,0)
   else:
    n={'reset':6,'stalks':4,'butter_raw':4,'reserve_raw':4,'separate':4,
       'sticks_pour':20,'reduce':20,'dye_pour':20,'ruby':14,'melt':16,'sift':16,'grease':12,
       'eggs_pour':20,'beat':16,'chop':14,'chop_pour':24,'fold':18,'growing':20,'jam':16,
       'teaspoon':28,'cream':16,'marble':24,'marbled':6,'oven_in':14,
       'set':8,'cooled_tin':10,'molten':6,'ribbon':20,'remainder':2,'zigzag':4,
       'cut':20,'pinch':22,'inside':24,'release':22,'detail':2}.get(name,0)
   if not n:return
  self.rec.start(self,name,view,n)
 def vapor(self,o,k,g):
  q=min(o.lot.get(k,0),g);o.lot[k]-=q;self.lost[k]=self.lost.get(k,0)+q;return q
 def thermal(self,h):
  f,b,r=self.b['fruit'],self.b['butter'],self.b['reserve'];s=self.slab
  L,R,A,D=self.joints
  power=unit(L/68) if norm(f.p-V([-.235,.179,HOB]))<.012 else 0.
  bp=unit(R/38) if norm(b.p-V([.235,.179,HOB]))<.012 else 0.
  self.air+=h*((21+159*unit(A/95)-self.air)/78-(self.air-21)*unit(D/65)/32)
  self.hotgas=power+.55*bp
  if f.grams>1.:
   C=f.grams*1.65+130
   q=620*power;exchange=(f.T-f.core)*(17+33*self.stirring)
   ev=min(.29,max(0.,f.T-95)*.047)*h
   self.fev+=self.vapor(f,'rhubarb',ev)
   f.T+=(h*(q-3.4*(f.T-21)-exchange)-ev*2250)/C
   f.core+=h*exchange/(f.grams*1.55+35)
   self.soft+=(1-self.soft)*max(0,f.core-71)*(.00039+self.stirring*.00058)*h
   self.fq+=q*h
   self.colour+=h*self.stirring*2.*(unit(f.lot.get('pink_colouring',0)/.15)-self.colour)
   self.noise[2]+=ev
  if b.grams>2:
   q=605*bp;ex=(b.T-b.core)*(19+self.stirring*19)
   dm=min(1-self.melt,h*max(0.,(b.T+b.core)*.5-29)*.00082)
   self.melt+=dm
   self.diss+=h*(1-self.diss)*self.melt*(.023+.21*self.stirring)
   b.T+=((q-ex-(2.05 if bp>.05 else 2.72)*(b.T-21))*h-dm*225*66)/(205+b.grams*1.12)
   b.core+=ex*h/(50+b.grams*1.12);self.bq+=q*h
  if self.heat=='coolButter':self.bcool+=h
  if r.grams>1:
   q=355.*int(self.burst and self.microdoor<.004 and norm(r.p-MICRO)<.01)
   self.mq+=q*h
   ex=(r.T-r.core)*8
   dm=min(1.-self.cocoa,h*max(0.,r.core-28)*.0068)
   self.cocoa+=dm
   r.T+=((.48*q-ex-.46*(r.T-21))*h-dm*37*r.grams)/(1.30*r.grams)
   r.core+=((.52*q+ex)*h-dm*37*r.grams)/(1.05*r.grams)
  if s.started:
   baking=norm(self.b['tin'].p-RACK)<.01
   if baking and self.heat=='bake':self.bake_s+=h
   before=s.ev
   s.heat(h,self.air if baking else 21.,3.75 if baking and self.heat=='bake' else 1.,norm(self.paper.p-self.b['tin'].p)<.01)
   if s.ev>before:
    water_sources={'rhubarb':.74,'fruit_water':1.,'egg':.74,'custard':.64,'salted_butter':.16,'plain_flour':.11,'custard_powder':.06,'vanilla_extract':.45}
    lots=self.pieces or [self.paper]
    avail=sum(o.lot.get(k,0)*frac for o in lots for k,frac in water_sources.items())
    for o in lots:
     for k,frac in water_sources.items():
      self.vapor(o,k,(s.ev-before)*o.lot.get(k,0)*frac/avail)
  elif s.base[20,30]>0 or s.chips:s.preheat(h)
  self.b['tin'].T=s.tin_T
  self.paper.T=s.paper_T
  self.material_s+=h
 def emit(self,c,dest,kind,rate,sub):
  if c.grams<1e-8 or not c.held:return
  sieve=c.kind=='sieve'
  if sieve:
   pos=c.p+V([.065*math.cos(self.drop_id*2.4),.064*math.sin(self.drop_id*2.4),.001])
   rate*=unit(abs(c.v[0])*5)
  else:
   # spilling threshold is the downstream lip relative to the free surface
   head=c.r*math.sin(c.a)-(c.h-min(c.h,c.depth))*math.cos(c.a)
   if head<=0 or c.a<(.38 if kind in ('icing','cream','jam') else .72):return
   rate*=unit(head/(c.r*.72))
   if kind=='icing':
    # Draw the viscous thread out under lateral motion, with a small gravity
    # drip at reversal. The free edge necks down as the spoon drains.
    speed=norm(c.v[:2])
    rate*=min(1.6,(.013+speed)/.27)
    rate*=.16+.84*math.sqrt(unit(c.grams/1.15))
   pos=c.lip
  if rate<1e-9:return
  velocity=c.v.copy()
  if not sieve:
   velocity+=V([.018+max(0.,math.cos(c.a))*.055,0.,-.038])
  move=take(c.lot,rate*dt);g=sum(move.values())
  if g<=0:return
  self.drop_id+=1
  temperature=(1.3*c.T+1.05*c.core)/2.35 if kind=='icing' else .53*c.T+.47*c.core
  self.drops.append([pos,velocity,dest,move,temperature,kind,self.drop_id])
  self.noise[3]+=g;c.v-=.001*g*(velocity-c.v)/c.mass
 def fall(self):
  if not self.drops:return
  air=[]
  for d in self.drops:
   p,v,dest,lot,T,kind,idx=d;o=self.b[dest]
   v[2]-=G*dt;p+=v*dt
   xy=p[:2]-o.p[:2];flat=dest=='paper'
   z=o.p[2]+(.00045+self.slab.surface_height(xy) if flat else min(o.depth,o.h-.002))
   if p[2]>z:air.append(d);continue
   if kind=='icing' and v[2]<0:
    # Find the actual surface crossing within this flight substep. Using
    # the overshoot as the impact XY gives sawtooth deposits at 240 Hz.
    p-=v*min(dt,(p[2]-z)/v[2])
    xy=p[:2]-o.p[:2]
   g=sum(lot.values())
   ok=(abs(xy[0])<.149 and abs(xy[1])<.099) if flat else norm(xy)<o.r
   if not ok:
    self.spill+=g;plus(self.waste,lot);raise RuntimeError(('miss',kind,dest,p,xy,g))
   if flat:
    self.slab.hit(kind,xy,g,T,lot,idx)
    self.slab.impact=dict(kind=kind,xy_m=xy.copy(),z_m=z,parcel_g=g,parcel_C=T,speed_m_s=norm(v))
   if dest=='mix' and kind=='chop':self.chip_used+=g
   if dest=='mix' and kind=='butter' and self.egg_shear<.85:raise RuntimeError('unbeaten')
   old=o.grams
   if not flat:o.T=(o.T*old+T*g)/(old+g);o.core=(o.core*old+T*g)/(old+g)
   plus(o.lot,lot);o.impact+=-g*.001*v[2];self.noise[0 if kind in ('chop','sticks','cubes') else 1]+=g*norm(v)
   self.flowed[kind]=self.flowed.get(kind,0)+g
  self.drops=air
 def engage(self,c,what,sub):
  s=self.slab;xy=c.p[:2]-self.paper.p[:2]
  if what is None:return 0.
  op,dest=what;o=self.b[dest];u=c.p-o.p
  if op=='fruit_drag':
   assert c.name=='teaspoon' and not len(s.cust) and not s.started
   return teaspoon.engage(self,c,dt)
  if op=='scoop':
   if norm(u[:2])<o.r-c.r and u[2]<o.depth and u[2]>=.003:
    depth=o.depth-u[2]
    m=min(max(0.,self.mask-c.grams),max(0.,o.grams),dt*(.112+norm(c.v))*depth*2*c.r*1.1e6)
    if m>0:
     c.T,c.core=o.T,o.core
     plus(c.lot,take(o.lot,m));self.noise[1]+=m*.17
    return min(.5,depth*28)
  if op=='grease' and abs(u[0])<.149 and abs(u[1])<.10 and u[2]<.0045:
   g=take(c.lot,dt*norm(c.v)*5.9);s.spread(u[:2],sum(g.values()),s.film,.014);plus(o.lot,g)
   return 1.8
  if op in ('stir','beat','mix','fold') and norm(u[:2])<o.r-.014 and .002<u[2]<o.depth+.002:
   speed=norm(c.v[:2]);self.stirring=unit(speed*5);self.noise[4]+=speed*dt
   if op=='beat':self.egg_shear+=(1-self.egg_shear)*speed*dt*2.4
   if op=='mix':self.mixed+=(1-self.mixed)*speed*dt*2.55
   if op=='fold':self.fold+=(1-self.fold)*speed*dt*2.5
   o.turn+=dt*speed/max(.01,norm(u[:2]));return .29
  if op=='swirl' and abs(xy[0])<.15 and abs(xy[1])<.1:
   depth=s.height()-u[2]
   if depth>0:
    self.noise[4]+=norm(c.v)*dt;self.strokes+=norm(c.v)*dt
    if sub%3==2:s.stir(xy,c.v[:2]*dt*3,depth)
    return depth*15
  if op in ('cut','chop'):
   Z=u[2]-(.0006 if op=='cut' else o.h)
   i=self.blade_i
   if op=='chop':
    if abs(u[0]-(i-4.5)*.014)<.002 and abs(u[1])<.003 and Z<.011:
     if c.v[2]<=0:
      D=unit(1-Z/.010);self.noise[5]+=.10*max(0.,D-self.chop[i]);self.chop[i]=max(D,self.chop[i])
     return .98
   elif Z<s.height()+.005:
    off=(u[0]-(i-1)*.074*s.shrink) if i<3 else (u[1]-(i-3.5)*(.196/3)*s.shrink)
    if abs(off)<.0018:
     F=4.2 if c.v[2]<=0 else .45
     self.noise[5]+=s.knife(i,Z,dt,F)
     return F
  return 0.
 def tick(self,c=None,goal=None,a=0.,zmin=None,op=None,jet=None,speed=1.,ramp=None):
  command=(c,goal,a,zmin,op,jet,ramp)
  pending=self.rec.before(self,command) if hasattr(self.rec,"before") else None
  point,sums=self.mechanics(*command) if pending is None else pending.result()
  # Load cells and dials run only after this command's contacts are known.
  # Only the returned PhysX angles can power this tick's heat transfer.
  self.joints=self.rec.advance(self)
  n=math.ceil(speed);h=.05*speed/n
  for _ in range(n):self.thermal(h)
  self.t+=1
  self.rec.step(self,point,sums,speed)
 def mechanics(self,c,goal,a,zmin,op,jet,ramp):
  self.spoon_tick=teaspoon.tick_record() if op and op[0]=='fruit_drag' else None
  self.noise[:]=0.;self.stirring=0.;self.tool=c;self.contact=op;self.jet=jet
  for obj in self.b.values():obj.impact=0.
  coupled=c is self.b['tin'] and self.carry=='paper'
  carry=self.paper if coupled else None
  # Every controlled degree advances in 12 microsteps. Fixed seats take the equal and opposite reaction.
  sums=np.zeros(4);point=V([0.,0.,0.])
  pinch=self.pinch
  pinch.begin();aperture=pinch.aperture
  gripping=c is pinch.wrist and bool(self.pieces)
  self.slab.impact=None
  for sub in range(12):
   if c:
    load=carry.mass if carry else 0.
    resist=self.engage(c,op,sub)
    # Static weight feedforward is applied only to the driven wrist.
    if gripping and pinch.closed and min(pinch.normal)>1.:
     resist=-self.pieces[0].mass*G
    # Linearly interpolate the force servo's target over a drizzle tick.
    # A position staircase causes false surges of lip speed every 50 ms.
    aim,tilt=goal,a
    if ramp is not None:
     start,angle=ramp
     u=(sub+1)/12
     aim,tilt=start+(goal-start)*u,angle+(a-angle)*u
    f,tau=c.step(aim,tilt,load,zmin,0. if gripping else resist,-resist if gripping else 0.)
    point=c.p;sums[:3]+=f/12;sums[3]+=tau/12
    self.peak=max(self.peak,norm(f));self.noise[6]+=abs(tau*c.w)*dt+norm(c.v)*dt*.03
    if carry:
     # holonomic no-slip contact with the liner, bilateral while held by the rim
     displacement=self.paper.p-c.p-V([0.,0.,.003])
     self.paper.v=-displacement/dt
     self.paper.p+=self.paper.v*dt
    if jet:self.emit(c,*jet,sub)
   if self.pieces:
    pinch.solve(self.pieces[0],dt,G,gripping)
    for piece in self.pieces[1:]:piece.step(None)
   self.fall()
   if abs(self.mtarget-self.microdoor)+abs(self.mv)>1e-8:
    self.mv+=dt*max(-15,min(15,88*(self.mtarget-self.microdoor)-19*self.mv))
    self.microdoor+=dt*self.mv
  if self.spoon_tick is not None:self.spoon_tick.pop('relief',None)
  self.force=sums
  for o in self.b.values():
   if o!=c and o!=carry and not o.held:o.support=o.mass*G+o.impact*20
  if c and op:self.b[op[1]].support+=self.spoon_tick['normal_Ns']/.05 if self.spoon_tick else max(0.,c.contact)
  if coupled:carry.support=0.
  if self.pieces:
   self.pieces[0].support=pinch.floor_impulse/.05
   if pinch.impact>0.:
    self.noise[0]+=pinch.impact*900
   self.noise[4]+=abs(pinch.aperture-aperture)*pinch.normal.sum()*.16
  # This redistributes mass and enthalpy inside the slab. The PhysX input
  # is the support reaction computed above, independent of internal flow.
  self.slab.flow(.05)
  return point,sums
