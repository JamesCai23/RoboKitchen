"""05C1. SI except grams and Celsius. Dynamics at 240Hz, heat in <=50ms increments."""
import math, json, time
from math import sin,cos,pi,sqrt,hypot
from pathlib import Path
import numpy as np
from bed import Bed
from bulb import Bulb, cuts
from contacts import Forceps, GRIP, RADIUS
ROOT=Path(__file__).resolve().parents[2]
LOTS=json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
GRAM={k:v['total_g'] for k,v in LOTS.items()}
MEAT='chicken_thigh';FLOUR='self_raising_flour';TOM='chopped_tomatoes';STOCK='chicken_stock'
OIL='olive_oil';THY='thyme_sprig';CHE='parmesan';PEST='tomato_pesto';ON='onion'
DRY=[FLOUR,'salt','butter','milk',CHE]
A=lambda *p:np.array(p,float)
Z=A(0,0,1); h=1/240; g=9.81
HOB=A(-.258,-1.004,.945);RACK=A(-.432,-.819,.385);SERVE=A(-.274,-2.19,.910)
BOWL=A(-.191,-1.382,.910); BENCH=A(-.183,-1.652,.928)
BOARD=A(-.54,-1.491,.928); ONION=BOARD+A(.122,.14,0)
LID=A(-.591,-1.94,.910);WASTE=A(-.646,-2.28,.916)
ORIG=[BOARD+A(i*.134-.064,j*.086-.121,0) for i in range(2) for j in range(4)]
ONION=A(-.685,-1.715,.928)
# dosing vessels. XY, inner radius, inner height
CUPS={TOM:(-.38,-.208,.078,.082),STOCK:(-.2,-.201,.055,.062),
 FLOUR:(-.50,-.13,.060,.06),'butter':(-.514,-2.234,.045,.052),'milk':(-.158,-.073,.035,.042),
 OIL:(-.416,-1.805,.031,.036),'garlic_clove':(-.344,-1.813,.03,.033),
 'chilli_flakes':(-.271,-1.822,.026,.027),PEST:(-.192,-1.82,.04,.044),
 'sugar':(-.103,-1.82,.028,.031),'salt':(-.102,-1.928,.024,.027),
 'black_pepper':(-.175,-1.923,.025,.028),'parsley':(-.317,-1.917,.049,.055)}
HERB=A(-.681,-2.184,.91);PARM=A(-.479,-1.714,.928)
TOOLS={'blade':A(-.395,-1.633,.928),'spoon':A(-.72,-.28,.91),'tongs':A(-.58,-.32,.91),
 'knife':A(-.098,-1.55,.928),'pads':A(-.29,-1.575,.928),'grater':A(-.38,-1.696,.928)}
def vec(p):return np.array(p,dtype=float)
def norm(x):return math.sqrt(x.dot(x))
def clamp(x):return min(1.,max(0.,x))
def smooth(t):return t*t*(3-2*t)
def bounded(x,b):return x*min(1,b/max(norm(x),1e-12))
def enc(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)
def dump(x):return json.dumps(x,default=enc,allow_nan=False,separators=(',',':'))
def pad_height(progress):
 return .008+.013*progress
def ring(i):
 a=(0,6,60,118,159,203,255,313)[i]*pi/180
 return A(.085*cos(a),.085*sin(a),0) if i else A(0,0,0)
class Body:
 def __init__(self,k,p,m,limit=16):
  self.k=k;self.p=p.copy();self.home=p.copy();self.v=Z*0;self.m=m;self.limit=limit
  self.ang=self.w=0.;self.support='counter';self.gripped=False
  self.force=Z*0;self.normal=self.J=self.work=0.;self.torque=0.;self.yaw=self.omega=0.
 def integrate(self,goal,floor,resist=0.,tilt=0.,extra=0.):
  self.gripped=goal is not None
  self.force=bounded(self.m*(2800*(goal-self.p)-92*self.v+g*Z)+extra*Z,self.limit) if self.gripped else Z*0
  self.torque=max(-1.6,min(1.6,(tilt-self.ang)*3.4-.123*self.w))
  self.w+=h*self.torque/.0016;self.ang+=h*self.w
  self.v+=h*((self.force+Z*(resist-extra))/self.m-g*Z)
  self.normal=0.
  if self.p[2]+h*self.v[2]<floor:
   dv=(floor-self.p[2])/h-self.v[2];self.normal=dv*self.m/h
   self.J+=max(0.,dv-1.5*h*g)*self.m
   self.v[2]+=dv
   self.v[:2]*=max(0.,1-.45*dv/max(1.e-12,hypot(*self.v[:2])))
  self.work+=self.force.dot(self.v)*h
  self.p+=self.v*h
class Physics:
 """CPU same controller boundary, unilateral base contact. Replaced by Isaac for both vessels."""
 def __init__(self):
  self.pan=Body('pan',HOB,1.78,145);self.bowl=Body('bowl',BOWL,.61,40)
  self.door=self.open=0.;self.door_speed=0.
 def step(self,goal,load,mix):
  p=self.pan.p
  floor=.91 if p[1]<-1.24 and p[0]<-.05 else .945 if p[2]>.8 and p[0]<-.08 else .385 if p[0]<-.2 else 0
  self.pan.integrate(goal,floor,extra=load-g*0 if goal is None else load)
  self.bowl.integrate(None,.91,extra=mix)
  self.door_speed+=h*max(-620,min(620,(self.open-self.door)*32-10*self.door_speed))
  self.door=max(0,min(85,self.door+h*self.door_speed))
 def shutdown(self):pass
class Thermal:
 def __init__(s):
  s.pan=s.oil=s.sauce=s.oven=s.lid=s.onion=21.;s.burn=s.setpoint=0.
  s.soft=s.loss=s.vent=s.sizzle=s.evap=s.juice=s.energy=s.boil=0.
  s.edge=np.full(16,6.);s.core=s.edge.copy();s.rim=s.edge.copy()
  s.film=np.zeros(16)
  s.mass=np.repeat(LOTS[MEAT]['body_masses_g'],2)*np.tile([.489,.511],8)
  s.raw=s.mass.copy();s.sear=np.zeros(16);s.cooked=s.sear.copy()
  s.bottom=np.full(8,16.);s.top=s.bottom.copy();s.center=s.top.copy()
  s.gas=np.zeros(8);s.set=s.gas.copy();s.brown=s.set.copy();s.melt=s.set.copy()
  s.char=s.set.copy();s.dry=s.set.copy();s.bound=s.set.copy()
  s.radius=.021*np.ones(8);s.ovencall=False
 def tick(s,w,n,scale):
  p=w.pan.p;covered=w.cover
  on=norm(p-HOB)<.028; inside=norm(p-RACK)<.035 and w.ph.door<6
  hot=w.inpan;wet=w.soup>170; active=w.placed
  t=s.burn if on else 0
  fraction=np.clip(s.bound/(.74*s.radius),0.,1.)
  for k in range(n):
   dt=.05
   if w.herbs or k%scale==0:w.jaws.exchange(s,w.herbs,dt)
   # unaffected oven uses only ordinary time
   if k%scale==0:
    s.oven+=dt*((min(2.15,max(0.,(200-s.oven)*.138)) if s.ovencall else 0)-(.002+.00018*w.ph.door)*(s.oven-21))
   env=s.oven if inside else 21
   q=min(1550.,max(0.,(t-s.pan)*51)) if t else 0.
   s.energy+=dt*q
   loss=(s.pan-env)*(4.6 if inside else 2.6)
   s.oil+=dt*(s.pan-s.oil)*.44 if w.used[OIL] else 0.
   if w.used[ON]:
    source=s.sauce if wet else s.oil
    s.onion+=dt*((source-s.onion)*.032-max(0,s.onion-98)*.45)
    s.soft+=dt*max(0,s.onion-67)*(1-s.soft)*.00024
   if hot.any():
    # surface/contact, interior, exposed rim, with distributed moisture rendering
    f=hot*(s.raw/54.)**(-.67)
    source=s.sauce if wet else s.oil
    flux=(source-s.edge)*(.071 if wet else .048)*f
    inner=(s.edge-s.core)*(.013 if wet else .0045)*f
    s.edge+=dt*(flux-1.9*inner)
    s.core+=dt*(inner+.0028*f*(s.rim-s.core)-np.maximum(0,s.core-97)*.17) if not wet else dt*(inner+.0028*f*(s.rim-s.core))
    s.rim+=dt*f*((source-s.rim)*.036-(s.rim-s.core)*.012-(s.rim-env)*(.001 if wet else .009))
    s.sear+=dt*np.maximum(0,s.edge-119)*.000080*(1-s.sear)
    s.cooked+=dt*np.maximum(0,s.core-58)*.00072*(1-s.cooked)
    runoff=np.maximum(0,s.core-49)*np.maximum(0,s.mass-.847*s.raw)*.00015*dt
    s.mass-=runoff;s.juice+=runoff.sum()
    if not wet:
     flash=min(max(0,s.juice-s.loss),max(0,s.oil-102)*.0038*dt);s.loss+=flash;s.juice-=0.;loss+=flash*2260/dt
    if not wet:loss+=(flux*s.mass).sum()*1.04
   lid_flux=(s.sauce-s.lid)*19. if covered else 0.
   if wet:
    # Retained slurry thickness in m, transport by wetting, splashing,
    # and stirring. Gravity drains it to the same pot. No extra ingredient.
    contact=np.clip((w.level-.009)/.019,0.,1.)*hot
    pickup=min(1.,w.used[TOM]/600)*contact*(.12+min(.18,s.evap)+.2*min(w.drag,1.))
    s.film+=dt*(pickup*(.00058-s.film)-.034*s.film)
    cp=max(500,w.soup*3.84)
    transfer=(s.pan-s.sauce)*35
    loss+=transfer
    d=max(0,s.sauce-79)/20
    rate=d*(.016 if covered else .157)*(1.25 if inside else 1.)
    rate=min(rate,max(0,w.soup-400)/dt)
    net=transfer-lid_flux+(env-s.sauce)*(.16 if covered else 2.8)-rate*2260-(flux*s.mass).sum()*1.04
    s.sauce+=dt*net/cp
    if s.sauce>99.6:
     rate+=(s.sauce-99.6)*cp/dt/2260;s.sauce=99.6
    s.loss+=dt*rate;s.evap=rate;s.boil+=dt*(s.sauce>91)
   if covered:s.lid+=dt*(lid_flux+1.72*(env-s.lid))/(.74*480.)
   elif k%scale==0:
    # The parked lid exchanges with the room on its own assigned clock.
    s.lid+=dt*(21.-s.lid)*.003
   s.pan+=dt*(q-loss)/910
   if active.any():
    f=active*1.;air=s.lid if covered else env
    damp=1-s.dry/6
    s.bottom+=dt*f*((s.sauce-s.bottom)*.051*fraction-.009*(s.bottom-s.center))
    s.top+=dt*f*((air-s.top)*.019*(1+.04*np.sin(np.arange(8)))-(s.top-s.center)*.006-.3*np.maximum(damp,0)*np.clip((s.top-85)/12,0,1))
    s.center+=dt*f*((s.bottom-s.center)*.0066+(s.top-s.center)*.0038-.12*np.maximum(s.center-98,0))
    s.gas+=dt*f*np.clip((s.center-34)/23,0,1)*.008*(1-s.gas)*(1-.86*s.set)
    s.set+=dt*f*np.maximum(0,s.center-68)*.00063*(1-s.set)
    s.dry+=dt*f*(np.maximum(s.top-80,0)*.000094*np.maximum(damp,0))
    s.melt+=dt*f*np.maximum(0,s.top-52)*.00025*(1-s.melt)*(w.topping>0)
    s.brown+=dt*f*np.maximum(0,s.top-119)*.000023*(1-s.brown)*s.melt
    s.char+=dt*f*np.maximum(0,s.top-153)*.000021*(1-s.char)*s.melt
    s.radius=.021*(1+1.23*s.gas-.018*s.dry)**(1/3)
  if w.tick%20==19:
   w.thermal_trace.append([w.material+n*dt,w.assigned+dt,s.pan,s.sauce,s.oil,s.onion,s.lid,s.oven,s.loss,s.juice,*s.edge,*s.core,*s.mass,*s.sear,*s.top,*s.center,*s.bottom,*s.set,*s.gas,*s.dry,*s.brown,*s.char])
  s.sizzle=(max(0,s.oil-98)/80*(w.used[ON]>0)*(1 if not wet else 0)+min(1,s.evap*4))

class Kitchen:
 def __init__(s,ph,case):
  s.bed=Bed();s.grater_goal=None;s.grate_load=s.pad_N=0.
  s.forming=None;s.pad_work=np.zeros(8);s.rasp_J=0.
  s.ph=ph;s.pan=ph.pan;s.case=case;s.thermal_trace=[];s.heat=Thermal();s.t=0;s.material=s.assigned=0.
  s.used=dict.fromkeys(GRAM,0.);s.reserve=GRAM.copy()
  s.parcels=np.empty((256,6));s.air=[];s.inpan=np.zeros(16,bool);s.placed=np.zeros(8,bool)
  s.topping=np.zeros(8);s.cut=np.zeros(8);s.split=np.zeros(8)
  s.slice=0.;s.crumb=s.gluten=s.knead=s.opening=s.crack=s.grated=0.
  s.angle=s.swirl=s.pressure=s.contact=s.flow=s.fracture=0.
  s.mixplace='bowl';s.cover=False;s.mitts=False;s.herbs=False
  s.wall=s.gripN=s.armload=s.spoonwork=s.stir=s.peak=0.
  s.bodies={};s.carry=None;s.pinching=False;s.slot=None;s.waste=0.;s.pieces={}
  s.free=np.zeros(8);s.anchors={};s.impact=0.;s.drag=s.pressure=0.
  s.dishload=s.payload=0.;s.jaws=Forceps();s.bulb=Bulb(.154);s.knifegap=1.;s.events=[];s.rest=0
  def add(k,p,m,lim=16):s.bodies[k]=Body(k,p,m,lim)
  for k,(x,y,r,z) in CUPS.items():add(k,A(x,y,.91),.082+1.2*r+GRAM[k]*.001,32)
  for k,p in TOOLS.items():add(k,p,.155,38)
  add('lid',LID,.74,32);add(THY,HERB,.0042,2);add(ON,ONION,.154,9)
  add(CHE,PARM,.18,9)
  for i,m in enumerate(s.heat.mass):add('m'+str(i),ORIG[i//2]+A((2*(i%2)-1)*.025,0,0),m*.001,6)
  s.yawaim={};s.fall=0.;s.loads=[];s.drag=0.;s.hit=0.;s.xsound=HOB.copy()
  s.landed=[];s.forceN=0.;s.contactpair='';s.pressure=0.
  s.stress=0.;s.release=0.;s.min_clearance=1.;s.oven_travel=0.;s.hist=[]
 @property
 def soup(s):return sum(s.used[k] for k in (STOCK,TOM,PEST,'sugar','garlic_clove','black_pepper','chilli_flakes'))+s.heat.juice-s.heat.loss
 @property
 def level(s):
  return s.bed.level
 @property
 def mix(s):return sum(s.used[k] for k in DRY)-s.topping.sum()
 @property
 def stew(s):
  return s.soup+s.used[OIL]+s.used[ON]+s.heat.mass[s.inpan].sum()+s.used['parsley']+(GRAM[THY] if s.herbs else 0)+(s.mix/8*s.placed.sum())+s.topping.sum()-s.heat.dry.sum()
 def sync(s):
  if s.used[OIL]:
   s.bed.solve(s)
   if s.herbs:s.anchors[THY][2]=s.level-.001
   for k,off in s.anchors.items():s.bodies[k].p=s.pan.p+off
 def weigh(s):
  remaining=sum(s.reserve.values())+sum(a[1] for a in s.air)
  dough=s.mix*(1-s.placed.sum()/8)
  return sum(GRAM.values())-s.stew-remaining-dough-s.waste-s.heat.loss-s.heat.dry.sum()
 def claim(s,k,d):
  s.reserve[k]-=d;s.used[k]+=d
 def anchor(s,b,parent):
  b.support=parent;b.gripped=False;b.force=Z*0
  s.anchors[b.k]=b.p-s.pan.p;b.v*=0
 def touch(s,pair,F,area,dist=0.):
  s.contactpair=pair;s.forceN=max(s.forceN,F);s.pressure=max(s.pressure,F/area);s.drag+=.32*F*dist
 def lip(s,b):
  _,_,r,H=CUPS[b.k];a=b.ang
  return b.p+A(r*cos(a)+H*sin(a),0,H*cos(a)-r*sin(a))
 def release_dose(s,b,d,target,slot=None):
  d=min(d,s.reserve[b.k])
  if d<=1e-10:return
  k=b.k;s.reserve[k]-=d
  if k in CUPS:pos=s.lip(b)
  else:pos=b.p.copy();pos[2]=s.bodies["grater"].p[2]
  # aggregates retain individual ballistic states, then merge by enthalpy
  vel=b.v*.15+A(.028 if k in CUPS else 0.,.036*sin(141*s.t),0)
  if k in CUPS:
   lever=pos-b.p
   vel=b.v+np.cross(A(0,b.w,0),lever)+A(.028,.012*sin(141*s.t),-.18)
  row=s.parcels[len(s.air)]
  row[:3]=pos;row[3:]=vel
  s.air.append([k,d,row[:3],row[3:],target,slot])
  b.m-=d*.001
 def flight(s):
  if not s.air:return 0.,0.
  from kernel import api
  api().ballistic(len(s.air),h,s.parcels.ctypes.data)
  tmp=[];load={'pan':0.,'bowl':0.}
  for ix,item in enumerate(s.air):
   k,d,p,v,dest,i=item

   c=s.ph.bowl.p if dest=='bowl' else s.pan.p
   height=.011+s.mix/16400 if dest=='bowl' else s.level
   if i is not None:height=s.bodies['d'+str(i)].p[2]-c[2]+s.heat.radius[i]
   if p[2]>c[2]+height:
    if ix!=len(tmp):
     row=s.parcels[len(tmp)];row[:]=s.parcels[ix]
     item[2]=row[:3];item[3]=row[3:]
    tmp.append(item);continue
   r=hypot(*(p-c)[:2]);assert r<(.099 if dest=='bowl' else .159),(k,p,c,r)
   if i is not None:
    assert norm((p-s.bodies['d'+str(i)].p)[:2])<s.heat.radius[i]+.002,(p,i)
    s.topping[i]+=d
   if k in (STOCK,PEST,TOM):
    m=max(0,s.soup);s.heat.sauce=(s.heat.sauce*m+21*d)/(m+d)
   impulse=.001*d*max(0.,(s.ph.bowl if dest=='bowl' else s.pan).v[2]-v[2])
   load[dest]+=impulse/h
   s.impact+=impulse;s.flow+=d;s.used[k]+=d;s.landed.append((k,d,p.copy()-c,i));s.xsound=p.copy()
  s.air=tmp
  return load['pan'],load['bowl']
 def sub(s,b,goal,floor,mode,arg,tilt):
  w=s.heat;p=s.pan.p;B=s.ph.bowl.p;contact=0.;area=.00016;push=0.
  extra=0.;down=0.;wall=0.
  s.pad_N=0.;s.grate_load=0.
  if b:
   s.xsound=b.p.copy()
   k=b.k;before=b.p.copy()
   if mode=='cut':
    z,thickness=arg[:2]
    if arg[2]=='onion':
     contact=s.bulb.resistance(b,s.bodies[ON].p,arg[3],goal)
     area=.000032
    elif b.p[2]<z+thickness and b.p[2]>=z-.0003:
     contact=(4.8 if arg[2]!='crumb' else 2.8)*(1+.36*sin(480*b.p[2])) if goal[2]<b.p[2] else .0
     area=.000037
   if mode in ('rub','mix','stir','knead','check'):
    z=arg[0]
    contact=min(10.,max(0.,(z-b.p[2])*820))
    if mode in ('rub','mix'):down=contact
    if mode in ('stir','check'):push=contact
   if k=='pan':
    b=None
   else:
    if mode=='grate':
     tool=s.bodies['grater'];offset=b.p-tool.p
     teeth=abs(offset[0])<.022 and abs(offset[1])<.037
     floor=tool.p[2]+.006 if teeth else 0.
    if mode=='shape':
     i=arg[0];d=s.bodies['d'+str(i)]
     delta=b.p-d.p
     tip=pad_height(s.free[i]);overlap=tip-delta[2]
     if overlap>0 and hypot(*delta[:2])<.018:
      contact=min(5.,max(0.,overlap*740.-2.5*(b.v[2]-d.v[2])))
     # Horizontal traction and normal load are applied in opposite pairs.
     traction=bounded(470*delta[:2]+6*(b.v[:2]-d.v[:2]),.85*contact)
     b.v[:2]-=h*traction/b.m
     d.v[:2]+=h*traction/d.m
     prev=d.p.copy()
     d.integrate(None,BENCH[2]+.021,extra=contact)
     d.support='board'
     s.pad_N=contact
     if contact:
      travel=norm(d.p-prev)
      plastic=.45*contact*travel+norm(traction)*h*norm((b.v-d.v)[:2])
      s.pad_work[i]+=plastic
      s.split[i]=max(s.split[i],clamp(norm((d.p-d.home)[:2])*s.knead/.026))
      s.free[i]=1.-math.exp(-18.*s.knead*s.pad_work[i])
    if mode=='orient':
     acc=np.clip(750*(arg[0]-b.yaw)-49*b.omega,-65.,65.)
     b.omega+=h*acc;b.yaw+=h*b.omega
     b.torque=acc*b.m*.0014
    if k=='tongs':s.jaws.pinch(s,h)
    b.integrate(goal,floor,contact,tilt)
    if k=='tongs' and s.jaws.travelling:
     if mode!='unpinch' or min(s.jaws.normal)>.075:
      s.jaws.transport(s,floor,h)
     else:s.jaws.travelling=False
    if mode=='unpinch' and not s.jaws.travelling:
     herb=s.bodies[THY]
     herb.integrate(None,floor)
     herb.support='waste bowl' if herb.normal else 'free'
     s.jaws.offset=herb.p-b.p
    if k=='knife' and s.placed[1]:
     # All of the swept grip must be outside the largest allowed crust
     # plus attached topping. Use a bounding capsule for every segment.
     pts=b.p+GRIP-s.bodies['d1'].p
     # Parting displaces the crumb in x only. Bound its full sweep in yz.
     pts[:,0]=0.
     u=pts[:-1];v=np.diff(pts,axis=0)
     a=np.clip(-(u*v).sum(1)/(v*v).sum(1),0.,1.)
     clear=np.linalg.norm(u+a[:,None]*v,axis=1)-np.maximum(RADIUS[:-1],RADIUS[1:])
     s.knifegap=min(s.knifegap,float(min(clear))-.00018-1.21*w.radius[1]-.0065)
    if k==ON and mode=='drop' and b.normal:
     if not s.bulb.free:s.touch('onion/enamel',b.normal,.00095)
     s.bulb.strike(b,s.pan,h)

    if mode=='grate' and teeth and b.normal>0.:
     # Finite cutting force of the teeth, remaining load goes into the plate.
     s.grate_load=b.normal
     contact=min(b.normal,1.65)
     area=.000042
    if k in s.yawaim and mode in ('carry','lower','drop'):
     acc=np.clip(139*(s.yawaim[k]-b.yaw)-21*b.omega,-32,32)
     b.omega+=h*acc;b.yaw+=h*b.omega
     b.torque=acc*b.m*.0005
    if b.normal>0 and goal is None:b.support='rest'
    elif b.gripped:b.support='external'
    dist=norm(b.p-before)
    if contact:
     s.touch('parmesan/grater' if mode=='grate' else ('pads/d'+str(i) if mode=='shape' else k+'/'+mode),contact,area,dist)
     if mode=='cut':
      typ=arg[2];i=arg[3];depth=clamp((z+thickness-b.p[2])/thickness)
      if contact>1.:
       if typ=='thigh':
        old=s.cut[i];s.cut[i]=max(old,depth)
        s.fracture+=contact*thickness*(s.cut[i]-old)
       elif typ=='onion':
        s.fracture+=s.bulb.sever(b,s.bodies[ON].p,i,contact,area,before)
        s.slice=s.bulb.damage.mean()
       elif typ=='crumb':
        old=s.crack;s.crack=max(old,depth)
        s.fracture+=contact*thickness*(s.crack-old)
     if mode=='rub':s.crumb+=.94*dist*contact*(1-s.crumb)
     if mode=='mix':s.gluten+=1.38*dist*contact*s.crumb*min(1,s.used['milk']/51)*(1-s.gluten)
     if mode=='knead':s.knead+=2.15*contact*dist*s.gluten*(1-s.knead)
     if mode=='stir':s.swirl+=.5*contact*dist;s.spoonwork+=.3*dist*contact
     if mode=='check':s.check=dict(pepper_g_per_kg=s.used['black_pepper']*1000/s.stew,liquid_C=w.sauce,force_N=contact)
     if mode=='grate':
      stroke=abs(b.p[1]-before[1]-h*tool.v[1])
      s.rasp_J+=contact*stroke
      d=min(max(0,s.reserve[CHE]-arg[1]),contact*stroke*61.)
      if d>0:
       s.release_dose(b,d,arg[2],arg[3]);s.grated+=d
    if mode=='pour' and b.ang>.96:
     s.release_dose(b,GRAM[k]*h*1.57*max(0,sin(b.ang-.96)),arg[0])
    if mode=='drop' and b.normal>0:
     if k.startswith(('d','m')) or k in ('lid',THY,ON):push+=b.normal
    if mode=='lift' and b.normal>0 and k=='dough':down+=b.normal
    if mode=='open' and s.crack>.98:
     # wedging through the set crust, restrained by viscous support
     f=min(4.,norm(b.force));s.opening+=h*max(0,f-.25)*.034*(1-s.opening/.018)
     s.touch('knife/crumb',f,.0001,dist)
  if s.grater_goal is not None:
   tool=s.bodies['grater']
   tool.integrate(s.grater_goal,tool.home[2],extra=s.grate_load)
   tool.support='clamp'
  fallPan,fallBowl=s.flight();push+=fallPan;down+=fallBowl
  for i in range(8):
   if s.cut[i]>.99 and not s.inpan[i*2]:
    for j in range(2):
     a=s.bodies['m'+str(2*i+j)]
     if a.support=='counter' and abs(a.p[0]-a.home[0])<.006:
      f=(2*j-1)*1.1
      a.v[0]+=h*f/a.m
      a.p+=a.v*h
      if abs(a.p[0]-a.home[0])>=.006:a.v*=0
  if s.bulb.free and mode=='stir' and not s.inpan.any():
   s.bulb.active=True
  if s.bulb.active:
   reaction=s.bulb.advance(h,s,b if mode=='stir' else None)
   if not (b and b.k==ON and mode=='drop'):push+=reaction-s.used[ON]*.001*g
  if s.placed.any():push+=s.bed.solve(s,h)
  elif fallPan:s.bed.solve(s)
  if s.herbs:s.anchors[THY][2]=s.level-.001
  if s.cover:push+=.74*g
  s.payload=.001*s.stew*g+push
  s.dishload=(s.mix*.001*g if s.mixplace=='bowl' else 0.)+down
  command=goal if mode=='pot' else None
  s.ph.step(command,s.payload,s.dishload)
  for name,off in s.anchors.items():s.bodies[name].p=s.pan.p+off
  s.t+=h
 def snapshot(s):
  w=s.heat
  return dict(t=s.t,assigned_s=s.assigned,material_s=s.material,pan=s.pan.p.copy(),velocity=s.pan.v.copy(),
   load_N=s.payload,bowl_load_N=s.dishload,normal_N=s.pan.normal,door=s.ph.door,covered=s.cover,
   cut=s.cut.copy(),onion=s.slice,bulb=s.bulb.report(),jaw=s.jaws.report(),grip_clearance_m=s.knifegap,soft=w.soft,stir_J=s.spoonwork,crumb=s.crumb,gluten=s.gluten,knead=s.knead,
   shape=s.free.copy(),divided=s.split.copy(),contact=s.contactpair,max_N=s.forceN,Pa=s.pressure,
   impulse_Ns=s.impact,scrape_J=s.drag,fracture_J=s.fracture,flow_g=s.flow,boiling=w.sizzle,
   retained_film_m=w.film.copy(),meat_g=w.mass.copy(),meat_core=w.core.copy(),meat_edge=w.edge.copy(),rim=w.rim.copy(),cooked=w.cooked.copy(),sear=w.sear.copy(),juice=w.juice,
   inpan=s.inpan.copy(),used_g=s.used.copy(),reserve_g=s.reserve.copy(),waste_g=s.waste,
   air=[(k,d,p.copy(),v.copy(),dest) for k,d,p,v,dest,_ in s.air],
   lips={k:s.lip(s.bodies[k]) for k in CUPS if s.bodies[k].ang>.96},
   error_g=s.weigh(),sauce_g=s.soup,level=s.level,serving_g=s.stew,bed=s.bed.report(),
   pad_N=s.pad_N,pad_work_J=s.pad_work.copy(),shaping=s.forming,grater_N=s.grate_load,grater_work_J=s.rasp_J,
   grater_offset_m=s.bodies[CHE].p-s.bodies['grater'].p,grated_g=s.grated,
   pan_C=w.pan,sauce_C=w.sauce,oven_C=w.oven,oil_C=w.oil,lid_C=w.lid,onion_C=w.onion,
   heat_J=w.energy,evap_g=w.loss,boil_s=w.boil,placed=s.placed.copy(),cheese_g=s.topping.copy(),
   top=w.top.copy(),center=w.center.copy(),bottom=w.bottom.copy(),immersion=w.bound.copy(),rise=(w.radius/.021)**3,
   set=w.set.copy(),melt=w.melt.copy(),brown=w.brown.copy(),char=w.char.copy(),dry=w.dry.copy(),
   crack=s.crack,opening=s.opening,check=getattr(s,'check',None),release=s.release,
   bodies={b.k:[b.p.copy(),b.v.copy(),b.m,b.force.copy(),b.limit,b.work,b.normal,b.J,b.ang,b.torque,b.support,b.yaw] for b in [s.pan,s.ph.bowl,*s.bodies.values()]})
