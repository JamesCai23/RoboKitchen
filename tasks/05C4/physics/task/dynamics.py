"""Reduced-coordinate physical kitchen. SI except ledger grams, temperatures Celsius."""
import math, collections
from lens import *
from math import pi,sin,cos,sqrt,exp,hypot
dt=.05
pan=np.array([1.213,-.164]);foil=np.array([-.377,.18])
index=names.index
beef=[index(h+str(j)) for h in 'AB' for j in range(7)]
fungi=[i for i,n in enumerate(names) if n[0] in 'KE']
food=beef+fungi+[index(n) for n in ['root','butter','L0','L1','T0','T1']]
tools=[index(n) for n in ('knife','mill','oil','sake','soy_sauce','spoon','tongs','spatula','turner','fork','bowl')]
mobile=np.array(food+tools)
home=np.array([[*b['p'],b['roll'],b.get('yaw',0),b.get('tilt',0)] for b in B.values()])
box=np.array([b['box'] for b in B.values()])
box_middle=box.mean(1)
centers=box_middle.copy();centers[:,2]=0
mass=np.array([b['mass'] for b in B.values()])
I=np.maximum(mass*.00012,mass*((box[:,1]-box[:,0])**2).sum(axis=1)/12)
groups={h:[i for i in beef if names[i].startswith(h)] for h in 'AB'}
from filaments import PACKING_STOP
packing_limit=np.array([PACKING_STOP.get(n,1.) for n in names])
lots=json.load(open(ROOT.parent/'amounts.json'))['lots']
def distance(a,b):return hypot(a[0]-b[0],a[1]-b[1])
def mass_lot(n):return lots[n]['total_g']
class World:
 def __init__(self):
  self.q=home.copy();self.v=self.q*0;self.goal={};self.power=0.;self.watts=0.;self.fold_drive=None
  self.t=0;self.fold=self.spin=0.;self.broken=set();self.damage=collections.Counter()
  self.zone="pan";self.stoves={n:dict(T=21.,liquid=collections.Counter(),residue=collections.Counter())for n in ("pan","bowl")}
  self.deposit={n:np.zeros((2,5)) for n in self.stoves}
  self.landing={n:np.zeros(2) for n in self.stoves}
  self.state=reset();self.pt=21.;self.foilT=21.;self.T=np.full((14,21),12.);self.peak=self.T.copy()
  self.edge_T=self.T.copy();self.edge_peak=self.peak.copy()
  with np.load(ROOT/'perimeter.npz') as geometry:
   self.edge_fraction=geometry['fraction'];self.edge_area=geometry['area_m2']
  self.hot=np.zeros((14,2));self.brown=self.hot.copy();self.season=self.hot.copy()
  self.dz=np.repeat([.00101,.00097],7)[:,None]
  self.raw=mass.copy()*1000;self.temp=np.full(len(names),21.);self.temp[food]=14;self.temp[beef]=12;self.temp[index('butter')]=8
  self.soft=np.zeros(len(names));self.turgor=np.zeros(len(names));self.fat=np.zeros(len(names))
  self.stain=np.zeros(len(names))
  self.pool=collections.Counter();self.fond=collections.Counter();self.spoon=collections.Counter();self.spoon_C=21.;self.scoop={};self.old_spoon=self.pos('spoon').copy()
  from dressing import Dressing
  self.dressing=Dressing()
  self.glaze_moment=np.zeros((14,3)) # g*m first moments and g dissolved colourant
  self.glaze=np.zeros(14);self.film=[collections.Counter(),collections.Counter()];self.escaped=collections.Counter();self.drip=collections.Counter()
  self.issued={k:mass_lot(k) for k in lots};self.stock={k:self.issued[k] for k in ['salt','black_pepper','oil','sake','soy_sauce']}
  self.flow=[];self.waste=collections.Counter();self.butterH=0;self.stir=0;self.closure=0;self.contacts={};self.bed={}
  self.applied=np.zeros_like(self.q);self.work=np.zeros(len(names));self.fold_work=0;self.events=[];self.sounds=[]
  self.tong=1.;self.camera=[.426,0,0,2.27,.02,-.3,1.]
  from bonds import Network
  self.tissue=Network();self.fracture_samples={}
  from grips import Grips
  from stem_modes import Stems
  self.stems=Stems();self.grip=Grips();self.inertia_mass=mass.copy()
  self.scales={};self.pan_order={};self.plate_order={};self.bowl_order={}
  self.drain=False;self.peel=0.;self.camtemp=0;self.load=np.zeros(len(names));self.fixture=None;self.supports()
  self.rise=0.;self.mist=np.zeros(12);self.evap_g_s=0.;self.bevel=None;self.host_knife=False;self.fixture=None;self.surfaces=None;self.meat=beef
  self.mist_sources=np.zeros((3,12));self.mist_moment=np.zeros((3,12,2))
  self.mist_centres=np.zeros((3,2))
 @property
 def pt(self):return self.stoves[self.zone]['T']
 @pt.setter
 def pt(self,value):self.stoves[self.zone]['T']=value
 @property
 def pool(self):return self.stoves[self.zone]['liquid']
 @pool.setter
 def pool(self,value):self.stoves[self.zone]['liquid']=value
 def film_shape(self,key):
  from wetting import footprint
  vessel=self.stoves[key]
  return footprint(vessel['liquid'],vessel['T'],.103 if key=='pan' else .080,self.landing[key])
 @property
 def fond(self):return self.stoves[self.zone]['residue']
 @fond.setter
 def fond(self,value):self.stoves[self.zone]['residue']=value
 @property
 def burner(self):return self.pos(self.zone)[:2]
 def event(self,*args):self.events.append(args)
 def sound(self,kind,x,energy):
  if energy>1e-10:self.sounds.append((kind,float(x),float(energy)))
 def pos(self,n):return self.q[index(n)]
 def center(self,i):
  q=self.q[i]
  if i in fungi and (abs(q[3])+abs(q[5]))>.01:
   c=rotation(*q[3:])@box_middle[i]
   return q[0]+c[0],q[1]+c[1]
  x,y=centers[i,:2];c=cos(q[4]);s=sin(q[4]);return q[0]+x*c-y*s,q[1]+x*s+y*c
 def linked(self):
  # Consecutive material cells sharing an intact interface have a common
  # bearing and grip. Splitting the group requires actual seam failure.
  yield from self.tissue.groups()
  for key,slots in (('A',7),('B',7)):
   cells=[]
   for j in range(slots):
    if j and key+str(j) in self.broken:
     yield cells
     cells=[]
    cells.append(index(key+str(j)))
   yield cells
 def supports(self):
  floors=np.zeros(len(names));bed={}
  food_xy={i:self.center(i) for i in food}
  for i in mobile:
   n=names[i];q=self.q[i];x,y=food_xy[i] if i in food_xy else q[:2]
   z=self.fixture['counter'] if getattr(self,'fixture',None) else 0;owner='counter'
   if hypot(x-pan[0],y-pan[1])<.119:z=self.fixture['pan']+.007002 if self.fixture else .042002;owner='pan'
   elif -.609<x<-.147 and -.296<y<.006:z=self.fixture['board'] if getattr(self,'fixture',None) else .026;owner='board'
   elif abs(x-foil[0])<.225 and abs(y-foil[1])<.105:z=.001;owner='foil'
   elif x>.641:
    owner='rail' if x<1.075 and y>.094 else 'hob'
    if self.fixture:
     z=self.fixture['rail'] if owner=='rail' else self.fixture['bowl']+.000002 if n=='bowl' else self.fixture['range']
    else:z=.064 if owner=='rail' else .035002
   else:
    for target,r in [('raw',.14),('salad',.128),('plate0',.153),('plate1',.153)]:
     if distance((x,y),self.pos(target))<r:z=.005;owner=target;break
   if self.zone=='bowl' and n!='bowl' and distance((x,y),self.burner)<.094:
    z=self.pos('bowl')[2]+.005;owner='bowl'
   if i in beef:
    # pre-fracture broad face and edge contact on a roll
    h=(.0109 if i<beef[7] else .0104)*(1-.06*min(1.,self.brown[beef.index(i)].mean()))
    z+=h*abs(cos(q[3]))+.041*abs(sin(q[3]))
   elif i in fungi or n=='root':
    h=-box[i,0,2]
    if distance((x,y),self.pos('bowl'))<.102 and np.max(abs(self.pos('bowl')[3:]))<.015 and self.pos('bowl')[2]<.039:
     owner='bowl';z=self.pos('bowl')[2]+.005+(.049 if n[0]=='E' and self.zone!='bowl' else 0)
    if owner.startswith('plate'):
     if any(distance(food_xy[j],(x,y))<.052 for j in beef):z+=.019
    if i in fungi and abs(q[3])+abs(q[5])>.01:
     row=rotation(*q[3:])[2]
     h=-np.minimum(row*box[i,0],row*box[i,1]).sum()
    z+=h
   elif n=='knife' :z+=.010*abs(sin(q[5]))**10
   elif n in ('spoon','tongs','turner','spatula','fork'):z-=box[i,0,2]
   bed[i]=owner;floors[i]=z
  self.bonded=[a for a in self.linked() if len(a)>1]
  for ids in self.bonded:
   if all(bed[i]==bed[ids[0]] for i in ids):
    # Under a common normal constraint gravity cannot pull the connected
    # strips to separate heights just because their radii differ.
    floors[ids]=max(floors[i] for i in ids)
  self.stack={}
  # Shallow compliant stack. Resolve neighbouring projected footprints once the broad cut lies down.
  for zone in (() if getattr(self,'surfaces',None) else (self.zone,'plate0','plate1')):
   layers=[]
   for i in fungi:
    if bed[i]!=zone or (abs(self.q[i,3])+abs(self.q[i,5]))<1.45:continue
    x,y=food_xy[i];radius=(.019,.023) if names[i][0]=='K' else (.026,.017)
    if self.q[i,2]>.135:continue
    base=floors[i]
    delta=0
    for j,u,r,top in layers:
     if abs(x-u[0])<radius[0]+r[0] and abs(y-u[1])<radius[1]+r[1] and top>delta:
      delta=top;self.stack[i]=j
    axis=0 if names[i][0]=='K' else 1
    thickness=box[i,1,axis]-box[i,0,axis]
    # porous fibres settle under load, supported portions transmit contact and heat
    delta=min(delta,.047)
    floors[i]=base+delta
    layers.append((i,(x,y),radius,delta+thickness*(.70 if axis==0 else .47)))
  if getattr(self,'surfaces',None):
   self.surfaces.constrain(self,bed,floors)
   if 'half' in self.broken and 'trim' in self.broken:
    for i in self.stems.i:
     if bed[i]=='board':
      floors[i]=(self.fixture['board'] if self.fixture else .026)-self.surfaces.get(i,self).lo[2]
    for ids in self.bonded:
     if ids[0] in self.stems.i and all(bed[k]=='board' for k in ids):floors[ids]=max(floors[ids])
  if self.grip.carrier is not None:
   floors[self.grip.carrier]=-np.inf
   floors[index('bowl')]=self.fixture['bowl'] if self.fixture else .035002
  self.bed=bed;self.floors=floors
 def mechanics(self):
  from loading import effective,plates
  self.inertia_mass=effective(self,mass,food,beef)
  inertia=I*self.inertia_mass/np.maximum(mass,1.e-12)
  self.grip.begin(self)
  before=self.v.copy()
  jaws=index('tongs')
  near=any(distance(self.q[jaws],self.q[i])<.045 and abs(self.q[jaws,2]-self.q[i,2])<.044 for i in beef)
  self.tong+=.38*((.61 if near else 1.)-self.tong)
  self.supports()
  q=self.q;v=self.v;self.applied.fill(0);self.work.fill(0);self.load.fill(0)
  driven=index('knife')
  dyn=mobile[mobile!=driven] if self.host_knife else mobile
  indices=np.array([i for i in self.goal if i!=driven or not self.host_knife],dtype=int)
  g=np.array([self.goal[i] for i in indices])
  steps=12 if self.host_knife else 10
  h=dt/steps;J=np.zeros_like(q);old=q.copy()
  self.old_spoon=old[index('spoon')]
  self.fracture_samples={}
  prep=not self.tissue.done
  if not prep:self.tissue.impulse.fill(0.)
  if self.surfaces:self.surfaces.mass[:]=self.inertia_mass
  if not prep and not self.grip.seats and not any(i in fungi or names[i]=='root' for i in indices) and self.surfaces and hasattr(self.surfaces,'integrate'):
   self.surfaces.integrate(dt,steps,dyn,indices,g,self.floors,q,v,self.applied,J)
  else:
   if prep:self.tissue.begin(self,self.inertia_mass,inertia)
   for step in range(steps):
    if len(indices):
     a=(g-q[indices])*2100-v[indices]*86
     if prep and self.tissue.free_base and self.tissue.active.any():
      # Stiffer transverse grip only on the pinched base. Force still
      # saturates at the same 23 m/s^2 (0.124 N per 5.375 g bundle).
      pinch=np.isin(indices,self.tissue.ends)
      a[pinch,1]=(g[pinch,1]-q[indices[pinch],1])*6300-v[indices[pinch],1]*140
     a[:,2]+=9.81
     a[:,:3]=np.clip(a[:,:3],-23,23);a[:,3:]=np.clip(a[:,3:],-115,115)
     self.grip.drive(self,indices,a,h,inertia)
     v[indices]+=a*h;self.applied[indices]+=a/steps
    v[dyn,2]-=9.81*h
    self.grip.constrain(self,h,inertia)
    if prep:
     self.tissue.substep=step
     self.tissue.constrain(self,h)
    q[dyn]+=v[dyn]*h
    hit=dyn[q[dyn,2]<=self.floors[dyn]+1e-10]
    if len(hit):
     speed=np.maximum(0,-v[hit,2]);J[hit,2]+=speed
     # unilateral reaction with a Coulomb friction pyramid
     brake=np.clip(-v[hit,:2],-.34*speed[:,None],.34*speed[:,None])
     v[hit,:2]+=brake;J[hit,:2]+=brake
     v[hit,2]+=speed;q[hit,2]=self.floors[hit]
     v[hit,3:]*=.70
  if prep:
   self.tissue.finish(self)
   self.bonded=[a for a in self.linked() if len(a)>1]
  self.applied[:,:3]*=self.inertia_mass[:,None];self.applied[:,3:]*=inertia[:,None]
  self.work[:]=(self.applied*(q-old)).sum(1)
  for i in fungi:
   p=self.center(i);d=distance(p,self.burner);rim=.068 if self.zone=='bowl' else .088
   if self.grip.carrier is None and self.bed[i]==self.zone and d>rim and q[i,2]<.087:
    direction=(np.array(p)-self.burner)/d
    dv=max(0,v[i,:2]@direction+(d-rim)/dt)
    v[i,:2]-=dv*direction
    self.event('rim',names[i],dv*mass[i])
  self.contacts={};J*=self.inertia_mass[:,None]
  for i in mobile:
   if J[i,2]>0:
    self.contacts[i]=self.bed[i]
    if i in self.stack:self.event('supported_by',names[i],names[self.stack[i]],float(J[i,2]))
    self.load[i]=J[i,2]/dt
    self.sound('impact',q[i,0],max(0,J[i,2]-self.inertia_mass[i]*.494))
  # advance_cells already included downward loads of seated lower bodies.
  # Read ground impulses before superimposing internal moving-pair forces
  # and changing stack links. Both constraints may act on a lift-off tick.
  self.J=J
  self.scales=plates(self,food,dt)
  for n,s in self.scales.items():
   self.load[index(n)]+=s['pool_N']
  self.transmitted={}
  if self.surfaces:
   for i,(j,height) in reversed(list(self.surfaces.contacts.items())):
    if i in self.contacts:
     self.transmitted[names[i]]=(names[j],self.load[i],height)
     self.load[j]+=self.load[i]
   for k,(lower,upper,offset,point) in enumerate(getattr(self.surfaces,'moving_pairs',())):
    impulse=self.surfaces.reactions[k]
    if impulse[2]<=1.e-9:continue
    J[upper,:3]+=impulse;J[lower,:3]-=impulse
    self.load[upper]+=impulse[2]/dt;self.contacts[upper]=self.bed[upper]
    self.stack[upper]=lower
    self.transmitted[names[upper]]=(names[lower],impulse[2]/dt,q[lower,2]+offset)
    self.event('fork_bearing',names[lower],names[upper],point.tolist(),impulse.tolist())
    self.event('supported_by',names[upper],names[lower],float(impulse[2]))
    if names[lower]=='fork':
     approach=((q[lower,2]-old[lower,2])-(q[upper,2]-old[upper,2]))/dt
     self.sound('tap',point[0],.5*impulse[2]*max(0.,approach))
   for tool,(piece,point,height) in getattr(self.surfaces,'presses',{}).items():
    if tool not in self.contacts or piece not in self.contacts:continue
    normal=J[tool,2]
    slip=v[tool,:2]-v[piece,:2]
    group=next((g for g in self.bonded if piece in g),[piece])
    total=mass[group].sum()
    reduced=total*mass[tool]/(total+mass[tool])
    shear=slip*min(reduced,.38*normal/(np.linalg.norm(slip)+1e-12))
    # Coulomb resistance at the loaded face, transmitted to the supporting pan.
    # Excess shear moves the food and always has an equal tool reaction.
    v[tool,:2]-=shear/mass[tool];J[tool,:2]-=shear
    base=.34*sum(J[g,2] for g in group)
    excess=shear*max(0.,1-base/(np.linalg.norm(shear)+1e-12))
    v[group,:2]+=excess/total
    J[group,:2]+=mass[group,None]*(excess/total)
    sliding_work=float(shear@slip)
    self.event('tool_bearing',names[tool],names[piece],point.tolist(),
               q[tool,2]-height,normal,shear.tolist(),sliding_work)
    # The loaded jaw and turner pick up the impact and friction at the measured face.
    closing=max(0.,((old[tool,2]-q[tool,2])-(old[piece,2]-q[piece,2]))/dt)
    self.sound('tap',point[0],.5*normal*closing+sliding_work)
  self.turn=abs(q[index("mill"),4]-old[index("mill"),4])
  self.J=J
  self.grip.report(self,dt)
  self.stems.advance(self,before,dt)
  # Creases have friction and end stops. Opening and closing moments are bounded.
  torque=0;start=self.fold
  for _ in range(steps):
   drive=0 if self.fold_drive is None else np.clip((self.fold_drive-self.fold)*.04-self.spin*.006,-.008,.008)
   self.spin+=h*(drive-.0018*self.spin)/.00032
   self.fold+=h*self.spin
   if self.fold>pi or self.fold<0:self.fold=min(pi,max(0,self.fold));self.spin=0
   torque+=drive/steps
  self.moment=float(torque);self.fold_work=torque*(self.fold-start)
  self.sound('foil',foil[0],abs(self.fold-start))
  if not self.host_knife:self.blade(old)
  for tool,rad in [('tongs',.034),('spatula',.039),('fork',.016),('spoon',.043),('turner',.034)]:
   j=index(tool);p=q[j]
   if j not in self.goal:continue
   for i in food:
    if self.surfaces and (tool=='fork' or (tool in ('tongs','turner') and i in beef)):continue
    x,y=self.center(i);d=hypot(x-p[0],y-p[1]);gap=p[2]+box[j,0,2]-(q[i,2]+box[i,1,2])
    if tool=='spatula' and self.surfaces and i in fungi:
     if self.stack.get(j)!=i or j not in self.contacts:continue
     f=self.load[j];slip=distance(v[j],v[i])
     shear=v[j,:2]-v[i,:2]
     dv=shear*min(.21,.23*f*dt/(self.inertia_mass[i]*(slip+1e-9)))
     reaction=dv*self.inertia_mass[i];v[i,:2]+=dv;v[j,:2]-=reaction/mass[j]
     self.J[i,:2]+=reaction;self.J[j,:2]-=reaction
     # The same point bearing supplies a yaw impulse when the blade
     # shears across a slice off centre. Limit kinetic energy to slip work.
     work=max(0.,float(reaction@shear))
     point=np.array([x,y,0.])
     self.surfaces.lib.bearing_point(self.surfaces.get(i,self).ptr,self.surfaces.get(j,self).ptr,point.ctypes.data)
     arm=point[:2]-[x,y]
     twist=arm[0]*reaction[1]-arm[1]*reaction[0]
     bound=min(.65*inertia[i],sqrt(.32*work*inertia[i]))
     twist=float(np.clip(twist,-bound,bound))
     v[i,4]+=twist/inertia[i];v[j,4]-=twist/inertia[j]
     self.J[i,4]+=twist;self.J[j,4]-=twist
     self.event('stir_turn',names[i],point[:2].tolist(),twist)
     heat=max(0.,work-.5*twist**2*(1/inertia[i]+1/inertia[j]));self.stir+=heat
     self.event('patch',tool,names[i],d,q[j,2]-self.floors[j],f,slip)
     self.sound('tap',x,heat+.05*f*abs(v[j,2])*dt)
     continue
    if d<rad+.013 and -.034<gap<.002:
     f=min(6.,max(0,.002-gap)*360)
     slip=distance(v[j],v[i])
     self.event('patch',tool,names[i],d,gap,f,slip)
     self.sound('tap',x,f*(min(.6,abs(v[j,2]))+slip*.1)*dt)
     if tool=='spatula' and i in fungi:
      self.stir+=slip*f*dt
      # tangential friction couples the blade to the tuft
      dv=v[j,:2]-v[i,:2]
      v[i,:2]+=dv*min(.19,f*.05)
 def blade(self,old,feedback=None):
  j=index('knife');p=self.q[j];x,y,z,r,yaw,tilt=p
  if j not in self.goal or z>.1:return
  # Test edge sweep against intact material seams. Cutting resistance in N.
  for key,i,offset,axis,slope in interfaces:
   if key in self.broken:continue
   a=self.q[i];depth=a[2]+box[i,1,2]-z
   if depth<=0 or self.bed[i]!='board':continue
   if abs(cos(yaw-axis*pi/2))<.94 or abs(tilt-slope)>.16:continue
   shrink=1-.05*min(1.,self.brown[beef.index(i)].mean()) if slope else 1.
   error=p[axis]-a[axis]-offset*shrink-(z-a[2])*math.tan(slope)
   if key.startswith('k') and (p[1]-a[1])*(1 if key[1]=='1' else -1)<.003:continue
   if abs(error)>(.004 if key.startswith('k') else .006) or abs(p[1-axis]-a[1-axis])>.091:continue
   draw=abs(p[1-axis]-old[j,1-axis]);fall=max(0,old[j,2]-z)
   if draw+fall<1e-6:continue
   if key in self.tissue.cuts:
    self.tissue.contact(self,key,axis,feedback,draw,fall,depth,error)
    continue
   force=1.9 if slope else 1.14
   delta=(draw+.32*fall)*force;self.damage[key]+=delta
   self.bevel=(key,i)
   self.event('edge',key,depth,error,draw,force,delta);self.sound('cut',x,delta)
   if feedback is not None:feedback(key,i,axis,force,draw,fall)
   else:self.v[j,1-axis]-=math.copysign(min(abs(self.v[j,1-axis]),force*dt/mass[j]),self.v[j,1-axis])
   if z<.0295 and self.damage[key]>(.052 if slope else .012):
    self.broken.add(key);self.event('fracture',key,self.damage[key],self.closure);self.sound('tap',x,.3*self.damage[key])
 def dosing(self):
  for n in ['oil','sake','soy_sauce','mill']:
   i=index(n);q=self.q[i];x,y,z=q[:3]
   if n=='mill':
    da=self.turn
    if da<.0001 or self.stock['salt']<=0:continue
    self.sound('mill',x,da*.043)
    for k,r in [('salt',.0625),('black_pepper',.015625)]:
     m=min(self.stock[k],da*r);self.stock[k]-=m
     self.flow.append([k,m,x,y,z,0.])
   else:
    m=min(self.stock[n],max(0,abs(q[3])-1.04)*dt*21)
    if m:
     self.flow.append([n,m,x,y-.032,z,0.]);self.stock[n]-=m
  from scoop import transfer
  transfer(self,self.old_spoon,dt)
  air=[]
  for a in self.flow:
   k,m,x,y,z,v=a;a[5]-=.4905;a[4]+=(v-.24525)*dt
   if a[4]>.042:air.append(a);continue
   if distance((x,y),self.burner)<(.088 if self.zone=='bowl' else .11):
    if k!='oil':
     source_C=21. if k in ('soy_sauce','sake') and self.stock[k]>0 else self.spoon_C
     self.pt+=(source_C-self.pt)*m*3.6/460
    existing=sum(self.pool.values())
    self.landing[self.zone]+=(np.array([x,y])-self.burner-self.landing[self.zone])*(m/(existing+m))
    self.pool[k]+=m;self.sound('pour',x,m);self.event('deposit',k,m,self.zone)
    if k in ('soy_sauce','sake'):self.sound('steam',x,m*max(0,self.pt-96)*.003)
    continue
   if k in ('salt','black_pepper'):
    hit=min(beef,key=lambda i:distance((x,y),self.center(i)))
    if distance((x,y),self.center(hit))<.049:
     self.season[beef.index(hit),int(cos(self.q[hit,3])>0)]+=m
     self.event('dust',names[hit],k,m)
     continue
   self.waste[k]+=m;self.event('miss',k,m)
  self.dressing.advance(self,dt)
  self.flow=air
 def heat(self):
  # finite volumes. Contact replaces the convective boundary on the loaded face only.
  T=self.T;panflux=0.;vapour=0.;foilg=0.
  wrapped=self.fold>3.09 and all(self.contacts.get(i)=='foil' for i in beef) and not any(k[0] in 'AB' for k in self.broken)
  if wrapped:self.closure+=1
  face=np.zeros((14,2));h=160.
  for j,i in enumerate(beef):
   if self.contacts.get(i)==self.zone:
    side=int(cos(self.q[i,3])<0)
    face[j,side]=min(1,self.load[i]/(self.inertia_mass[i]*9.6))
    if face[j,side]>0:self.hot[j,side]+=dt
  if self.pool['oil']>.0 and face.any():
   from wetting import wet_fraction
   radius=.103 if self.zone=='pan' else .080
   field=self.film_shape(self.zone)
   xy=np.array([self.center(i) for i in beef])-self.burner
   h=160.+240.*wet_fraction(xy,field,radius)[:,None]
  area=mass[beef,None]/(1040*21*self.dz)
  from perimeter import transfer
  skin,evaporated,panflux,foilg=transfer(self,face,h,area,wrapped,dt)
  self.brown+=dt*face*np.maximum(0,skin-111)/1240
  for j,i in enumerate(beef):
   water=float(evaporated[j])
   m=float((np.maximum(skin[j]-67,0)*face[j]).sum()*mass[i]*.006*dt)
   self.raw[i]-=m+water;self.escaped['chuck_steak']+=water;vapour+=water
   if m>0:
    # Per-cut zeroth, first and second spatial moments in the pan frame.
    # These components describe existing fond, never an extra mass source.
    x,y=self.center(i)-self.burner
    self.deposit[self.zone][j//7]+=m*np.array([1,x,y,x*x,y*y])
   self.fond['chuck_steak']+=m
   if self.contacts.get(i)=='foil':
    drip=max(0,T[j,10]-40)*mass[i]*.001*dt;self.drip['chuck_steak']+=drip;self.raw[i]-=drip
   self.temp[i]=T[j,20 if cos(self.q[i,3])>0 else 0]
  self.foilT+=dt*(foilg-.25*(self.foilT-21))/5.4
  i=index('butter')
  if self.contacts.get(i)==self.zone and self.raw[i]>0:
   watts=max(0,.51*(self.pt-self.temp[i]));panflux+=watts
   self.butterH+=dt*watts;self.temp[i]=min(33,8+self.butterH/21)
   melted=min(self.raw[i],max(0,self.butterH-525)/95)
   self.raw[i]-=melted;self.butterH-=95*melted;self.pool['salted_butter']+=melted
   self.sound('foam',self.burner[0],melted)
  for i in fungi:
   g=self.raw[i];T0=self.temp[i];k=B[names[i]]['lot']
   if self.contacts.get(i)==self.zone:
    power=g*(self.pt-T0)*(.075 if k=='king_oyster' else .105)*(.72 if i in self.stack else 1.)
    loss=max(0,T0-84)*.00015*g
    self.temp[i]+=dt*(power-loss*2260)/(g*3.91);panflux+=power
    # Cumulative thermal softening drives irreversible cellular collapse.
    # Resolve strain changes at 0.25 percent, less than 50 micrometres
    # transverse motion. A single geometry state is shared by load and RGB.
    self.turgor[i]+=dt*max(0,T0-50)*(1-self.turgor[i])/590
    # Thermal relaxation continues after neighbouring stem surfaces bear.
    self.soft[i]=min(packing_limit[i],math.floor(self.turgor[i]*400)*.0025)
    water=loss*dt;juice=max(0,T0-57)*dt*.000023*g
    self.escaped[k]+=water;vapour+=water;self.pool[k]+=juice;self.raw[i]-=water+juice
    self.fat[i]+=dt*(1-self.fat[i])*min(.08,sum(self.pool.values())*.005)
    # Optical concentration in the existing surface film. The liquid
    # ledger owns its mass, and stock still in the cup cannot stain a cap.
    concentration=self.pool['soy_sauce']/max(.001,sum(self.pool.values()))
    self.stain[i]+=dt*.18*self.fat[i]*(concentration-self.stain[i])
   else:self.temp[i]+=(21-T0)*.002*dt
  # Only deposited matter is available for dissolution and subsequent serving.
  solvent=sum(self.pool[k] for k in ('sake','soy_sauce','salted_butter'))
  for k,g in self.fond.copy().items():
   if self.drain:
    out=min(g,dt*.9);self.waste[k]+=out;self.fond[k]-=out;g-=out
    if out:self.event('drain',k,out);self.sound('pour',pan[0],out)
   dm=g*dt*min(.64,solvent*(.009+.001*min(self.stir,20)))
   self.fond[k]-=dm;self.pool[k]+=dm
  for k in ['sake','soy_sauce','king_oyster','enoki','salted_butter']:
   dm=self.pool[k]*max(0,self.pt-96)*(.00003 if k=='salted_butter' else .00044)*dt
   self.pool[k]-=dm;self.escaped[k]+=dm;panflux+=dm*2260/dt;vapour+=dm
  attached=self.deposit[self.zone]
  total=attached[:,0].sum()
  if total>0:attached*=self.fond['chuck_steak']/total
  # Rising moisture is already in the escaped ledger. This is an optical
  # residence field (grams in 20 mm bins), not an additional mass sink.
  self.evap_g_s=vapour/dt
  advect=min(.95,dt*(.18+.10*min(self.evap_g_s,.3))/.020)
  # Lagrangian displacement of the optical quadrature follows the same
  # face velocity as the Eulerian transport, including after heat is off.
  if vapour or self.mist.max()>1e-8:self.rise+=advect*.020
  source=np.array([evaporated[:7].sum(),evaporated[7:].sum(),0.])
  source[2]=max(0.,vapour-source[:2].sum())
  moment=np.zeros((3,2))
  for j in np.flatnonzero(evaporated):
   moment[j//7]+=evaporated[j]*np.asarray(self.center(beef[j]))
  moment[2]=source[2]*self.burner
  decay=exp(-dt/1.15)
  for cells,feed in ((self.mist_sources,source),(self.mist_moment,moment)):
   cells*=decay
   cells[:,1:]=cells[:,1:]*(1-advect)+advect*cells[:,:-1]
   cells[:,0]=cells[:,0]*(1-advect)+feed
  self.mist[:]=self.mist_sources.sum(axis=0)
  contained=self.mist_sources.sum(axis=1)
  self.mist_centres[:]=self.burner
  np.divide(self.mist_moment.sum(axis=1),contained[:,None],out=self.mist_centres,
            where=contained[:,None]>1.e-18)
  self.sound('steam',self.burner[0],vapour)
  self.flux=panflux
  self.watts=min(1240,max(0,(self.power-self.pt)*92)) if self.power else 0
  for name,record in self.stoves.items():
   capacity=(510*.83 if name=='pan' else 830*.39)+sum(record['liquid'].values())*2.6
   power=(self.watts-panflux) if name==self.zone else 0.
   record['T']+=dt*(power-2.13*(record['T']-21))/capacity
   self.temp[index(name)]=record['T']
  self.temp[index("spoon")]+=(self.spoon_C-self.temp[index("spoon")])*.03 if sum(self.spoon.values())>.1 else (21-self.temp[index("spoon")])*.0008
  self.temp[index('foil')]=self.foilT
 def opening(self,s):
  s[:,64:77]=0
  if self.bevel is None:return
  key,ref=self.bevel
  knife=self.q[index('knife')]
  if knife[2]>.096 or self.contacts.get(ref)!='board':return
  if key=='cross':parts=[(i,1 if names[i][1]=='1' else -1) for i in fungi if names[i][0]=='K']
  elif key.startswith('k'):parts=[(i,1 if names[i][2]>=key[2] else -1) for i in fungi if names[i].startswith('K'+key[1])]
  elif key in ('trim','half'):
   parts=[(i,-1 if names[i].startswith('E0') and key=='half' else 1) for i in fungi if names[i][0]=='E']
   if key=='trim':parts.append((index('root'),-1))
  else:parts=[(i,1 if names[i][1]>=key[1] else -1)for i in groups[key[0]]]
  R=rotation(*knife[3:])
  for i,side in parts:
   rot=rotation(*self.q[i,3:])
   # Seam direction is material-relative even with a reversed draw.
   along=1 if key=='cross' else 0
   s[i,64]=side*(1 if R[along,0]>=0 else -1)
   s[i,65:74]=(R.T@rot).ravel()
   s[i,74:77]=rot.T@(knife[:3]-self.q[i,:3])
 def visual(self):
  s=self.state;s[:,:3]=self.q[:,:3];s[:,12]=self.temp
  s[index('tongs'),19]=s[index('tongs'),63]=self.tong
  for i in mobile:s[i,3:12]=rotation(*self.q[i,3:]).flatten()
  s[beef,13:15]=self.brown;s[beef,15]=np.minimum(1,self.brown.mean(1));s[beef,20:41]=self.T;s[beef,41:62]=self.peak
  s[beef,80:101]=self.edge_T;s[beef,101:122]=self.edge_peak
  for ids in self.bonded:
   if ids[0] in beef:s[ids,15]=np.average(s[ids,15],weights=mass[ids])
  s[beef,17:19]=self.season[:,::-1]*10
  s[fungi,15]=self.soft[fungi];s[fungi,16]=self.fat[fungi];s[fungi,19]=self.stain[fungi]
  s[fungi,77:80]=box_middle[fungi]
  s[self.stems.i,26:54]=self.stems.x[self.stems.i].reshape(-1,28)
  s[index('foil'),13]=self.fold;s[index('pan'),16]=sum(self.pool.values())+sum(self.fond.values())
  s[index('butter'),15]=(self.raw[index('butter')]/10)**(1/3)
  for k in ['oil','sake','soy_sauce']:s[index(k),15]=self.stock[k]/self.issued[k]
  # Visible ballistic parcels, including salt, move with the ledger.
  droplets=self.flow.copy()
  for a in sorted(self.dressing.flying,key=lambda a:-sum(a.mix.values())):
   droplets.append(['sauce',sum(a.mix.values()),*a.p,a.temp])
  for i in range(24):
   j=index('drop'+str(i));s[j,15]=0
   if i<len(droplets):
    k,m,x,y,z,v=droplets[i];s[j,:3]=x,y,z;s[j,15]=(m/.48)**(1/3);s[j,12]=self.spoon_C if k not in ('salt','black_pepper') and self.spoon_C>21. else 21
    s[j,16]=1 if k in ('soy_sauce','chuck_steak','sauce') else .16
    if k=='sauce':
     s[j,12]=v
     s[j,15]=(m/.468)**(1/3)
  for h in range(2):s[index('plate'+str(h)),62]=self.dressing.pool_C[h]
  s[index('spoon'),62]=self.spoon_C
  for key,vessel in self.stoves.items():
   liquid=vessel['liquid'];j=index(key)
   volume,*shape=self.film_shape(key)
   s[j,44:49]=shape
   s[j,16]=sum(liquid.values())+sum(vessel['residue'].values())
   s[j,22:34]=self.mist if key==self.zone else 0.
   s[j,20]=volume
   for side,segment in enumerate(self.deposit[key]):
    grams=segment[0]
    if grams>1.e-9:
     x,y,xx,yy=segment[1:]/grams
     sx=sqrt(max(0,xx-x*x)+.008**2)
     sy=sqrt(max(0,yy-y*y)+.020**2)
     s[j,34+5*side:39+5*side]=[grams,x,y,sx,sy]
    else:s[j,34+5*side:39+5*side]=0
   s[j,21]=min(1.,(liquid['soy_sauce']+liquid['chuck_steak'])/max(1.,.55*volume))
   s[j,17]=liquid['salted_butter'];s[j,18]=self.watts/1240 if key==self.zone else 0.
  for j,i in enumerate(beef):
   s[i,16]=1-exp(-self.glaze[j]/.32)
  self.tissue.deform(self,s)
  self.opening(s)
  return s
 def tick(self):
  self.t+=1;self.events=[];self.sounds=[]
  self.mechanics();self.dosing();self.heat()
 def balance(self):
  have=collections.Counter(self.stock)
  for i in food:have[B[names[i]]['lot']]+=self.raw[i]
  for a in self.flow:have[a[0]]+=a[1]
  for a in self.dressing.flying:have.update(a.mix)
  for v in self.stoves.values():
   have.update(v['liquid']);have.update(v['residue'])
  for c in [self.spoon,self.escaped,self.drip,self.waste,*self.film]:have.update(c)
  have['salt']+=self.season.sum()*.8;have['black_pepper']+=self.season.sum()*.2
  return {k:self.issued[k]-have[k] for k in self.issued}
interfaces=[('cross',index('K00'),0,1,0),('trim',index('root'),-.054,0,0),('half',index('E00'),0,0,0)]
for j in range(2):
 for a in range(1,6):interfaces.append((f'k{j}{a}',index(f'K{j}{a}'),(a-3)*.006,0,0))
for h,edges in [('A',[-53,-31,-11,10,31,52]),('B',[-54,-29,-10,13,30,53])]:
 for j,u in enumerate(edges):interfaces.append((h+str(j+1),index(h+str(j+1)),u*.001,0,.80))
