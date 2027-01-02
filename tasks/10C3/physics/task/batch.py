"""10C3. Generalized coordinates in m, s, rad. Food inventories g, heat J."""
import numpy as np, math, time, json
from pathlib import Path
from math import pi,sin,cos,sqrt,exp
A=np.array
G=9.81
H=1/240
names='sweet_potato coconut_milk spinach cooked_rice roasted_peanut water onion coconut_oil garlic_clove ginger vegan_red_curry_paste peanut_butter lime salt black_pepper'.split()
issue=A([500,404,200,400,25,200,134,13.8,7,15,48,16,78,1,.4])
cp=A([3.5,3.74,3.9,3.1,2,4.18,3.9,2,3.6,3.7,3.1,2.1,4.,.9,1.4])
water=A([.76,.78,.92,.63,.025,1,.89,0,.6,.8,.61,.015,.87,0,0])
pan=A([1.251,.241,.962])
bowls=A([[1.963,.143,.915],[2.202,.157,.915],[1.965,.391,.915],[2.208,.396,.915]])
stations=np.vstack([pan,bowls])
tare=A([1.28,.392,.403,.396,.398])
supply={7:(.321,.353,.035,.036),6:(.448,.36,.068,.056),8:(.564,.347,.032,.033),9:(.65,.35,.035,.033),
10:(.747,.354,.046,.04),11:(.853,.347,.037,.036),1:(.385,.514,.053,.145),5:(.535,.515,.05,.108),
13:(.658,.502,.031,.023),14:(.75,.51,.03,.024)}
rack={'spoon':A([.862,.499,.927]),'ladle':A([.976,.497,.921]),'knife':A([.585,.200,.924])}
CATCH_Z=1.150  # raised clamp carriage stop, 1 mm below the lift setpoint
# Two lathe clamps on the butcher block
axles=A([[.824,.096,.972],[.826,.225,.972]])
lime=A([.984,.166,.968])
board=A([.833,.154,.937])
src={2:A([.186,.169,.923]),3:A([.447,.155,.923]),4:A([.192,.451,.922])}
rng=np.random.default_rng
L=A([.076,.080])
def profile(b,x,phi):
 u=x/L[b]
 return (.0263+.0006*b)*np.maximum(.012,1-abs(u)**2.38)**.49*(1+.092*np.sin(4*u+b)+.032*np.cos(3*phi+1.4*u+b)+.018*np.sin(7*phi-3*u))
def arc(b,x):
 return .0022*np.sin(3*x/L[b]+b)
def rz(a):
 return A([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]])
def rx(a):
 return A([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
def ry(a):
 return A([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
def norm(d):return sqrt(d@d)
def limit(v,maxv):return v*min(1,maxv/(norm(v)+1e-15))
def dump(p,x):
 Path(p).write_text(json.dumps(x,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist(),allow_nan=False,indent=1))
def ids(mask):return np.flatnonzero(mask)
def disc(n,r,phase):
 i=np.arange(n)
 a=i*2.399963+phase
 return np.c_[np.cos(a),np.sin(a)]*(r*np.sqrt((i+.34)/n))[:,None]


# The two jugs have constant inside radii down to the offset base. Integrate
# horizontal columns in the tilted frame. Each strip has exact circular area.
def strips(radius, n=128):
 x=np.linspace(-radius,radius,n+1)
 u=x/radius
 area=np.diff(radius**2*(np.arcsin(u)+u*np.sqrt(np.maximum(0,1-u*u))))
 return .5*(x[1:]+x[:-1]),area

JUG={k:(supply[k][2]-.0025,supply[k][3],.005,1.01 if k==1 else 1.) for k in (1,5)}
JCOL={k:strips(r) for k,(r,*_) in JUG.items()}

def jug_fill(k,grams,angle):
 r,h,base,rho=JUG[k]
 s,c=sin(angle),cos(angle)
 x,areas=JCOL[k]
 # lower and upper elevations of the same columns in world vertical
 low=min(base*c,h*c)-s*x
 high=max(base*c,h*c)-s*x
 lip=h*c-r*s
 volume=grams*1.e-6/rho
 capacity=np.clip((lip-low)/max(1e-9,abs(c)),0,h-base)@areas
 lo,hi=low.min(),high.max()
 for _ in range(24):
  mid=.5*(lo+hi)
  if np.clip((mid-low)/max(1e-9,abs(c)),0,h-base)@areas<volume:lo=mid
  else:hi=mid
 return float((lo+hi)*.5),lip,capacity*rho*1e6

# Centre of wooden spoon head is the grip pivot. Stand the neck up within
# the clear radius of the pan. Flare the handle only above the rolled lip.
SHAFT=A([[0,-.012,.003],[0,-.020,.011],[0,-.023,.029],[0,-.026,.065],
         [0,-.030,.098],[0,-.044,.126],[0,-.086,.183],[0,-.113,.211],[0,-.115,.212]])
SHAFT_R=A([.006,.0063,.0061,.0062,.0065,.0066,.008,.009,.0025])
SHAFT=SHAFT@rz(.32).T

# 96 mm scoop with a retracting stainless iris under its rolled collar.
# The nested sectors are guided on the same profile used by the solver.
CUP=.048
LIP=.046
MOUTH=.0465
LINER=.04545  # inside the lower collar (45.9 mm), including facet allowance
RHO=1.03e6    # g/m^3, reduced coconut emulsion
def floor_at(r):
 return .036*(r/CUP)**5
def mouth(a):
 return MOUTH*np.clip(a/1.04,0,1)
def cup_volume(level):
 # integral of volume above the curved floor up to the free surface
 r=CUP*min(1,max(0,level/.036))**.2
 return 1e6*pi*r*r*(level-2*floor_at(r)/7)
def cup_height(ml):
 knee=cup_volume(.036)
 return .036*(ml/knee)**(5/7) if ml<=knee else .036+(ml-knee)*1e-6/(pi*CUP**2)

def rice_mounds(rand):
 # Four loose portions in one wide bowl. Seven parcels at the base of
 # each pile support the remaining two irregular, staggered layers.
 piles=[]
 for i,sgn in enumerate(((-1,-1),(1,-1),(-1,1),(1,1))):
  o=src[3]+[* (np.array(sgn)*.049),0]
  for z,rad,n in ((.0074,.0218,7),(.019,.0211,7),(.030,.0177,6)):
   a=rand.uniform(0,2*pi)+np.arange(n-1)*2*pi/(n-1)
   xy=np.vstack([np.zeros(2),np.c_[np.cos(a),np.sin(a)]*rad])
   piles.extend(o+np.c_[xy,np.full(n,z)]+rand.uniform(-.001,.001,(n,3)))
 return piles

class Grip:
 """Translational force clamp and damped wrist. Position is a pivot, never a pose target write."""
 def __init__(self,p,m):
  self.p=p.copy()
  self.v=np.zeros(3)
  self.mass=m
  self.a=self.w=0.
  self.work=self.peak=self.tpeak=0.
  self.goal=p.copy()
  self.turn=0.
  self.active=False
  self.force=np.zeros(3)
  self.torque=0.
  self.floor=p[2]
  self.support_N=0.
 def advance(self,grams,resist,base):
  m=self.mass+.001*grams
  dv=limit((self.goal-self.p)*25,.87)
  f=(dv-self.v)*(m*57)
  if getattr(self,"probe",False):f[2]+=np.clip(650*(self.goal[2]-self.p[2])-9*self.v[2],-6.,6.)
  f[2]+=m*G
  self.force=limit(f,42.) if self.active else np.zeros(3)
  load=self.force+resist
  load[2]-=G*m
  self.v+=H*load/m
  self.p+=H*self.v
  self.support_N=0.
  if self.p[2]<base:
   self.support_N=max(0.,-m*self.v[2]/H)
   self.p[2]=base
   self.v[2]=max(0,self.v[2])
  J=m*.004
  self.torque=max(-.9,min(.9,J*(min(6,max(-6,(self.turn-self.a)*24))-self.w)*55)) if self.active else 0.
  self.w+=H*(self.torque/J-.9*self.w)
  self.a+=H*self.w
  self.work+=H*(self.force@self.v+self.torque*self.w)
  self.peak=max(self.peak,norm(self.force))
  self.tpeak=max(self.tpeak,abs(self.torque))

class Batch:
 def __init__(self):
  self.rand=rng(103)
  self.clock=self.t=self.tick=0
  self.z=stations[:,2].copy()
  self.heat=np.full(5,21.)
  self.T=np.full(5,21.)
  self.liq=np.zeros((5,15))
  self.ev=np.zeros(15)
  self.issued=issue.copy()
  self.orbit=0.
  self.yaw=-pi/2
  self.damage=0.
  self.issued[[0,2,3,4]]=0
  self.waste=np.zeros(15)
  self.pour=[]
  self.carry=np.zeros(15)
  self.cT=21.
  self.boil=self.vap=self.melt=self.soft=self.fragrant=self.diff=self.mix=self.shear=self.swirl=self.power=self.gas=self.energy=0.
  self.overflow=0.
  self.dial=0.
  self.peel=np.zeros((2,10))
  self.spin=np.zeros(2)
  self.omega=np.zeros(2)
  self.depth=np.zeros((2,8))
  self.juiced=self.strain=self.bisect=0.
  self.task=''
  self.tools={k:Grip(p,m) for (k,p),m in zip(rack.items(),[.093,.205,.225])}
  for k,(x,y,r,h) in supply.items():self.tools[k]=Grip(A([x,y,.915]),.13 if h<.1 else .255)
  self.tools['citrus']=Grip(lime,.015)
  self.tools['leaves']=Grip(src[2]+[0,0,.075],.08)
  self.tools['nuts']=Grip(src[4]+[0,0,.024],.026)
  self.carriage=set()
  self.disengagement=[]
  self.held=None
  self.blade=0.
  self.cut=None
  self.squeeze=False
  self.stir=False
  self.active=None
  self.pinch=0.
  self.drop=False
  self.aperture=0.
  self.audit=[]
  self.first_out=set()
  self.jaw=None
  self.pick=None
  self.clearance=1.
  self.swept=None
  self.draw=None
  self.contact=self.fract=self.impact=self.flow=self.press=self.scrape=0.
  self.rim=0.
  self.force=np.zeros(3)
  self.logs=[]
  self.transfer=[]
  self.roots=[]
  self.seams=[]
  p=[];m=[]
  for b in range(2):
   ends=L[b]*A([-1,-.695,-.40,-.115,.157,.435,.722,1])
   self.seams.append(ends)
   for j,(a,c) in enumerate(zip(ends,ends[1:])):
    x=(a+c)/2
    for q in range(4):
     phi=(q+.5)*pi/2
     radius=profile(b,x,phi)
     cen=A([x,.587*radius*cos(phi),arc(b,x)+.587*radius*sin(phi)])
     self.roots.append((b,j,q,a,c,cen))
     p.append(axles[b]+cen)
     m.append(radius**2*(c-a)*pi*.25*1e6)
  self.skin=issue[0]*.056/20
  self.rest=np.array(p)
  self.kind=np.repeat([0,2,3,4],[56,80,80,52])
  self.mass=np.r_[np.array(m)*472/sum(m),np.full(80,2.5),np.full(80,5.),np.full(52,25/52)]
  for k,n,r,h in [(2,80,.085,.132),(3,80,.083,.041),(4,52,.048,.013)]:
   xy=disc(n,r,.7*k)
   pile=src[k]+np.c_[xy,.006+h*(1-(xy**2).sum(1)/r**2)*self.rand.uniform(.3,1,n)]
   p.extend(rice_mounds(rng(733)) if k==3 else pile)
  self.p=A(p)
  self.v=np.zeros_like(self.p)
  self.N=len(p)
  self.loc=np.full(self.N,-1) # source, -2 clamp, -3 flight, 0 pan, 1..4 dishes
  self.angles=self.rand.uniform(-pi,pi,self.N)
  self.orient=np.zeros(self.N)
  self.radius=np.where(self.kind==0,.0127*(self.mass/10)**.333,np.where(self.kind==3,.011,np.where(self.kind==2,.011,.004)))
  self.surface=np.full(self.N,21.)
  self.core=self.surface.copy()
  self.done=np.zeros(self.N)
  self.wet=np.zeros(self.N)
  # In a vessel, skin_g is a subset of liq. In transit the actual
  # ingredient vector follows each wet piece, separately from the jet.
  self.skin_g=np.zeros(self.N)
  self.bound=np.zeros((self.N,15))
  self.capacity_g=np.select([self.kind==0,self.kind==2],
      [1.92*(self.mass/10.)**(2/3),.19*(1+.13*np.sin(self.angles))],default=0.)
  self.rel=np.zeros_like(self.p)
  self.loaded=None
  self.source_mass=0
  self.base_load=np.zeros(5)
  self.loads=np.zeros(5)
  self.last_forces={}
  self.tender=None
  self.testing=False;self.test_id=-1
  self.probe_force=self.test_peak=self.indent=self.split=self.plastic_J=self.probe_z=0.
  self.press_axis=np.zeros(3)
  self.heights=np.zeros(5)
  self.cook_hist=[]
  self.wet_skin=0.
  self.dust=0.
  self.film=np.zeros(5)
  self.imp=np.zeros(5)
  self.phase=0.
  self.max_error=0.
  self.lost=[]
  self.level()
 def solid(self,j,k=None):
  return self.mass[(self.loc==j)&(True if k is None else self.kind==k)].sum()
 def level(self):
  self.base_load=np.bincount(self.loc.clip(0),weights=self.mass*(self.loc>=0),minlength=5)+self.liq.sum(1)
  self.pool_radius=.101*min(1,max(.33,(self.base_load[0]/455)**(1/3)))
  self.heights[0]=self.base_load[0]*1e-6/(pi*self.pool_radius**2)
  self.heights[1:]=self.base_load[1:]*1e-6/(pi*.068**2)
  self.loads[:]=self.base_load*.00981
  self.loads[0]+=self.probe_force
 def bottom(self,j):return self.z[j]+(.009 if j==0 else .008)
 def inventory(self):
  stock=self.issued+self.waste+self.ev+self.liq.sum(0)+self.carry+self.bound.sum(0)
  for p,v,c,temp in self.pour:stock+=c
  stock+=np.bincount(self.kind,weights=self.mass,minlength=15)
  stock[0]+=self.skin*(20-self.peel.sum())
  return stock-issue
 def pool(self,j):
  return self.liq[j].sum()-self.skin_g[self.loc==j].sum()
 def snap(self):
  return dict(tick=self.tick,elapsed_s=self.t,material_s=self.clock,operation=self.task,
   clamp_carriage={k:vars(self.tools[k]) for k in ('leaves','nuts')},
   carriage_disengagement=self.disengagement,
   probe=dict(id=self.test_id,force_N=self.probe_force,max_N=self.test_peak,indent_m=self.indent,
    split=self.split,axis=self.press_axis,work_J=self.plastic_J,top_m=self.probe_z,resistance_N=self.tender),
   breakdown=self.damage,steam_g_s=self.vap,mass_error_g=self.inventory(),pan_and_bowl_g=self.base_load,load_N=self.loads,
   bottom_m=self.z,shell_C=self.heat,bulk_C=self.T,burner=self.gas,input_J=self.energy,
   steam_g=self.ev,liquid_g=self.liq,transit_g=self.carry,moisture_g=(self.liq*water).sum(1),
   liquid_on_pieces_g=self.skin_g,free_pool_g=[self.pool(j) for j in range(5)],
   adhered_in_transit_g=self.bound.sum(0),ladle_C=self.cT,
   oil_melt=self.melt,onion_soft=self.soft,aromatic=self.fragrant,dispersion=self.mix,
   root_core_C=[self.core[:56].min(),self.core[:56].max()],root_surface_C=[self.surface[:56].min(),self.surface[:56].max()],
   min_soft=self.done[:56].min(),wilt=self.done[56:136].mean(),lime_g=self.juiced,peel_g=self.waste[0],
   flight=int((self.loc==-3).sum()),clamped=self.solid(-2),contact_N=self.contact,impact_Ns=self.impact,
   shear_W=self.scrape,squeeze_N=self.press,boil_g_s=self.boil,flow_g=self.flow,
   opening_m=mouth(self.aperture),ladle_tilt_rad=self.tools['ladle'].a,charge_height_m=self.cup_charge(),
   in_flight=[dict(position_m=p,velocity_m_s=v,mass_g=c,temp_C=t) for p,v,c,t in self.pour],
   last_ladle_contact=self.pick,min_spoon_clearance_m=self.clearance,
   jug=self.jug_state(),first_discharge=self.audit,tool=str(self.active),grip=None if self.active is None else vars(self.tools[self.active]))
 def jug_state(self):
  k=self.active
  if k not in JUG:return None
  g=self.tools[k]
  r,h,_,_=JUG[k]
  level,lip,cap=jug_fill(k,self.issued[k],g.a)
  return dict(lot=names[k],g=self.issued[k],retained_capacity_g=cap,lip=g.p+ry(g.a)@A([r,0,h]),
    head_m=level-lip if self.issued[k] else None,surface_z=g.p[2]+level if self.issued[k] else None)
 def record(self,tag):
  s=self.snap();s['label']=tag
  # immutable copy at observation time
  self.logs.append(json.loads(json.dumps(s,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())))
  print(self.tick,tag,'T %.1f core %.1f soft %.3f wilt %.3f'%(self.T[0],min(self.core[:56]),min(self.done[:56]),self.done[56:136].mean()),self.base_load.round(1),flush=True)
 def thermal(self,dt):
  # Pan metal -> continuous phase -> skin of each solid -> centre
  self.clock+=dt
  self.phase+=dt*(1+4*self.boil)
  if self.liq[0].sum()>0 and self.loc[56]==0:self.damage+=dt*max(0,self.T[0]-70)/36000
  m=self.liq[0].sum()
  if m<1e-6:m=0.
  self.power=self.gas*3020*.69
  self.energy+=dt*self.power
  h=0 if not m else min(72.,m*1.18)
  h*=1+.12*min(self.shear,3)
  C=max(1,self.liq[0]@cp)
  Q=(self.heat[0]-self.T[0])*h
  self.heat[0]+=dt*(self.power-Q-2.35*(self.heat[0]-21))/(tare[0]*505)
  e=dt*(Q-(self.T[0]-21)*(.66 if m else 0))
  inpan=ids(self.loc==0)
  if len(inpan):
   k=self.kind[inpan]
   isroot=(k==0)
   s=self.surface[inpan]
   core=self.core[inpan]
   heatcap=self.mass[inpan]*cp[k]
   tau=np.where(isroot,17.*(self.radius[inpan]/.012)**1.35,3.6)
   edge=(self.T[0]-s)*dt*(1+.18*min(4,self.shear))/tau
   centre=(s-core)*dt/np.where(isroot,79.*(self.radius[inpan]/.012)**2,3.)
   self.surface[inpan]+=edge-centre*1.22
   self.core[inpan]+=centre
   e-=.45*edge@heatcap
   self.wet[inpan]+=(1-self.wet[inpan])*dt*min(.75,.03+m*.00042+.11*self.shear)
   self.done[inpan]+=(1-self.done[inpan])*dt*np.where(isroot,np.maximum(0,core-69)**1.35/10300,np.maximum(0,s-47)/159)
  self.boil=self.vap=0.
  if m>1e-6:
   if self.liq[0,7]>0 and self.melt<1:
    latent=min(max(0,e+(self.T[0]-25)*C),(1-self.melt)*issue[7]*103)
    self.melt+=latent/(issue[7]*103);e-=latent
   # open surface loss distributed over water-bearing constituents
   self.T[0]+=e/C
   wet=self.liq[0]*water
   if wet.sum()>0:
    v=min(wet.sum()*.06,max(0,(self.T[0]-100)*C/2256)+dt*.019*max(0,(self.T[0]-52)/48)**2)
    if m<235:v=min(v,dt*.117)
    loss=wet*(v/wet.sum())
    self.liq[0]-=loss;self.ev+=loss
    self.T[0]-=v*2256/C;self.vap=v/dt
    self.boil=max(0,self.vap-.018)
   if self.liq[0,6]>0:self.soft+=(1-self.soft)*dt*max(0,self.T[0]-52)/4120
   if self.liq[0,8]>0:self.fragrant+=(1-self.fragrant)*dt*max(0,self.T[0]-55)/990
   if self.liq[0,11]>0:
    self.diff+=dt*max(0,self.T[0]-34)/63*(.001+4.6*self.shear)
    self.mix=1-exp(-self.diff)
   milk=self.liq[0,1]
   if milk:self.wet_skin+=(1-self.wet_skin)*dt*(self.shear*.65+.002)
   if milk and len(inpan):
    # Wet surface area scales with parcel size. Starch conversion,
    # emulsification and immersion control uptake. Evaporation also
    # concentrates the last liquid films on the unswept pieces.
    reach=self.bottom(0)+self.heights[0]+self.radius[inpan]-self.p[inpan,2]
    soaked=np.clip(reach/(2*self.radius[inpan]),0,1)
    sat=self.capacity_g[inpan]*self.wet[inpan]*self.wet_skin*self.mix
    sat*=.58+.42*self.done[inpan]
    coat=self.skin_g[inpan]
    coat+=(sat-coat)*(1-np.exp(-dt*(soaked+.3*self.shear)))
    self.skin_g[inpan]=coat*min(1,self.liq[0].sum()/(coat.sum()+1e-10))
  if (self.loc>0).any() or self.carry.sum():
   for j in range(1,5):
    I=ids(self.loc==j)
    mc=self.liq[j]@cp
    if not len(I) and not mc:continue
    if mc>1.:
     q=(self.T[j]-self.heat[j])*4
     self.heat[j]+=dt*(q-.83*(self.heat[j]-21))/(tare[j]*840)
     self.T[j]-=dt*(q+.54*(self.T[j]-21))/mc
    if len(I):
     s=self.surface[I];c=self.core[I]
     d=dt*(c-s)/42
     q=(self.T[j]-s)*dt/np.where(self.kind[I]==3,58,26) if mc>1. else 0
     self.surface[I]+=q+1.22*d-dt*(s-21)/570
     self.core[I]-=d
     if mc>1.:self.T[j]-=.45*(q@(self.mass[I]*cp[self.kind[I]]))/mc
     # Excess trickles back to the common pool. A yield film remains
     # as the emulsion cools. No additional mass enters the bowl.
     excess=np.maximum(0,self.skin_g[I]-.78*self.capacity_g[I])
     self.skin_g[I]-=excess*(1-exp(-dt*max(0,self.T[j]-25)/420))
   self.cT+=(21-self.cT)*dt/640
  self.swirl*=exp(-dt*1.55)
  self.film*=exp(-dt*2.8)
 def receive(self,j,c,T):
  cap=self.liq[j]@cp
  self.T[j]=(self.T[j]*cap+T*(c@cp))/(cap+c@cp)
  self.liq[j]+=c
 def jet(self,k,g,p,v,T=21.):
  if g<=0:return
  c=np.zeros(15)
  if k is None:
   c=self.carry*min(1,g/self.carry.sum());self.carry-=c
   if self.carry.sum()<1e-10:c+=self.carry;self.carry[:]=0
  else:
   c[k]=min(g,self.issued[k]);self.issued[k]-=c[k]
  if c.sum()<=0:return
  self.pour.append((p.copy(),v.copy(),c,T))
  self.flow+=c.sum()
 def land(self,p):
  d=np.sum((stations[:,:2]-p[:2])**2,axis=1)
  j=d.argmin()
  if d[j]>(.102 if j==0 else .085)**2:raise ValueError(('miss',self.tick,self.task,p,j))
  return j
 def streams(self,dt):
  keep=[]
  for p,v,c,temp in self.pour:
   v[2]-=dt*G;p+=dt*v
   j=self.land(p)
   if p[2]<=self.bottom(j)+self.heights[j]:
    self.receive(j,c,temp)
    self.film[j]+=c.sum()*.00014
    impulse=abs(v[2])*c.sum()*.001
    self.impact+=impulse;self.imp[j]+=impulse
   else:keep.append((p,v,c,temp))
  self.pour=keep
 def lift(self,tool,available,n,radius):
  if tool=='ladle':raise ValueError('use swept pickup')
  g=self.tools[tool];d=self.p[available]-g.p
  dxy=np.linalg.norm(d[:,:2],axis=1)
  ok=(dxy<radius)&(abs(d[:,2])<.098)
  I=available[ids(ok)[np.argsort(dxy[ok])[:n]]]
  if not len(I):raise RuntimeError(('empty grasp',tool,g.p,d.min(0),d.max(0)))
  self.rel[I]=self.p[I]-g.p
  self.loc[I]=-2
  self.loaded=tool
  self.transfer.append(dict(tick=self.tick,tool=tool,at=g.p.copy(),pickup=I,g=self.mass[I].sum()))
  return I
 def aim_ladle(self):
  # Pick a dense reachable area. The physical collar must stay inside the
  # pan. Only the swept region at the final pose may enter the ladle.
  I=ids(self.loc==0)
  if not len(I):return pan[:2].copy()
  u=self.p[I,:2]-pan[:2]
  r=np.linalg.norm(u,axis=1)
  xy=u*np.minimum(1,.047/(r+1e-12))[:,None]
  options=np.vstack([xy*.8,xy,[[0.,0.]]])
  dist=np.linalg.norm(options[:,None,:]-u[None,:,:],axis=2)
  score=(np.clip((.039-dist)*270,0.,1.)*(self.mass[I]+.2)).sum(axis=1)
  return pan[:2]+options[score.argmax()]

 def begin_sweep(self,lot):
  g=self.tools['ladle']
  if self.loaded or mouth(self.aperture)<.046:raise RuntimeError('scoop closed')
  origin=src[3][2] if lot==3 else self.bottom(0)
  I=ids(((self.kind==3)&(self.loc==-1)) if lot==3 else self.loc==0)
  delta=self.p[I]-g.p
  rad=np.linalg.norm(delta[:,:2],axis=1)
  clearance=g.p[2]-origin
  if not -.0002<=clearance<.001:raise RuntimeError(('no floor contact',clearance))
  # The open collar descends around the pile. Reject anything beyond the
  # actual cutting circle or vertically separated from its support.
  keep=(rad<mouth(self.aperture)-.005)&(delta[:,2]>0)&(delta[:,2]<LIP+self.radius[I])
  I=I[keep];rad=rad[keep];delta=delta[keep]
  depth=0 if lot==3 else self.heights[0]-clearance
  if lot==3:
   # A parcel needs a path to the blade through wet grains already supported
   # below it. The same bounds are used to generate the individual grains.
   supported=delta[:,2]<=.0088
   D=np.linalg.norm(delta[None,:,:2]-delta[:,None,:2],axis=2)
   Z=delta[:,None,2]-delta[None,:,2]
   adjacent=(D<.022)&(Z>0)&(Z<=.015)
   for _ in range(len(I)):
    more=supported|(adjacent&supported[None,:]).any(1)
    if (more==supported).all():break
    supported=more
   I=I[supported];rad=rad[supported];delta=delta[supported]
   if not len(I):raise RuntimeError('no supported rice')
  else:
   if depth<=0:raise RuntimeError(('dry scoop',depth))
   # Buoyancy or support on the floor, bounded by the nearby material.
   wet=delta[:,2]<=np.maximum(depth+.013,self.radius[I]*1.06)
   I=I[wet];rad=rad[wet];delta=delta[wet]
  self.swept=dict(start_tick=self.tick,source=int(lot),opening_m=float(mouth(self.aperture)),
      pivot=g.p.copy(),particles=I,relative_m=delta,radius_m=rad,ingress_m=depth,
      stand_off_m=clearance)
  self.jaw=I
  self.drop=False

 def close_scoop(self):
  g=self.tools['ladle']
  if mouth(self.aperture)>.001:raise RuntimeError(('incomplete closure',self.aperture))
  I=self.jaw
  d=self.p[I]-g.p
  rad=np.linalg.norm(d[:,:2],axis=1)
  if np.any(rad>=MOUTH) or np.any(d[:,2]<0):raise RuntimeError('lost scoop contact')
  m=self.mass[I].sum()
  if self.swept['source']==3 and len(I)!=20:
   raise RuntimeError(('rice support',len(I),self.swept))
  if m>194:raise RuntimeError(('overloaded cup',m))
  depth=self.swept['ingress_m']
  if self.swept['source']==0:
   available=self.liq[0].sum()
   # Thin compliant blades skim the bottom. Account for the local column
   # and gravity-driven refill during closure. Leave unswept liquid in pan.
   slots=max(1,round(self.base_load[0]/174))
   dt=(self.tick-self.swept['start_tick'])*.05
   swept=pi*MOUTH*MOUTH*depth
   refill=.27*(2*pi*MOUTH)*depth*sqrt(G*depth)*dt
   wanted=self.skin_g[I].sum()
   left=max(0,self.skin_g[self.loc==0].sum()-wanted)
   pickup=min(max(0,available-left),194-m,max(wanted,min(available/slots,1e6*(swept+refill))))
   blend=self.liq[0]/available if available else np.zeros(15)
   self.skin_g[I]*=min(1,pickup/max(wanted,1e-12))
   self.bound[I]=self.skin_g[I,None]*blend
   self.carry=blend*max(0,pickup-self.skin_g[I].sum())
   self.cT=self.T[0]
   self.liq[0]=np.maximum(0,self.liq[0]-blend*pickup)
  if len(I):
   self.rel[I]=d
   if self.swept['source']==0:
    # Damp the charge into the shallow bed as the liquid drains back.
    # The contact spring in transport advances the bodies. The collar
    # and floor remain lower and lateral bounds throughout lifting.
    surface=cup_height(m+self.carry.sum()+self.skin_g[I].sum())
    bed=surface+np.where(self.kind[I]==2,.001,-.007)+.004*np.sin(3*self.angles[I])
    self.rel[I,2]=np.minimum(d[:,2],bed)
   self.loc[I]=-2
   self.loaded='ladle'
  self.jaw=None
  self.pick=dict(**self.swept,tick=self.tick,tool='ladle',at=g.p.copy(),pickup=I,g=m,
    radius_at_closure_m=rad,broth=self.carry+self.bound[I].sum(0),
    free_g=self.carry.sum(),coat_g=self.skin_g[I],contact_N=(m+self.skin_g[I].sum())*.001*G)
  self.transfer.append(self.pick)
  self.level()
  if not len(I) and self.carry.sum()<=1e-9:raise RuntimeError(('empty scoop',depth))

 def unseat(self):
  if mouth(self.aperture)<.044:raise RuntimeError('blocked release')
  if self.loaded:self.unlock()
 def cup_charge(self):
  # Solid displacement in the free surface calculation.
  if not self.carry.sum():return 0.
  I=ids(self.loc==-2)
  h=cup_height(self.carry.sum())
  for _ in range(6):
   displaced=(self.mass[I]+self.skin_g[I])@np.clip(.5+(h-self.rel[I,2])/(2*self.radius[I]),0,1)
   h=cup_height(self.carry.sum()+displaced)
  return h
 def unlock(self):
  I=ids(self.loc==-2)
  g=self.tools[self.loaded]
  self.transfer.append(dict(tick=self.tick,release=I,at=g.p.copy()))
  self.loc[I]=-3
  self.v[I]=g.v+self.rand.normal(0,[.032,.032,.018] if self.loaded=="ladle" else [.048,.048,.022],(len(I),3))
  self.loaded=None
 def transport(self,dt):
  if self.loaded is not None:
   g=self.tools[self.loaded];I=ids(self.loc==-2)
   # damped compliant sticking contact in the grasp, compression against cup walls
   envelope=np.where(self.kind[I]==2,.0155,self.radius[I])
   R=(LINER-1.13*envelope if self.loaded=='ladle' else .057)
   r=self.rel[I]
   r[:,:2]*=np.minimum(1,R/(1e-9+np.linalg.norm(r[:,:2],axis=1)))[:,None]
   if self.loaded=='ladle':
    outer=np.linalg.norm(r[:,:2],axis=1)+envelope
    zmin=floor_at(outer)+np.where(self.kind[I]==3,.007,.65*self.radius[I])
    r[:,2]=np.maximum(zmin,np.minimum(r[:,2],LIP-.004))
   if self.loaded=='leaves':r[:,2]=r[:,2].clip(-.049,.046)
   self.rel[I]=r
   arm=r@ry(g.a).T if self.loaded=='ladle' else r
   acc=(g.p+arm-self.p[I])*3100+(g.v-self.v[I])*92
   acc*=np.minimum(1,65/(np.linalg.norm(acc,axis=1)+1e-8))[:,None]
   self.v[I]+=dt*acc;self.p[I]+=dt*self.v[I]
  I=ids(self.loc==-3)
  if len(I):
   self.v[I,2]-=dt*G;self.p[I]+=dt*self.v[I]
   self.orient[I]+=dt*2.8
   for i in I:
    j=self.land(self.p[i])
    floor=self.bottom(j)+self.heights[j]+self.radius[i]*.72
    if self.p[i,2]<=floor:
     self.loc[i]=j
     self.p[i,2]=floor
     self.v[i,:2]*=.17
     u=(self.mass[i]+self.skin_g[i])*abs(self.v[i,2])*.001;self.imp[j]+=u;self.impact+=u
     if self.skin_g[i]>0:
      self.receive(j,self.bound[i],self.cT)
      self.bound[i]=0
     self.v[i,2]=0
 def settle(self,j,dt):
  I=ids(self.loc==j)
  if not len(I):return
  p=self.p[I];kind=self.kind[I]
  o=stations[j,:2]
  u=p[:,:2]-o
  r=self.radius[I]
  phi=self.angles[I]
  # A free-surface layer of submerged bodies. Lateral pressure and wall slip
  if j==0:
   if self.task=='service':
    # Gravity draws the remaining solids into the contracting pool. A
    # descending collar parts the bed, keeping exterior pieces outside.
    rr=np.linalg.norm(u,axis=1)
    u*=np.minimum(1,(self.pool_radius-.006)/(rr+1.e-12))[:,None]
    cup=self.tools['ladle']
    if self.active=='ladle' and cup.p[2]+.033<self.bottom(0)+self.heights[0]+.022:
     diff=o+u-cup.p[:2]
     dr=np.linalg.norm(diff,axis=1)
     edge=np.where(dr<.041,CUP-r-.003,CUP+r+.001)
     u+=diff*(np.where(dr<.041,np.minimum(0,edge-dr),np.maximum(0,edge-dr))/(dr+1e-8))[:,None]*.45
   a=self.swirl*dt
   u=u@A([[cos(a),sin(a)],[-sin(a),cos(a)]])
   self.angles[I]+=a
   if self.stir:
    d=o+u-self.tools['spoon'].p[:2]
    s=np.linalg.norm(d,axis=1)
    u+=d*(.61*np.maximum(0,.014+r-s)/(s+1e-6))[:,None]
  dz=np.maximum(0,self.heights[j]-.017)
  z0=self.bottom(j)
  target=z0+np.maximum(r*.94,self.heights[j]+np.where(kind==0,.002+.008*np.sin(phi*3.8),np.where(kind==2,.005+(.052+.027*np.sin(phi*7))*(1-self.done[I])-.005*np.sin(3*phi),0)))
  if j:
   # underlying grains reach the shoulders of the dish under lateral displacement
   rice_mask=kind==3
   if rice_mask.any() and self.liq[j].sum()>0:
    rxy=np.linalg.norm(u[rice_mask],axis=1)
    u[rice_mask]+=u[rice_mask]*np.minimum(.28,.15*np.maximum(0,.056-rxy)/(rxy+.0001))[:,None]
   # cooked rice is a porous mound. Garnish falls to local highest solid or film
   rice=kind==3
   target[rice]=z0+.009+.011*(.5+.5*np.sin(5*phi[rice]))+np.minimum(.018,dz*1.28)*np.clip((np.linalg.norm(u[rice],axis=1)-.022)*29,0,1)
   target[kind==0]=np.maximum(target[kind==0]+.005,z0+.022)
   target[kind==2]+=.006
   target[kind==4]=z0+self.heights[j]+.005
  rad=np.where(kind==2,.0085,r)
  for mask in ([kind==0,kind==2] if not j else [kind==3,(kind==0)|(kind==2),kind==4]):
   if mask.sum()<2:continue
   xy=u[mask]
   d=xy[:,None,:]-xy[None,:,:]
   dis=np.sqrt((d*d).sum(2)+1e-12)
   goal=rad[mask,None]+rad[mask]
   if j and (kind[mask]==3).any():goal*=.91
   dr=(d*np.maximum(0,goal/dis-1)[:,:,None]).sum(1)
   length=np.linalg.norm(dr,axis=1)
   if j:
    # In a packed dish the same particle can be in several simultaneous
    # contacts. Bound the Jacobi relaxation by the active graph degree.
    # A common weight preserves the opposite pair corrections. Continuous
    # static-friction shrinkage avoids switching a full impulse on/off.
    degree=(dis<goal).sum(1).max()-1
    relax=min(.38,.90/max(1,degree))
    u[mask]+=dr*(np.minimum(.006,relax*np.maximum(0,length-.00012))/(length+1e-12))[:,None]
   else:
    dr[length<.00012]=0
    u[mask]+=dr*np.minimum(.38,.006/(1e-9+np.linalg.norm(dr,axis=1)))[:,None]
  lim=(.100 if not j else .071)-np.where(kind==2,.018,r)
  u*=np.minimum(1,lim/(np.linalg.norm(u,axis=1)+1e-12))[:,None]
  if j:
   for k in [2,4]:
    low=(kind==0) if k==2 else ((kind==0)|(kind==2))
    above=kind==k
    if low.any() and above.any():
     dist=np.linalg.norm(u[above,None]-u[low],axis=2)
     h=target[low]+np.where(kind[low]==0,r[low],.003)+.0011*self.skin_g[I[low]]/self.capacity_g[I[low]]
     target[above]=np.maximum(target[above],(h+.003-1.6*np.maximum(0,dist-.010)).max(1))
  p[:,:2]=u+o
  p[:,2]+=(target-p[:,2])*(1-exp(-dt*17))
  p[:,2]=np.maximum(z0+np.where(kind==0,r,.003),p[:,2])
  self.v[I]=(p-self.p[I])/dt
  self.p[I]=p
 def mechanics(self,dt):
  for tool in self.carriage:
   grip=self.tools[tool]
   if not grip.active:
    grip.advance(0.,np.zeros(3),CATCH_Z)
  self.aperture+=H*min(8,max(-8,((1.04 if self.drop else 0)-self.aperture)*25))
  k=self.active
  if k is None:return
  g=self.tools[k]
  f=np.zeros(3);floor=0.;grams=self.carry.sum()
  if self.loaded==k:grams+=self.solid(-2)+self.skin_g[self.loc==-2].sum()
  if k in supply:
   x,y,r,h=supply[k]
   grams=self.issued[k]
   floor=.915+r*abs(sin(g.a))
   if k in JUG:
    ri,h,base,rho=JUG[k]
    if grams>0 and g.a>.05:
     level,lip_z,cap=jug_fill(k,grams,g.a)
     head=level-lip_z
     if head>0 and grams>cap:
      # At the low end of the round lip the wetted arc broadens with head.
      # Integrate weir flow. Beyond horizontal, drain the remaining film
      # by acceleration along the inverted wall.
      span=min(1.,head/(ri*max(.001,sin(g.a))))
      width=2*ri*sqrt(span*(2-span))
      rate=.40*width*sqrt(2*G)*head**1.5*rho*1e6
      rate+=rho*1e6*.00024*sqrt(2*G*(h-base)*max(0,-cos(g.a)))
      R=ry(g.a)
      lip=g.p+R@A([ri,0,h])
      v=g.v+A([.101,0,-.11-.4*sqrt(2*G*head)])+self.rand.normal(0,.012,3)
      if k not in self.first_out:
       self.first_out.add(k)
       self.audit.append(dict(tick=self.tick,event="lip",**self.jug_state(),angle=g.a))
      self.jet(k,min(grams-cap,rate*dt),lip,v)
   else:
    lip=g.p+ry(g.a)@A([r,0,h])
    fill=grams/issue[k]
    angle=math.atan2(h*(1-fill),r)+(.62 if k in (11,10,7) else .14)
    if grams>0 and g.a>angle and lip[2]>1.064:
     rate=issue[k]*min(2.6,3.1*(g.a-angle)**.65)
     v=g.v+A([.075,-.003,-.14])+self.rand.normal(0,.018,3)
     self.jet(k,rate*dt,lip,v)
  elif k=='knife':
   b=self.blade
   floor=.937 if g.p[0]>.644 else .924
   if self.cut is not None:
    kind,i=self.cut
    o=lime if kind=='lime' else axles[b]
    d=g.p-o
    if kind=='peel':
     # spring shoe rides varying periderm. Driven spindle is torque limited
     error=min(.003,max(0,.028-d[2]))
     if error and abs(d[1])<.003 and abs(d[0])<.006:
      force=error*2200
      f[2]=force
      self.contact=max(self.contact,force)
      w=self.omega[b]
      tau=min(.19,max(-.19,.021*(self.turn_speed-w)))
      drag=min(.069,force*.009)*min(1,w*5)
      self.omega[b]=max(0,w+H*(tau-drag-.003*w)/.00011) if self.turn_speed else w*.38
      self.omega[b]=min(self.omega[b],4.9)
      angle=self.omega[b]*H
      self.spin[b]+=min(angle,2*pi-self.spin[b])
      if force>.86:
       self.fract+=angle*drag
       old=self.peel[b].sum()
       self.peel[b]=np.clip(self.spin[b]*10/(2*pi)-np.arange(10),0,1)
       self.waste[0]+=self.skin*(self.peel[b].sum()-old)
    else:
     plane=(self.seams[b][i-1] if kind=='cross' else 0.)
     edge=abs(d[0]-plane) if kind in ('cross','lime') else abs(d[1])
     thickness=.030 if kind=='lime' else (.031 if kind=='split' else .001+profile(b,plane,1.1)*1.085)
     if edge<.002 and abs(d[2])<thickness and g.v[2]<0:
      force=min(6.,-g.v[2]*19.)
      f[2]=force
      self.contact=max(self.contact,force)
      self.fract+=force*(-g.v[2])*H
      depth=min(1,(thickness-d[2])/(2*thickness))
      if kind=='lime':self.bisect=max(self.bisect,depth)
      else:self.depth[b,i]=max(self.depth[b,i],depth)
     if edge<.002 and d[2]<=-thickness:
      if kind=='lime' and self.bisect>.78:self.bisect=1.
      elif kind!='lime' and self.depth[b,i]>.7:self.depth[b,i]=1.
  elif k=='spoon':
   if norm(g.p[:2]-pan[:2])<.088:
    floor=self.bottom(0)+.0045
    if self.testing:
     # The spoon presses the contacted section against its packed neighbours.
     # Series compliance of the bed and starch. Only work above yield
     # opens a permanent cleft. Recovery is unloaded at separation.
     i=self.test_id
     gap=norm(g.p[:2]-self.p[i,:2])
     pen=max(0.,self.probe_z-.009*self.split+.0038-g.p[2]) if gap<.016 else 0.
     resistance=1.1+13.4*(1-self.done[i])
     normal=min(10.,pen*(920+240*(1-self.done[i])))
     self.probe_force=normal
     self.indent=pen
     self.test_peak=max(self.test_peak,normal)
     self.contact=max(self.contact,normal)
     f[2]+=normal
     work=max(0.,normal-resistance)*max(0.,-g.v[2])*dt
     self.plastic_J+=work
     self.split=1.-exp(-self.plastic_J/.004)
     self.fract+=work
    # Conservative bound on the whole swept rail, including taper.
    if g.p[2]<self.z[0]+.096:
     neck=SHAFT+g.p
     r=np.linalg.norm(neck[:,:2]-pan[:2],axis=1)+SHAFT_R
     near=(neck[:,2]-SHAFT_R<=self.z[0]+.096)
     rmax=max(r[:min(len(r),int(near.sum())+1)])
     # Clip the last rising segment to the rim's upper plane.
     if near.any() and not near.all():
      i=int(near.sum())
      low=neck[:,2]-SHAFT_R
      t=(self.z[0]+.096-low[i-1])/(low[i]-low[i-1])
      rmax=max(max(r[:i]),r[i-1]*(1-t)+r[i]*t)
     self.clearance=min(self.clearance,.105-rmax)
     if self.clearance<=0:raise RuntimeError(('shaft at wall',self.tick,self.clearance))
    depth=max(0,floor+self.heights[0]+.004-g.p[2])
    if depth>0 and self.base_load[0]>0:
     speed=norm(g.v)
     drag=min(4.,(.73+depth*93)*speed)
     f-=g.v*(drag/(speed+1e-6))
     self.shear+=drag*speed/12
     self.scrape+=drag*speed/12
     self.contact=max(self.contact,drag)
     d=g.p-pan
     self.swirl+=H*(d[0]*g.v[1]-d[1]*g.v[0])*111.
     self.film[0]+=drag*.00036
   else:floor=rack[k][2]
  elif k=='citrus':
   grams=self.issued[12]
   floor=lime[2]
   # opposed press compliance of rind, juice only after segment rupture
   load=36 if self.squeeze else 0
   self.strain+=H*(load-54*self.strain)/7.8
   self.press=load
   if load and self.bisect==1 and self.strain>.17:
    dg=min(37-self.juiced,dt*55*(self.strain-.17))
    if dg>0:
     self.jet(12,dg,g.p+[0,0,-.02],self.rand.normal([0,0,-.37],.06))
     self.juiced+=dg
  elif k=='ladle':
   if norm(g.p[:2]-pan[:2])<.084:floor=self.bottom(0)+.00003
   elif norm(g.p[:2]-src[3][:2])<.1:floor=src[3][2]
   else:floor=rack[k][2]
   if self.jaw is not None:
    # The closing blades load the contacted pile progressively.
    grams+=self.mass[self.jaw].sum()*(1.-mouth(self.aperture)/MOUTH)
    self.contact=max(self.contact,float(grams*.001*G))
    self.scrape+=grams*.001*G*abs(self.aperture)*.013
   if self.drop and self.carry.sum()>0 and mouth(self.aperture)>.0005:
    # Flow through the actual underside opening. A broad stream thins
    # under gravity as the ladle empties.
    opening=mouth(self.aperture)
    head=cup_height(self.carry.sum())
    speed=sqrt(2*G*head)
    rate=min(485.,.53*pi*opening**2*speed*1e6)
    offset=ry(g.a)@A([.22*opening,0,floor_at(.22*opening)])
    velocity=g.v+ry(g.a)@A([0,0,-.68*speed])+self.rand.normal(0,.036,3)
    self.jet(None,min(self.carry.sum(),dt*rate),g.p+offset,velocity,self.cT)
  if not g.active:floor=g.floor
  g.advance(grams,f,floor)
  self.force=g.force
  if k=='knife':
   self.yaw+=H*max(-9,min(9,30*((0 if self.long else (-pi/2 if self.blade==0 else pi/2))-self.yaw)))
   for b in [self.blade]:
    I=np.arange(b*28,b*28+28)
    self.p[I]=axles[b]+(self.rest[I]-axles[b])@rx(self.spin[b]).T
    for j in range(1,7):self.p[I[j*4:],0]+=.0015*self.depth[b,j+1]
 def run_tick(self,factor,native):
  if native is None:
   self.integrate(factor,True)
  else:
   native.integrate(self,factor)
   native.advance(self)
  err=abs(self.inventory()).max()
  self.max_error=max(self.max_error,err)
  if err>1e-5 or not np.isfinite(self.T).all():raise ArithmeticError((self.task,self.tick,err))
 def integrate(self,factor,offline=False):
  self.tick+=1;self.t=self.tick*.05
  self.contact=self.fract=self.impact=self.flow=self.press=self.scrape=self.shear=0.
  self.imp[:]=0
  if offline:self.gas+=(self.dial-self.gas)*.57
  moving=self.loaded is not None or (self.loc==-3).any()
  for n in range(12):
   self.mechanics(H)
   if self.pour:self.streams(H)
   if moving:self.transport(H)
   if n==11 and (self.stir or moving or self.swirl>.024 or self.task in ('settling','wilt','service','release','spinach')):
    self.level()
    for j in ids(self.base_load>0):self.settle(j,.05)
  for _ in range(factor):
   self.thermal(.05)
   if hasattr(self,'integration'):
    self.integration.write(A([self.tick,self.clock,self.gas,self.energy,*self.heat,*self.T,self.vap,
     *self.ev,*self.liq[0],self.mix,self.soft,self.fragrant,self.damage,self.skin_g.sum(),*self.core[:136],
     *self.surface[:136],*self.done[:136]]).tobytes())
  self.level()
  self.loads+=self.imp/.05
