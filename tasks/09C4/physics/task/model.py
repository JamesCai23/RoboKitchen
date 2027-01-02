import ctypes as ct, os, subprocess, time, json, math
from pathlib import Path
import numpy as np
from math import pi,cos,sin
root=Path(__file__).resolve().parents[2]
here=Path(__file__).resolve().parent
scene=root.parent/'references/runtime/scenes/kitchen_09'
lots='onion streaky_bacon fish_stock new_potato milk fish_pie_mix single_cream cooked_shellfish bread_slice plain_flour vegetable_oil mace cayenne parsley salt black_pepper'.split()
names='onion bacon potato salmon haddock smoked prawn mussel squid parsley'.split()
vessels='stockpot north_west north_east south_west south_east ladle oil onion bacon flour jug potatoes spice milk fish cream paddle cover knife shellfish parsley1 parsley2 parsley3 parsley4 bread1 bread2 bread3 bread4'.split()
# array schema defined and size checked against contact.cpp
spec={0:(7,136),1:(8,100),2:(11,225),3:(14,106),4:(14,110),5:(14,104),6:(19,94),7:(19,76),8:(19,80),9:(20,12)}
def dump(path,data):
 Path(path).write_text(json.dumps(data,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),indent=1,allow_nan=False))
def kernel():
 src=here/'contact.cpp'
 lib=here.parent/'contact.so'
 if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
  subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fopenmp-simd','-fPIC','-shared',str(src),'-o',str(lib)],check=True,env=dict(os.environ,TMPDIR=str(here.parent)))
 lib=ct.CDLL(str(lib))
 ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 indices=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 lib.advance.argtypes=[ptr,ptr,ct.c_int,ptr,ct.c_int,ptr,ct.c_int,ptr,indices,ptr,ptr,ptr]
 lib.advance.restype=None
 return lib

def make(case='reference'):
 return Batch(case)

class Batch:
 def __init__(self,case):
  self.case=case
  self.lib=kernel()
  ar=[self.lib.arity(i) for i in range(3)]
  assert ar==[56,33,25],ar
  b=self.b=np.zeros((28,ar[0]))
  def put(i,x,y,r,h,tare,z=.921,T=21,limit=25):
   b[i,:3]=x,y,z;b[i,8:16]=r,h,tare,z,tare,T,0,limit
   b[i,16:19]=b[i,:3];b[i,29]=.001;b[i,54]=2.8
  put(0,.243,.202,.094,.108,1.31,.955,limit=80)
  for j in range(4):
   put(j+1,.574+.198*(j%2),-.251-.300*(j//2),.081,.037,.368,.923)
   put(j+20,-.50+j*.084,-.653,.034,.017,.047)
   put(j+24,-.012+(j%2)*.113,-.53-.098*(j//2),.047,.018,[.063,.058,.061,.065][j],.941)
  put(5,.096,-.348,.050,.025,.205,.919)
  put(6,-.095,-.191,.031,.024,.064)
  put(7,-.455,-.235,.071,.049,.148)
  put(8,-.294,-.235,.068,.049,.14,T=7)
  put(9,-.10,-.277,.034,.024,.046)
  put(10,-.485,-.538,.05,.109,.238)
  put(11,-.140,-.413,.079,.052,.155)
  put(12,-.189,-.19,.030,.016,.052)
  put(13,-.348,-.54,.041,.086,.152,T=7)
  put(14,-.461,-.401,.081,.059,.166,T=5)
  put(15,-.22,-.556,.036,.039,.082,T=8)
  put(16,.036,-.208,.017,.011,.095,.916)
  put(17,.304,-.607,.103,.01,.43,.916)
  put(18,-.150,-.678,.012,.004,.086,.916)
  put(19,-.295,-.406,.076,.063,.165,T=6)
  for i,k,m in [(6,10,.0138),(9,9,.008),(10,2,.606),(13,4,.309),(15,6,.060),(12,11,.0003),(12,12,.0003),(12,14,.0005),(12,15,.0002)]:
   b[i,32+k]=m
  b[6,29]=.043;b[15,29]=.009
  rng=np.random.default_rng(904)
  q=[]
  for k,(i,m) in spec.items():
   count=[42,30,16,8,8,8,10,10,8,64][k]
   weights=rng.uniform(.78,1.22,count); weights*=.001*m/weights.sum()
   if k==9:
    weights=weights.reshape(4,-1)
    weights=(weights*.003/weights.sum(1)[:,None]).ravel()
   for j,w in enumerate(weights):
    if k==9:i=20+j//16
    x=np.zeros(ar[1])
    x[6:8]=i,k
    r=(w/(4*pi/3*1030))**(1/3)
    x[8:10]=r*np.array([(1.04,.72),(1.19,.56),(1.19,.695),(1.03,.84),(1.08,.77),(1.03,.82),(1.12,.73),(1.11,.67),(1.22,.63),(1.44,.29)][k])
    x[10]=x[20]=w;x[11]=rng.uniform(-pi,pi)
    x[12:14]=x[23]=b[i,13]
    x[14]=float(k in (6,7,8))
    x[15]=w*[.89,.42,.78,.67,.78,.70,.74,.71,.75,.82][k]
    x[21]=[0,1,3,5,5,5,7,7,7,13][k];x[22]=rng.uniform(.85,1.15);x[24]=1
    # loose loading for gravity settle. Packing is solved before tick zero.
    s=sum(y[6]==i for y in q)
    a=s*2.39996
    rad=(b[i,8]-x[8])*math.sqrt(((s*17)%41+.5)/41)
    x[:3]=b[i,:3]+[rad*cos(a),rad*sin(a),x[9]+s*.0024]
    q.append(x)
  self.q=q=np.array(q)
  self.d=np.zeros((1856,ar[2]));self.e=np.zeros(16)
  self.home=b[:,:3].copy()
  self.home[0,2]=.955
  self.groups=[q[:,7]==k for k in range(10)]
  self.k=q[:,7].astype(int)
  from .anatomy import Anatomy
  self.food=Anatomy(self)
  self.contact_Ns=np.zeros((len(q),2))
  self.relief=np.zeros((4,96,252))
  self.substeps=np.zeros((12,len(q),16))
  self.waves_active=set()
  self.tau=np.array([19,14,101,48,43,45,21,25,17,9])[self.k]*(q[:,10]/.012)**.13
  self.tick=self.seconds=self.gel=self.brown=self.flour=self.roux=self.gas=self.joules=0.
  self.lost=np.zeros(16)
  self.transfer=np.zeros(16)
  self.vapour=np.zeros(16)
  self.simmer=np.zeros(10)
  self.burn=0;self.coverT=21.;self.panT=21.;self.vapW=self.mixing=self.bubble=0.
  self.bowlT=np.full(5,21.); self.flow=0.;self.lifted=[];self.spill=0.
  self.phase='reset';self.n=0;self.blend=0
  self.temp_delta=np.zeros(5)
  self.film_turn=np.zeros(6)
  self.impacts=[]
  self.C=0
  for _ in range(190):self.step_mech(1)
  self.initial=self.total()
  self.zero_speed=np.linalg.norm(q[:,3:6],axis=1).max()
  self.origin=self.ledger()
  self.settled=self.b.copy()
  assert len(q)<512 and np.all(q[:,6]>=0)
 def ledger(self):
  b=self.b;q=self.q
  a=b[:,32:48].copy()
  contained=q[:,6]>=0
  np.add.at(a,(q[contained,6].astype(int),q[contained,21].astype(int)),q[contained,10])
  a[24:,8]+=b[24:,12]
  return a
 def total(self):
  return self.ledger().sum()+self.q[self.q[:,6]<0,10].sum()+self.d[:,6].sum()+self.vapour.sum()+self.spill
 def step_mech(self,settle=0):
  # During a transfer resolve local wakes at the incoming piece. Away from
  # entry use the displaced mean level for the settled bulk.
  b=self.b
  if self.waves_active or np.any(b[1:5,50]>0):
   from .flow import bowl_surface
   active=set()
   incoming=self.q[(self.q[:,6]<0)|(self.q[:,6]==5),:2]
   for i in range(1,5):
    if b[i,50]<1.e-7:continue
    if ((len(incoming) and np.any(np.sum((incoming-b[i,:2])**2,axis=1)<.10**2))
        or (b[19+i,14] and b[19+i,3]>.3)
        or any(idx==i and self.seconds-t<.4 for t,idx,_,_ in self.impacts)):
     self.relief[i-1]=bowl_surface(self,i,height_only=True)[0]-b[i,28]
     active.add(i)
   for i in self.waves_active-active:self.relief[i-1].fill(0)
   self.waves_active=active
  self.lib.advance(self.b,self.q,len(self.q),self.d,len(self.d),self.e,settle,
                   self.food.profile,self.food.starts,self.contact_Ns,self.relief,self.substeps)
  self.spill+=self.e[7]
  self.film_turn+=.05*self.b[:6,30]
  if self.e[0]>0:
   xy=self.e[14:16]/self.e[0]
   idx=int(np.argmin(np.linalg.norm(self.b[:5,:2]-xy,axis=1)))
   self.impacts.append((self.seconds,idx,xy-self.b[idx,:2],self.e[1]))
  if self.impacts and self.impacts[0][0]<self.seconds-1:
   self.impacts=[p for p in self.impacts if p[0]>self.seconds-1]
 def thermal(self):
  b=self.b;q=self.q;u=b[0];dt=.05
  active=q[:,6].astype(int)
  inpot=active==0
  on=(np.linalg.norm(u[:2]-[.243,.202])<.015 and u[2]<.974)
  covered=(np.linalg.norm(b[17,:2]-u[:2])<.02 and b[17,2]-u[2]<u[9]+.002)
  self.coverT+=(u[13]-self.coverT)*.003*covered+(21-self.coverT)*.00008
  b[17,13]=self.coverT
  # Proportional gas regulator, hot clad floor and bulk enthalpy.
  self.gas=min(1950,max(0,(self.burn-u[13])*165+max(0,self.burn-21)*4.9)) if on and self.burn else 0.
  self.joules+=self.gas*dt
  soup=u[34]>.1

  amt=u[32:48]
  cp=amt.sum()*3920+10
  UA=150 if soup else min(50,cp*1.4)
  conduction=UA*(self.panT-u[13])
  self.panT+=(.77*self.gas-1.46*(self.panT-21)-conduction)*dt/651
  H=(conduction-(.52 if covered else 1.45)*(u[13]-21))*dt
  if u[50]<1e-7:H=0
  contact=(active<=5)&(active>=0)
  ids=np.where(contact,active,0)
  medium=b[ids,13]
  rel=q[:,:3]-b[ids,:3]
  # shallow oil has a strong base gradient, stirred liquid a smaller one
  immersed=np.clip((b[ids,28]-rel[:,2]+q[:,9])/(2*q[:,9]),0,1)
  immersed=np.where((active>=1)&(active<=4),q[:,32],immersed)
  wet=np.where(contact,immersed,0)
  gradient=(self.panT-u[13])*np.exp(-np.maximum(rel[:,2]-q[:,9],0)*75)
  bottom=np.where(inpot,medium+gradient*.53,medium)
  ambient=np.where(contact,medium-(medium-21)*(.075 if soup else .09)*(1-wet),b[ids,13])
  env=np.where(contact,ambient,21.)
  f=np.where(contact,dt*(.55+.45*wet)/(.072*self.tau+1),dt/3400)
  A,B,C=q[:,12],q[:,23],q[:,13]
  ext1=(env-A)*f;ext2=(np.where(contact,bottom,21)-B)*f*1.55
  diff1=(A-C)*dt/self.tau;diff2=(B-C)*dt/self.tau
  A+=ext1-1.65*diff1;B+=ext2-1.65*diff2;C+=(diff1+diff2)*.55
  joule=(ext1+ext2)*q[:,10]*680
  transfer=np.bincount(ids,weights=joule*contact,minlength=6)
  H-=transfer[0]
  # first order setting, collagen, starch and interface weakening
  low=np.array([63,61,74,50,49,51,58,58,58,55])[self.k]
  rate=np.array([.011,.018,.0068,.025,.029,.026,.03,.03,.03,.01])[self.k]
  q[:,14]+=(1-q[:,14])*dt*rate*np.clip((C-low)/14,0,2)
  q[:,18]+=dt*(inpot&(u[13]>=89)&on&bool(self.burn))
  q[:,26]+=dt*(C>62)
  q[:,16]+=dt*(1-q[:,16])*np.maximum(C-78,0)*np.where((self.k>=6)&(self.k<=8),.000115,.000039)
  q[:,24]=1+np.where(self.k>=6,.42,-.65)*q[:,14]+q[:,16]*.7
  # liberated water and rendered fat retain source identity
  rate_loss=np.array([.24,.32,.01,.062,.072,.056,.028,.035,.026,0])[self.k]
  released=np.maximum(0,rate_loss*q[:,20]*q[:,14]-q[:,25])*dt*.06*inpot
  q[:,25]+=released;q[:,10]-=released;q[:,15]-=released*np.where(self.k==1,.29,1.)
  amt+=np.bincount(q[:,21].astype(int),weights=released,minlength=16)
  free=amt[:8].copy();free[1]=max(0,free[1]-.025);mobile=free.sum()
  self.bubble=min(1.,max(0.,(u[13]-91)*.118)) if soup else 0.
  boil=(max(0,u[13]-93)*.000009 if soup else max(0,u[13]-80)*.0000048)
  vapor=min(mobile*.002,dt*boil*(.16 if covered else 1))
  if mobile>1e-9:
   loss=free*(vapor/mobile);amt[:8]-=loss;self.vapour[:8]+=loss
  self.vapW=vapor*2256000/dt
  u[13]+=(H-vapor*2256000)/cp
  if u[41]>.0001:
   self.mixing+=dt*(abs(u[30])+.45*b[16,53])
   self.flour+=dt*min(1,max(0,(u[13]-85)/15))*(not soup)
   self.roux=1-math.exp(-self.flour/51)
   self.gel+=(1-self.gel)*dt*.036*np.clip((u[13]-62)/15,0,1)*min(1,self.mixing/3)*(mobile>.2)
  u[29]=(.0007+.032*self.gel*(amt[9]/max(mobile,.01)/.011)**1.35+.009*amt[6]/max(.055,mobile))/(1+.09*abs(u[30])) if soup else .039*math.exp(-.014*(u[13]-20))
  self.temp_delta[0]=self.panT-u[13]
  s=b[16]; inbroth=(np.linalg.norm(s[:2]-u[:2])<u[8] and s[2]<u[2]+u[28]+.005)
  s[13]+=dt*((u[13]-s[13])*.18 if inbroth else (21.-s[13])*.004)
  s[27]*=math.exp(-dt*.16)
  for i in range(1,6):
   bowl=b[i]
   if bowl[50]>.0001:
    wall=(bowl[13]-self.bowlT[min(i,4)])*(3.8 if i<5 else .22)
    bowl[13]-=(transfer[i]+dt*(wall+.45*(bowl[13]-21)))/max(45,bowl[50]*3940)
    if i<5:
     self.bowlT[i]+=dt*wall/328;self.temp_delta[i]=self.bowlT[i]-bowl[13]
     bowl[29]=.0008+.032*self.gel*(bowl[41]/max(.001,bowl[50])/.011)**1.35
  self.seconds+=dt
 def state(self):
  q=self.q;b=self.b
  return dict(tick=int(self.tick),material_s=self.seconds,phase=self.phase,case=self.case,net_kg=self.ledger().sum(1),pan_C=self.panT,bulk_C=b[:6,13].copy(),loads_N=b[:6,25].copy(),pressure_Pa=b[:6,51].copy(),level_mm=b[:6,28]*1000,mu_Pas=b[0,29],power_W=self.gas,gel=self.gel,roux=self.roux,flour_effective_s=self.flour,vapor_g=self.vapour.sum()*1000,air_g=q[q[:,6]<0,10].sum()*1000,spill_g=1000*self.spill,error_g=1000*(self.total()-self.initial),regions={name:dict(core_min_C=q[g,13].min(),top_C=q[g,12].mean(),base_C=q[g,23].mean(),set_min=q[g,14].min(),hot_max_s=q[g,18].max(),damage=q[g,16].mean(),loss_g=q[g,25].sum()*1000,at=np.bincount(q[g,6].astype(int)+1,minlength=29)) for name,g in zip(names,self.groups)})
 def update(self,mult=1):
  self.step_mech()
  for _ in range(mult):self.thermal()
  self.tick+=1
  if not np.isfinite(self.b).all() or not np.isfinite(self.q).all() or self.tick>96000:raise RuntimeError(self.phase)
