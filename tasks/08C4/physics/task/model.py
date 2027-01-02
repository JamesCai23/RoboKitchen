from pathlib import Path
import ctypes as ct, numpy as np, json,math,subprocess,time,os
ROOT=Path(os.environ.get("EN26_TRIAL_ROOT",Path(__file__).resolve().parents[3])).resolve()
TASK=Path(__file__).resolve().parent
names='wok service basket saucepan kettle pork vegetables aromatics bowl measure first_soy soy chilli water oil turner'.split()
W,D,B,P,K,M,V,A,S,U,Y,R,C,H,O,T=range(16)
foods='pork egg mangetout babycorn beansprout carrot redpepper ginger garlic'.split()
fields='x y z vx vy vz theta omega R H flat tare boil powder soy chilli dilute oil temp blend paste load support work Fx Fy Fz torque grip contact flow cos sin'.split()
nf='x y z vx vy vz r0 m0 kind id in surface core absorbed lost brown set oil coat touch pressure lift joule wet r'.split()
mf='steam runoff heatJ boilJ shear fractures impact scrape sizzle pour absorbed gel soak hot toss high err drained spilt wok_in hit stirred steamP steamV steamK steamN steamSauce clumps dist filmC immersion tipforce'.split()
assert (len(fields),len(nf),len(mf))==(33,25,32)
def convert(obj):
 if isinstance(obj,np.ndarray):return obj.tolist()
 if isinstance(obj,Path):return str(obj)
 return obj.item()
def js(obj):return json.dumps(obj,default=convert,allow_nan=False)
def ptr(a):return a.ctypes.data_as(ct.c_void_p)
def native_lib():
 lib=TASK/'cook.so';src=TASK/'cook.cpp'
 if not lib.exists() or max(f.stat().st_mtime for f in (src,TASK/'skin.cpp',TASK/'contacts.hpp'))>lib.stat().st_mtime:
  subprocess.run(['c++','-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-math-errno','-fPIC','-shared',str(src),'-o',str(lib)],env=dict(os.environ,TMPDIR=str(TASK)),check=True,timeout=60)
 return ct.CDLL(str(lib))
def build():
 rng=np.random.default_rng(2244)
 # internal bottom heights, cavity radii and profiles, tare kg
 setup=[
 (-.235,.179,.967,.198,.095,.088,1.12),(-.770,.197,.924,.193,.081,.126,.87),
 (.235,.179,.976,.123,.118,.100,.295),(.235,.179,.968,.137,.123,.115,.815),
 (.565,.324,.924,.094,.152,.079,.71),(-1.075,.158,.922,.096,.068,.073,.32),
 (.702,.136,.922,.122,.077,.093,.355),(-1.074,.327,.921,.051,.035,.036,.102),
 (.94,.190,.921,.068,.058,.032,.156),(.866,.114,.918,.021,.013,.012,.036),
 (.958,.066,.919,.033,.036,.022,.072),(1.052,.071,.919,.039,.039,.031,.075),
 (1.087,.191,.92,.042,.049,.032,.085),(1.077,.324,.92,.039,.038,.026,.075),
 (.950,.335,.92,.041,.040,.029,.079),(-.521,.330,.918,.037,.036,.025,.149)]
 b=np.zeros((16,len(fields)));b[:,:3]=np.array(setup)[:,:3];b[:,8:12]=np.array(setup)[:,3:];b[:,18]=22;b[:,31]=1
 for j,q,g in [(K,0,1200),(U,1,5.4),(Y,2,17.4),(R,2,52.2),(C,3,72),(H,4,30),(O,5,41.4)]:b[j,12+q]=g
 pieces=[];ids=0
 def make(k,owner,path,r,m,t):
  nonlocal ids
  ids+=1
  for xyz in path:
   pieces.append([*(b[owner,:3]+xyz),0,0,0,r,m/len(path),k,ids,owner,t,t]+[0.]*11+[r])
 # Small raw clumps, with weak interfaces between adjacent diced granules.
 for iz in range(3):
  for iy in range(-4,5):
   path=[]
   for ix in range(-4,5):
    x=ix*.017+(.003 if iy%2 else -.003);y=iy*.017
    if math.hypot(x,y)>.073:continue
    path.append(np.array([x,y,.009+.0175*iz])+rng.uniform(-.0009,.0009,3))
    if len(path)==4:make(0,M,path,rng.uniform(.00755,.0084),len(path),6);path=[]
   if path:make(0,M,path,.0079,len(path),6)
 # Retain the mass and phase of each of the 18 dry nests. Resolve each
 # cross section as three separate 5-strand chains in triangular packing.
 # The two outer courses contain shorter folded lengths with staggered ends.
 pasta=np.random.default_rng(4608)
 for layer in range(6):
  for row in range(3):
   radius=.046+.0205*row;count=int(2*np.pi*radius/.0158)
   origin=rng.uniform(0,6)
   for dr,dz in ((-.00445,.00255),(.00445,.00255),(0.,-.00515)):
    rad=radius+dr
    steps=round((2*np.pi*rad-.015)/.0097)
    a=np.arange(steps)*(.0097/rad)+origin+pasta.uniform(-2.8,2.8)
    r=rad+.00115*np.sin(4*a+layer)
    path=np.stack([r*np.cos(a),r*np.sin(a),.0107+.0165*layer+dz+.00068*np.cos(3*a)],1)
    cuts=[int(steps*pasta.uniform(.39,.61))] if row and pasta.random()<.84 else []
    for chain in np.split(path,cuts):
     make(1,B,chain,.00373,count/3*len(chain)/steps,22)
 # pre-cut stir-fry mix. Arc length, curvature, section and mass differ by tissue.
 for layer in range(5):
  for y0 in np.linspace(-.075,.075,11):
   for side in [-1,1]:
    if abs(y0)>.066 and side==1:continue
    k=rng.choice([2,3,4,5,6],p=[.18,.115,.30,.21,.195])
    rad=[0,0,.0064,.0069,.0034,.0046,.0057][k]*rng.uniform(.89,1.03)
    L=rng.uniform(.03,.059) if abs(y0)<.065 else .028
    t=np.linspace(-.5,.5,max(4,int(L/(1.6*rad))+1));q=rng.uniform(-.13,.13)
    x0=side*(.037 if abs(y0)<.065 else .018)
    arc=rng.uniform(.018,.047) if k==6 else rng.uniform(-.018,.018)
    path=np.stack([x0+t*L,y0+t*L*q+arc*(t*t-.1),.008+layer*.0141+t*.002],1)
    make(k,V,path,rad,1e6*L*rad**2*[0,0,1.65,2.95,1.2,1.85,2.14][k],12)
 for i in range(45):
  x=(i%7-3)*.009;y=(i//7-3)*.009
  make(7 if i%2==0 else 8,A,[[x,y,.009+.007*rng.random()]],rng.uniform(.0034,.00455),1,14)
 n=np.asarray(pieces,float);assert n.shape[1]==25 and len(n)<4096
 for mask,total in [(n[:,8]==0,350),(n[:,8]==1,350),(n[:,10]==V,320),(n[:,8]==7,15)]:
  n[mask,7]*=total/n[mask,7].sum()
 for group,total in zip(np.array_split(np.flatnonzero(n[:,8]==8),3),[4.2,4.5,3.9]):n[group,7]=total/len(group)
 return b,n
def allocate(b,n):
 amounts=json.loads((ROOT.parent/'references/quantities.json').read_text())['lots'];entries={}
 masses=[[n[n[:,9]==i,7].sum() for i in np.unique(n[n[:,10]==j,9])] for j in (M,B,V)]
 masses.extend([[1200],[30],[41.4],[15],[4.2,4.5,3.9],[17.4,52.2],[5.4],[72]])
 values=['diced raw bonded granules','18 dry nests, 3 independent courses per nest, 5 filaments per course','five cut tissues, normalized net mix','1.00 g/ml','2 x 15 ml','45 ml at 0.92 g/ml','grated, measured net','3 cloves minced, split 8/7/7 fragments','15 + 45 ml at 1.16 g/ml','10 ml level measure at 0.54 g/ml','60 ml at 1.20 g/ml']
 for (key,l),mass,s in zip(amounts.items(),masses,values):
  entries[key]=dict(unit=l['unit'],issued=l['quantity'],asset='task/model.py:build/'+key,resolution=s,body_masses_g=mass,total_g=sum(mass))
 (TASK/'amounts.json').write_text(js(dict(id='08C4',lots=entries)))
class Kitchen:
 def __init__(self,case,clock):
  self.case=case;self.scale=clock;self.lib=native_lib();self.b,self.n=build();self.m=np.zeros(len(mf))
  self.initb=self.b.copy();self.initn=self.n.copy();self.total=self.n[:,7].sum()+self.b[:,12:18].sum()
  self.base=self.b[:,2].copy();self.go=np.zeros((16,5));self.go[:,:3]=self.b[:,:3];self.at=self.go.copy()
  self.lib.create(ptr(self.b),ptr(self.n),ptr(self.m),len(self.n),['good','wet','dry'].index(case))
  self.plate=np.zeros((5,101,101))
  self.contacts=np.zeros((len(self.n),7))
  self.balance=np.zeros(3);self.supported=np.zeros(len(self.n),np.uint8)
  self.lib.ceramic(ptr(self.plate),ptr(self.contacts),ptr(self.balance))
  self.integration=1;self.tick=0;self.recipe=0;self.stages=[];self.last=None;self.backend=None
  for _ in range(24):self.step(0,0,1,True,0)
  # Prepared static equilibrium is the initial condition. Only the mechanical settling pass runs before t0.
  self.n[:,3:6]=0;self.m[:]=0;self.m[29]=22;self.b[:,23]=0
  from strand import Filaments
  self.strands=Filaments(self)
  self.sound=np.zeros(12)
  self.static=sum(1<<j for j in [M,B,V,A]);self.film=np.zeros(12)
 def step(self,gas,boiler,x,init,freeze):
  self.lib.step(ptr(self.go),ptr(self.base),ct.c_double(gas),ct.c_double(boiler),x,int(init),freeze)
  if init:return
  self.lib.events(ptr(self.sound));self.lib.plate_mask(ptr(self.supported))
  if not self.backend:self.strands.step(self)
  self.integration=x
  self.tick+=1;self.recipe+=x*.05
  if self.backend:self.backend.advance(self,gas)
 def flow(self):
  d=np.empty((self.lib.readflow(None,ptr(self.film)),17));self.lib.readflow(ptr(d),ptr(self.film));return d
 def plate_obs(self):
  q,air,stored=self.balance
  c=self.contacts
  return dict(contact_J=q,ambient_J=air,stored_J=stored,residual_J=q-air-stored,
              tick_J=c[:,4].sum(),drag_J=c[:,5].sum(),normal_Ns=c[:,1].sum(),
              touching=np.count_nonzero(c[:,0]),heated_cells=np.count_nonzero(self.plate[4]),
              hottest_C=self.plate[0].max(),mean_C=self.b[D,18])
 def obs(self,detail=False):
  b,n,m=self.b,self.n,self.m;d=self.flow();stats=dict(zip(mf,m))
  masses=n[:,7]+n[:,13]-n[:,14]+n[:,17]+n[:,18]
  allmass=masses.sum()+b[:,12:18].sum()+d[:,16].sum()+self.film[6:].sum()+m[0]
  data=dict(tick=self.tick,recipe_s=self.recipe,metrics=stats,error_g=allmass-self.total,free_g=b[:,12:18],support_N=b[:,22],loads_g=b[:,21],temps=b[:,18],paste=b[S,20],mixed=b[S,19],film=self.film.copy(),drops=len(d))
  for j,k in enumerate(foods):
   a=n[n[:,8]==j];data[k]=[a[:,11].mean(),a[:,12].min(),a[:,12].mean(),a[:,15].mean(),a[:,16].mean(),a[:,18].sum(),a[:,21].max()]
  data['location']={str(int(j)):int((n[:,10]==j).sum()) for j in np.unique(n[:,10])}
  data['plate']=self.plate_obs()
  if detail:
   t=np.zeros(6);data['bonds']=self.lib.inspect(ptr(t));data['contact']=t
   data['by_location_g']={str(int(q)):[masses[(n[:,10]==q)&(n[:,8]==k)].sum() for k in range(9)] for q in np.unique(n[:,10])}
  return data
 def restore(self,path):
  with np.load(path) as d:
   for name,target in [('nodes',self.n),('vessels',self.b),('plate',self.plate),('strands',self.strands.p),('balance',self.balance),('film',self.film),('stats',self.m),('contacts',self.contacts),('supported',self.supported),('controls',self.go)]:target[:]=d[name]
   self.tick=int(d['timing'][0]);self.recipe=float(d['timing'][1]);self.static=int(d['static'])
   aux=d['aux'];self.lib.restore(ptr(aux),1)
   assert (self.n[:,10]==D).all() and abs(self.obs()['error_g'])<.001
 def snapshot(self,name):
  if self.backend:self.backend.sync()
  links=np.array([self.tick,self.recipe])
  aux=np.zeros(3*len(self.n)+40)
  self.lib.restore(ptr(aux),0)
  np.savez(self.directory/(name+'.npz'),nodes=self.n,vessels=self.b,stats=self.m,film=self.film,strands=self.strands.p,parents=self.strands.index,plate=self.plate,contacts=self.contacts,balance=self.balance,supported=self.supported,timing=links,aux=aux,controls=self.go,static=self.static)
