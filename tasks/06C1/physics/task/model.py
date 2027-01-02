"""06C1 coupled material solver. SI except explicit grams, Celsius and degrees."""
from pathlib import Path
import json, math, time
import numpy as np
from .kernels import free_step, guided
from functools import lru_cache
from scipy.ndimage import map_coordinates
from math import sin, cos, exp, pi, hypot
A=np.array
def js(o):
    return o.tolist() if isinstance(o,np.ndarray) else o.item() if isinstance(o,np.generic) else str(o)
def save(path,x):
    Path(path).write_text(json.dumps(x,default=js,separators=(",",":"),allow_nan=False))
PAN=A([.085,-1.392,1.006])
BOARD=A([-.47,-1.368,.954])
PL=A([[1.,-1.297,.942],[1.,-1.618,.942]])
T=22.
RI=range(18)
TH=[(-.59,-1.307),(-.47,-1.307),(-.35,-1.307)]
ON=(-.53,-1.438)
# 35 mm half bulb, measured allocation 86 g. Wedges have unequal cross-sections.
ORAD=.035
OW=.2*ORAD
edges=np.linspace(-ORAD,ORAD,11)
volumes=pi*.5*np.diff(ORAD**2*edges-edges**3/3)
OM=86*volumes/volumes.sum()
@lru_cache(None)
def texture(k,layer):
    return np.random.default_rng(3625+147*k+layer).normal(size=(128,128))
def noise(k,layer,x,y,dx,dy):
    return map_coordinates(texture(k,layer),np.broadcast_arrays(64+y/dy,64+x/dx),order=3,mode='reflect')
# Volume integrals of the continuous raw anatomical chart also determine thermal mass.
def tissue(k,x,y):
    # physical x,y from the centre. Edge taper and lobes leave the central deboning groove.
    u=x/.051
    v=y/.035
    q=x*87+y*38+k*1.7
    edge=np.maximum(0,1-np.abs(u)**2.8-np.abs(v)**2.15)
    seam=v+.21*np.sin(4*u+1.7*k)-.16
    # Muscle bundles change direction across the deboning groove. The random
    # field lives in parent coordinates so either side of a cut samples it alike.
    broad=noise(k,0,x,y,.016,.010)
    seam+=.063*noise(k,1,x,y,.009,.012)
    along=y-.16*x-.003*np.sin(78*x+1.8*k)+.0018*broad
    filament=noise(k,2,x,along,.0055,.00115)
    pockets=noise(k,3,x,y,.0045,.003)
    grain=.44*broad+.29*filament+.27*pockets+.12*noise(k,4,x,y,.0015,.001)
    fat=np.exp(-(seam/.079)**2)*np.clip(.54+.49*pockets,0,1)
    fat+=np.clip((.24*abs(v)+.12*abs(u)+.25*pockets+.19*broad-.45)*2.3,0,1)
    d=.032*(1+.074*np.cos(2*q)+.075*np.sin(5*v+k)+.048*broad+.05*grain)
    d*=1-.27*np.exp(-(seam/.145)**2)+.065*fat
    return edge**.47*d,grain,fat
def outline(k,x):
    return np.maximum(0,1-abs(x/.051)**2.8)**(1/2.15)*(1+.085*np.sin(111*x+k*2.54)+.057*np.sin(197*x+4.8*k))
def chart_mass():
    y,x=np.mgrid[-.035:.035:161j,-.051:.051:241j]
    y=y[:-1,:-1]+.035/160
    x=x[:-1,:-1]+.051/240
    v=[]
    for k in range(3):
        t=np.maximum(0,1-abs(x/.051)**2.8)**(1/2.15)
        h=tissue(k,x,y*t)[0]*outline(k,x)
        v.append(h.reshape(2,80,3,80).mean((1,3))*.034*.035*1040000)
    return np.array(v).reshape(3,6)
# Preserve the three incoming weights from the original allocation; locally
# redistribute their volume over the lobe, seam and edge thickness fields.
VOLUME_G=chart_mass()
HEIGHT=A([135.95454942830852,134.04684554276665,134.8193121018483])/VOLUME_G.sum(1)
CM=(VOLUME_G*HEIGHT[:,None]).ravel()
# name, grams per dispenser, footprint radius, initial Celsius, moisture fraction.
SPEC=[
 ('sunflower_oil',13.8,.029,22,0),('salt',.28,.021,22,0),('garlic_clove',4.8,.025,22,.61),
 ('ginger',7.5,.025,22,.79),('tikka_paste',24.75,.033,22,.6),('chopped_tomatoes',200,.055,22,.94),
 ('water',125,.043,22,1),('greek_yogurt',50,.04,6,.83),('ground_almond',25,.039,22,.05),
 ('coriander',3.6,.034,22,.89),('salt',.12,.021,22,0),('coriander',.7,.027,22,.89),('coriander',.7,.027,22,.89)]
Q=A([x[1] for x in SPEC])
W=A([x[4] for x in SPEC]+[.9,.75])
# order in sauce ledger = SPEC, onion, meat juice
def amounts(root):
    d=json.loads((root/'references/quantities.json').read_text())
    m={name:[sum(b[1] for b in SPEC if b[0]==name)] for name,*_ in SPEC}
    m.update(chicken_thigh=CM.reshape(3,6).sum(1),onion=[86.],lime_wedge=[12.4,13.1],cooked_basmati_rice=[150.,150.])
    lots={}
    for name,row in d['lots'].items():
        lots[name]=dict(unit=row['unit'],issued=row['quantity'],asset='task/model.py '+name,
            resolution='Integrated raw chart at 1040 kg/m3' if name=='chicken_thigh' else '15 ml per tbsp at 0.92 oil or 1.10 paste g/ml' if row['unit']=='tbsp' else 'Net allocation by portion excluding tare, count masses estimated from dimensions' ,body_masses_g=m[name],total_g=sum(m[name]))
    lots['onion'].update(slice_g=OM,volume_ml=volumes.sum()*1e6,density_kg_m3=.086/volumes.sum(),resolution='Half bulb with equal-width slices integrated by section')
    save(Path(__file__).resolve().parents[1]/'amounts.json',dict(id='06C1',lots=lots))
def layout():
    p=[[x+(c-1)*.034,y+(r-.5)*.035,BOARD[2]] for x,y in TH for r in range(2) for c in range(3)]
    p.extend([[ON[0]+(j-4.5)*OW,ON[1],BOARD[2]] for j in range(10)])
    # Open prep bowls, handled jug and spice dishes.
    p.extend([[x,y,.932] for x,y in [(-.62,-1.593),(-.54,-1.584),(-.465,-1.59),(-.39,-1.595),(-.30,-1.595),
      (-.598,-1.73),(-.469,-1.728),(-.353,-1.728),(-.245,-1.735),(-.211,-1.607),(-.274,-1.821),(-.555,-1.85),(-.451,-1.85)]])
    p.extend([[1.23,y,.944] for y in PL[:,1]])
    p.extend([[1.252,y-.131,.941] for y in PL[:,1]])
    p.extend([[-.28,-1.446,.954],[-.323,-1.178,.933],[-.797,-1.517,.932]])
    return A(p)
C=28
R=41
L=43
K=45
S=46
D=47
home=layout()
mass0=np.r_[CM,OM,Q+64,[150,150,12.4,13.1,182,69,161]]*.001
# Bounded velocity feedback. Targets are force references only.
def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3-2*t)
def ring(n,r,start):
    return A([[r*cos(start+2*pi*i/n),r*sin(start+2*pi*i/n)] for i in range(n)])
def footprint():
    xy=np.vstack([ring(12,.085,.17),ring(6,.043,-.19)])
    return xy+np.random.default_rng(601).uniform(-.002,.002,xy.shape)
MEAT=PAN+np.column_stack((footprint(),np.zeros(18)))
ONION=PAN+np.column_stack((np.vstack((ring(7,.073,.16),ring(3,.032,.66))),np.zeros(10)))
# Plate-local serving axes, also used by the grain and gravy contacts.
ANGLE=(-.69,.173)
def local(i,xy):
    a=ANGLE[i]
    return A(xy)@A([[cos(a),sin(a)],[-sin(a),cos(a)]])
def plate_xy(i):
    return PL[i,:2]+local(i,[.039,-.004] if not i else [.036,.006])
def rice_xy(i):
    return PL[i,:2]+local(i,[-.058,-.007] if not i else [-.06,-.002])
def lime_xy(i):
    return PL[i,:2]+local(i,[-.027,.087] if not i else [-.042,.09])
def service(i):
    # Independent, reproducible force targets. Reject the rim and reserve
    # space for the measured section widths of adjacent pieces and sides.
    rng=np.random.default_rng(60827+71*i)
    for _ in range(72):
        pts=[]
        for x,y in rng.uniform([-.009,-.079],[.088,.078],(620,2)):
            if hypot(x,y)>.089 or (x<.014 and ((x+.058)/.071)**2+((y+.004)/.088)**2<1):continue
            q=PL[i,:2]+local(i,[x,y])
            if np.linalg.norm(q-lime_xy(i))<.045:continue
            if all(hypot(*(q-p))>.0376 for p in pts):
                pts.append(q)
                if len(pts)==9:return np.column_stack([pts,np.full(9,PL[i,2])])
    raise ValueError('insufficient service area')
def crit(v,a):
    if not v: raise RuntimeError(a)
class Batch:
    def __init__(self,case='positive'):
        self.case=case
        self.p=home.copy()
        self.v=np.zeros_like(home)
        self.m=mass0.copy()
        self.bottom=home[:,2].copy()
        self.cut=np.zeros(18)
        self.turnrate=0.
        self.torque=0.
        self.angref=0.
        self.depth=np.zeros(18)
        self.knife=0.
        self.FIN=np.stack([service(0),service(1)])
        self.pan=self.sauce=T
        self.skin=np.full(18,6.)
        self.core=self.skin.copy()
        self.top=self.skin.copy()
        self.set=np.zeros(18)
        self.brown=self.set.copy()
        self.lost=self.set.copy()
        self.adhere=self.set.copy()
        self.toss=np.zeros(18)
        self.onT=T
        self.soft=self.gold=self.shear=self.ev=self.split=self.mix=self.flux=self.slide=0.
        self.gas=self.dial=self.delivered=self.air=self.elapsed=self.phys=0.
        self.stock=Q.copy()
        self.left=np.zeros(15)
        self.bound=np.zeros(15)
        self.vap=self.left.copy()
        self.plated=np.zeros((2,15))
        self.carried=np.zeros((2,15))
        self.portion=np.zeros(2)
        self.tp=np.full(2,T)
        self.grip=np.zeros(len(home),bool)
        self.f=np.zeros_like(home)
        self.work=np.zeros(len(home))
        self.peak=self.work.copy()
        self.normal=self.work.copy()
        self.drag=self.work.copy()
        self.timeHeld=self.work.copy()
        self.impulse=self.speed=self.cutload=self.flow=self.spat=0.
        self.drop=[]
        self.omega=np.zeros(11)
        self.tilt=np.zeros(11)
        self.tip_time=np.zeros(11)
        self.tip_tau=np.zeros(11)
        self.tip_work=np.zeros(11)
        self.lip=np.zeros((11,3))
        self.pours=[]
        self.unmixed_C=A([6.,22.,22.])
        self.herb=0.
        self.herb_hits=[]
        self.leaf_contact=np.zeros(3)
        self.leaf_support=self.leaf_flux=0.
        self.leaf_bed=None
        self.film_audit={}
        self.hot=np.zeros(18,dtype=bool)
        self.onion_tip=np.zeros(10)
        self.onions=False
        self.onion_loc=np.full(10,-1,int)  # -1 pan or board, -2 in transit, 0 or 1 plated
        self.onion_g=OM.copy()
        self.onion_bound=OM*.1
        self.onion_landed=np.zeros(2)
        self.transfer=None
        self.max_onion_error=0.
        self.ywhirl=0.
        self.onang=pi/2+np.random.default_rng(61).uniform(-2.4,2.4,10)
        self.rot=np.zeros(18)
        self.tRice=58.
        self.wet=0.
        self.almond=0.
        self.maxtouch=0.
        self.ion=0
        self.doseAt=np.zeros((13,2))
        self.lastfold=0
        self.transitions=[]
        self.stepno=0
        self.regions=np.zeros(18)
        self.envelope=0.
        self.released=0
        self.panLoad=0.
        from .service import Service
        self.serve=Service()
        from .supports import Supports
        self.support=Supports()
    def weigh_onion(self):
        if self.onions:
            here=self.onion_loc==-1
            if here.any():
                w=OM[here]/OM[here].sum()
                self.onion_g[here]=w*self.left[13]
                self.onion_bound[here]=w*self.bound[13]
            self.m[18:28]=self.onion_g*.001
            self.max_onion_error=max(self.max_onion_error,abs(self.onion_g.sum()+self.vap[13]-OM.sum()))
    def onion_contact(self):
        if self.transfer is None:return
        pieces=slice(9*self.transfer,9*self.transfer+9)
        self.hot[pieces]&=self.p[pieces,2]<=PAN[2]+self.level()
        ids=np.arange(5)+5*self.transfer
        for j in ids:
            i=j+18
            if self.onion_loc[j]==-1 and self.p[i,2]>PAN[2]+self.level() and self.grip[i]:
                self.left[13]=max(0.,self.left[13]-self.onion_g[j])
                self.bound[13]=max(0.,self.bound[13]-self.onion_bound[j])
                self.onion_loc[j]=-2
            if self.onion_loc[j]==-2 and not self.grip[i] and self.normal[i]>0 and np.linalg.norm(self.p[i,:2]-PL[self.transfer,:2])<.10:
                self.onion_loc[j]=self.transfer
                if self.onion_landed[self.transfer]==0:self.tp[self.transfer]=self.onT
                self.plated[self.transfer,13]+=self.onion_g[j]
                self.onion_landed[self.transfer]+=self.onion_g[j]
    def input(self,i,g,target):
        crit(target<0,"stock input requires pan contact")
        cap=max(.1,self.left.sum())*3.65
        self.sauce+=(SPEC[i][3]-self.sauce)*g*3.65/(cap+3.65*g)
        self.left[i]+=g
        self.bound[i]+=g*(1-W[i])
        if 7<=i<=9:
            old=self.streak_g()[i-7]
            self.unmixed_C[i-7]+=(SPEC[i][3]-self.unmixed_C[i-7])*g/(old+g)
        if i==9:self.herb+=g
        if i==7:self.wet+=g
        if i==8:self.almond+=g
    def streak_g(self):
        return np.minimum([self.wet,self.almond,self.herb],self.left[7:10])
    def thermal(self,dt,ratio=1):
        # Effective pan capacity from the assigned vessel. Sauce is a stirred control volume;
        # 3 heat cells and one moisture reservoir per meat portion.
        hot=self.hot
        for _ in range(ratio):
            h=dt
            p=self.pan
            q=self.sauce
            mass=self.left.sum()
            water=self.left@W
            liquid=min(1.,(self.left[5]+self.left[6])/115)
            rate=self.dial*1810
            self.delivered+=h*rate
            leak=1.36*(p-T)
            self.air+=h*leak
            heat=0
            self.ev=0.
            if mass>0:
                heat=(p-q)*min(36,2.1+mass*.092+liquid*8)
                q+=h*(heat-(.14+liquid*.44)*(q-T))/(max(8,mass)*3.65)
                self.air+=h*(.14+liquid*.44)*(self.sauce-T)
            if hot.any():
                g=(CM-self.lost)*3.45
                scale=(CM/CM.mean())**.66
                a,b,c=self.skin,self.core,self.top
                # Contact film to lower surface, conduction towards centre then free surface.
                ha=(p-a)*(.30-.22*liquid)*scale*hot
                cond=(a-b)*.159*scale
                cond2=(b-c)*.128*scale
                sauceA=(q-a)*(.032+.50*liquid)*scale*hot
                sauceC=(q-c)*(.034+.72*liquid)*scale*hot
                env=(T-c)*(.008+.006*(~hot))*scale
                self.air-=h*env.sum()
                heat+=ha.sum()
                if mass>1:q-=h*(sauceA+sauceC).sum()/(mass*3.65)
                a+=h*(ha+sauceA-cond)/(g*.235)
                b+=h*(cond-cond2)/(g*.52)
                c+=h*(cond2+sauceC+env)/(g*.245)
                self.set+=h*(1-self.set)*np.maximum(b-53,0)*.00039
                self.brown+=h*(1-self.brown)*np.maximum(a-114,0)*.00032*(1-liquid)
                move=np.minimum((CM*.20-self.lost).clip(min=0), np.maximum(.27*a+.73*b-46,0)*h*.000016*CM)*hot
                self.lost+=move
                juices=move.sum()
                if juices:
                    q+=((move@a)-q*juices)/(mass+juices)
                    self.left[14]+=juices
                    self.bound[14]+=juices*.25
                # Contact residence and shear control coating before any dilution.
                coverage=min(1,self.left[4]/15)
                self.adhere+=h*(1-self.adhere)*hot*coverage*(.023+1.65*self.slide+liquid*.052)
            else:
                self.core+=h*(self.skin-self.core)*.003
                self.skin+=h*((T-self.skin)*.0017+(self.core-self.skin)*.003)
                self.top+=h*((T-self.top)*.0018+(self.core-self.top)*.003)
            self.pan+=h*(rate-leak-heat)/(935*.458)
            if water>1:
                # Saturation shifts with available unbound moisture.
                pool=(self.left*np.maximum(0,W-.32))
                pool=np.minimum(pool,np.maximum(0,self.left-self.bound)*.82)
                free=pool.sum()
                sat=99.4+max(0,1-free/43)**2*38
                excess=max(0,q-sat)*mass*3.65
                evap=min(.000003*h*free*max(0,q-64)+excess/2257,free*.006*h)
                if evap>0:
                    take=evap*pool/free
                    self.left-=take
                    self.vap+=take
                    q-=evap*2257/(mass*3.65)
                self.ev=evap/h
            self.sauce=q
            if self.left[13]>0:
                self.onT+=h*(q-self.onT)*.17
                self.soft+=h*(1-self.soft)*max(0,self.onT-63)*.00024
                self.gold+=h*(1-self.gold)*self.soft*max(0,self.onT-103)*.00032*(1-liquid)
            if self.left[7]>.01:
                self.split+=h*(1-self.split)*max(0,q-93)*.002
                self.wet*=exp(-h*(self.slide*1.65+.003))
                self.almond*=exp(-h*(self.slide*1.65+.002))
                self.herb*=exp(-h*(self.slide*1.58+.009))
                # Equal effective cp = 3.65 J/(g K), as in input(). The bulk
                # includes the streaks. Their heat gain is debited from the
                # remaining bath by the enthalpy partition in sauce_mesh().
                from .finish import exchange
                exchange(self,h)
                self.ywhirl+=self.slide*h*3.8
                self.mix=1-self.wet/max(.001,self.wet+self.left[7]*(1-self.wet/50))
            self.elapsed+=dt
        self.tRice+=(T-self.tRice)*dt*.00047
        self.tp+=(T-self.tp)*dt*.00095
    def balance(self):
        return float(CM.sum()+86+Q.sum()-(self.left.sum()+self.onion_g[self.onion_loc==-2].sum()+self.serve.flying_g()+self.stock.sum()+sum(d[3] for d in self.drop)+self.vap.sum()+self.plated.sum()+self.carried.sum()+(CM-self.lost).sum()+86*(not self.onions)))
    def step(self,ids,target,cut=None,nozzle=None,native=None,extra=1,ratio=1):
        self.stepno+=1
        self.serve.start_tick()
        self.support.reset()
        dt=.05
        self.grip[:]=False
        self.grip[ids]=True
        self.impulse=self.flow=self.cutload=self.slide=self.speed=self.spat=0.
        if native:self.dial=native(self.gas)
        else:self.dial+=(self.gas-self.dial)*.65
        if self.case=='cold' and self.hot.any():self.dial=0.
        from .pouring import advance_cup
        cup=ids[0]-C if len(ids)==1 and C<=ids[0]<C+11 else None
        self.tip_tau.fill(0.)
        # 240 Hz semi-implicit Newton steps, anchored contacts with inelastic normal impulse.
        if cup==9 and nozzle is not None:
            from .finish import bed
            self.leaf_bed=bed(self)[0]
        # No reduction of dt or substeps. A falling, supported or resting lot
        # without active callbacks can stay in the native loop for all 12.
        free=(not len(ids) and cut is None and nozzle is None and not self.drop
              and not self.serve.active and self.transfer is None
              # With no grip, tangential friction can only reduce the speed
              # until the spoon enters the wet contact cylinder. Bound the
              # entire swept interval, including denormal residual velocities.
              and hypot(*(self.p[S,:2]-PAN[:2]))-dt*hypot(*self.v[S,:2])>math.sqrt(.0115)+1.e-12
              and (not self.onions or np.max(np.abs(self.v[:28,:2]))<=.0001))
        if free:free_step(self)
        accelerated=self.onions and cut is None and not free
        callbacks=(cup is not None or nozzle is not None or bool(self.drop)
                   or self.transfer is not None or self.serve.active)
        # Once service has ended the counter has no feedback to the solids.
        # Bound the entire horizontal sweep using the ladle's acceleration
        # limit. Any possible contact keeps the original coupled callbacks.
        dry=None
        if (accelerated and self.serve.active and self.transfer is None and not self.hot.any()
            and cup is None and nozzle is None and not self.drop and not self.serve.flying
            and self.serve.command=='idle' and self.serve.valve==self.serve.pressure==0
            and self.m[D]==.161 and not self.carried.any() and not self.stock.any()
            and hypot(*(self.p[D,:2]-PAN[:2])) > .061+dt*(hypot(*self.v[D,:2])+dt*32)+1.e-12):
            dry=np.empty((12,len(self.m),4))
            callbacks=False
        substeps=guided(self,ids,target,PAN,S,K,callbacks,dry) if accelerated else range(0 if free else 12)
        for sub in substeps:
            h=1/240
            if not accelerated:
                p=self.p
                self.torque=float(np.clip(.37*(self.angref-self.knife)-.017*self.turnrate,-.18,.18))
                self.turnrate+=h*self.torque/.00026
                self.knife+=h*self.turnrate
                v=self.v
                f=self.f
                f[:]=0.
                if len(ids):
                    d=target-p[ids]
                    accel=1900*d-78*v[ids]
                    accel[:,2]+=9.81
                    acc=np.sqrt((accel*accel).sum(axis=1))
                    limits=np.where(ids==K,150.,np.where(ids==S,57.,32.))
                    f[ids]=accel*self.m[ids,None]*np.minimum(1.,limits/np.maximum(.001,acc))[:,None]
                    self.timeHeld[ids]+=h
                    self.speed=max(self.speed,np.linalg.norm(v[ids],axis=1).max())
                    self.spat=p[ids[0],0]
                self.peak=np.maximum(self.peak,np.sqrt((f*f).sum(1)))
                self.work+=h*(f*v).sum(1)
                v+=h*f/self.m[:,None]
                v[:,2]-=h*9.81
                if cut is not None:
                    j,xy,axis,height=cut
                    offset=abs(p[K,axis]-xy[axis])
                    z=p[K,2]-BOARD[2]
                    if abs(sin(self.knife-(pi/2 if axis else 0)))<.018 and offset<.0016 and z<=height and self.depth[j]<height and v[K,2]<0:
                        load=(3.4 if j<9 else 6.8+1.2*cos(j))*(1+.18*sin(520*z))
                        self.cutload=max(self.cutload,load)
                        v[K,2]=min(0.,v[K,2]+h*load/self.m[K])
                        ds=min(-v[K,2]*h,max(0.,height-self.depth[j]))
                        self.cut[j]+=load*ds
                        self.depth[j]=max(self.depth[j],height-max(0,z+h*v[K,2]))
                # Wet friction against the spoon, plus displacement and reaction at meat edges.
                sr=p[S]-PAN
                if sr[2]<.036 and sr[0]**2+sr[1]**2<.0115 and self.left.sum()>0:
                    vel=v[S,:2]
                    force=-vel*(.62+min(1,self.left.sum()/250))
                    self.slide+=hypot(*vel)/12
                    self.shear+=h*hypot(*force)*hypot(*vel)
                    self.spat=p[S,0]
                    if self.hot.any():
                        vec=p[:18,:2]-p[S,:2]
                        r=np.maximum(.00001,np.sqrt((vec*vec).sum(1)))
                        u=vec/r[:,None]
                        w=np.maximum(.035-r,0)*self.hot
                        push=u*(180*w)[:,None]
                        v[:18,:2]+=h*push/self.m[:18,None]
                        force-=push.sum(0)
                        self.toss+=w*h
                    if self.onions:
                        dr=p[18:28,:2]-p[S,:2]
                        w=np.maximum(0,1-(dr*dr).sum(1)/.005)[:,None]
                        v[18:28,:2]+=h*w*(vel-v[18:28,:2])*28
                        self.onang+=w[:,0]*h*10*hypot(*vel)
                    self.drag[S]=hypot(*force)
                    v[S,:2]+=h*force/self.m[S]
                p+=h*v
                hit=p[:,2]<=self.bottom
                impulse=np.maximum(0,-v[:,2])*self.m*hit
                self.normal=impulse/h
                self.impulse+=np.maximum(0,impulse-self.m*9.81*h).sum()
                p[hit,2]=self.bottom[hit]
                v[hit,2]=np.maximum(0,v[hit,2])
                v[hit,:2]*=np.where(self.grip[hit],.86,.73)[:,None]
                if self.onions and (self.slide>0 or np.max(np.abs(v[:28,:2]))>.0001):
                    self.confine()
            self.onion_contact()
            if self.serve.active:self.serve.substep(self,h,sub)
            if self.serve.active:self.support.step(self,h)
            if cup is not None:
                advance_cup(self,cup,h,nozzle,sub)
            if nozzle is not None and nozzle[1]>=0:
                i,pl,duration=nozzle
                self.serve.release_herb(self,i,pl,sub,duration)
            for dr in self.drop.copy():
                a,b,i,g,pl,seed=dr
                b[2]-=9.81*h
                a+=b*h
                level=PAN[2]+self.level()
                if i==9 and self.leaf_bed is not None:
                    from .finish import at
                    level=PAN[2]+at(self.leaf_bed,*(a[:2]-PAN[:2]))
                if a[2]<=level:
                    if i==9:self.herb_hits.append([*(a[:2]-PAN[:2]),g,seed])
                    crit(hypot(*(a[:2]-(PAN if pl<0 else PL[pl])[:2]))<.112,'spill')
                    self.doseAt[i]+=(a[:2]-self.doseAt[i])*g/(self.left[i]+g)
                    self.input(i,g,pl)
                    self.impulse+=abs(b[2])*g*.001
                    self.drop.pop(next(k for k,r in enumerate(self.drop) if r is dr))
        if dry is not None:self.support.dry_steps(self,dry)
        self.phys+=dt
        self.onion_tip=np.maximum(self.onion_tip,np.clip((self.p[18:28,2]-.955)/.135,0,1))
        self.m[C:R]=(64+self.stock)*.001
        self.m[:18]=(CM-self.lost)*.001
        for j in range(extra):self.thermal(dt,ratio)
        self.weigh_onion()
        if self.serve.active:self.serve.finish_tick(self,dt)
        self.panLoad=self.left.sum()+((CM-self.lost)*self.hot).sum()
    def level(self):
        return self.left.sum()*.000001/max(.019,.040-.00073*self.hot.sum())
    def confine(self):
        # Unilateral floor-plane discs for mobile lobes, radial pan wall.
        for sl,rad in [(slice(0,18),.095),(slice(18,28),.085)]:
            d=self.p[sl,:2]-PAN[:2]
            r=np.sqrt((d*d).sum(1))
            active=(r>rad)&(r<.117)&(self.p[sl,2]<1.041)&~self.grip[sl]
            if active.any():
                u=d[active]/r[active,None]
                self.p[sl,:2][active]-=(r[active]-rad)[:,None]*u
                vel=self.v[sl,:2][active]
                self.v[sl,:2][active]-=np.maximum(0,(u*vel).sum(1))[:,None]*u
        a,b=np.triu_indices(18,1)
        d=self.p[a,:2]-self.p[b,:2]
        r=np.sqrt((d*d).sum(1))
        keep=(r<.038)&(r>.0001)&self.hot[a]&self.hot[b]
        self.project(zip(a[keep],b[keep]))
    def project(self,pairs):
        for i,j in pairs:
            d=self.p[i,:2]-self.p[j,:2]
            r=hypot(*d)
            gap=.038-.0008*(self.set[i]+self.set[j])-r
            if gap>0:
                n=d/max(.0001,r)
                self.p[i,:2]+=.5*n*gap
                self.p[j,:2]-=.5*n*gap
                self.maxtouch=max(self.maxtouch,gap)
                dv=min(0,(self.v[i,:2]-self.v[j,:2])@n)
                self.v[i,:2]-=.5*n*dv
                self.v[j,:2]+=.5*n*dv
                self.rot[i]+=11*gap
                self.rot[j]-=7*gap
    def obs(self):
        return dict(step=self.stepno,simulation_s=self.phys,material_s=self.elapsed,dial=self.dial,pan_C=self.pan,
          pan_load_g=self.panLoad,onion_slice_g=self.onion_g.copy(),onion_locations=self.onion_loc.copy(),
          onion_unexplained_g=self.max_onion_error,service=self.serve.status(self),support=self.support.state(),liquid_C=self.sauce,onion_C=self.onT,soft=self.soft,gold=self.gold,
          surface_C=self.skin.copy(),upper_C=self.top.copy(),core_C=self.core.copy(),brown=self.brown.copy(),set=self.set.copy(),
          adhesion=self.adhere.copy(),juice_g=self.lost.copy(),stir_J=self.shear,unfolded_g=self.wet,split=self.split,almond_g=self.almond,
          pan_g=self.left.copy(),stock_g=self.stock.copy(),vapor_g=self.vap.copy(),plates_g=self.plated.copy(),
          cut_J=self.cut.copy(),depth_m=self.depth.copy(),mass_error_g=self.balance(),burner_J=self.delivered,loss_J=self.air,
          peak_N=self.peak.copy(),work_J=self.work.copy(),time_held_s=self.timeHeld.copy(),positions=self.p.copy(),
          speed_max=np.linalg.norm(self.v,axis=1).max(),free=not self.grip.any(),max_constraint_projection_m=self.maxtouch)
