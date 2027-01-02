"""01C2 coupled tool, finite volume thermal and batch transport solver."""
import math,time,json,copy
from collections import defaultdict
import numpy as np
from .lots import *
from .contact import Service,surface
from .discharge import pan_disks
A=np.array
up=A([0.,0.,1.])
def unit(x):return min(1.,max(0.,x))
def normal(x):return float(np.sqrt(x@x))
def dump(data):return json.dumps(data,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),allow_nan=False)
def site(k):return A(sites[k][:3])
def mix(dst,src):
 for k,v in src.items():dst[k]=dst.get(k,0.)+v
def take(src,keys,ratio=1):
 part={k:src[k]*ratio for k in keys if src.get(k,0)>1e-9}
 for k,v in part.items():src[k]-=v
 return part

class Batch(Service):
 def __init__(self,driver=None,miss='',verify=True,observe=None):
    self.driver=driver
    self.miss=miss
    self.verify=verify
    self.observe=observe
    self.box={k:{} for k in sites}
    self.box.update(cup={},vapour={},loss={})
    for k in mass:
        if k in ('green_paste','coconut_milk'):continue
        dest=('spices' if k in seeds else 'soaked' if k in aroma[:2] else 'coriander' if k in ['coriander_leaf','coriander_stalk'] else
              'veg' if k in solid[1:3] else 'garnish' if k in trim and k!='spring_onion' else 'onion' if k in ['spring_onion','onion_ice_water'] else
              dict(chicken_stock='stock',cooked_rice='rice').get(k,k))
        self.box[dest][k]=mass[k]
    for k in ('can0','can1'):self.box[k]=dict(cream=160.,serum=240.)
    self.T={k:21. for k in self.box}
    self.T.update(chicken=5.,onion=2.,rice=69.)
    self.p=A(park);self.v=np.zeros(3);self.F=np.zeros(3)
    self.angle=self.omega=self.torque=0.
    self.attached='';self.tool='';self.destination='';self.flying=[];self.log=[];self.segments=[]
    self.t=self.tick=self.work=self.rotwork=self.jolt=self.flow=self.maxF=self.maxErr=self.maxTorque=0.
    self.tick=0
    self.lids=dict(mill=0.,jar=0.,can0=1.,can1=1.)
    self.spindle=self.phase=self.energy=self.motor=self.scraped=self.scrapeWork=self.grind=0.
    self.wall=0.;self.seedHeat=21.;self.toastHeat=21.;self.fragrant=self.toastW=self.power=0.
    self.panHeat=21.;self.field=np.full(12,21.)
    self.hotspot=np.cos(np.arange(12)*math.pi/6+.33)
    self.fat=self.ev=self.fry=self.boil=self.wake=self.drag=self.curl=self.soft=0.
    self.seedXY=np.random.default_rng(35).uniform(-.032,.032,(148,2))
    self.seedV=self.seedXY*0
    self.firstWet=None
    self.pan=self.box['pan']
    self.idkeys=[(k,i) for k,n in zip(solid,[20,20,16,4,12]) for i in range(n)]
    self.N=len(self.idkeys)
    self.ids={k:[] for k in self.box}
    self.origin=A([weights[k][i] if k!='basil' else mass[k]/12 for k,i in self.idkeys])
    for i,(k,j) in enumerate(self.idkeys):self.ids[k if k not in ('green_bean','aubergine') else 'veg'].append(i)
    self.X=np.zeros((self.N,2));self.V=self.X.copy()
    self.Y=np.zeros(self.N)
    self.rot=np.random.default_rng(102).uniform(-3.14,3.14,self.N)
    self.bottom=np.full(self.N,21.);self.bottom[:20]=5.
    self.skin=self.bottom.copy();self.core=self.skin.copy()
    self.coat=self.skin*0;self.set=self.skin*0;self.brown=self.skin*0;self.juice=self.skin*0
    self.overlap=self.maxR=self.scrub=self.stir=self.cooling=self.impact=0.
    self.clock='reset';self.dilute=0.;self.ladle=0;self.splash=0.;self.meter=0.
    self.batchmass=0.;self.dose=[];self.paths=[]
    self.impacts=0;self.minClear=.1
    self.contained=[];self.ground=0.;self.start=time.monotonic()
    self.seedStart=0.
    self.init_service()
    self.prep_meat()
    self.wall_force=np.zeros(3)
    self.check_initial()
 def check_initial(self):
    b=self.box
    assert b['soaked']=={'lemongrass':23,'lime_juice':15.3} and sum('lime_juice' in v for v in b.values())==1
    assert not self.grind and not b['mill'] and not b['pan'] and b['chicken']['chicken']==mass['chicken']
    assert abs(self.balance())<1e-6
 def g(self,k):return sum(self.box[k].values())
 def balance(self):return sum(sum(v.values()) for v in self.box.values())+sum(sum(f[2].values()) for f in self.flying)-initial
 def summary(self):
    return dict(tick=self.tick,material_s=self.t,wall_s=time.monotonic()-self.start,mode=self.miss or 'positive',max_N=self.maxF,work_J=self.work,torque_Nm=self.maxTorque,roll_J=self.rotwork,maxGripMismatch_m=self.maxErr,
      seed_C=self.seedHeat,toast_C=self.toastHeat,fragrance=self.fragrant,blade_J=self.energy,grind=self.grind,scrape_J=self.scrapeWork,batch_g=self.batchmass,reserve_g=self.g('jar'),dose_g=self.dose,
      pan_C=self.panHeat,field_C=self.field.copy(),free_fat_g=self.fat,fry=self.fry,vapour_g=self.ev,eff_viscosity_mPas=self.viscosity(),peak_core_min_C=self.ground,
      initial_dilution=self.firstWet,core_min_C=min(self.core[:20]),skin_max_C=max(self.skin[:20]),set_min=min(self.set[:20]),min_sear=min(self.brown[:20]),coat_min=min(self.coat[:20]),juice_g=sum(self.juice),soft=self.soft,curl=self.curl,
      served_exits=self.exit_count,pan_g=self.g('pan'),rice_bowls=sum(self.box[k].get('cooked_rice',0)>99 for k in bowls),bowls_g=[self.g(k) for k in bowls],spill_g=self.g('loss'),error_g=self.balance(),release_speed_m_s=normal(self.v),impacts=self.impacts)
 def state(self):
    return dict(self.summary(),locations=copy.deepcopy(self.box),p=self.p,v=self.v,ids=copy.deepcopy(self.ids),axis=self.rot.copy(),centres=self.X.copy(),height=self.Y.copy(),bottom=self.bottom.copy(),skin=self.skin.copy(),core=self.core.copy(),film=self.coat.copy(),sear=self.brown.copy(),yield_g=self.origin-self.juice,probes=self.T.copy(),lids=self.lids.copy(),trims=copy.deepcopy(self.trims),oil_g={k:self.fat_at(k) for k in self.box},piece_names=self.idkeys,unserved_rice=self.rice,flight_fat_g=sum(self.oil_air.values()),glaze=self.glaze.copy(),in_flight=self.flying,tilt=self.roll.copy(),vertical_m_s=self.vertical.copy(),settling=self.moving.copy())
 def sauce(self):
    return sum(v for k,v in self.pan.items() if k not in solid)
 def viscosity(self):
    f=self.sauce()
    return 0 if f<1 else 1.35*math.exp(min(6,10.5*(self.pan.get('cream',0)*.0+self.dry())/f+.009*(90-self.T['pan'])))
 def dry(self):
    return min(113.6*(max(0.,self.pan.get('cream',0))/max(.01,320-self.box['vapour'].get('cream',0)) if self.dilute else 1.),self.pan.get('cream',0)+self.ev)+sum(self.pan.get(k,0)*.42 for k in aroma+seeds)+self.pan.get('palm_sugar',0)
 def record(self,event,**d):
    self.log.append(dict(tick=self.tick,t=self.t,event=event,**d))
 def driverstep(self,goal,release):
    # Translational DOFs belong to PhysX in the live scene. Feed load reaction at the grip.
    h=.025
    self.substeps=[]
    for i in range(2):
        err=goal-self.p
        load=self.load
        reaction=-up*load*9.81-self.v*(self.drag+.02)+self.wall_force
        f=.18*(525*err-38*self.v+9.81*up)-reaction
        f*=min(1,28/max(.0001,normal(f)))
        if release:f*=0
        self.F=f;self.maxF=max(self.maxF,normal(f));p=self.p
        if self.driver:
            self.p,self.v=self.driver.step(f+reaction)
        else:
            self.v=self.v+h*((f+reaction)/.18-up*9.81)
            self.p=self.p+self.v*h
            if self.p[2]<.014 and release:self.p[2]=.014;self.v*=0
        self.work+=float(f@(self.p-p))
        I=.0018+load*self.radius**2
        restoring=load*9.81*self.radius*.32*math.sin(self.angle)
        self.torque=float(np.clip(I*(430*(self.aim-self.angle)-35*self.omega)+restoring,-1.5,1.5))
        self.maxTorque=max(self.maxTorque,abs(self.torque))
        self.omega+=h*(self.torque-restoring)/I
        self.angle+=h*self.omega
        self.rotwork+=abs(self.torque*h*self.omega)
        self.substeps.append(dict(F=self.F,reaction_N=reaction,point=p,velocity=self.v,
                                   work_J=float(f@(self.p-p)),load_kg=load,roll_Nm=self.torque))
    self.load=.001*self.g('cup')+(.085 if self.tool in ('measure','scoop','ladle','pinch','rice') else 0)+(.001*self.g(self.attached)+self.tare if self.attached else 0)
 @property
 def tare(self):return .34 if self.attached=='toast' else .16
 def lock(self,k,target):
    residual=normal(self.p-target)
    self.maxErr=max(residual,self.maxErr)
    if residual>.005 or normal(self.v)>.065:raise ValueError(('failed contact',k,self.clock,self.p,target,residual))
    self.attached=k;self.load=self.tare+.001*self.g(k);self.record('grasp',body=k,clearance=residual,anchor=self.p.copy(),kg=self.load)
 def deposit(self,k,d,ids,T,xy,vel):
    old=self.g(k)
    inc=sum(d.values())
    if k in bowls:
        old-=sum(self.box[k].get(l,0.) for l in solid)
        if self.ids[k]:self.moving[k]=max(self.moving.get(k,0),.45)
    oil=self.oil_air.pop(id(d),0.)
    self.oil[k]+=oil
    if k=='pan':
        if d.get('serum',0)>0 and self.firstWet is None:
            self.firstWet=dict(tick=self.tick,coat=self.coat[:20].tolist(),pan_C=self.panHeat,fry=self.fry,grind=self.grind,core_max=max(self.core[:20]))
        wet=sum(v for key,v in d.items() if key not in solid)
        if wet:
            cap=self.sauce()
            self.field=(self.field*cap+T*wet)/(cap+wet)
            self.T[k]=float(self.field.mean())
        if 'serum' in d or 'chicken_stock' in d:self.dilute+=inc
    elif not (k in bowls and ids):self.T[k]=(old*self.T[k]+inc*T)/max(.0001,old+inc)
    mix(self.box[k],d)
    if k=='toast':self.seedHeat=self.T[k]
    if k=='mill':self.wall+=.12*inc
    self.impacts+=1;self.jolt+=inc*.001*abs(vel)
    self.splash+=inc*.000035*abs(vel)
    if ids:
        self.ids[k].extend(ids)
        for j in ids:
            if k in bowls:continue
            a=j*2.399963+vel*.51
            self.X[j]=xy+.014*A([math.cos(a),math.sin(a)])
            self.V[j]=A([math.cos(a),math.sin(a)])*min(.35,-vel*.17)
    self.record('impact',receiver=k,grams=d,ids=ids,point=xy.copy(),speed=vel,T=T,free_oil_g=oil)
 def flight(self,h):
    rest=[]
    for q,v,d,ids,T,k in self.flying:
        if ids and (ids[0] in self.rolling or ids[0] in self.airroll):
            rest.append((q,v,d,ids,T,k));continue
        v[2]-=9.81*h;q+=v*h;xy=q[:2]-site(k)[:2]
        if q[2]>sites[k][2]+self.level(k):
            rest.append((q,v,d,ids,T,k));continue
        clear=sites[k][3]-normal(xy)
        self.minClear=min(self.minClear,clear)
        self.deposit(k if clear>0 else 'loss',d,ids,T,xy,v[2])
    self.flying=rest
 def level(self,k):
    f=self.g(k)
    if k=='pan' or k in bowls:return surface(self,k)[1]
    return min(sites[k][4]-.002,f*1e-6/(math.pi*(sites[k][3]*.88)**2))
 def spill(self,h):
    k=self.attached or 'cup'
    if k=='chicken':return
    if self.tool=='ladle':
        self.sauce_out(h)
        return
    if not self.destination or self.angle<1.25 or self.g(k)<1e-6:return
    frac=unit((self.angle-1.25)/.66)
    a=min(self.g(k),self.rate*h*frac)
    ids=self.ids[k]
    if k=='cup' and ids:raise RuntimeError('solid load needs ladle')
    self.meter+=a
    keep={self.idkeys[j][0] for j in ids}
    liquid=[u for u in self.box[k] if u not in keep]
    fraction=min(1,a/max(.0001,self.g(k)))
    dose=take(self.box[k],liquid,fraction)
    if k=='cup' and self.oil[k]>0 and sum(dose.values())>1.e-8:
        carried=self.oil[k]*fraction
        self.oil[k]-=carried;self.oil_air[id(dose)]=carried
    self.meter-=sum(dose.values())
    sent=[]
    while ids:
        j=ids[0];lot=self.idkeys[j][0]
        w=self.origin[j]-self.juice[j]
        if self.meter<w-.0001:break
        self.meter-=w
        ids.pop(0);sent.append(j)
        dose[lot]=dose.get(lot,0)+w;self.box[k][lot]-=w
    if sum(dose.values())<1e-8:return
    # Negative Y lip, gravity fed exit. Relative speed bounded by the free surface head.
    q=self.lip()
    v=A([.018*math.sin(self.t*34),-.050,-.09])
    self.flow+=sum(dose.values())/h
    self.flying.append((q,v,dose,sent,self.T[k],self.destination))
 def sauce_out(self,h):
    if not self.destination:return
    m=sum(v for lot,v in self.box['cup'].items() if lot not in solid)
    if m<1.e-9:return
    a=self.angle;r=self.scoopR-.001
    head=(m+.57*(self.g('cup')-m))*1.e-6/(math.pi*r*r)
    above=r*math.sin(a)-(self.scoopH-head)*math.cos(a)
    if above<=0:return
    # Driven by the free head over the rim. Volume remains independent
    # of any solid crossing. Position at the actual interpolated wet lip.
    f=self.stroke_fraction
    p0,v0,t0=self.previous_grip
    a=t0+f*(self.angle-t0)
    from .interfaces import tilt
    R=tilt(a)
    rate=min(self.rate*1.25,1.e6*.57*.032*math.sqrt(2*9.81)*above**1.5)
    fraction=min(1.,rate*h/m)
    d=take(self.box['cup'],[l for l in self.box['cup'] if l not in solid],fraction)
    mass=sum(d.values())
    if not mass:return
    carried=self.oil['cup']*fraction
    self.oil['cup']-=carried;self.oil_air[id(d)]=carried
    rim=R@A([0.,-self.scoopR,self.scoopH])
    q=p0+(self.p-p0)*f+rim
    velocity=v0+f*(self.v-v0)+(self.angle-t0)/.05*A([0.,-rim[2],rim[1]])
    velocity+=R@A([0.,-.04,.24*math.sqrt(2*9.81*above)])
    self.load-=.001*mass
    self.flow+=mass/h
    self.flying.append((q,velocity,d,[],self.T['cup'],self.destination))
 def lip(self):
    x=self.angle;r=self.radius;z=self.height
    return self.p+A([0,-r*math.cos(x)-z*math.sin(x),-r*math.sin(x)+z*math.cos(x)])
 def heat(self,dt):
    # Surface power balance in W. Spatial sectors share flux with a common pan floor.
    dry=self.g('toast')
    q=(self.toastHeat-self.seedHeat)*.45 if dry>0 else 0
    self.toastHeat+=dt*(self.toastW-1.9*(self.toastHeat-21)-q)/164
    if dry:
        self.seedHeat+=dt*(q-.065*(self.seedHeat-21))/max(1.,dry*1.60)
        self.T['toast']=self.seedHeat
        self.fragrant+=dt*max(0,self.seedHeat-96)/920
    elif self.g('saucer')>0:
        self.T['saucer']+=(21-self.T['saucer'])*dt*.117
        self.seedHeat=self.T['saucer']
    self.T['onion']+=(21-self.T['onion'])*dt*.00055
    self.curl+=dt*(1-self.curl)*.018*('spring_onion' in self.box['onion'] and self.box['onion']['spring_onion']>0 and self.T['onion']<12)
    self.T['rice']+=(21-self.T['rice'])*dt*.00032
    for k in bowls:
        self.T[k]+=(21-self.T[k])*dt*.0017
    f=self.sauce();m=self.field.mean()
    htc=min(35.,f*.18)
    flux=htc*(self.panHeat-self.field)*(1+.15*self.hotspot)
    qfood=0.;qpan=0.
    self.boil=0.
    idx=self.ids['pan']
    if idx:
        i=np.asarray(idx)
        a=self.X[i];r2=(a*a).sum(axis=1)
        sector=(np.arctan2(a[:,1],a[:,0])*6/np.pi).astype(int)%12
        bath=self.field[sector]
        bot=self.bottom[i];face=self.skin[i];core=self.core[i]
        contact=(.82-.32*r2/.020)*np.clip(1-self.Y[i]/.022,.06,1)
        wet=unit(self.dilute/310)
        if wet:
            depth=self.level('pan')-self.Y[i]
            reach=np.clip(depth/np.where(i<20,.021,.012),0,1)
            self.glaze[i]+=dt*(1-self.glaze[i])*wet*(.07*reach+.14*self.stir)
        cap=self.origin[i]*3.53
        # All three nodes exchange equal/opposite heat. Smaller leaves use mass-scaled conductance.
        base=(self.panHeat-bot)*contact*(1-.95*wet)*cap*.033
        low=(bath-bot)*cap*(.009+.021*wet)
        top=(bath-face)*cap*(.003+.026*wet)
        tc=(face-core)*cap*.009;bc=(bot-core)*cap*.009
        self.bottom[i]+=dt*(base+low-bc)/(cap*.22)
        self.skin[i]+=dt*(top-tc-.00036*cap*(face-21))/(cap*.23)
        self.core[i]+=dt*(bc+tc)/(cap*.55)
        self.set[i]+=dt*np.maximum(0,core-58)*.0014*(1-self.set[i])
        self.brown[i]+=dt*np.maximum(0,bot-102)*.008*(1-self.brown[i])
        qfood=(low+top).sum();qpan=base.sum()
        if self.fry>0 and not self.dilute:
            self.coat[i]+=dt*(1-self.coat[i])*(.058+.6*self.stir)*np.clip(contact+.18,.15,1)*unit(self.fry)*unit(self.grind)
        j=i[i<20];dw=(self.origin[j]*.144*self.set[j]-self.juice[j])*dt*.021
        if len(j):
            self.juice[j]+=dw
            self.pan['chicken']-=dw.sum()
            self.pan['jus']=self.pan.get('jus',0)+dw.sum()
        self.ground=max(self.ground,min(self.core[:20]))
        if any(i>=20):self.soft+=dt*max(0,m-63)*.00012*(1-self.soft)
    for k in bowls:
        if self.ids[k]:
            ii=self.ids[k]
            # Sauce left on the upper faces drains back to the same bowl.
            exposed=np.clip((self.Y[ii]+.012-self.level(k))/.021,0,1)
            self.glaze[ii]+=dt*.032*(1.-.29*exposed-self.glaze[ii])
            cap=(self.origin[ii]-self.juice[ii])*3.53
            # Conduction from both faces into the middle. Return heat to
            # the coconut/rice bath, cool exposed surfaces to the room.
            low=(self.T[k]-self.bottom[ii])*(.019-.006*exposed)
            high=(self.T[k]-self.skin[ii])*(.016-.009*exposed)
            bc=(self.bottom[ii]-self.core[ii])*.009
            tc=(self.skin[ii]-self.core[ii])*.009
            self.bottom[ii]+=dt*(low-bc)/.22
            self.skin[ii]+=dt*(high-tc-.00038*exposed*(self.skin[ii]-21))/.23
            self.core[ii]+=dt*(bc+tc)/.55
            bath_g=self.g(k)-cap.sum()/3.53
            self.T[k]-=dt*((low+high)*cap).sum()/max(1.,3.57*bath_g)
    self.panHeat+=dt*(self.power-2.4*(self.panHeat-21)-flux.mean()-qpan)/372
    if f>.01:
        self.field+=dt*((flux-qfood-1.05*(self.field-21))/max(f*3.57,5)+(.047+self.stir*.64)*(m-self.field))
        # water activity and latent heat of vaporisation. The cream solids stay in the pan.
        water=max(0,self.pan.get('cream',0)-113.6)+self.pan.get('serum',0)*.96
        activity=unit(water/60.)
        boilPoint=99.2+12*(1-activity)
        surplus=np.maximum(0,self.field-boilPoint)
        loss=np.minimum(surplus*f*3.57/2257,water)*activity
        loss+=min(water,dt*unit((m-70)/30)*.021*activity)
        self.field-=loss*2257/(max(2,f)*3.57)
        dm=loss.mean()
        for lot,floor in [('serum',0),('cream',113.6)]:
            lost=min(dm,max(0,self.pan.get(lot,0)-floor));dm-=lost
            if lost:
                self.pan[lot]-=lost;self.ev+=lost;self.box['vapour'][lot]=self.box['vapour'].get(lot,0)+lost
                self.boil+=lost/dt
        self.T['pan']=float(self.field.mean())
        concentration=self.dry()/f
        self.fat+=dt*((max(0,concentration-.47)*max(0,m-84)*.0035)*(min(80.,self.pan.get('cream',0))-self.fat)-self.fat*(.003*self.stir+.006*unit(self.dilute/340)))
        if self.pan.get('shallot',0)>0:self.fry+=dt*unit((m-84)/20)*(.5+self.stir*.8)/38
    self.splash*=math.exp(-dt*5)
 def contacts(self,h):
    self.drag=self.stir=0.
    if self.tool in ('wood','scraper'):
        k=self.where;r=sites[k][3]
        d=self.p-site(k);rad=normal(d[:2]);speed=normal(self.v[:2])
        contact=unit((.018+self.level(k)-d[2])/.014)*unit((r-rad)/.012)
        self.stir=contact*min(1,speed*2.5)
        self.drag=contact*(1.4+min(3.,self.g(k)*.002))
        self.wake+=h*(self.stir-self.wake)*4
        if k=='mill':
            scrape=self.drag*speed*h*unit((rad-.035)/.01)
            self.scrapeWork+=scrape;self.wall*=math.exp(-scrape*27)
        if k=='toast' and self.g(k):
            a=self.seedXY;v=self.seedV
            dxy=a-d[:2];rr=np.linalg.norm(dxy,axis=1)+1e-7
            n=dxy/rr[:,None]
            push=contact*np.maximum(.020-rr,0)
            v+=n*(29*push[:,None]);a+=h*v
            rr=np.linalg.norm(a,axis=1)+1e-7
            mask=rr>.084
            if mask.any():
                n=a[mask]/rr[mask,None];a[mask]=n*.084
                v[mask]-=1.42*n*(v[mask]*n).sum(1)[:,None]
            self.jolt+=.000034*(push>0).sum()*speed+.000009*abs(v[mask]).sum()
            v*=.76
    if self.g('mill')>0:
        kg=self.g('mill')*.001
        speed=self.spindle
        tau=(self.motor*(1-.87*abs(speed)/212))
        drag=(.00015+kg*.0025*(1.25-self.grind*.55))*speed
        self.spindle+=h*(tau-drag)/.00045
        self.phase+=h*self.spindle
        engaged=unit(1-self.wall/(kg*1000))*(self.lids['mill']>.95)
        work=h*speed*drag*engaged
        self.energy+=work
        self.grind+=(1-self.grind)*(1-math.exp(-work/(kg*264)))
        self.T['mill']+=work*.68/(kg*3590)
    if self.ids['pan']:
        i=np.asarray(self.ids['pan'])
        # Wet planar motion, unilateral wall, two-lobe strip contacts and buoyant stacking.
        a=self.X[i];v=self.V[i];rot=self.rot[i]
        active=(self.tool=='wood' and self.where=='pan')
        if active:
            delta=a-self.p[:2];rr=np.linalg.norm(delta,axis=1)+.00001
            impulse=delta/rr[:,None]*np.maximum(.034-rr,0)[:,None]*16*self.stir
            v+=impulse
            v+=self.v[:2]*.081*self.stir
            rot+=h*(.42+np.sin(i)*.25)*self.stir
            self.jolt+=.001*np.linalg.norm(impulse)
        a+=v*h
        v*=.53
        r=np.linalg.norm(a,axis=1)+1e-7
        lim=np.where(i<20,.112,.125)
        a*=np.minimum(1,lim/r)[:,None]
        if self.dilute<150 or active or self.flow:
            # Resolve projected contacts within each layer.
            for mask in [i<20,(i>=20)&(i<56)]:
                ids=np.flatnonzero(mask)
                if len(ids)<2:continue
                j=i[mask];rr=np.where(j<20,.0145-.001*self.set[j],np.where(j<40,.006,.011))
                axis=np.column_stack([np.cos(rot[mask]),np.sin(rot[mask])])*np.where(j<20,.017,np.where(j<40,.012,.004))[:,None]
                lobes=np.concatenate([a[mask]-axis,a[mask],a[mask]+axis])
                n=len(j)
                shift,gap=pan_disks(lobes,rr)
                a[mask]+=.16*shift.reshape(3,n,2).sum(0)
                self.overlap=max(self.overlap,gap)
                rot[mask]+=.022*((shift[2*n:]-shift[:n])*np.column_stack([-axis[:,1],axis[:,0]])).sum(1)/(.00025+np.square(axis).sum(1))
        self.X[i]=a;self.V[i]=v;self.rot[i]=rot
        height=self.level('pan')
        target=np.where(i<20,0,np.maximum(.0,height-np.where(i<56,.008,.001)))
        if height<.024:
            meat=i<20
            if np.any(meat) and not meat.all():
                delta=a[meat,None]-a[None,~meat]
                near=(np.square(delta).sum(2)<.020**2).any(0)
                target[~meat]=np.where(near,np.maximum(.017,target[~meat]),target[~meat])
        self.Y[i]+=(target-self.Y[i])*h*15
    self.dip_wall(h)
    self.aperture(h)
    self.settle_bowls(h)
 def tick_once(self,target,aim=0,multi=1,release=False):
    self.aim=aim
    self.flow=self.jolt=0.
    self.previous_grip=(self.p.copy(),self.v.copy(),self.angle)
    self.slide_work=0.;self.bowl_J=np.zeros(3)
    self.driverstep(target,release)
    self.reset_contact_tick()
    for sub in range(2):
        self.stroke_fraction=(sub+1)*.5
        self.contacts(.025)
        self.motion(.025);self.spill(.025);self.flight(.025)
        self.settle_roll(.025)
        self.slide_bowl(.025,sub)
    self.flow*=.5
    if self.tool=='ladle' and self.destination:
        self.wall_force=-self.lip_J/.05
        self.wall_force[2]+=min(self.load, .001*sum(self.origin[j]-self.juice[j] for j in self.ids['cup']))*9.81
        if not self.ids['cup']:self.wall_force[:]=0.
        if self.contacts_tick:
            self.record('serving_contact',dst=self.destination,metal_Ns=self.lip_J.copy(),contacts=self.contacts_tick)
    for _ in range(multi):
        self.heat(.05)
        self.t+=.05
    self.tick+=1
    if self.tool in ('measure','scoop','rice','ladle','pinch'):
        self.record('tool_sample',tool=self.tool,op=self.clock,p=self.p.copy(),v=self.v.copy(),
            force_N=self.F.copy(),angle=self.angle,torque_Nm=self.torque,load_kg=self.load,gate=self.gate,
            jaw_gap_m=2*self.gap,normal_N=self.squeeze,drag_N=self.drag*normal(self.v),cup_g=self.g('cup'),
            cup_oil_g=self.oil['cup'],cup_ids=self.ids['cup'].copy(),pan_oil_g=self.fat,head=self.intake_height('pan'))
    if self.observe:self.observe.sample(self)

def make(**kw):return Batch(**kw)
