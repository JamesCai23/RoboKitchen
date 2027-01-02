"""Single control loop shared by the guarded live adapter and CPU contact tests."""
import math, time, json
import numpy as np
from .strands import Pasta, PLATES, HOT, COOL, POT, DRY, M
from math import sin, cos, pi
from . import contact,decant,server,film,board,emulsion
A=np.array
BOWL=A([.661,.354,.922])
GRATE=A([.661,.522,.975])
MEAT=A([.742,.102,.935])
GAR=A([.790,.204,.935])
BUT=A([.961,.186,.935])
EGGS=A([[.640,.056+.063*i,.937] for i in range(3)])
WASTE=A([.435,-.126,.93])
SALT=A([1.94,.145,.933])
CUP=A([1.935,.313,.924])
CHEESE=A([[.863,.091,.949],[.95,.091,.949]])
TRAY=A([.81,.124,.935])
MILL_REST=A([.650,.110,.935])
def unit(x):return min(1.,max(0.,float(x)))
def smooth(x):
    f=unit(x)
    return f*f*(3-2*f)
def arc(a,b,u,h=.2):
    w=smooth((u-.2)/.51)
    x=(1-w)*a+w*b
    x[2]+=(max(a[2],b[2])+h-x[2])*smooth((u-.07)/.22)*(1-smooth((u-.64)/.22))
    return x
def scale(v,limit):
    return v*min(1.,limit/max(1e-9,np.linalg.norm(v)))
def native_types(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def encode(d):return json.dumps(d,default=native_types,allow_nan=False)
class Recipe:
    def __init__(self,case='normal',factor=1):
        self.case=case
        self.factor=factor
        self.rng=r=np.random.default_rng(10004)
        self.p=Pasta(r)
        self.tick=0
        self.pan=HOT.copy()
        self.panv=np.zeros(3)
        self.knob=np.zeros(2)
        self.target=self.pan.copy()
        self.drive=np.zeros(2)
        self.tool=MEAT+[0,0,.103]
        self.vel=np.zeros(3)
        self.toolF=np.zeros(3)
        self.panF=np.zeros(3)
        self.theta=0.
        self.contact=0.
        self.power=0.
        self.work=0.
        self.cuts=np.zeros(16)
        self.ij=np.indices((10,8)).reshape(2,-1).T
        self.org=(self.ij-[4.5,3.5])*[.011,.011]
        self.pork=MEAT+np.column_stack([self.org,np.full(80,.00535)])
        self.pv=np.zeros_like(self.pork)
        self.angle=np.zeros(80)
        self.fat=r.uniform(.24,.47,80)
        self.cooked=np.zeros(80)
        self.loss=np.zeros(80)
        self.render=np.zeros(80)
        self.skin=np.full(80,20.)
        self.core=self.skin.copy()
        self.hit=np.zeros(80,bool)
        self.gar=GAR+[[0,-.0005,.010],[.042,.001,.0095]]
        self.bruise=0.
        self.damage=np.zeros(2)
        self.elastic=np.zeros(2)
        self.blade_N=np.zeros(2)
        self.press_J=np.zeros(2)
        self.gv=np.zeros_like(self.gar)
        self.gar_pan=np.zeros(2,bool)
        self.gar_N=np.zeros(2)
        self.gar_off=np.zeros(2,bool)
        self.server=server.Skimmer()
        self.insert=board.Board(MEAT)
        self.film=film.Film()
        self.water_flight=[]
        self.water_impact=0.
        self.water_xyz=HOT.copy()
        self.last_rim=None
        self.plate_id=np.full(80,-1)
        self.just_off=np.zeros(80,bool)
        self.applied_g=self.applied_J=0.
        self.dial_delta=np.zeros(2)
        self.panImpulse=0.
        self.coating=np.zeros((M,25))
        self.coat_contact=np.zeros_like(self.coating)
        self.garT=20.
        self.extract=0.
        self.egg=EGGS.copy()
        self.opened=np.zeros(3)
        self.broken=np.zeros(3)
        self.pep=np.zeros(5)
        self.butter=BUT+A([[x,y,.011] for x,y in [(-.025,-.014),(.001,-.014),(.027,-.014),(-.013,.013),(.013,.013)]])
        self.melt=0.
        self.bT=20.
        self.solid=np.full(2,50.)
        self.cheese=CHEESE.copy()
        self.rub=0.
        self.shreds=np.zeros((2,800,3))
        self.shv=np.zeros_like(self.shreds)
        self.shborn=np.zeros((2,800),bool)
        self.water=2500.
        self.evaporated=0.
        self.salt=0.
        self.wT=20.
        self.sT=20.
        self.cT=20.
        self.panT=20.
        self.eggT=20.
        self.cupT=20.
        self.uptake=0.
        self.starch=0.
        self.drop=0.
        self.ladle=0.
        self.reserve=0.
        self.added=0.
        self.simmer=0.
        self.fry=0.
        self.clock=0.
        self.cover=0.
        self.lid=A([2.205,.415,.919])
        self.mixed=0.
        self.beat=0.
        self.coat=0.
        self.curd=0.
        self.set=0.
        self.poured=0.
        self.garnish=np.zeros(4)
        self.pose=BOWL.copy()
        self.spout=decant.Discharge(self.pose)
        self.millNormal=.235*9.81
        self.millImpact=0.
        self.millTurn=0.
        self.millHeld=False
        self.bowlNormal=.32*9.81
        self.opening=.042
        self.support_gap=np.zeros(4)
        self.meat_supported=np.zeros(4,dtype=int)
        self.serveDrift=np.zeros(2)
        self.tong_gap=None
        self.cheesemix=0.
        self.mill=A([2.144,.122,.915])
        self.saltpos=SALT.copy()
        self.pitch=0.
        self.tilt_rate=0.
        self.pourEdge=SALT.copy()
        self.toolTorque=0.
        self.decision={}
        self.evapRate=self.sizzle=self.flow=0.
        self.burn=np.zeros(2)
        self.moving=False
        self.tip0=self.tool.copy()
        self._heap=self.pork.copy()
        self.hold=np.zeros(80,bool)
        self.pending=False
        self.pan_anchor=HOT.copy()
    def level(self):return (self.water+sum(self.p.loc==-1)*(350+self.uptake)/M/1.24)*1e-6/(pi*.14**2)
    def done(self):
        return {'heat':self.wT>=99.85,'simmer':self.simmer>=122.,'melt':self.melt>.985,'fry':self.fry>=300 and self.cooked.mean()>.54,'finish':self.simmer>=600 and self.p.h>.81}.get(self.action,False)
    def begin(self,a,n,i):
        self.action=a
        self.age=0
        self.length=n
        self.which=i
        self.tip0=self.tool.copy()
        self.lid0=self.lid.copy()
        self.angle0=self.angle.copy()
        self.gar0=self.gar.copy()
        self.meat0=self.pork.copy()
        self.anchor0=self.pan.copy()
        self.anchor_egg=self.egg.copy()
        self.savedL=self.ladle
        self.savedR=self.reserve
        self.drag0=self.p.x[self.p.group==i,12].mean(0) if i<4 else DRY
        self.prevtool=self.tool.copy()
        self.hold.fill(False)
        self.moving=a=='away' and self.case!='live'
        self.stage_start=time.monotonic()
        self.stage_clock=self.clock
        self.origin_sh=self.shreds.copy()
        self.mill0=self.mill.copy()
        self.ch0=self.cheese.copy()
        self.b0=self.butter.copy()
        self.t0=self.pose.copy()
        self.base=self.p.h
        self.grate_start=self.solid.copy()
        if a=='chop':self.drive[1]=1
        if a=='butter':self.drive[0]=.57
        if a=='remove':self.drive[0]=.060
        if a=='uncover':self.drive[1]=0
        if a=='away':self.drive[0]=1. if self.case=='live' else 0.
        if a=='twist':self.drive[:]=0
        if a=='release':
            self.drive[:]=0
            self.released=(self.p.x.copy(),self.pork.copy())
        self.server.begin(self,GAR,WASTE)
        if a=='pepper':self.millTurn=0.
    def skillet(self):
        # Keep transferred ingredients on their physical support. Servings
        # departing the pan take a proportionate share of the bound emulsion.
        pan=self.p.loc==0
        carrying=self.p.band!=0
        q=self.p.x
        base=np.sqrt((q[:,:,0]-self.pan[0])**2+(q[:,:,1]-self.pan[1])**2)<.132
        inside=base&(self.p.x[:,:,2]<self.pan[2]+.067)
        fraction=inside.mean(1)
        supported=np.where(carrying,fraction,np.where(pan,1.,0.))
        if self.action=='lift':supported=np.where(self.p.loc==-1,fraction,supported)
        pan_share=supported.mean()
        butter=50.*(self.melt>0 or np.linalg.norm(self.butter.mean(0)-self.pan)<.049)
        fat=1.25*np.sum(self.render*self.fat)
        sauce_share=(1.-self.coat)+self.coat*pan_share
        return dict(pork=float(server.mass(self)[self.hit].sum()*1000),garlic=self.gar_N.sum()*1000/9.81,
            butter=butter*sauce_share,rendered= fat*sauce_share,
            pasta=(350+self.uptake)*pan_share,
            egg_cheese=250*self.poured*sauce_share,pepper=self.pep[0]*self.poured*sauce_share,
            starch_water=self.added*sauce_share,
            wet_film=sum(g*(1.-self.coat+self.coat*supported[k::4].mean()) for k,g in enumerate(self.film.in_pan)))
    def pan_force(self):
        weight=.001*self.applied_g
        drive=scale(1.12*(960*(self.target-self.pan)-56*self.panv+[0,0,9.81*(1+weight/1.12)]),46) if self.moving else np.zeros(3)
        self.panF=drive
        return drive-[0,0,9.81*weight+self.panImpulse/.05]
    def cpu(self):
        for _ in range(12):
            self.knob+=(self.drive-self.knob)*.22
            self.panv+=(self.pan_force()/1.12-[0,0,9.81])/240
            self.pan+=self.panv/240
            floor=.923 if self.pan[0]<1.055 else .970
            if self.pan[2]<floor:
                self.pan[2]=floor
                self.panv[2]=0.
                self.panv[:2]*=.57
    def grains(self):
        a,j,t,u=self.action,self.which,self.age,self.u
        if a=='grate':
            self.cheese[j]=self.tool
            depth=.014*self.solid[j]/50+GRATE[2]-self.tool[2]
            if abs(self.tool[0]-GRATE[0])<.072 and abs(self.tool[1]-GRATE[1])<.034:
                self.contact=min(19.,max(depth*8200,0))
            energy=self.contact*abs(self.tool[0]-self.prevtool[0])
            self.rub+=energy
            m=min(self.solid[j],energy*4.4)
            self.solid[j]-=m
            mask=(np.arange(800)<round((50-self.solid[j])*16))&~self.shborn[j]
            self.shreds[j,mask]=self.tool+[0,0,-max(.014*self.solid[j]/50,.002)]+self.rng.normal(0,[.015,.012,.0002],(mask.sum(),3))
            self.shv[j,mask]=self.rng.normal(0,[.084,.085,.06],(mask.sum(),3))
            self.shborn[j,mask]=True
        if a in ('grate','combine','fold','dust','pour','beat','crack'):
            b=self.shborn
            x=self.shreds
            v=self.shv
            xy=x[:,:,:2]-GRATE[:2]
            rr=np.linalg.norm(xy,axis=2)
            if a=='combine':
                inrange=(np.linalg.norm(x-self.tool,axis=2)<.034)&b
                self.contact=1.4*inrange.sum()/165
                v[inrange]+=.26*self.vel
                self.cheesemix+=self.contact*self.speed*.05
            # transport in the tines / fingers before gravitational release
            idx=np.broadcast_to(np.arange(800),(2,800))
            main=idx<672
            select=b&main if a=='fold' else b&(~main)&((idx-672)//32==j)
            if a=='fold' and u>.51:
                self.mixed+=min(1-self.mixed,.12*self.speed)
            if a in ['fold','dust']:
                rel=self.origin_sh-GRATE
                target=self.tool+(rel+[0,0,.035])*.60
                if (a=='fold' and u<.48) or (a=='dust' and u<.78):
                    self.pull(x,v,select,target,50)
                else:
                    center=BOWL if a=='fold' else PLATES[j]
                    if a=='dust':
                        self.garnish[j]=np.count_nonzero(select&(np.linalg.norm(x[:,:,:2]-PLATES[j,:2],axis=2)<.105))*.0625
                    self.fall(x,v,select,center,.021 if a=='fold' else .049,.063)
            else:
                self.fall(x,v,b & ((idx>=672) if self.mixed>0 else True),GRATE-[0,0,.053],.002,.069)
    def pull(self,x,v,mask,target,limit):
        if not np.any(mask):return
        for _ in range(6):
            acc=2200*(target[mask]-x[mask])-79*v[mask]
            v[mask]+=acc*np.minimum(1.,limit/(np.linalg.norm(acc,axis=1,keepdims=True)+1e-9))/120
            x[mask]+=v[mask]/120
    def fall(self,x,v,mask,c,z,r):
        if not np.any(mask):return
        y=x[mask]
        w=v[mask]
        w[:,2]-=.4905
        y+=.05*w
        dr=y[:,:2]-c[:2]
        rad=np.linalg.norm(dr,axis=1)
        y[:,:2]-=dr*np.maximum(0.,1-r/(rad[:,None]+1e-9))
        floor=c[2]+z+(1-np.clip(rad/r,0,1)**2)*.013+.002*np.sin(np.arange(len(y))*19)
        on=y[:,2]<floor
        y[on,2]=floor[on]
        w[on]*=.1
        x[mask]=y
        v[mask]=w
    def mechanics(self):
        a,j,t,u=self.action,self.which,self.age,self.u
        self.grains()
        if a=='chop':
            k=self.sub
            axis=int(k>=9)
            plane=MEAT[axis]+.011*(k-(12 if axis else 4))
            if abs(self.tool[axis]-plane)<.006:
                self.contact= min(27.,max(0.,MEAT[2]+.0107-self.tool[2])*2150)
                self.cuts[k]+=self.contact*max(0.,self.prevtool[2]-self.tool[2])
            if self.cuts[k]>.083:
                # separate only fractured interfaces, retaining the two matching faces
                self.pork[:,axis]+=.000035*np.sign(self.pork[:,axis]-plane)
        if a=='crack':
            self.egg[j]=self.tool
            dist=abs(self.tool[1]-BOWL[1]+.064)
            if dist<.016 and self.tool[2]<BOWL[2]+.091:
                self.contact=min(16.,(BOWL[2]+.091-self.tool[2])*1560)
                self.opened[j]=min(1.,self.opened[j]+max(0,self.contact-3)*.16)
            if self.opened[j]>.6 and abs(self.tool[1]-BOWL[1])<.056:
                f=min(.28,self.opened[j]-self.broken[j])
                self.broken[j]+=f
                self.flow=f*1.1
        if a in ('beat','fold'):
            if np.linalg.norm(self.tool-BOWL)<.058:
                self.contact=1.1*self.speed
                self.beat+=unit(1-self.beat)*self.speed*self.contact*.38*self.broken.mean()
        if a=='pepper':
            self.mill=self.tool.copy()
            dst=BOWL if j==0 else PLATES[j-1]
            turn=abs(self.theta-self.millTurn)
            self.millTurn=self.theta
            if np.linalg.norm(self.mill[:2]-dst[:2])<.035 and self.mill[2]>dst[2]+.097 and turn>.001:
                self.contact=min(5.,2.8*turn)
                self.pep[j]=min(.20 if not j else .1,self.pep[j]+turn*.018)
            self.contact+=self.millImpact/.05
        if a=='salt':
            self.saltpos=self.tool.copy()
            self.pourEdge=self.tool+A([-.025,0,.012])@decant.rotation(self.pitch)
            if np.linalg.norm(self.pourEdge[:2]-POT[:2])<.073 and self.pitch<-.60:
                m=min(5.5-self.salt,1.4*abs(sin(self.pitch)))
                self.salt+=m
                self.flow=.025*m
        if a in ('cover','uncover'):
            self.lid=self.tool.copy()
            self.cover=unit(1-np.linalg.norm(self.lid-POT-[0,0,.116])/.015)
        if a=='bruise':
            self.contact=float(self.blade_N.sum())
        if a=='butter':
            self.butter=self.b0-self.b0.mean(0)+self.tool
            if u>.65:self.butter[:,2]=np.maximum(self.butter[:,2],self.pan[2]+.011)
        self.insert.step(self)
        self.gar_off.fill(False)
        self.just_off.fill(False)
        self.server.step(self)
        server.cloves(self,GAR,WASTE)
        if self.effector=='slotted':
            self.tool=self.server.xyz.copy()
            self.vel=self.server.v.copy()
            self.speed=np.linalg.norm(self.vel)
            self.toolF=self.server.force.copy()
        water_out=0.
        if a in ('save','adjust'):
            self.last_rim=self.pourEdge.copy()
            self.pourEdge=self.tool+A([.032,0,.037])@decant.rotation(self.pitch)
        if a=='save':
            if np.linalg.norm(self.tool[:2]-POT[:2])<.11 and self.tool[2]<POT[2]+self.level():
                m=min(60-self.ladle,22.)
                self.water-=m
                self.ladle+=m
                self.cupT=self.wT
            if np.linalg.norm(self.pourEdge[:2]-CUP[:2])<.030 and self.ladle>0 and self.pitch>.47:
                m=min(14.*sin(self.pitch),self.ladle)
                self.ladle-=m
                self.reserve+=m
                self.flow=m*.02
        if a=='adjust':
            if np.linalg.norm(self.tool[:2]-CUP[:2])<.034 and self.tool[2]<CUP[2]+.035:
                m=min(self.reserve,45.-self.ladle,18.)
                self.reserve-=m
                self.ladle+=m
            if np.linalg.norm(self.pourEdge[:2]-self.pan[:2])<.087 and self.ladle>0 and self.pitch>.47:
                m=min(9.*sin(self.pitch),self.ladle)
                self.ladle-=m
                water_out=m
                self.flow=m*.02
        if a=='pour':
            self.pose=self.tool.copy()
            self.spout.step(self)
        if self.effector=='tongs':
            self.tong_gap=float(np.linalg.norm(self.tool[:2]-self.pose[:2])-.073-.073)
        self.p.step(self)
        self.film.step(self)
        self.panImpulse=self.insert.J+film.adjust(self,water_out)+self.film.impact+(self.spout.impulse if a=='pour' else 0.)
        if a=='away' or self.moving:
            if self.age==0:self.pan_anchor=self.anchor0.copy()
            self.pv+=(self.pan-self.pan_anchor)*17
            self.pan_anchor=self.pan.copy()

        if a!='tip' and (self.fry>0 or a=='fry'):
            if a=='fry':
                rel=self.pork-self.tool
                near=np.linalg.norm(rel,axis=1)<.043
                self.pv[near]+=.48*self.vel
                self.angle[near]+=np.linalg.norm(self.vel)*.36
                self.contact=near.sum()*.038
            onboard=self.plate_id>=0
            loose=(~self.hold)&(~onboard)
            server.traction(self,loose)
            if a=='toss' and self.p.load[0]>0:
                # Tangential traction of the stirring bundle on the oiled pieces.
                r=self.pork[loose,:2]-self.pan[:2]
                drift=-1.65*r+np.column_stack((-r[:,1],r[:,0]))*sin(.19*t)
                self.pv[loose,:2]+=.72*unit(self.p.load[0]/1.2)*(drift-self.pv[loose,:2])
            for sub in range(4):
                self.pv[loose,2]-=9.81*.0125
                self.pork[loose]+=.0125*self.pv[loose]
                self.pv[loose,:2]*=.82
                z=self.pan[2]+contact.height(self)
                hit=loose&(self.pork[:,2]<=z)
                self.pork[hit,2]=z[hit]
                self.pv[hit,2]=0.
            cloves=np.linalg.norm(self.gar.mean(0)-self.pan)<.114
            contact.spread(self,loose,self.pan,.115,24 if a in ('tip','fry','away','twist') else 5,cloves,a=='fry')
            self.hit=(np.abs(self.pork[:,2]-z)<.001)&loose
        # Resolve deposited solids against the strand free surface in each plate.
        for part,plate in enumerate(PLATES):
            idx=np.flatnonzero(self.plate_id==part)
            if len(idx)==0:continue
            if a=='twist' and part==j:
                flight=idx[~self.just_off[idx]]
                self.pork[flight,:2]+=.05*self.pv[flight,:2]
                contact.spread(self,self.plate_id==part,plate,.092,12)
            contact.support(self,part,idx)
        if a=='release':
            self.serveDrift=np.maximum(self.serveDrift,[np.linalg.norm(q-x,axis=-1).max()
                for q,x in zip((self.p.x,self.pork),self.released)])
        if a in ('toss','twist','lift'):
            self.contact+=self.p.load[0]+self.p.pad[0]/.05
            if self.effector=='tongs':
                reaction=self.p.jaw_impulse[5:]/.05
                self.toolF=scale(self.toolF+reaction,32.)
                self.work+=abs(reaction@(self.tool-self.prevtool))
            if a=='twist':
                # The pressure fixture supplies the equal and opposite
                # force to maintain its loaded motion, within its drive cap.
                self.toolF=scale(self.toolF+self.p.fork.stats[3:6],32.)
                self.work+=abs(self.p.fork.stats[1])
            if a=='lift':
                # Additional suspended water weight at the tong jaws.
                self.contact+=self.film.grams.sum()*.00981
        if a=='release':
            self.toolF*=0
            self.panF*=0
        self.power=self.contact*self.speed
    def thermal(self):
        a=self.action
        self.rate=self.factor if a in ('heat','simmer','finish','fry','melt') else 1.
        secs=.05*self.rate
        self.clock+=secs
        contact=np.linalg.norm(self.pan-HOT)<.035
        wet=np.mean(self.p.loc==-1)
        fry=self.hit.astype(float)
        meat=fry.mean()
        load=np.mean(self.p.loc==0)
        self.burn=self.knob*[3020*.60*contact,2500*.73]
        count=math.ceil(secs/.20)
        dt=secs/count
        for _ in range(count):
            # Thermal capacities in J/K. Evaporation consumes 2257 J/g.
            potWatts=self.burn[1]
            if self.wT>99.5 and wet>.99:potWatts=min(330.,potWatts)
            heat=(self.wT-self.sT)*wet*78.
            self.wT+=dt*(potWatts-(self.wT-20)*(2.4-1.55*self.cover)-heat)/(560+4.18*self.water)
            self.evapRate=max(0,self.wT-100)*(560+4.18*self.water)/2257/dt
            self.evaporated+=self.evapRate*dt
            self.water-=self.evapRate*dt
            self.wT=min(100.,self.wT)
            if wet>.99 and self.wT>=99.45 and self.cover>.9:self.simmer+=dt
            feed=0.
            butter=np.linalg.norm(self.butter.mean(0)-self.pan)<.049
            if butter or self.melt>.99:
                feed=9*(self.panT-self.bT)
                if self.bT>31 and self.melt<1:
                    self.melt=unit(self.melt+dt*feed/5140.)
                else:self.bT+=dt*feed/128
            oilContact=fry*(2.6+2*self.melt)/80.
            flux=oilContact*(self.panT-self.skin)
            inward=.043*(self.skin-self.core)
            dry=np.maximum(self.skin-72,0)*.000080*(1-self.loss)
            self.loss+=dt*dry
            self.render+=dt*np.maximum(self.skin-45,0)*.000065*(1-self.render)*fry
            self.skin+=dt*(flux-inward-(self.skin-20)*.003-dry*540)/1.24
            self.core+=dt*inward/2.55
            self.sizzle=float(dry@fry*.25*unit((self.panT-75.)/25.))
            self.cooked+=dt*.00048*np.maximum(self.skin-112,0)*fry*(1-self.cooked)
            if meat>.90 and self.panT>83. and a in ('fry','tip'):self.fry+=dt
            if self.gar_pan.any():
                self.garT+=dt*(self.panT-self.garT)/27
                self.extract+=dt*self.bruise*max(0,self.garT-50)*.00017*(1-self.extract)
            panP=(self.panT-self.sT)*load*55.
            stir=unit(self.p.load[0]/1.5) if a=='toss' else 0.
            eggP=self.poured*(self.panT-self.eggT)*(25+23*stir)*(1.-self.coat*(1.-load))
            mixP=(self.sT-self.eggT)*self.poured*(91+91*stir)
            self.panT+=dt*(self.burn[0]-feed-sum(flux)-panP-eggP-5.1*(self.panT-20))/565.6
            if wet or load or self.uptake:
                capacity=350*1.61+(self.uptake+self.drop)*4.18
                g=28*(self.sT-self.cT)
                self.sT+=dt*(heat+panP-mixP-g-(1-wet)*16*(self.sT-20))/(capacity*.50)
                self.cT+=dt*g/(capacity*.50)
                h=unit((self.cT-60)/35)
                dm=wet*dt*h*(480.-self.uptake)/254.
                self.uptake+=dm
                self.water-=dm
                self.p.h=self.uptake/480.
                self.starch+=dt*wet*h*self.p.h*.021*(1-self.starch/12.)
            self.eggT+=dt*(eggP+mixP-4.*(self.eggT-20))/765.
            if self.reserve>0:self.cupT+=dt*(20-self.cupT)/145
            if self.poured:
                local=self.eggT+max(0,self.panT-self.eggT)*(.17-.11*stir)
                self.set+=dt*.059*max(local-57.,0)*(1-self.set)*self.poured
                self.curd+=dt*.088*max(0.,local-76)*(1-self.curd)*self.poured
                starch=self.starch*(self.added+self.drop)/max(1.,self.water)
                self.coat+=dt*stir*min(1.,starch*5+.25)*self.set*self.poured*(1-self.coat)*2.95
        if self.poured and a in ('pour','toss','adjust'):
            # Wetting from the impact footprint, shear and contact with
            # the film in the pan. Diffuse only along neighbouring nodes.
            z=self.p.x[:,:,2]-self.pan[2]
            immersed=(self.p.loc==0)[:,None]*np.clip((.021-z)/.018,0,1)
            if a=='pour' and self.spout.delivered:
                d=self.p.x[:,:,:2]-self.spout.strike[:2]
                self.coat_contact+=np.exp(-(d*d).sum(-1)/.0007)*self.spout.delivered*5
            self.coat_contact+=.05*immersed*(.45+stir*1.3)*self.poured
            f=self.coat_contact
            df=np.diff(f,axis=1)*.15
            f[:,:-1]+=df
            f[:,1:]-=df
            self.coating=self.coat*(.16+.84*(1.-np.exp(-.16*f)))
        if self.wT>=99.6 and wet>.99 and self.cT>92. and a not in ('uncover','save','lift'):self.drive[1]=.19
    def advance_material(self):
        self.mechanics()
        self.thermal()
        self.tick+=1
    def portions(self):
        servings=[]
        q=self.p.x
        low=q[:,:,2].min(1)
        high=q[:,:,2].max(1)
        for k,p in enumerate(PLATES):
            r=np.sqrt((q[:,:,0]-p[0])**2+(q[:,:,1]-p[1])**2)
            n=np.sum((r.max(1)<.124)&(low>=p[2]-.001)&(high<p[2]+.135))
            meat=np.sum((np.linalg.norm(self.pork[:,:2]-p[:2],axis=1)<.125)&(self.pork[:,2]>p[2])&(self.plate_id==k))
            servings.append((int(n),int(meat)))
        return servings
    def report(self):
        garlicIn=np.linalg.norm(self.gar.mean(0)-self.pan)<.14
        counts=self.portions()
        depth=[float(self.p.x[self.p.loc==k+1,:,2].max(initial=p[2])-p[2]) for k,p in enumerate(PLATES)]
        return dict(nest_height_m=depth,tick=self.tick,action=self.action,i=self.which,t=self.age,material_s=self.clock,
            fork=self.p.fork.report(self) if self.action=="twist" else None,board=self.insert.report(self),spoon=self.server.report(self),clove_v=self.gv,
            clove_damage=self.damage,clove_elastic_m=self.elastic,clove_press_N=self.blade_N,
            clove_press_J=self.press_J,clove_height_m=2*server.garlic_h(self),
            blade_gap_m=self.tool[2]-self.gar[:,2]-server.garlic_h(self) if self.effector=='flat' else None,
            clove_pan_N=self.gar_N,meat_plate=self.plate_id,
            applied_food_g=self.applied_g,applied_impact_Ns=self.applied_J,skillet_g=self.skillet(),emulsion=emulsion.budget(self),film=self.film.report(),
            water_impact_g=self.water_impact,water_inflight_g=sum(b[2] for b in self.water_flight),dial_delta=self.dial_delta,coating_range=np.percentile(self.coating,[0,50,100]),
            bowl=self.pose,small_tilt=self.pitch,small_torque_Nm=self.toolTorque,decant=self.spout.report(),bowl_support_N=self.bowlNormal,
            mill=self.mill,mill_held=self.millHeld,mill_normal_N=self.millNormal,mill_impact_Ns=self.millImpact,
            jaw_J_Ns_contacts_peak_m=self.p.pad,pad_Ns=self.p.jaw_impulse[3:5],jaw_reaction_N=-self.p.jaw_impulse[5:]/.05,tong_halfspan=self.opening,tong_bowl_margin_m=self.tong_gap,
            rake_contacts=getattr(self,'rake_contacts',0),pork_envelope_gap_m=contact.gap(self) if self.fry>0 else None,pork_supported=self.meat_supported,
            pork_max_gap_m=self.support_gap,release_peak_motion_m=self.serveDrift,

            cut_work=self.cuts,grated_g=50-self.solid,cheese_mixed_J=self.cheesemix,eggs=self.broken,beat=self.beat,pepper=self.pep,salt=self.salt,bruise=self.bruise,melt=self.melt,
            heat_W=self.burn,dials=self.knob,pan=self.pan,pan_v=self.panv,tool=self.tool,velocity=self.vel,external_N=self.toolF,pan_N=self.panF,work_J=self.work,contact_N=self.contact,
            rod_grip_N_work_J_support_Ns=self.p.load,flow=self.flow,boil_gps=self.evapRate,sizzle_gps=self.sizzle,
            T_C=dict(pan=self.panT,water=self.wT,skin=self.skin.mean(),core=self.core.mean(),egg=self.eggT,surface=self.sT,pasta_core=self.cT,reserve=self.cupT,butter=self.bT),
            lid=self.cover,starch_g=self.starch,hydration=self.p.h,water_g=dict(absorbed=self.uptake,left=self.water,evap=self.evaporated,drips=self.drop,ladle=self.ladle,cup=self.reserve,added=self.added),
            simmer_s=self.simmer,fry_s=self.fry,pork_contact=self.hit.sum(),crisp=self.cooked.mean(),garlic_in=garlicIn,garlic=self.gar,aroma=self.extract,rendered_g=(self.render*self.fat).sum()*1.25,pork_evap_g=self.loss.sum()*.25,
            fork_mix=self.mixed,egg_in=self.poured,egg_set=self.set,curds=self.curd,coating=self.coat,egg_entry=self.decision,counts=counts,
            servings=sum(n==96 and m==20 for n,m in counts),garnish_g=self.garnish,loc=np.bincount(self.p.loc+2,minlength=7))


def raw_reset(case='normal',factor=1):
    """Build the authored raw state for the native stage and CPU checks."""
    state=Recipe(case,factor)
    state.begin('reset',8,0)
    state.effector=''
    state.u=0.
    return state
