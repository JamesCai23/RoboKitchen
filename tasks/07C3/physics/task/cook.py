"""07C3. Compliant force drives, free-surface flow, mixed vessel + tissue integrator.
SI mechanics. Inventory in g, effective volume in mL, sensible heat J/K.
"""
import math as m
import numpy as np
from types import SimpleNamespace as NS
from . import ladle as cup

A=np.array
G=9.81
Z=A([0.,0.,1.])
X=A([1.,0.,0.])
Y=A([0.,1.,0.])
H=1/240
table=.927
pot=A([-.589,.295,.938])
places=A([pot]+[[x,y,.927] for y in (.176,.397) for x in (-1.17,-.951)])
tare=A([1.62,.414,.425,.421,.412])
radius=A([.115]+[.084]*4)
bottom=A([.007]+[.006]*4)
lot=['butter','olive_oil','onion','sugar','garlic_clove','plain_flour','dry_white_wine','beef_stock']
issue=A([50.,13.65,1000.,4.,16.,16.,247.5,1300.])
density=A([.92,.91,.51,.8,.68,16/30,.99,1.])
bread_g=A([21.,23.,21.5,22.,22.8,21.8,20.7,22.6])
rack=A([[x,y,.946] for y in (-.361,-.212) for x in (-1.207,-1.102,-.998,-.893)])
N=768
def rot(a):
    c,s=m.cos(a),m.sin(a)
    return A([[c,0,s],[0,1,0],[-s,0,c]])
def clip(x,a=0.,b=1.):
    return min(b,max(a,x))
def norm(x):
    return float(x@x)**.5
def limited(v,f):
    return v*min(1.,f/(norm(v)+1.e-14))

# Fill integral across chord strips. Local origin on low rim.
u=(np.arange(80)+.5)/40-1
chord=(1-u*u)**.5
class Carrier:
    def __init__(self,key,r,h,home,kg):
        self.r,self.h=r,h
        self.key=key
        self.home=A(home)+r*X+h*Z
        self.p=self.home.copy()
        self.v=Z*0
        self.goal=self.p.copy()
        self.a=self.w=self.theta=self.torque=self.work=self.peak=0.
        self.load=kg
        self.cap=cup.CAP if key==8 else 1e6*m.pi*r*r*h
        self.oldgoal=self.goal.copy()
        self.oldtheta=0.
        self.f=Z*0
        self.active=False
        self.parts=np.zeros(8)
        self.T=21.
        self.head=0.
        self.reaction=0.
    def volume(self):
        if self.key<8:return self.parts[self.key]/density[self.key]
        return self.parts.sum()/cup.DENSITY
    def mass(self):
        return self.load+.001*self.parts.sum()
    def axis(self):
        return self.p-rot(self.a)@A([self.r,0,self.h])
    def drive(self,sub,normal=0.,resist=0.,extra=0.):
        if not self.active:return
        M=self.mass()+extra
        # Force-controlled hand fixture at rim or handle. The moment of
        # weight about the rim is balanced within the same torque limit.
        q=self.oldgoal+(self.goal-self.oldgoal)*((sub+1)/12)
        a=self.oldtheta+(self.theta-self.oldtheta)*((sub+1)/12)
        f=M*(42**2*(q-self.p)-75*self.v+G*Z)
        if sub==11:self.oldgoal=self.goal.copy();self.oldtheta=self.theta
        self.f=limited(f,56.)
        self.peak=max(self.peak,norm(self.f))
        self.v+=H*((self.f+normal*Z-limited(self.v*A([10,10,0]),resist))/M-G*Z)
        self.p+=H*self.v
        J=M*(.003+self.h**2*.44+self.r**2)
        gravity=-G*M*(self.r*m.cos(self.a)+.5*self.h*m.sin(self.a))
        self.torque=clip(J*(38**2*(a-self.a)-66*self.w)-gravity,-6,6)
        self.w+=H*(self.torque+gravity)/J
        self.a+=H*self.w
        self.work+=H*(self.f@self.v+self.torque*self.w)
    def overflow(self):
        angle=self.a
        if self.key in (0,2,3,4,5):angle-=.49 if self.key!=0 else .32
        if angle<=0:return 0.
        if self.key==8:
            self.head=max(0.,self.volume()-cup.retained(angle))*1e-6/(m.pi*self.r**2)
            return self.head
        retained=0. if angle>=m.pi/2 else self.cap*(np.clip(1+(u-1)*(self.r*m.tan(angle)/self.h),0,1)@chord)/chord.sum()
        self.head=max(0.,self.volume()-retained)*1e-6/(m.pi*self.r**2)
        return self.head
    def lip(self):
        return self.p

class Cook:
    def __init__(self):
        self.rng=np.random.default_rng(703)
        self.base=places.copy()
        self.k=0
        self.seconds=0.
        self.pieces=self.rng.random((N,10))
        self.where=np.full(N,2,int) # 2 raw dish, 10..14 pot/bowl, 8 ladle, <0 flying
        self.spin=self.pieces[:,0]*6.283
        self.rad=self.pieces[:,1]**.5
        self.layer=self.pieces[:,2].copy()
        self.rates=.79+.42*self.pieces[:,3]
        self.soft=np.zeros(N)
        self.gold=np.zeros(N)
        self.skin=np.full(N,21.)
        self.core=self.skin.copy()
        self.fond=self.extracted=self.roux=self.dispersion=self.scrape=0.
        self.firststock=None
        self.wall=self.T=21.
        self.fat=self.watts=self.boil=self.steam=self.simmer=self.energy=0.
        self.tools=[]
        for i,(x,y,r,h,kg) in enumerate([(-.68,-.46,.052,.045,.125),(-.53,-.46,.027,.037,.055),
            (-.60,-.21,.107,.100,.43),(-.414,-.46,.024,.031,.04),(-.31,-.46,.032,.031,.064),(-.18,-.46,.035,.038,.056),
            (-.115,-.212,.047,.071,.15),(-.324,-.21,.071,.132,.34)]):
            c=Carrier(i,r,h,[x,y,table],kg)
            c.parts[i]=issue[i]
            self.tools.append(c)
        self.ladle=Carrier(8,cup.R,cup.H,[.218,.205,table+.002],.233)
        self.lid=Carrier(9,0,0,[-.131,.295,.939],.546)
        self.spoon=Carrier(10,0,0,[.127,.051,table],.074)
        self.tong=Carrier(11,0,0,[-1.628,-.24,table],.140)
        self.mill=Carrier(12,0,0,[-1.489,-.24,table],.326)
        self.grill=Carrier(13,0,0,[-1.053,-.29,1.154],1.75)
        self.tools.extend([self.ladle,self.lid,self.spoon,self.tong,self.mill,self.grill])
        self.soup=np.zeros((5,8))
        self.vapor=np.zeros(8)
        self.lost=np.zeros(8)
        self.air=[]
        self.serial=0
        self.stir=0.
        self.water=np.full(4,21.)
        self.glaze=np.full(4,21.)
        self.ripple=np.zeros(5)
        self.impulses=np.zeros(5)
        self.extra=np.zeros(5)
        self.b=rack.copy()
        self.bv=np.zeros_like(rack)
        self.hold=-1
        self.open_stop=.038
        self.jaw=np.full(2,self.open_stop)
        self.pads=self.jaw.copy()
        self.compression=np.zeros(2)
        self.close=False
        self.support=np.full(8,-1)
        self.pressure=np.zeros(8)
        self.lift=np.zeros(8)
        self.seat=np.zeros(8)
        self.sip=np.zeros((8,8))
        self.skinB=np.full((8,12),21.)
        self.crumb=np.full(8,21.)
        self.toast=np.zeros_like(self.skinB)
        self.dry=np.zeros_like(self.skinB)
        self.flux=self.coil=0.
        self.coil=21.
        self.stop_g=0.
        self.block=140.
        self.omega=self.motor=self.turn=self.cutwork=0.
        self.flying=[]
        self.teeth=0
        self.curls=[[] for i in range(8)]
        self.cheese=np.zeros((8,12))
        self.top=np.full((8,12),21.)
        self.melt=np.zeros((8,12))
        self.brown=np.zeros((8,12))
        self.cheeseLost=0.
        self.power=False
        self.vary=self.rng.uniform(.82,1.22,(8,12))
        self.mixer=False
        self.min_clear=.1
        self.submerged=False
        self.active=None
        self.negative=''
        self.noise=np.zeros(6)
        self.contact=0.
        self.force=np.zeros(5)
        self.sealed=False
        self.step_load()
    def breadmass(self):
        return (bread_g-self.dry.sum(1)+self.sip.sum(1)+self.cheese.sum(1))*.001
    def levels(self):
        mass=self.soup.sum(1)
        disp=np.zeros(5)
        for j in np.flatnonzero(self.support>=0):
            disp[self.support[j]]+=max(0.,self.lift[j])/G*1000
        return self.base[:,2]+bottom+(mass/1.01+disp)*1.e-6/(m.pi*radius**2)
    def step_load(self):
        self.force=self.soup.sum(1)*.001*G+self.extra+self.impulses/.05
        for j,d in enumerate(self.support):
            if d>0:self.force[d]+=self.lift[j]
        if self.sealed:self.force[0]+=G*self.lid.load
    def error(self):
        q=self.soup.sum(0)+self.sip.sum(0)+self.vapor+self.lost+sum(t.parts for t in self.tools)
        for a in self.air:q+=a.g
        cheese=self.block+self.cheese.sum()+self.cheeseLost+sum(c.g for c in self.flying)
        return np.r_[q-issue,cheese-140]
    def heat(self):
        # Pan base to wet bulk with vapour/condensation and drying-dependent interface.
        p=self.soup[0]
        g=p.sum()
        h=.05
        self.energy+=self.watts*h
        fluids=p[6:].sum()
        wet=clip((p[2]-355)/350+fluids/160)
        K=min(125.,g*.28)*(1 if fluids else .48)
        q=K*(self.wall-self.T)
        self.wall+=h*(self.watts-3.45*(self.wall-21)-q)/810
        C=max(12.,3.88*g-1.73*(p[0]+p[1]))
        self.T+=h*(q-(1.95 if self.sealed else 3.35)*(self.T-21))/C
        if p[0] and self.T>32 and self.fat<1:
            df=min(1-self.fat,(self.T-32)*C/(p[0]*68))
            self.fat+=df
            self.T-=df*p[0]*68/C
        limit=99.4+(1-wet)*17.
        self.steam=0.
        if self.T>limit and (p[2]>240 or fluids>0):
            # Reflux through lid returns enthalpy to the room at the lid.
            dm=min(max(0,p[2]-235)+fluids,(self.T-limit)*C/2260)
            self.T-=dm*2260/C
            self.boil=dm/h
            if self.sealed:dm*=.17
            if fluids>0:
                frac=min(1,dm/fluids)
                self.vapor[6:]+=p[6:]*frac
                p[6:]*=1-frac
            else:
                p[2]-=dm
                self.vapor[2]+=dm
            self.steam=dm/h
        else:self.boil=0.
        if fluids>400 and self.sealed and self.T>=96:self.simmer+=h
        if p[2]:
            # Conduction from hot patches on the base, through exposed wet layers to cores.
            a=self.where==10
            drive=self.T+max(0,self.wall-self.T)*(.06+.48*(1-self.layer)**2)*(1-.8*wet)
            self.skin+=a*h*((drive-self.skin)*self.rates*.61-(self.skin-self.core)*.16)
            self.core+=a*h*(self.skin-self.core)*self.rates*.18
            self.soft+=a*h*np.maximum(self.core-68,0)*(.000265*self.rates)*(1-self.soft)
            browning=np.maximum(0,self.skin-100.5)*.000184*(1-wet*.89)*self.rates*(1+p[3]*.07)
            self.gold+=a*h*browning*(1-self.gold)
            self.fond+=float((a*browning).mean())*h*(1-self.fond)
            shear=self.stir*min(1,fluids/65)
            lift=min(self.fond,h*self.fond*(shear*1.4+min(1,fluids/200)*.003))
            self.fond-=lift
            self.extracted+=lift
            self.roux+=h*clip(p[5]/16)*self.stir*clip((self.T-54)/38)*(1-self.roux)*1.9
            self.dispersion+=h*clip(fluids/200)*self.roux*(.65*self.stir+.004)*(1-self.dispersion)
        if self.ladle.parts.sum()>0:self.ladle.T-=h*(self.ladle.T-21)*1.5/(4*self.ladle.parts.sum()+65)
        if self.power or self.coil>21.01 or self.soup[1:].sum()>0:
            self.gratin(h)
    def gratin(self,h):
        # Surface cells, heatsink crumb, radiative flux, evaporation and latent melt.
        self.coil+=h*((740. if self.power else 21.)-self.coil)/(9 if self.power else 19)
        ix=self.b-self.grill.p
        view=np.clip((.238-abs(ix[:,0]))*36,0,1)*np.clip((.219-abs(ix[:,1]))*25,0,1)
        view*=np.clip((.16/np.maximum(.12,-ix[:,2]))**2,0,1.2)
        rad=5.67e-8*((self.coil+273)**4-(self.skinB+273)**4)
        power=np.maximum(rad,0)*.000235*.70*view[:,None]*self.vary
        self.flux=power.sum()
        mass=self.soup[1:].sum(1)
        exchange=6.4*(self.water-self.glaze)
        self.glaze+=h*(exchange-1.25*(self.glaze-21))/(tare[1:]*830)
        self.water-=h*(exchange+2.9*(self.water-21))/(3.95*mass+1)
        cond=(self.skinB-self.crumb[:,None])*.014
        evap=np.minimum(np.maximum(0,.23-self.dry),h*np.maximum(0,self.skinB-92)*.000023)
        self.dry+=evap
        cover=np.clip(self.cheese/.66,0,1)
        bridge=(self.top-self.skinB)*.031*cover
        self.skinB+=(h*(power*(1-cover)+bridge-cond-.005*(self.skinB-21))-2260*evap)/1.97
        self.crumb+=h*(cond.sum(1)-.11*(self.crumb-21))/(bread_g*2.4)
        self.toast+=h*np.maximum(self.skinB-120,0)*.00083*(1-self.toast)
        self.top+=h*(power*cover-bridge-.009*cover*(self.top-21))/(self.cheese*2.76+.12)
        df=np.minimum(1-self.melt,np.maximum(0,self.top-53)*.0038*h)
        self.melt+=df
        self.top-=df*16
        self.brown+=h*self.melt*np.maximum(0,self.top-119)*.00062*(1-self.brown)
        for j in np.flatnonzero(self.support>0):
            d=self.support[j]
            # Capillary uptake slows after grilling. Subtract each constituent from free broth.
            target=bread_g[j]*.86
            take=min(self.soup[d].sum(),h*(target-self.sip[j].sum())*(.0032-.00205*self.toast[j].mean()))
            take=max(0,take)*clip(self.lift[j]*3)
            dm=self.soup[d]*(take/max(.01,self.soup[d].sum()))
            self.sip[j]+=dm
            self.soup[d]-=dm
            q=.36*(self.water[d-1]-self.crumb[j])
            self.crumb[j]+=h*q/(bread_g[j]*2.6)
            self.water[d-1]-=h*q/(4*mass[d-1]+1)
    def drop(self,c,amount):
        total=c.parts.sum()
        if amount<=0 or total<.000001:return
        g=c.parts*min(amount/total,1)
        remain=c.parts-g
        who=np.empty(0,int)
        if g[2]>0:
            ids=np.flatnonzero(self.where==c.key)
            n=round(len(ids)*g[2]/c.parts[2])
            who=ids[:n]
            self.serial+=1
            self.where[who]=-self.serial
        c.parts=remain
        width=min(.038,c.r*.46)
        deviation=self.rng.uniform(-1,1) if c.key not in (1,6,7,8) else .09*m.sin(self.k)
        vel=c.v+X*(.14+.32*min(.28,c.head))+Y*deviation*.09-Z*.07
        self.air.append(NS(g=g,p=c.p.copy()+Y*width*deviation,v=vel,T=c.T,who=who,src=c.key,age=0.))
    def fly(self,h):
        for index in range(len(self.air)-1,-1,-1):
            a=self.air[index]
            a.v-=Z*(G*h)
            a.p+=h*a.v
            a.age+=h
            d=int(np.argmin(((self.base[:,:2]-a.p[:2])**2).sum(1)))
            level=self.levels()[d]
            if d==0 and a.src==2:level+=.000036*self.soup[0,2]*(1-self.soft.mean())
            if a.p[2]>level:continue
            self.air.pop(index)
            if norm(a.p[:2]-self.base[d,:2])>=radius[d]:
                self.lost+=a.g
                self.where[a.who]=-900000
                continue
            self.where[a.who]=d+10
            if len(a.who):
                rel=(a.p[:2]-self.base[d,:2])/radius[d]
                self.spin[a.who]=m.atan2(rel[1],rel[0])+self.rng.normal(0,1.42,len(a.who))
                self.rad[a.who]=np.clip(norm(rel)+self.rng.normal(0,.43,len(a.who)),.05,1)**.65
                if a.src==8 and d>0:
                    # The jet spreads at impact. Advect slivers out of its
                    # core, with angular dispersion and area-weighted radii.
                    spread=clip(-a.v[2]*.65)*self.dispersion
                    q=self.pieces[a.who]
                    self.rad[a.who]+=.92*spread*(np.sqrt(q[:,1])-self.rad[a.who])
                    self.spin[a.who]+=spread*6.28*(q[:,4]-.5)
            t=self.T if d==0 else self.water[d-1]
            g=self.soup[d].sum()
            temp=(t*g+a.T*a.g.sum())/(g+a.g.sum())
            if d==0:
                self.T=temp
                if a.g[7] and self.firststock is None:
                    self.firststock=[self.soup[0,2],self.gold.mean(),self.soft.mean(),self.k]
            else:self.water[d-1]=temp
            self.soup[d]+=a.g
            j=abs(a.v[2])*a.g.sum()*.001
            self.impulses[d]+=j
            self.ripple[d]=min(1,self.ripple[d]+j*12)
            self.noise[1]+=j
    def pour(self,c):
        if c.a<.005 or not c.active or c.parts.sum()<.000001:return
        h=c.overflow()
        if h>0 and c.key==8:
            # At 60 Hz shed just the part above the gravity-low rim.
            # This makes the remaining liquid plane meet the actual pouring edge.
            self.drop(c,h*m.pi*c.r**2*1e6*cup.DENSITY)
            return
        if h>0:
            # Torricelli outflow through wetted rim, with granular angle of repose above.
            area=min(h,c.r)*c.r*(.27 if c.key in (6,7) else .83)
            flow=area*(2*G*h)**.5*1e6
            if c.a>1.57 and c.key in (0,2,3,4,5) or c.a>1.56 and c.key in (1,6,7,8):
                flow=max(flow, .75*c.cap)
            self.drop(c,flow/60)
    def scoop(self,c):
        # Advance a low edge under the moving surface. Width integral of swept
        # inflow plus hydrostatic head, limited by storage and pan inventory.
        edge=c.p
        rel=edge[:2]-self.base[0,:2]
        if norm(rel)>.11 or c.a<.032:return
        pool=self.soup[0].sum()
        if pool<=0:return
        depth=self.levels()[0]-edge[2]
        if depth<=0:return
        self.submerged=True
        if c.a>1.22:return
        room=min(c.cap*cup.DENSITY,cup.DOSE)-c.parts.sum()
        opening=min(c.h,depth)
        flux=1e6*opening*1.68*c.r*(max(0,c.v[0])+1.03*m.sqrt(2*G*depth))
        g=min(pool,room,flux/60)
        if g<=.00001:return
        mix=self.soup[0]*(g/pool)
        c.T=(c.T*c.parts.sum()+self.T*g)/(c.parts.sum()+g)
        self.soup[0]-=mix
        c.parts+=mix
        ids=np.flatnonzero(self.where==10)
        n=len(ids)-round(N*self.soup[0,2]/max(.0001,issue[2]-self.vapor[2]))
        if n>0:
            r=.082*self.rad[ids]
            ds=(r*np.cos(self.spin[ids])-rel[0])**2+(r*np.sin(self.spin[ids])-rel[1])**2
            self.where[ids[np.argsort(ds)[:n]]]=8
        self.noise[1]+=g*.00036
        self.ripple[0]=.56

    def millstep(self):
        tool=self.mill
        press=7.5 if self.motor and self.block>self.stop_g else 0.
        drag=.014*self.omega+.024*press*(self.omega>0)
        self.omega=max(0.,self.omega+(.62*self.motor-drag)*H/.0023)
        self.turn+=self.omega*H
        # Hand-cranked drum, four staggered rows. Only loaded tooth travel cuts.
        self.cutwork+=.024*press*self.omega*H
        self.noise[3]+=press*self.omega*H
        while self.cutwork>.132 and self.block>self.stop_g+.00001:
            self.cutwork-=.132
            g=min(.25,self.block)
            self.block-=g
            # Three staggered cutters share the measured bite. Preserve
            # work per gram, let the three distinct chips fall independently.
            self.teeth+=1
            phase=self.turn*2.49
            frac=.31+.064*m.sin(self.teeth*2.4)
            for i,share in enumerate((frac,.33,.67-frac)):
                a=phase+i*2.0944+.24*m.sin(self.teeth*5.11+i)
                skew=2.399963*(self.teeth*3+i)
                p=tool.p+A([.012*m.sin(a),.027*m.cos(a*1.78),0])
                v=tool.v+A([.024*m.cos(skew),.042*m.sin(a*2),-.10])
                self.flying.append(NS(g=g*share,p=p,v=v,a=a+skew))
        for i in range(len(self.flying)-1,-1,-1):
            f=self.flying[i]
            f.v-=H*G*Z
            f.p+=H*f.v
            j=int(np.argmin(((self.b[:,:2]-f.p[:2])**2).sum(1)))
            dx,dy=f.p[:2]-self.b[j,:2]
            sector=int((m.atan2(dy*.43,dx)%(2*m.pi))*6/m.pi)
            if f.p[2]<=self.b[j,2]+.018+.00054*self.cheese[j].sum():
                self.flying.pop(i)
                if (dx/.022)**2+(dy/.048)**2<1:
                    self.cheese[j,sector]+=f.g
                    self.curls[j].append((dx,dy,f.a,sector,f.g))
                else:self.cheeseLost+=f.g
    def breadstep(self,levels,masses):
        from .surfaces import pad_stops
        c=self.tong
        # Two spring-backed jaws. The motor can travel beyond first contact,
        # but only 6% of that stroke compresses silicone against the crust.
        j=self.hold
        if j<0 and (self.close or self.compression.any()):
            near=int(np.argmin(((self.b-c.p)**2).sum(1)))
            if norm(self.b[near]-c.p)<.006:j=near
        stops=pad_stops(self,j) if j>=0 else 0.
        goal=stops-.0033 if self.close and j>=0 else self.open_stop
        self.jaw+=np.clip(goal-self.jaw,-.078*H,.078*H)
        self.compression=np.maximum(0.,stops-self.jaw)
        self.pads=self.jaw+.94*self.compression
        pinch=min(5.,1000*self.compression.min())
        if self.close and pinch>=.30:self.hold=j
        if pinch<=0:self.hold=-1
        self.contact=0
        for j in range(8):
            if self.support[j]<0 and j!=self.hold and self.b[j,2]<=rack[j,2] and not self.bv[j].any():continue
            mass=masses[j]
            p=self.b[j]
            v=self.bv[j]
            self.pressure[j]=self.lift[j]=0.
            f=-G*mass*Z
            if self.hold==j:
                self.pressure[j]=pinch
                applied=limited((c.p-p)*74+(c.v-v)*2.1,1.22*self.pressure[j])
                f+=applied
                self.contact=applied[2]
            d=int(np.argmin(((self.base[1:,:2]-p[:2])**2).sum(1)))+1
            r=norm(self.base[d,:2]-p[:2])
            if r<.049:
                immersion=levels[d]-p[2]
                if immersion>0:
                    self.lift[j]=max(0,1007*G*.00309*min(.0185,immersion)-1.59*v[2])
                    f+=self.lift[j]*Z
                    f[:2]-=v[:2]*.78
                    if self.support[j]!=d:
                        self.noise[2]+=mass*abs(v[2])
                    self.support[j]=d
                    self.seat[j]=immersion
                ground=self.base[d,2]+bottom[d]
            else:
                ground=table
                if norm(p[:2]-rack[j,:2])<.055:ground=rack[j,2]
            v+=H*f/mass
            p+=H*v
            if p[2]<ground:
                p[2]=ground
                v[:]=0
    def advance(self,ratio):
        self.impulses.fill(0)
        self.extra.fill(0)
        self.noise.fill(0)
        self.ripple*=.917
        self.stir=0.
        self.sealed=bool(norm(self.lid.p-(self.base[0]+Z*.132))<.002)
        live=[c for c in self.tools if c.active]
        bake=self.tong.active or self.support.max()>0
        levels=self.levels()
        mass=self.breadmass()
        for sub in range(12):
            for c in live:
                resistance=normal=extra=0.
                if c is self.spoon:
                    gap=c.p[2]-self.base[0,2]-bottom[0]
                    if norm(c.p[:2]-self.base[0,:2])<.09 and gap<.00035:
                        normal=clip(-1320*gap-4*c.v[2],0,6)
                        speed=norm(c.v[:2])
                        resistance=.29*normal+.7*speed
                        self.extra[0]+=normal/12
                        self.stir+=min(1,speed*3.6)*normal/12
                        self.scrape+=H*normal*speed
                        self.noise[0]+=H*resistance*speed
                if c is self.tong:normal=-self.contact
                if c is self.mill:extra=self.block*.001
                c.drive(sub,normal,resistance,extra)
                if c is self.ladle and self.mixer:
                    # Actual revolved outer wall: minimum over the pan-facing meridian.
                    zmin=c.p[2]-self.base[0,2]-bottom[0]+cup.gap(c.a)
                    self.min_clear=min(self.min_clear,zmin)
                if sub%4==3 and c.key<=8:
                    if c is self.ladle and self.mixer:self.scoop(c)
                    else:self.pour(c)
            if sub%4==3 and self.air:self.fly(1/60)
            if bake:self.breadstep(levels,mass)
            if self.mill.active or self.flying:self.millstep()
        if self.stir>0:
            r=self.spoon.p[:2]-self.base[0,:2]
            lateral=m.atan2(r[1],r[0])
            contact=.4+.6*np.maximum(0,np.cos(self.spin-lateral))
            self.spin+=.06*self.stir*(.45+self.rates)*contact
            self.layer=(self.layer+.037*self.stir*contact)%1
            self.rad+=.023*self.stir*np.sin(self.spin*2+self.layer*6)
            self.rad=np.clip(self.rad,0,1)
            self.ripple[0]=min(1,self.stir)
        for i in range(ratio):self.heat()
        self.seconds+=ratio*.05
        self.k+=1
        self.step_load()
        self.noise[4:]=[self.boil+min(1,self.steam),self.flux/500]
    def state(self):
        return dict(ladle_floor_clearance=self.min_clear,k=self.k,t=self.seconds,burner_W=self.watts,pan_C=self.wall,bulk_C=self.T,
            core_C=self.core.mean(),skin_C=[self.skin.min(),self.skin.max()],melted_butter=self.fat,
            soft=self.soft.mean(),gold=self.gold.mean(),scrape_J=self.scrape,fond=self.fond,extracted=self.extracted,
            roux=self.roux,broth=self.dispersion,steam_g_s=self.steam,simmer_s=self.simmer,first_stock=self.firststock,
            covered=self.sealed,retained_g=self.soup,evap_g=self.vapor,waste_g=self.lost,
            air_g=sum(a.g.sum() for a in self.air),crock_C=self.glaze,soup_C=self.water,
            ladle=self.ladle.parts,ladle_g=self.ladle.parts.sum(),ladle_ml=self.ladle.volume(),
            ladle_rim_ml=self.ladle.cap,ladle_working_g=cup.DOSE,inventory_error_g=self.error(),input_left_g=[c.parts.sum() for c in self.tools[:8]],
            payload_N=self.force,levels_m=self.levels(),onion_locations=np.bincount(self.where.clip(0),minlength=15),
            heater_C=float(self.coil),heater_over_cK=bool(self.coil>382.2),toast=self.toast.mean(1),surface_C=self.skinB.mean(1),dry_g=self.dry.sum(1),
            immersion_m=self.seat,buoyant_N=self.lift,bread_N=self.breadmass()*G,bread_origin_m=self.b,
            speed=np.linalg.norm(self.bv,axis=1),grip_N=self.pressure,support=self.support,
            tong_half_spans_m=self.pads,tong_stroke_m=self.compression,tong_hold=self.hold,
            uptake_g=self.sip.sum(1),block_g=self.block,cut_bites=self.teeth,
            shreds_per_toast=[len(curls) for curls in self.curls],airborne_shreds=len(self.flying),
            airborne_cheese_g=sum(chip.g for chip in self.flying),grater_rad_s=self.omega,grating_loss_g=self.cheeseLost,cheese_g=self.cheese.sum(1),
            gratin_C=self.top.mean(1),melt_g=(self.melt*self.cheese).sum(1),brown=(self.brown*self.cheese).sum(1),
            tools={c.key:[c.p,c.v,c.a,c.f,c.torque,c.work,c.mass()] for c in self.tools if c.active},
            events=self.noise)
