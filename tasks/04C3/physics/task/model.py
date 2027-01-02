"""04C3 reduced-order contact and thermal solver. Units m kg s N; lot accounting in g."""
from pathlib import Path
import json, math, numpy as np
from math import pi, sin, cos, exp
from . import transfers as flow
from .grasp import Sticks
from .packing import Packing, supports, contact_buffers
from .herbs import foot
L=json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
G={k:v['total_g'] for k,v in L.items()}
A=np.array
B=A([1.786,-.506,.945]); PAN=A([1.784,-.853,.992]); PL=A([1.772,-.166,.934])
M=A([2.087,-.549,.934]); S=A([2.064,-.338,.934])
HERB=B+[-.134,.129,.002]; LEEK=B+[.045,.136,.010]
DOCK=PAN+[.311,0,.047]; COVER=PAN+[0,0,.047]
R=np.repeat([.0218,.0224,.0209],2)
D=np.repeat([.099,.104,.098],2)
# Reserve both the full 119 mm edge and the raised grip between rows.
# Use the same stations for initial stock, trim, spread, slit and pickup.
ROW=(-.129,-.037,.055)
RAW=A([B+[-.043,ROW[i//2],R[i]] for i in range(6)])
PREP=A([B+[(-.069,.089)[i%2],ROW[i//2],0] for i in range(6)])
FRY=A([PAN+[.055*(2*(i%2)-1),.052*(i//2-1),0] for i in range(6)])
SERVE=A([PL+[(.055+.0015*(i//2==1))*(2*(i%2)-1)+(.002,-.001,.001,-.002,.003,-.003)[i],.051*(i//2-1)+(.002,-.002,.001,-.001,.002,.001)[i],0] for i in range(6)])
MINCE=A([M+[.029*(i%3-1),.018*(2*(i//3)-1),.011] for i in range(6)])
SAUCE=('sake','sugar','soy_sauce','grated_ginger')
DOSES=('salt','black_pepper',*SAUCE,'potato_starch','vegetable_oil')
CUPS={k:A([2.201+.058*(j%2),-.59+.08*(j//2),.934]) for j,k in enumerate(DOSES)}
KN,SP,LID,ON,SH,SB,SIEVE=range(12,19)
names=['half%d'%i for i in range(6)]+['pork%d'%i for i in range(6)]+['knife','spoon','cover','onion','shiso','sauceBowl','sifter']
CUP={k:j+len(names) for j,k in enumerate(DOSES)}
names+=['cup_'+k for k in DOSES]
CUP_TARE=.039
SIFT_STAND=A([2.106,-.246,1.021])
PARK=A([2.105,-.083,1.118])
def neck(i):
    x=.068;j=i//2
    return R[i]*(.63+.08*x/.15)*(1+.024*sin(7*x+2.2*j)+.014*sin(11*x-1.8*j))
def neck_curve(i):
    x=.068;j=i//2
    return (-1)**i*((.0015,.0028,-.0012)[j]*sin(x*pi)+.00065*sin(7*x+j))
def start():
    return np.vstack((RAW,MINCE,PARK,PARK+[0,-.08,0],DOCK,LEEK,HERB,S,PARK+[0,-.16,0],*CUPS.values()))
def norm(v):return math.sqrt(float(v@v))
def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))
def dumps(x):return json.dumps(x,default=encode,allow_nan=False,separators=(',',':'))
def ramp(v):return max(0.,min(1.,v))
def smooth(t):
    u=ramp(t)
    return u*u*(3-2*u)
def blend(a,b,u):return a+(b-a)*smooth(u)
def flight(a,b,u,h=1.104):
    # Retract clear of rim before traversing. Descent begins over destination.
    p=blend(a,b,(u-.20)/.6)
    p[2]=blend(a[2],h,u/.24) if u<=.5 else blend(h,b[2],(u-.76)/.24)
    return p

class Batch:
    def __init__(self,failure='',scale=1):
        self.failure=failure
        self.scale=scale
        self.p=start(); self.v=np.zeros_like(self.p)
        self.mass=A([*(np.repeat(L['aubergine']['body_masses_g'],2)-5)/2,*([100/6]*6),132,36,502,36.001,3.78,162,40,*([CUP_TARE*1000]*8)])/1000
        self.base_mass=self.mass.copy()
        self.mass[19:]+=A([G[k] for k in DOSES])/1000
        self.sticks=Sticks()
        self.contact=Packing()
        self.herb_on=-1
        self.herb_gap=0.
        self.charge=np.zeros(len(names))
        self.omega=np.zeros(len(names))
        self.pour_torque=np.zeros(len(names))
        self.pour_work=np.zeros(len(names))
        self.lifted={}
        self.events=[]
        self.packets=[]
        self.sifter_g=0.
        self.leek_g=0.
        self.spill_g=dict.fromkeys((*DOSES,'sauce'),0.)
        self.impact_N=0.
        self.snag_N=0.
        self.ejected_sauce=0.
        self.wilt=0.
        self.leaf_C=21.
        self.puddle=np.zeros(6)
        self.film=np.zeros((6,2))
        self.film_solids=np.zeros((6,2))
        self.held=False
        self.overcut=np.zeros(6)
        self.incisions=np.zeros(6)
        self.lift_tool=False
        self.limits=A([*([5.]*6),*([1.55]*6),26,15,38,3,.4,19,5,*([6.]*8)])
        self.angle=np.tile([pi/2,-pi/2],3)
        self.w=np.zeros(6); self.gap=np.zeros(6); self.strain=np.zeros(6)
        self.hinge=np.ones(6,bool);self.cut=np.zeros(3); self.trim=np.zeros(3)
        self.notch=np.zeros(6);self.leafcut=0;self.leekcut=0;self.petiole=False
        self.dust=np.zeros(6); self.pack=np.zeros(6);self.slip=np.zeros(6)
        self.bond=np.zeros(6,bool);self.shed=np.zeros(6,bool)
        self.bowl=True; self.sprigs=False; self.onion_in=0.
        self.reserve={k:G[k] for k in DOSES}; self.dispensed=dict.fromkeys(DOSES,0.)
        self.tack=self.stir=self.shear=self.mix_angle=0.
        self.T=np.tile([21.,21.,21.,6.,6.],(6,1)) # face, sponge, skin, pork surface, pork centre
        self.set=np.zeros(6); self.brown=np.zeros((6,2));self.soft=np.zeros(6)
        self.evap=np.zeros((6,2));self.oil=np.zeros(6);self.coat=np.zeros(6)
        self.pan=self.lid=self.liquid=self.plate=21.
        self.sauce=self.boil=self.heat=self.power=self.hiss=self.wet=self.solute=self.splash=0.
        self.energy=0.;self.covered=np.zeros(2);self.inpan=np.zeros(6,bool)
        self.served=np.zeros(6,bool);self.garnished=False
        self.yaw=0.;self.t=0;self.material_t=0.;self.tag='reset';self.i=-1;self.u=0.
        self.total_work=np.zeros(len(names));self.torque=np.zeros(6)
        self.support=np.zeros(len(names));self.bond_load=np.zeros(6);self.shear_peak=np.zeros(6)
        self.rack={KN:PARK,SP:PARK+[0,-.08,0],SIEVE:PARK+[0,-.16,0]}
        self.dose=0.;self.hit=0.;self.scrape=0.;self.rattle=0.
        self.force=np.zeros_like(self.p); self.fext=self.force.copy()
        self.cuts=[]; self.periods=[];self.overheat=False;self.delivery=None
        self.landmarks=np.stack((B,PAN,PL,M,foot,COVER,DOCK,LEEK,HERB,S,
                                 self.rack[KN],self.rack[SP],self.rack[SIEVE]))
        assert len(names)==27 and (KN,SP,LID,ON,SH,SB,SIEVE)==tuple(range(12,19))
    def begin(self,tag,i,n):
        self.tag=tag;self.i=i;self.n=n;self.a=self.p.copy();self.a0=self.angle.copy()
        self.local=0;self.done=0.;self.dose=0.;self.prevz=self.p[KN,2]
        self.mclock=self.scale if tag in ('heat','sear','reverse','reduce') else 1
        self.held=False
        self.lift_tool=False
        self.sticks.tick()
        self.pour_torque.fill(0.)
        self.u=0.
        self.periods.append(dict(stage=tag,index=i,start=self.t,count=n,material_s=n*self.mclock/20))
    def target(self,k):
        if k=='potato_starch':return self.p[SIEVE]
        if k in SAUCE:return self.p[SB]
        return PAN if k in ('vegetable_oil','sauce') else M
    def empty_vessel(self,dt):
        bowl=self.tag=='pour'
        k='sauce' if bowl else self.tag
        j=SB if bowl else CUP[k]
        tilt=self.charge[j]
        if not self.held or self.support[j]>.001 or tilt<.1:return
        r,h=(flow.BOWL_R,flow.BOWL_H) if bowl else (flow.RIM,flow.HEIGHT)
        origin=flow.lip(self.p[j],tilt,r,h)
        dst=self.target(k).copy()
        if k in SAUCE:dst[2]+=.006
        if k in ('salt','black_pepper'):dst[2]+=.025
        if origin[2]<dst[2]:return
        initial=sum(self.dispensed[l] for l in SAUCE) if bowl else G[k]
        stock=initial-self.ejected_sauce if bowl else self.reserve[k]
        if stock<1.e-8:return
        repose=.47 if k in ('potato_starch','sugar','salt','black_pepper','grated_ginger') else 0.
        hold=flow.retained(r,h,max(0.,tilt-repose),flow.DENSITY[k])
        heel=.012*initial if bowl else 0.
        # Grains slide as a bed once the cup has inverted.
        if tilt>1.62:hold=0.
        dm=min(max(0.,stock-max(heel,hold)),dt*initial*(2.1 if bowl else 3.85)*max(0.,sin(tilt-repose)))
        if dm<=1.e-10:return
        if self.dose==0:self.events.append([self.t,'lip',k,stock,origin.copy(),tilt])
        self.dose+=dm
        if bowl:self.ejected_sauce+=dm
        else:self.reserve[k]-=dm
        v=self.v[j].copy()+[-.068,0,-.10]
        catch=.022 if k=='potato_starch' else .13 if k in ('sauce','vegetable_oil') else .059
        self.packets.append((k,dm,origin,v,dst,catch))
    def catch(self,f,dt,k,m,x,v,target,r):
        if norm(x[:2]-self.target(k)[:2])>r:
            self.spill_g[k]+=m
            return
        self.splash+=m
        impact=-v[2]*m*.001/dt
        self.impact_N+=impact
        if k=='sauce':
            self.liquid=(self.wet*self.liquid+21*m)/(self.wet+m)
            self.sauce+=m;self.wet+=m;self.solute+=.24*m
        elif k=='potato_starch':
            f[SIEVE,2]-=impact
            self.sifter_g+=m
        else:
            self.dispensed[k]+=m
            if k in SAUCE:f[SB,2]-=impact
            elif k in ('black_pepper','salt'):f[6:12,2]-=impact/6
    def remass(self):
        # Onion becomes distributed inclusions under measured shear. A 1 mg
        # numerical marker remains on the now-empty node, never counted as food.
        self.mass[ON]=(G['long_onion']-self.leek_g)*.001+1e-6
        self.mass[SH]=(G['shiso']-.18*self.petiole)*.001
        self.mass[6:12]=((100+self.leek_g+self.dispensed['salt']+self.dispensed['black_pepper'])/6-self.evap[:,1])*.001
        self.mass[:6]=self.base_mass[:6]+(self.dust+self.coat+self.oil-self.evap[:,0])*1e-3
        self.mass[SB]=self.base_mass[SB]+(sum(self.dispensed[k] for k in SAUCE)-self.ejected_sauce)*.001
        self.mass[SIEVE]=self.base_mass[SIEVE]+self.sifter_g*.001
        for k,j in CUP.items():self.mass[j]=CUP_TARE+self.reserve[k]*.001
    def loads(self):
        mix=np.linalg.norm(self.p[6:12,:2]-M[:2],axis=1)<.076
        return dict(onion_free_g=G['long_onion']-self.leek_g,onion_bound_g=self.leek_g,
                    onion_node_N=self.support[ON],mix_food_N=self.support[6:12][mix].sum()+self.support[ON]*float(norm(self.p[ON,:2]-M[:2])<.077),
                    sauce_bowl_net_g=(self.mass[SB]-self.base_mass[SB])*1000,
                    bowl_support_N=self.support[SB],cup_support_N=self.support[19:],cup_content_g=self.reserve,
                    airborne_g=sum(a[1] for a in self.packets),sifter_g=self.sifter_g,loss_g=self.spill_g,
                    flight=[(k,m,x,v) for k,m,x,v,_,_ in self.packets],impact_N=self.impact_N,
                    pan_food_N=self.support[:6][self.inpan].sum()+.00981*(self.wet+self.dispensed['vegetable_oil']-self.oil.sum()),
                    plate_food_N=self.support[:6][self.served].sum()+self.puddle.sum()*.00981)
    def pinch(self,f,dt):
        i=self.i;tag=self.tag
        if tag=='garnish':
            if self.leafcut<20:return
            goal=PAN+[.003,0,.002] if self.failure=='herb_pan' else self.p[3]+[.001,0,.001]
            self.sticks.contact(self,f,SH,goal,0.,0.,0.,.015,.008,dt)
            return
        roll=pi if tag in ('flip','glaze') or (tag=='plate' and i in (0,3,4)) else 0.
        goal=(SERVE if tag=='plate' else FRY)[i].copy()
        if cos(self.a0[i]+roll)<0:goal[2]+=R[i]*(1-.07*self.soft[i])+.98*self.gap[i]
        r=neck(i)*(1-.032*self.soft[i])
        y=neck_curve(i)*(1-.032*self.soft[i])
        self.sticks.contact(self,f,i,goal,roll,-.432*D[i]*(1-.033*self.soft[i]),y,r*cos(.29),r*sin(.29),dt)
    def contacts(self,f,active,dt,buffers):
        p,v,m=self.p,self.v,self.mass
        tag,i,u=self.tag,self.i,self.u
        supports(self,f,active,dt,buffers)
        N=self.support
        if tag in ('trim','halve','slit','destem','shred','mince'):
            self.fracture(dt,f)
        if tag=='onion' and norm(p[ON]-M)<.035 and self.leekcut>=30:self.onion_in=G['long_onion']
        if tag in DOSES or tag=='pour':self.empty_vessel(dt)
        if tag=='dust' and norm(p[SIEVE,:2]-p[i,:2]-[.022,0])<.025 and self.notch[i]>.84 and self.gap[i]>.014 and p[SIEVE,2]-p[i,2]<.078:
            dm=max(0,min(self.sifter_g,1-self.dose,4*dt))
            self.dust[i]+=.964*dm;self.dose+=dm
            self.sifter_g-=dm
            self.dispensed['potato_starch']+=dm
        self.impact_N=0.
        if self.packets:
            self.packets=flow.arc(self.packets,dt,lambda *args:self.catch(f,dt,*args))
        if tag in ('knead','stir'):
            cen=M if tag=='knead' else S
            if norm(p[SP]-cen)<.046 and .0001<p[SP,2]-cen[2]<.029:
                speed=norm(v[SP])
                drag=min(3.7,speed*(6 if tag=='knead' else 1.45))
                f[SP]-=v[SP]*(drag/(speed+1.e-6))
                work=speed*drag*dt;self.scrape+=work
                if tag=='knead':
                    self.shear+=work
                    self.mix_angle+=speed*dt*3.
                    if self.onion_in and norm(p[ON,:2]-M[:2])<.077:
                        self.leek_g=self.onion_in*ramp(self.shear/.48)
                    salt=self.dispensed['salt']/G['salt']
                    self.tack=1-exp(-self.shear*2.7*salt)
                    r=p[6:12,:2]-M[:2]
                    tang=np.stack((-r[:,1],r[:,0]),axis=1)
                    f[6:12,:2]+=.01666*(240*(MINCE[:,:2]-p[6:12,:2])+50*(speed*4*tang-v[6:12,:2]))
                else:self.stir=1-(1-self.stir)*exp(-work*21)
        self.garnished=bool(self.herb_on>=0 and N[SH]>.005 and self.leafcut>=20)
        self.contact.solve(self,f,dt,SP,buffers)
        return f
    def fracture(self,dt,f):
        tag,i,u=self.tag,self.i,self.u
        x=self.p[KN];v=self.v[KN];z=x[2]-B[2]
        if u<.125 and tag not in ('shred','mince'):return
        if tag=='slit':
            rel=x-self.p[i]
            if abs(rel[1])<R[i] and .004<rel[2]<.015 and -.009<rel[0]<D[i]*.50 and v[0]<0:
                load=1.1+.7*(rel[0]>.042);f[KN,0]+=load
                self.notch[i]=max(self.notch[i],min(1.,1-2*rel[0]/D[i]))
                self.hit+=load*abs(v[0])*dt
                self.incisions[i]+=load*abs(v[0])*dt
            if abs(rel[1])<R[i] and .004<rel[2]<.015 and -.5*D[i]<rel[0]<0 and v[0]<0:
                load=.92
                f[KN,0]+=load
                self.overcut[i]=max(self.overcut[i],-rel[0])
                self.incisions[i]+=load*abs(v[0])*dt
                self.hit+=load*abs(v[0])*dt
                if self.overcut[i]>.47*D[i] and self.incisions[i]>.080:self.hinge[i]=False
            return
        if tag in ('trim','halve'):
            err=x[:2]-RAW[i,:2]
            if tag=='trim':err[0]+=D[i]*.5
            if norm(err)>.012:return
            h=R[i]*2
        else:
            c=LEEK if tag=='mince' else HERB
            if abs(x[1]-c[1])>.024:return
            h=.020 if tag=='mince' else .005
        if z<h and v[2]<0:
            load=(1.55 if z>h-.003 else .53) if tag in ('trim','halve') else .21
            f[KN,2]+=load;self.hit-=load*dt*v[2]
            frac=ramp((h-z)/(h-.0035))
            if tag=='trim':self.trim[i//2]=max(self.trim[i//2],frac)
            if tag=='halve' and self.trim[i//2]>.95:self.cut[i//2]=max(self.cut[i//2],frac)
            if z<.0039 and self.prevz>=B[2]+.0039:
                self.cuts.append([self.t,tag,x.copy(),load])
                if tag=='destem':self.petiole=True
                if tag=='mince':self.leekcut+=1
                if tag=='shred' and self.petiole:self.leafcut+=1
        self.prevz=x[2]
    def tilt(self):
        return self.charge[SB]
    def thermal(self,dt):
        if norm(self.p[SH,:2]-PAN[:2])<.14 and self.p[SH,2]<PAN[2]+.008 and self.wet>0:
            self.leaf_C+=(self.liquid-self.leaf_C)*dt*1.36
            self.wilt+=(1-self.wilt)*dt*max(0,self.leaf_C-43)*.034
        # Five finite volumes per half; pair fluxes cancel, boil-off carries latent heat.
        face,sp,skin,meat,core=self.T.T
        cap=np.stack((R*1020,R*3650,R*1030,np.full(6,30.),np.full(6,43.)),axis=1)
        paired=self.bond.astype(float)
        seated=norm(self.p[LID]-COVER)<.003
        down=np.clip(np.cos(self.angle),0.,1)
        if seated:
            self.covered[0]+=dt*float(np.mean(self.inpan*down))
            self.covered[1]+=dt*float(np.mean(self.inpan*(1-down)))
        contact=self.inpan*(.95+np.arange(6)*.017)
        air=21.+self.inpan*(min(94.,21+.66*max(0.,self.pan-21))-21)*(1. if seated else .17)
        qf=(self.pan-face)*contact*down*1.35
        qs=(self.pan-skin)*contact*(1-down)*1.05
        a=(face-sp)*.71;b=(skin-sp)*.56
        g=(sp-meat)*paired*.56;h=(face-meat)*paired*.23
        k=(meat-core)*.48
        flux=np.stack((qf-a-h, a+b-g,qs-b,g+h-k,k),axis=1)
        flux+=(air[:,None]-self.T)*A([.074,.024,.088,.044,.005])
        self.lid+=dt*((min(self.pan,103)-self.lid)*float(seated)*2.35-(self.lid-21)*.55)/380
        rates=np.minimum(np.maximum(np.stack((np.maximum(face,skin)-94,meat-79),axis=1),0)*A([.00019,.00024]),np.maximum(0.,[6,3]-self.evap)/dt)
        self.evap+=rates*dt
        flux[:,0]-=rates[:,0]*2250*(face>=skin)
        flux[:,2]-=rates[:,0]*2250*(face<skin)
        flux[:,3]-=rates[:,1]*2250
        self.T+=dt*flux/cap
        self.set+=dt*(1-self.set)*np.maximum(0,core-57)*.0025
        self.soft+=dt*(1-self.soft)*np.maximum(0,sp-57)*.00042
        self.brown+=dt*(1-self.brown)*np.maximum(0,np.stack((face,skin),axis=1)-110)*.00031
        incoming=self.dispensed['vegetable_oil']-self.oil.sum()
        self.oil+=dt*contact*.0035*incoming/6
        target=228 if self.failure=='rush' else (169 if self.wet<.05 else 149)
        self.power=min(1005.,max(0.,(target-self.pan)*39.)) if self.heat else 0.
        self.energy+=dt*self.power
        bath=0.;steam=0.
        if self.wet>.01:
            bath=(self.pan-self.liquid)*11
            self.liquid+=dt*bath/(max(6,self.wet)*3.65)
            bp=99+8*self.solute/self.wet
            steam=min(max(0.,self.wet-self.solute*1.24),max(0.,self.liquid-bp)*self.wet*3.65/2250)
            self.liquid-=steam*2250/(self.wet*3.65)
            self.boil+=steam;self.wet-=steam
            thick=self.solute/self.wet
            pickup=np.minimum(self.wet/12,contact*(1-self.coat/6.1)*thick*dt*(.14+np.abs(self.w)*.32))
            pickup=np.maximum(0.,pickup)
            # Bath wets the downward side first, flow around the edge increases during a roll.
            side=.18+.64*down
            portions=np.stack([side,1-side],axis=1)*pickup[:,None]
            self.film+=portions
            self.film_solids+=portions*thick
            self.coat+=pickup;self.wet-=pickup.sum();self.solute-=pickup.sum()*thick
        if self.coat.any():
            # Surface film concentrates in the hot pan, then runs onto the plate.
            sides=self.T[:,[0,2]]
            water=np.maximum(0.,self.film-1.32*self.film_solids)
            loss=water*(1-np.exp(-np.maximum(0.,sides-83)*.00036*dt))
            self.film-=loss
            self.boil+=loss.sum()
            self.T[:,[0,2]]-=loss*2250/cap[:,[0,2]]
            drain=np.minimum(self.film,np.maximum(0.,self.film-1.1)*self.served[:,None]*dt*.39)
            self.film_solids*=1.-drain/np.maximum(1.e-8,self.film)
            self.film-=drain
            self.puddle+=drain.sum(axis=1)
            self.coat=self.film.sum(axis=1)
        self.pan+=dt*(self.power-qf.sum()-qs.sum()-bath-1.78*(self.pan-21))/(.72*890+2*self.dispensed['vegetable_oil'])
        self.hiss=steam/dt+float(rates.sum())+float(np.maximum(qf+qs,0).sum())*.00021
        self.plate+=dt*np.sum(self.served*(np.maximum(face,skin)-self.plate))*.00018
    def observe(self):
        return dict(tick=self.t,action=self.tag,i=self.i,u=self.u,p=self.p,v=self.v,angle=self.angle,w=self.w,
            snag_N=self.snag_N,packing=self.contact.record(),inpan=self.inpan,herb_on=self.herb_on,herb_gap_m=self.herb_gap,mass_kg=self.mass,sticks=self.sticks.record(),load=self.loads(),tilt_rad=self.charge,
            tip_torque_Nm=self.pour_torque,tip_work_J=self.pour_work,film_g=self.film,
            film_solids_g=self.film_solids,puddle_g=self.puddle,shiso_C=self.leaf_C,wilt=self.wilt,
            sweep_m=self.overcut,blade_work_J=self.incisions,reaction_N=self.support,external_N=self.fext,total_force_ex_gravity_N=self.force,
            torque_Nm=self.torque,work_J=self.total_work,skin_flesh_cuts=self.cut,trim=self.trim,slit=self.notch,
            leaf=self.leafcut,leek=self.leekcut,petiole=self.petiole,onion_g=self.onion_in,tack=self.tack,
            knead_J=self.shear,stir=self.stir,dust=self.dust,packed=self.pack,bond=self.bond,
            hinge=self.hinge,gap=self.gap,strain=self.strain,slip=self.slip,bond_N=self.bond_load,
            spill=self.shed,T=self.T,pan_C=self.pan,lid_C=self.lid,liquid_C=self.liquid,heat_W=self.power,
            set=self.set,soft=self.soft,brown=self.brown,evap_g=self.evap,oil_g=self.oil,
            sauce_g=self.sauce,coat_g=self.coat,boil_g=self.boil,wet_g=self.wet,solids_g=self.solute,
            reserve=self.reserve,dispensed=self.dispensed,cover_s=self.covered,plated=self.served,
            garnish=self.garnished,material_s=self.material_t,cut_J=self.hit,drag_J=self.scrape,lid_Ns=self.rattle,
            flow_g=self.splash,frying=self.hiss)
    def result(self):
        fill=(100+self.onion_in+self.dispensed['salt']+self.dispensed['black_pepper'])/6
        cooked=(self.T[:,4]>=72)&(self.set>.85)&self.bond&self.hinge&(self.brown[:,0]>.1)
        return dict(tick=self.t,positive=bool((cooked&self.served&(self.coat>.5)).all() and self.stir>.7 and self.garnished and self.tack>.7 and self.onion_in>0 and min(self.notch)>.84 and min(self.dust)>.85 and self.covered[0]>=299 and self.covered[1]>=149 and max(self.reserve.values())<.001 and self.sifter_g<.001 and max(self.spill_g.values())<.001 and self.wilt<.05 and self.leek_g>35.99 and not self.packets),
            cooked_filled_halves=int((cooked&self.served).sum()),initial_fill_per_half_g=fill,
            retained_filling_g=self.bond*(fill-self.evap[:,1]),peak_load_N=self.shear_peak,
            core_C=self.T[:,4],browned=self.brown[:,0],hinge=self.hinge,trim=self.trim,cut=self.cut,notch=self.notch,
            dust=self.dust,mixed=self.tack,stir=self.stir,onion_g=self.onion_in,leaf=self.leafcut,leek=self.leekcut,
            pack=self.pack,packing=self.contact.record(),herb_on=self.herb_on,herb_gap_m=self.herb_gap,bond=self.bond,spilled=self.shed,in_plate=self.served,garnish=self.garnished,
            covered_s=self.covered,pan_C=self.pan,heat_J=self.energy,oil_residue_g=self.dispensed['vegetable_oil']-self.oil.sum(),
            starch_board_g=self.dispensed['potato_starch']-self.dust.sum(),waste_cap_g=5*self.trim.sum(),waste_petiole_g=.18*self.petiole,
            sauce_bowl_g=sum(self.dispensed[k] for k in SAUCE)-self.sauce,coat_g=self.coat,pan_sauce_g=self.wet,
            vapor_g=self.boil+self.evap.sum(),mass_residual_sauce_g=self.sauce-self.wet-self.coat.sum()-self.boil-self.puddle.sum(),
            parent=[j//2 for j in range(6)],loads=self.loads(),events=self.events,spill_g=self.spill_g,
            pan_drip_plate_g=self.puddle,film_g=self.film,film_solids_g=self.film_solids,
            remaining=self.reserve,speed=max(np.linalg.norm(self.v[:12],axis=1)))
