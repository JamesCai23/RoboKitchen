"""SI mechanics, grams for the extensive material fields. No rendered-state input."""
from anatomy import *
from interfaces import Interfaces
import time, math, threading
HOME,AIR,HOT,REST,SERVE=0,1,2,3,4
def clamp(x):return np.clip(x,0.,1.)
def bounded(v,limit):
    return v*np.minimum(1.,limit/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10))
def ease(u):
    u=min(1.,max(0.,u));return u*u*(3-2*u)
def blade_matrix(angle,flat):
    return rot(angle)@rot(flat,1)
def lid_force(p,v,target):
    if target is None:return np.zeros(3)
    return bounded(.61*(1200*(target-p)-66*v+[0,0,9.81]),19.)
def signature(x):
    return [float(np.min(x)),float(np.mean(x)),float(np.max(x))]
class Batch:
    def __init__(self,trial):
        self.trial=trial
        self.local_events=threading.local()
        self.parts,self.cuts=build()
        self.k=A([b.lot for b in self.parts])
        self.q=A([b.portion for b in self.parts])
        self.n=n=len(self.k)
        self.loc=np.zeros(n,'i')
        self.p=A([b.home for b in self.parts]);self.v=self.p*0
        self.m0=A([b.mass for b in self.parts]);self.m=self.m0.copy()
        self.loss=np.zeros(n);self.fat=self.loss.copy();self.coat=self.loss.copy()
        self.rot=np.zeros((n,3))
        self.normal=np.zeros(n);self.tangent=np.zeros(n)
        self.index=[np.flatnonzero(self.k==a) for a in range(10)]
        self.ready=np.zeros(len(self.cuts),bool)
        self.fracture=np.zeros(len(self.cuts))
        self.T=np.repeat(np.where(np.isin(self.k,(CH,SA)),6.,21.)[:,None],3,axis=1)
        self.H=np.full(4,21.);self.coverT=21.;self.plate=21.
        self.phase=np.zeros((n,3));self.brown=np.zeros((n,2))
        self.water=np.zeros((n,2));self.split=np.zeros(n);self.crush=np.zeros(n)
        self.cp=A([3.45,3.85,3.85,2.9,3.45,1.92,1.7,1.45,3.9,4.18])[self.k]
        self.contact=A([.046,.044,.028,.03,.036,.12,.035,.021,.02,.022])[self.k]
        self.conduct=A([.011,.066,.05,.067,.065,.12,.075,.082,.04,.12])[self.k]
        self.evap=A([.00054,.00081,.00068,.00028,.00061,0,0,0,.00047,.00058])[self.k]
        self.w0=A([.72,.87,.91,.38,.61,0,0,.105,.93,1])[self.k]
        self.filmLoss=np.zeros(n);self.absorbed=np.zeros(n);self.fatOff=np.zeros(n)
        self.gas=0.;self.power=0.;self.heatJ=0.;self.material=0.
        self.covered=False; self.under=0.;self.used_plate=set();self.returned=set()
        self.lid=PARK.copy();self.lv=self.lid*0;self.lidtarget=None
        self.lidN=0.;self.angle=0.;self.wood=A([.718,-.79,.891])
        self.server=A([.55,-.782,.891]);self.knife=A([.507,-.108,1.043])
        self.ka=0.;self.flat=0.;self.kl=.084
        self.toolV={x:np.zeros(3) for x in ('knife','wood','server')}
        self.loads={};self.sounds={};self.turn=0.
        self.contacts=[];self.miss=0.;self.tick=0;self.volume=0.
        self.rng=np.random.default_rng(109); self.bed=np.zeros(n);self.stackZ=np.zeros(n)
        self.panxy=self.layout()
        self.wet=0.;self.oil=0.;self.film=0.;self.hiss=0.; self.bubbles=0.
        self.forcepeak=0.;self.work=0.;self.motion=None;self.maxerr=0.
        self.firstoil=False;self.stirred=0.;self.feed=0;self.exposed=0.
        self.bonds=Interfaces(self)
        self.impact_armed=False
        from decant import Cup
        self.cups={l:Cup(self,l) for l in CUPS}
        self.spout=None
        self.probes=[]
        self.vessel0=self.m0.sum()
    def layout(self):
        pts=np.zeros((self.n,2));rng=self.rng
        # Non-lattice seed for the force controller. End positions are integrated.
        for l,I in enumerate(self.index):
            for j,i in enumerate(I):
                sector=self.q[i]; a=(sector+.5)*pi/2
                J=np.sum(self.q[I[:j]]==sector)
                m=np.sum(self.q[I]==sector)
                if l==CH:
                    r=[.037,.082,.083,.119,.117][J]
                    a+=[-.08,-.488,.329,-.088,.561][J]+rng.uniform(-.025,.025)
                else:
                    r=np.sqrt((J+.54)/m)*(.094 if l==PE else .133)
                    a+=(((J*.618+.137*l)%1)-.5)*1.52+rng.uniform(-.072,.072)
                pts[i]=r*A([cos(a),sin(a)])
        return pts
    def sound(self,key,x,energy):
        row=getattr(self.local_events,'row',None)
        if row is not None:
            row.append(('sound',(key,x,energy)))
            return
        if energy<=0:return
        a,b=self.sounds.get(key,(0.,0.))
        self.sounds[key]=(a+energy,b+x*energy)
    def heat(self,dt):
        k=self.k; T=self.T;H=self.H
        inpan=self.loc==HOT;reserve=self.loc==REST
        zone=np.arange(self.n); rel=self.p[:,:2]-PAN[:2]
        z=(rel[:,0]>0).astype(int)+2*(rel[:,1]>0)
        r2=(rel**2).sum(1)
        self.material+=dt
        if self.covered and self.lidtarget is None:self.under+=dt
        water=inpan & ((k==TO)|(k==ST))
        active=inpan & (k==RI)
        sa=inpan & (k==SA)
        free=np.maximum(self.m-self.m0*np.where(k==TO,.24,.015),0)*water
        supply=free.sum()
        wet=min(1.,supply/115.)
        self.wet=wet
        # Conductance in W/K, capacities in J/K. Dry gas couples chiefly at contact.
        cap=np.maximum(.04,(self.m-self.absorbed)*self.cp+self.absorbed*4.18)
        dT=np.zeros_like(T)
        qk=(T[:,0]-T[:,1])*self.conduct*self.m
        qu=(T[:,1]-T[:,2])*self.conduct*self.m
        dT[:,0]=-qk;dT[:,1]=qk-qu;dT[:,2]=qu
        q=(H[z]-T[:,0])*self.contact*self.m*(1.15-.36*np.minimum(1,r2/.023))*inpan
        q*=np.where(inpan & (k==CH) & (self.bed>.002),.46,1.)
        dT[:,0]+=q
        plateQ=reserve*(self.plate-T[:,0])*.014*self.m
        dT[:,0]+=plateQ
        self.plate-=dt*(plateQ.sum()+1.4*(self.plate-21))/375
        air=21.+(self.coverT-21)*self.covered*inpan
        dT[:,2]+=(air-T[:,2])*self.m*.003
        dT[:,0]+=(21-T[:,0])*self.m*.002*(~inpan & ~reserve)
        if water.any():
            # common liquid exchange and mass-weighted equal and opposite reaction
            bulk=np.average(T[water].mean(axis=1),weights=self.m[water])
            g=inpan*self.m*(.037*wet+.012*self.covered)
            exchange=g[:,None]*(bulk-T)
            dT+=exchange
            dT[water]-=exchange.sum()*self.m[water,None]/(3*self.m[water].sum())
        else:bulk=21.
        lidflux=(bulk-self.coverT)*float(self.covered)*6.
        self.coverT+=dt*(lidflux-1.3*(self.coverT-21))/415
        if water.any():dT[water,2]-=lidflux*self.m[water]/self.m[water].sum()
        self.power=3600*.49*clamp(self.angle/100)
        self.heatJ+=self.power*dt
        H+=dt*(self.power*A([.245,.271,.258,.226])-np.bincount(z,weights=q,minlength=4)-.9*(H-21)+7*(H.mean()-H))/236
        # Contact flash, evaporation and reflux. Protein free water migrates more slowly.
        potential=clamp((T[:,0]-81)/31)*self.evap*self.m0*inpan
        potential*=(1-.95*float(self.covered))*(1-.72*wet)
        vap=np.minimum(np.maximum(0,self.w0*self.m0*.39-self.loss),dt*potential)
        vap=np.minimum(vap,np.maximum(T[:,0]-80,0)*cap*.18/2257)
        dT[:,0]-=vap*2257/dt
        T+=dt*dT/(cap[:,None]*[.24,.48,.28])
        # Latent heat above boiling in the broth. Reflux returns condensed material.
        if water.any():
            excess=np.maximum(T[water]-100.,0)*cap[water,None]*[.24,.48,.28]
            boil=excess.sum()/2257
            T[water]=np.minimum(100,T[water])
            reflux=.83 if self.covered else 0.
            vap[water]+=np.minimum(np.maximum(0,free[water]-vap[water]),excess.sum(1)*(1-reflux)/2257)
            self.coverT+=min(max(0,100-self.coverT),boil*2257*reflux/1800)
            self.bubbles=boil/dt
        else:self.bubbles=0.
        self.loss+=vap;self.m-=vap
        self.hiss=vap.sum()/dt
        # Fat melts from the discrete salami inclusions into the mobile oil film.
        df=dt*clamp((T[:,0]-43)/42)*np.maximum(0,.185*self.m0-self.fat)*sa*.008
        self.m-=df;self.fat+=df
        oil=self.index[OI]
        self.m[oil]+=df.sum()/len(oil)
        self.fatOff[oil]+=df.sum()/len(oil)
        self.oil=self.m[oil][inpan[oil]].sum()
        # serial starch transport: shell hydration, diffusion to centre, then gelatinisation
        if active.any() and supply>1e-6:
            I=self.index[RI]; old=self.water[I].copy()
            shell,core=old.T
            flux=(shell-core)*.0048*clamp((T[I,1]-54)/39)
            fill=(1-shell)*.014*clamp((T[I,0]-51)/40)*(1-.18*np.minimum(1,r2[I]/.02))
            fill*=active[I]*min(1.,supply/37.)
            dm=dt*fill*self.m0[I]*1.97*.53
            avail=np.maximum(self.m-self.m0*np.where(k==TO,.24,.015),0)*water
            scale=min(1.,avail.sum()/(dm.sum()+1e-12))
            dm*=scale
            self.water[I,0]+=dt*(fill*scale-flux)
            self.water[I,1]+=dt*flux*.53/.47
            self.m[I]+=dm;self.absorbed[I]+=dm
            debit=dm.sum()*avail/max(avail.sum(),1e-10)
            self.m-=debit;self.filmLoss+=debit
            T[I]+=(bulk-T[I])*(dm*4.18/(cap[I]+4.18*dm))[:,None]
        coeff=A([.039,.011,.008,.017,.018,0,0,.0078,.012,0])[k]
        onset=A([48,67,62,47,60,110,92,69,59,100])[k]
        rate=clamp((T-onset[:,None])/22)*coeff[:,None]
        I=self.index[RI]
        rate[I]*=clamp((self.water[I][:,[0,1,0]]-.14)/.7)
        self.phase+=(1-self.phase)*rate*dt
        self.brown+=(1-self.brown)*clamp((T[:,[0,2]]-112)/38)*dt*.014*inpan[:,None]
        self.split+=dt*(1-self.split)*inpan*(k==TO)*clamp((T[:,1]-62)/34)*.008
        self.coat+=dt*(1-self.coat)*inpan*min(1,self.m[(k==CJ)&inpan].sum()/7)*(.007+.009*wet)
        self.film=(self.m[water].sum()-.17*self.m0[(k==TO)&inpan].sum())/57500.
        self.maxerr=max(self.maxerr,abs(self.m.sum()+self.loss.sum()-self.vessel0))
    def addload(self,name,point,F,work,limit):
        row=getattr(self.local_events,'row',None)
        if row is not None:
            row.append(('force',(name,point.copy(),F.copy(),work,limit)))
            return
        # tick impulse summary, force extrema and work (SI)
        f=float(np.linalg.norm(F));self.forcepeak=max(self.forcepeak,f)
        if name not in self.loads:self.loads[name]=[0.,0.,0.,limit,None,[0.,0.,0.]]
        b=self.loads[name];b[0]+=1/240;b[2]+=work;self.work+=work
        if f>=b[1]:b[1]=f;b[4]=np.asarray(point).tolist();b[5]=np.asarray(F).tolist()
    def tool(self,key,target,mass,limit,floor=-1.,reaction=0.):
        x=getattr(self,key);v=self.toolV[key];h=1/240
        F=bounded(mass*(5100*(target-x)-132*v+[0.,0.,9.81]),limit)
        was_above=x[2]>floor
        v+=h*((F+[0.,0.,reaction])/mass-[0.,0.,9.81]);x+=v*h
        if x[2]<floor:
            if was_above:self.sound('tap',x[0],.5*mass*v[2]**2)
            x[2]=floor;v[2]=max(v[2],0.)
        self.addload(key,x,F,float(F@v)*h,limit)
        return F
    def lidstep(self,native):
        F=lid_force(self.lid,self.lv,self.lidtarget)
        if self.lidtarget is not None:self.addload('lid',self.lid,F,float(F@self.lv)/240,19.)
        before=self.lv[2]
        if native:native.advance(self,F)
        else:
            self.lv+=(F/.61-[0,0,9.81])/240; self.lid+=self.lv/240
            floor=RIM if np.linalg.norm(self.lid[:2]-PAN[:2])<.035 else PARK[2]
            if self.lid[2]<floor:self.lid[2]=floor;self.lv[2]=max(self.lv[2],0.)
            self.angle+=np.clip(self.gas-self.angle,-1.2,1.2)
        self.lidN=max(0.,(self.lv[2]-before)*240*.61+9.81*.61-F[2])
        self.covered=bool(np.linalg.norm(self.lid[:2]-PAN[:2])<.006 and abs(self.lid[2]-RIM)<.003 and self.lidN>1.)
        if self.lidtarget is not None and self.lidN<.4 and before<-.05:
            self.impact_armed=True
        if self.lidN>1.:
            if self.impact_armed and before<-.035 and self.lv[2]>before:
                self.sound('metal',self.lid[0],.305*max(0,before**2-self.lv[2]**2))
            self.impact_armed=False
    def report(self):
        C,O,P,S,G,L,J,R,D,W=self.index
        return dict(tick=self.tick,material_s=self.material,under_s=self.under,at_plate=len(self.used_plate),back=len(self.returned),
          cut=int(self.ready.sum()),pan_C=self.H.tolist(),plate_C=self.plate,lid_C=self.coverT,lid=self.lid.tolist(),lid_N=self.lidN,
          gas_deg=self.angle,core_C=signature(self.T[C,1]),crust=signature(self.brown[C].max(1)),protein=signature(self.phase[C,1]),
          translucent=signature(self.phase[O,1]),pepper_soft=signature(self.phase[P[self.q[P]>=0],1]),rendered_g=self.fat.sum(),rice_C=signature(self.T[R,1]),
          rice_shell=signature(self.water[R,0]),rice_core=signature(self.water[R,1]),gel=signature(self.phase[R,1]),uptake_g=self.absorbed.sum(),
          servings_g=[self.m[self.loc==SERVE+i].sum() for i in range(4)],evap_g=self.loss.sum(),waste_g=self.m[self.q<0].sum(),
          drift_g=self.maxerr,max_N=self.forcepeak,work_J=self.work,lots_g=[self.m[i].sum() for i in self.index],vapor_g=[self.loss[i].sum() for i in self.index],
          active_L=self.oil,bulk_mm=1000*self.film,wood_J=self.stirred,hot_g=self.m[self.loc==HOT].sum(),vmax=np.linalg.norm(self.v,axis=1).max(),support_N=self.normal.sum())
    def endpoint(self):
        r=self.report()
        return r['rice_core'][0]>=.87 and r['gel'][0]>=.9 and r['protein'][0]>=.96 and r['uptake_g']>430 and abs(self.under-1200)<.02
