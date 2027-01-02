"""Kitchen 10. SI positions/forces, Celsius, material accounting in grams."""
import numpy as np, math, json, time
import ctypes as ct
from pathlib import Path
from math import sin,cos,pi,exp,sqrt
here=Path(__file__).resolve().parent
lots=json.loads((here.parent/'amounts.json').read_text())['lots']
names=list(lots)
mass=np.array([l['total_g'] for l in lots.values()],float)
tom=np.array(lots[names[0]]['body_masses_g'])
bread=np.array(lots[names[6]]['body_masses_g'])
R=(tom*1e-6/(.95*4.18879*.899))**(1/3)
Z=.915
board=.933
P=np.array([1.629,.241,.970])
rim=.120
B=np.array([[1.935+.300*(i%2),.119+.223*(i//2),Z] for i in range(4)])
bstart=np.array([[1.927+.144*i,.525,Z+.011] for i in range(4)])
bdest=B+[.144,.0,.011]
prep=np.array([[.702+.103*(i%3)+.005*sin(i*4),.116+.102*(i//3)+.006*cos(3*i),board] for i in range(9)]+[[.548,.116,board],[.540,.219,board],[.533,.302,board]])
stock=4;cream=5;oil=7;paste=8;sugar=9;bay=10;pepper=11;salt=12
# Dedicated retaining clamps, spaced along the rear and left quartz.
park=dict(knife=[.52,.434,1.01],wash=[.69,.457,1.04],spoon=[1.015,.46,.94],
          lid=[1.258,.428,.99],blade=[1.437,.125,.952],ladle=[1.016,.147,.958],
          stock=[1.475,.49,1.098],cream=[1.02,.566,1.005],
          peel=[.395,.11,1.00],oil=[1.013,.295,1.02],oil2=[1.013,.363,1.02],cutter=[.405,.417,1.075],paste=[1.102,.51,1.04],
          sugar=[1.14,.375,1.05],pepper=[1.135,.226,1.05],salt=[1.122,.14,1.05],
          fork=[1.802,.423,.985],sense=[1.45,.375,1.04])
def lens(a):return float(np.linalg.norm(a))
def bound(v,b):
    return v*min(1.,b/max(1.e-12,lens(v)))
def ease(u):return u*u*(3-2*u)
import scoop,streams
from scoop import lip as ladle_lip
from streams import waterline
class Drive:
    def __init__(self,pos,m=.18,cap=16):
        self.p=np.array(pos,dtype=float); self.v=np.zeros(3)
        self.m=m; self.cap=cap; self.f=self.v.copy(); self.tilt=self.omega=0.
        self.work=self.reaction=self.torque=0.
    def step(self,target,angle=0.,floor=.915,drag=0.,resist=0.,side=0.):
        h=1/240;g=np.array([0,0,9.81]);self.reaction=0.;self.path=[]
        for _ in range(12):
            # Force clamp, velocity-limited critical damping and gravity compensation.
            desired=bound((target-self.p)*32,1.45)
            self.f=bound(self.m*(g+56*(desired-self.v))+[side,0,-resist],self.cap)
            reaction=-drag*self.v
            if self.v[0]>=0:reaction[0]-=side
            if self.v[2]<=0:reaction[2]+=resist
            self.v+=h*((self.f+reaction)/self.m-g)
            stop=floor(self.tilt+h*self.omega) if callable(floor) else floor
            if self.p[2]+h*self.v[2]<stop:
                self.reaction=max(self.reaction,-self.v[2]*self.m/h)
                self.v[2]=(stop-self.p[2])/h
            self.p+=h*self.v;self.work+=h*float(self.f@self.v)
            inertia=.0028*self.m
            self.torque=max(-.65,min(.65,inertia*(810*(angle-self.tilt)-54*self.omega)))
            self.omega+=self.torque*h/inertia
            self.tilt+=h*self.omega
            self.path.append((self.p.copy(),self.v.copy(),self.tilt,self.omega))
    def log(self):
        return [*self.p,*self.v,*self.f,self.tilt,self.torque,self.reaction,self.work,self.cap]
class Batch:
    def __init__(s,case='normal',verify=True):
        s.case=case;s.verify=verify;s.tick=0;s.stage='reset';s.recipe=0.;s.t=0.
        s.dt=.05;s.segments=[];s.events=[];s.metrics={};s.windows=[];s.win=None
        s.d={k:Drive(v,{'stock':1.52,'lid':.51,'blade':.67,'ladle':.42}.get(k,.18),
                     45 if k=='stock' else 24) for k,v in park.items()}
        s.active={};s.bpos=bstart.copy();s.bvel=np.zeros((4,3));s.bforce=np.zeros((4,3))
        s.bquat=np.tile([0.,0.,0.,1.],(4,1));s.bgoal=None;s.bexternal=None;s.pan_executor=None
        s.cuts=np.zeros((12,3));s.rinsed=np.zeros(9);s.skins=np.zeros(12)
        s.carriers=[Drive(p,.24,18) for p in prep];s.on=np.ones(12,bool)
        s.removed=[];s.bay_p=np.array([[.795+.014*(i%2)*2,.427+(i//2)*.036,.935] for i in range(4)])
        s.bay_state=['whole']*4;s.leafv=np.zeros((4,3));s.bay_on=-1
        s.reserve=mass.copy();s.pan=mass*0;s.scrap=mass*0;s.waste=mass*0;s.evap=mass*0
        s.portion=np.zeros((4,len(mass)));s.cup=mass*0;s.jet=[]
        # At most one parcel per 240 Hz nozzle substep in the 82 controls.
        s.deposits=np.empty((len(B),82*12,5),'d')
        s.film=[row[:0] for row in s.deposits]
        s.inflight=[];s.hits=[];s.emission=None;s.flowing=False;s.intake_g=0.;s.stroke=-1
        s.pot=P.copy();s.pv=0.;s.shakeF=0.;s.tool='';s.power=0;s.lid=False
        s.mix=0.;s.spin=0.;s.yaw=0.;s.work=0.;s.coat=0.;s.steam=0.
        s.hotplate=21.;s.bulk=21.;s.lidT=21.;s.surface=21.;s.core=np.full(12,21.)
        s.soft=np.zeros(12);s.brown=np.zeros(12);s.chunk=np.array([34.]*9+[9.,8.,10.])
        s.juice=0.;s.T=np.full(4,21.);s.wall=np.full(4,21.);s.ladleT=21.
        s.heat=0.;s.latent=0.;s.boil=0.;s.splash=np.zeros(4);s.stirwork=0.;s.bladeJ=0.
        s.buffer=0.;s.moving=False;s.faults=[];s.bay_in_blade=0;s.spinphase=0.
        s.levels=[];s.trace=[];s.record=None;s.peak=0.;s.shots=[];s.rinse=0.
        s.audio=np.zeros(7);s.flux=0.;s.gpresent=np.zeros(12);s.stirs=0;s.rack=set(s.d)
        s.F=np.zeros(3);s.head=0.;s.bowl_index=-1;s.current=-1;s.attack=0
        from tissue import Bed
        s.heat_steps=ct.CDLL(str(here/'librays.so')).heat_steps
        s.heat_steps.argtypes=[ct.c_int]*3+[ct.c_double]*4+[ct.c_void_p]*8
        s.heat_steps.restype=None
        s.heat_state=np.empty(10,'d')
        s.bed=Bed();s.front=np.zeros((3,3));s.peeled=np.zeros(2)
        s.edge=None;s.edgeF=0.;s.edgeJ=0.;s.dicer=None
        s.bladeT=21.;s.shaftT=21.;s.bladeQ=0.
        s.grams={'oil':13.65,'oil2':13.65,'paste':mass[paste],'sugar':mass[sugar],'pepper':mass[pepper],'salt':mass[salt]}
        s.grind=0.;s.squeeze=0.;s.nozzle=None;s.dosing=[];s.deposit=[]
        s.speed=0.;s.last=-1;s.cream_v=np.zeros((4,2));s.elapsed=0.
    def event(s,label,**kw):
        s.events.append(dict(tick=s.tick,material_s=s.t,event=label,**kw))
    def check(s,x,label):
        if not x and label not in s.faults:s.faults.append(label)
    def balance(s):
        return mass-s.reserve-s.pan-s.portion.sum(0)-s.scrap-s.waste-s.evap-s.cup-sum((d[0] for d in s.jet+s.inflight),start=0)-s.bed.airborne
    def line(s):
        return s.pan.sum()*1e-6/(pi*.108**2)
    def liquid(s):
        base=s.still_level()
        if s.stage.startswith(('dip','scoop','lift')) and s.bowl_index>=0:
            return scoop.displaced(s.d['ladle'],s.pot,base)
        return base
    def still_level(s):
        return (s.pan.sum()-s.pan[0]*(1-s.juice)-s.pan[1:4].sum()*(1-min(1,s.bladeJ/1100)))*1e-6/(pi*.108**2)
    def add(s,g,T):
        a=s.pan.sum();b=g.sum()
        if b>0:s.bulk=(a*s.bulk+b*T)/(a+b)
        s.pan+=g;s.audio[2]+=b
    def portion_in(s,g,T,i,xy):
        a=s.portion[i].sum()-s.portion[i,6];b=g.sum()
        s.T[i]=(a*s.T[i]+b*T)/(a+b)
        s.portion[i]+=g;s.splash[i]+=b*.0003
        if g[cream]>0:
            n=len(s.film[i])
            s.deposits[i,n]=[*(xy-B[i,:2]),g[cream],T,s.t]
            s.film[i]=s.deposits[i,:n+1]
            s.cream_v[i]+=(xy-B[i,:2])*.001*g[cream]/.127
    def thermal(s,steps):
        # Three pan nodes + independent tissue centres, steel and ceramic.
        g=s.pan.sum()
        if g<.001 and not s.power and s.hotplate<21.001:return
        state=s.heat_state
        state[:]=(s.hotplate,s.bulk,s.lidT,s.surface,s.heat,s.latent,s.boil,s.steam,s.juice,s.coat)
        s.heat_steps(steps,int(s.lid),int(s.gpresent.any()),g,s.power,s.limit,s.mix,
            *(a.ctypes.data for a in (state,s.pan,s.evap,s.gpresent,s.chunk,s.core,s.soft,s.brown)))
        (s.hotplate,s.bulk,s.lidT,s.surface,s.heat,s.latent,s.boil,s.steam,s.juice,s.coat)=state
    def integrate(s,n,food_only=False):
        s.intake_g=0.;s.t+=.05*n;s.audio[0]=s.audio[1]=0.;s.speed=0.;s.head=0.
        for key,(goal,tilt,floor,drag,cut) in s.active.items():
            d=s.d[key] if isinstance(key,str) else s.carriers[key]
            side=0.
            s.edgeF=0.
            if s.edge and key==s.edge[0]:
                _,j,index,ax,lo,hi,force=s.edge
                if lo<=d.p[ax]<=hi:
                    if ax==0:side=force
                    else:cut=force
                old=d.p.copy()
            if key=='ladle' and s.stage.startswith(('dip','scoop','lift')):
                floor=lambda a:s.pot[2]+.00045-scoop.heel(a)
                drag+=min(2.,max(0.,s.liquid()+s.pot[2]-d.p[2]-scoop.heel(d.tilt))*82)
            d.step(goal,tilt,floor,drag,cut,side)
            if key=='ladle' and s.stage.startswith(('dip','scoop')):
                scoop.intake(s,d)
            if s.edge and key==s.edge[0]:
                # Integrate finite kerf work only while crossing tissue.
                dist=(min(hi,d.p[ax])-max(lo,old[ax])) if ax==0 else (min(hi,old[ax])-max(lo,d.p[ax]))
                if dist>0 and abs(d.p[1]-prep[j+9,1])<.001:
                    s.edgeF=force;s.edgeJ+=force*dist;s.audio[1]+=force*dist/.05
                    f=min(1.,s.edgeJ/(force*(hi-lo)))
                    if index<0:s.peeled[j]=f
                    else:s.front[j,index]=f
            s.speed+=lens(d.v);s.audio[0]+=d.reaction
            s.audio[1]+=drag*lens(d.v)**2
        # Sliding grate and contents. Coulomb resistance, hand through both handles.
        if s.shakeF or s.pv:
            for _ in range(12):
                m=1.15+s.pan.sum()*.001+.51*s.lid
                v=s.pv+s.shakeF/(m*240)
                s.pv=np.sign(v)*max(0,abs(v)-.27*9.81/240)
                s.pot[0]+=s.pv/240
            s.mix+=abs(s.pv)*.95
        s.mix*=.911;s.spin*=.96
        if 'spoon' in s.active:
            d=s.d['spoon'];r=d.p-s.pot
            if lens(r[:2])<.090 and -.001<r[2]<max(.014,s.line()+.013) and s.pan.sum()>0:
                v=lens(d.v[:2]);s.mix=min(1.6,s.mix+.42*v)
                s.stirwork+=.05*v*v*2.4;s.spin+=.13*(r[0]*d.v[1]-r[1]*d.v[0])*50
                s.audio[1]+=2.4*v*v
        s.yaw+=.05*s.spin;s.spinphase+=.05*s.attack
        d=s.d['blade'];r=d.p-s.pot
        s.head=max(0,s.liquid()-r[2]-.009) if r[2]>.001 and lens(r[:2])<.077 else 0.
        load=min(1,s.head/.022)
        if 'blade' in s.active:
            J=.05*min(170.,s.attack*.118)*load
            if J:
                s.bladeJ+=J;s.mix=min(1.6,s.mix+.31);s.spin+=.07
                s.bay_in_blade=max(s.bay_in_blade,s.bay_state.count('floating'))
                # Continuous entrainment, shear and resistant raw fibres.
                reach=.63+.37*np.cos(s.yaw+np.arange(12)*2.4-math.atan2(r[1],r[0]))**2
                s.chunk*=np.exp(-J*reach*(.000018+.0022*s.soft**2))
                s.bulk+=J*.45/max(1,s.pan.sum()*3.92)
            s.audio[3]=s.attack/1500;s.audio[4]=load
        # 66 g steel bell + rotor, 94 g shaft. Convective and shaft fluxes
        # continue through unpowered inspection and withdrawal.
        if load or s.bladeT!=21.:
            wet=load*(4.5+4*s.mix)
            Q=.05*wet*(s.bulk-s.bladeT)
            link=.05*.92*(s.bladeT-s.shaftT)
            s.bladeT+=(Q-link-.05*(1-load)*.28*(s.bladeT-21))/32.5
            s.shaftT+=(link-.05*.38*(s.shaftT-21))/46.
            s.bladeQ+=Q;s.bulk-=Q/max(1.,s.pan.sum()*3.9)
        # These two support problems are disjoint. Only the main thread
        # touches PhysX and the bread arrays. Join before film, heat,
        # acoustic sources, observation, or any following control.
        if food_only:
            assert s.bgoal is None or s.stage=="bread3_2"
            s.bed.advance(s)
        elif s.pan_executor is not None and s.bed.present.any() and s.chunk.max()>=.12 and s.bgoal is None:
            pan=s.pan_executor.submit(s.bed.advance,s)
            try:s.advance_bread()
            finally:pan.result()
        else:
            s.advance_bread()
            s.bed.advance(s)
        for j in range(4):
            st=s.bay_state[j];p=s.bay_p[j]
            if st=='pinched':p[:]=s.d['fork'].p
            elif st=='fall':
                s.leafv[j,2]-=.4905;p+=s.leafv[j]*.05
                if p[2]<=s.pot[2]+s.line()+.001:
                    s.bay_state[j]='floating'
            elif st=='floating':
                angle=1.57*j+.33+s.yaw
                p[:]=s.pot+[.073*cos(angle),.073*sin(angle),s.line()+.001+.001*sin(6*s.t+j)]
            elif st=='discard':
                s.leafv[j,2]-=.4905;p+=s.leafv[j]*.05
                if p[2]<.974:p[2]=.974;s.bay_state[j]='out'
        s.jet_next=[]
        for g,p,v,T,i in s.jet:
            p+=v*.05-[0,0,.0122625];v[2]-=.4905
            z=s.pot[2]+s.liquid() if i<0 else Z+.009+waterline(s.portion[i].sum())
            if i<0 and g[stock]==0 and s.bed.present.any():
                close=(np.sum((s.bed.pos[:,:2]+s.pot[:2]-p[:2])**2,axis=1)<.009**2)&(s.bed.scale>.05)
                if close.any():z=max(z,s.pot[2]+np.max((s.bed.pos[:,2]+s.bed.support[:,2]*s.bed.scale)[close]))
            if p[2]>z:s.jet_next.append((g,p,v,T,i));continue
            if i<0 and lens(p[:2]-s.pot[:2])<.103:
                s.add(g,T)
                if g[paste] or g[sugar] or g[pepper] or g[salt]:
                    s.deposit.append([int(np.argmax(g)),g.sum(),p[0]-s.pot[0],p[1]-s.pot[1],z-s.pot[2],s.stirwork,s.t])
                s.audio[0]+=g.sum()*.001*abs(v[2])/.05
            elif i>=0 and lens(p[:2]-B[i,:2])<.084:s.portion_in(g,T,i,p[:2]);s.audio[2]+=g.sum()
            else:s.waste+=g;s.check(False,'stream missed')
        s.jet=s.jet_next
        streams.flight(s,B,cream)
        s.thermal(n)
        s.audio[5]=s.boil+.13*s.steam;s.audio[6]=s.speed
        s.splash*=.79
        for j,f in enumerate(s.film):
            if s.T[j]>21:
                q=4.5*(s.T[j]-s.wall[j])
                s.wall[j]+=.05*(q-1.3*(s.wall[j]-21))/310
                s.T[j]-=.05*(q+1.5*(s.T[j]-21))/(3.96*max(1,s.portion[j].sum()-s.portion[j,6]))
            s.cream_v[j]*=.944
            if len(f):
                s.T[j]=s.bed.advect(len(f),f.ctypes.data,*s.cream_v[j],
                                     max(1.,s.portion[j].sum()),s.T[j])
        if s.hits:
            g,hit,v,T,i=s.hits[-1]
            if g[cream]:
                # The terminal film element is advected with this tick's impact.
                hit[:2]=B[i,:2]+s.film[i][-1][:2]
            hit[2]=B[i,2]+streams.bowl_surface(s,i,*(hit[:2]-B[i,:2]))
        s.elapsed+=.05
    def advance_bread(s):
        if s.bexternal:s.bexternal(s)
        elif s.bgoal is not None or np.any(s.bvel):
            for _ in range(12):
                s.bread_force()
                s.bvel+=(s.bforce/(bread[:,None]*.001)-[0,0,9.81])/240
                s.bpos+=s.bvel/240
                stop=s.bpos[:,2]<Z+.011
                s.bvel[stop]=0.;s.bpos[stop,2]=Z+.011
    def bread_force(s):
        s.bforce[:]=0.
        if s.bgoal is not None:
            i,target=s.bgoal
            s.bforce[i]=bound(.001*bread[i]*(np.array([0.,0.,9.81])+45*(bound((target-s.bpos[i])*20,1.)-s.bvel[i])),1.8)
    def log_control(s,n):
        s.trace.append([s.tick,s.t,n,s.hotplate,s.bulk,s.surface,s.lidT,s.power,s.heat,s.latent,
            s.boil,s.steam,s.juice,s.mix,s.spin,s.coat,s.bladeJ,s.head,s.stirwork,s.shakeF,s.pot[0],s.pv,
            *s.core,*s.soft,*s.chunk,*s.pan,*s.evap,*s.T,*s.portion.sum(1),*s.bpos.flat,*s.bforce.flat])
        if s.active:
            for name in s.active:
                d=s.d[name] if isinstance(name,str) else s.carriers[name]
                s.loads.append([s.tick,name,*d.log()])
