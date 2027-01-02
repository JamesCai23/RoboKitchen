"""02C5. SI mechanics, lots in grams, temperature in Celsius. All valves depend
on actual body coordinates. Controls request external forces via a spring grip."""
import math, json
from .citrus import Section,OFFSET,PAD_Z,FACE_Z,SIDE,transform
from .ingredients import Pat, Shell, settle, surface_speed
from .support import Rocker
from .surface import Slice,low,DEPTH,ELONG,RIM,K
from pathlib import Path
from math import sin,cos,pi,exp,sqrt,hypot
import numpy as np
A=np.asarray
U=json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
H=A([-.24,-.337,1.004]); Z=A([.14,-.46,.969]); J=A([.311,-.444,.969]); E=A([.14,-.26,.969])
R=A([-.555,-.32,.896]); S=R+[0,0,.127]; G=A([-.716,-.496,.906]); P=A([-.54,-.542,.909])
# radius at floor, radius at rim and inner height. Frustum volumes match art.
vessels=dict(Bowl=(.046,.105,.080),Jug=(.046,.053,.086),Jar=(.028,.028,.088),
 Sieve=(.018,.067,.044),Egg=(.041,.049,.049),Juice=(.039,.045,.048),
 Zest=(.055,.066,.046),Sugar=(.038,.047,.046),Butter=(.043,.052,.044))
bodies={}
def actor(k,p,m,r=.045):
    bodies[k]=(np.r_[p,0.],m,m*r*r)
for k,p,m in [('Bowl',H,.48),('Jug',R,.23),('Jar',G,.146),('Sieve',S,.122),
    ('Egg',E,.12),('Juice',J,.126),('Zest',Z,.085),('Sugar',[.427,-.50,.969],.112),
    ('Butter',[.417,-.315,.969],.1),('Bread',[.574,-.50,.891],.036),
    ('Grate',Z+[0,0,.050],.126),('Blade',[.31,-.244,1.124],.12),
    ('Near',J+[0,-SIDE,PAD_Z],.39),('Far',J+[0,SIDE,PAD_Z],.39),
    ('Whisk',[.541,-.21,.894],.094),('Wood',[.605,-.21,.894],.067),('Spoon',[-.732,-.305,.894],.052),('Plate',P,.312)]:
    actor(k,p,m,.074 if k=='Bowl' else .048)
radius=[.031,.0325,.0215,.0225]
orig=[A([.045,-.50,.995]),A([.042,-.366,.9965]),A([.23,-.242,.9855]),A([.23,-.315,.9865])]
def halves(i):
    return [('LE'[i>=2]+str(i%2)+s,d) for s,d in [('a',-1),('b',1)]]
for i in range(4):
    for k,d in halves(i):
        actor(k,orig[i],U['egg' if i>1 else 'lemon']['body_masses_g'][i%2]/2000,.022)
keys=list(bodies); idn={k:j for j,k in enumerate(keys)}
start=np.array([bodies[k][0] for k in keys]); M=np.array([bodies[k][1] for k in keys]); I=np.array([bodies[k][2] for k in keys])
def home(k):return bodies[k][0][:3]
def vol(k,h):
    a,b,c=vessels[k]; r=a+(b-a)*h/c
    return pi*h*(a*a+a*r+r*r)*1e6/3
def level(k,ml):
    a,b,c=vessels[k]; m=(b-a)/c
    return ((a**3+3*m*ml*1e-6/pi)**(1/3)-a)/m if m else ml*1e-6/(pi*a*a)
def lip(p,k):
    r,h=vessels[k][1:]; t=p[3]
    if k=='Jug':r+=.009
    return p[:3]+[-r*cos(t)+h*sin(t),0,r*sin(t)+h*cos(t)]
def aimed(k,at,t):return np.r_[at-lip(np.array([0.,0.,0.,t]),k),t]
def norm(x):return sqrt(x[0]**2+x[1]**2)
def cap(x,hi=1.):return min(hi,max(0.,x))
def pose(x):return np.r_[x,0.] if len(x)==3 else A(x)
def mass(x):return float(sum(x))
# Integrated volume below the lowest lip of an inclined open cup.
def retention(k,theta):
    a,b,h=vessels[k]; t=max(.001,min(1.57,-theta))
    z=(np.arange(48)+.5)*h/48;r=a+(b-a)*z/h
    x=np.clip(((h-z)/math.tan(t)-b-(.009 if k=="Jug" else 0.))/r,-1,1)
    return float(((np.arccos(-x)+x*np.sqrt(1-x*x))*r*r).sum()*h/48*1e6)
# [zest0,zest1,juice0,juice1,sugar,butter,white0,yolk0,white1,yolk1,bath,clots]
N=12
def lot(j,n):
    a=np.zeros(N);a[j]=n;return a
def jug_pose(theta):
    # Keep the inside of the true projecting spout over the jar. The full
    # convex envelope must clear even with the jar unloaded and fully raised.
    high=.0885+.020
    rise=.091*cos(theta)+(.050-.062)*abs(sin(theta))
    at=G+[.002,0,max(.134,high+rise)]
    return aimed('Jug',at,theta)

def clearance(q,jar):
    # Signed lower bound on Euclidean separation. Vertical separating plane
    # uses the outer bottom and lip rings. Horizontal bound includes the handle.
    a=q[3]
    h=min(z*cos(a)-r*abs(sin(a)) for r,z in
          ((.0493,-.005),(.0665,.081),(.0665,.0865),(.083,.014 if a>0 else .081)))
    dz=q[2]+h-jar[2]-.0886
    dr=norm(q[:3]-jar[:3])-.033-(.083+abs(sin(a))*.087)
    return max(dr,dz)

class Material:
    def __init__(self):
        self.pats=[Pat(j,g) for j,g in enumerate(U['butter']['body_masses_g'])]
        self.shells=[Shell(i,radius[i],g) for i,g in [(2,49.5),(3,54.)]]
        self.discharge=[];self.grains=np.random.default_rng(3302);self.packet=0
        self.sections=[Section(i,radius[i]) for i in range(2)]
        self.pools={k:np.zeros(N) for k in [*vessels,'Spoon','Bread','Spill','Vapour']}
        self.pools['Butter'][5]=50;self.pools['Sugar'][4]=100
        self.T={k:21. for k in self.pools};self.T.update(Butter=12.,Bowl=21.)
        self.bath=94.;self.water=481.;self.steam=0.;self.boil=0.;self.W=22.;self.hob=0.
        self.solid=self.crystals=self.beat=self.mix=self.gel=self.paste=self.fleck=0.
        self.damage=np.zeros(4);self.zest=np.zeros(2);self.extracted=np.zeros(4)
        self.strokes=self.eggwhisk=self.heat_s=self.work=self.shear=self.adhesion=0.
        self.air=[];self.events=[];self.mound={k:0. for k in self.pools};self.smear=[]
        self.red={};self.contacts=[];self.flow={};self.dump=0.;self.entering=0.;self.scoop=False
        self.t=0.; self.probe=[];self.validation={}
        self.whiskDist=self.noContact=self.maxGap=self.eggTime=0.
        self.slice=Slice();self.plated=False;self.breadZ=P[2];self.support=0.
        self.jarGap=self.minJarGap=1.;self.spoonT=21.
        self.stress=0.;self.weigh=[];self.scale0=None;self.on=True
        self.impact={};self.sliceLoads=[];self.pressLoads=[];self.nearmiss=[]
        self.bathDelta=self.foodDelta=0.
        self.source='bath';self.controls={}
        self.directJ=self.bathJ=0.
        self.peakT=21.
        self.bathLink=0.
        self.landings=[]
        self.previous_rims={}
    def fields(self):
        # Two equal-area radial zones per free surface, central minus annular
        # difference on the bath and annular minus central on the curd.
        return dict(Bath=self.bath+self.bathDelta/2,BathRim=self.bath-self.bathDelta/2,
            BowlLiquid=self.T['Bowl']-self.foodDelta/2,BowlRimLiquid=self.T['Bowl']+self.foodDelta/2)
    def heat_observation(self):
        return dict(field_C=self.fields(),bath_link_W=self.bathLink,wall_C=self.W,
            T_C=self.T['Bowl'],peak_C=self.peakT,gel=self.gel,viscosity_Pa_s=self.paste,
            clumping_index=self.fleck,contact_speed=self.shear,food_g=self.g('Bowl'),
            butter_solid_g=self.solid,crystal_g=self.crystals,vapor_g=self.g('Vapour'),
            direct_J=self.directJ,bath_J=self.bathJ)
    def install_controls(self):
        # Independent material states start with the same incoming inventory.
        # Only the boundary condition changes, at first egg delivery.
        for key in ('off_stand','direct_unstirred','direct_stirred'):
            trial=Material()
            trial.source=key
            self.controls[key]=trial
    def g(self,k):return mass(self.pools[k])
    def ml(self,k):
        v=self.pools[k]
        return (v[:2].sum()/(.21 if k in ('Zest','Sieve') else .93)+v[2:4].sum()/1.035+
         v[4]/(.83 if k=='Sugar' else 1.58)+v[5]/.92+v[6:10].sum()/1.03+v[10:].sum())
    def bowl_surface_ml(self):
        # The mass ledger and the receiving bed height include all the peel.
        # Only the submerged fraction contributes to free-surface displacement.
        b=self.pools['Bowl']
        tissue=sum(b[:2])/.93
        free=max(0.,self.ml('Bowl')-self.solid/.92-self.crystals/1.58-tissue)
        voids=sum(b[:2])/.21-tissue
        submerged=cap(free/max(voids,1.e-9))
        return free+submerged*tissue
    def top(self,k):return level(k,self.ml(k))
    def add(self,k,v,temp):
        x=mass(v);g=self.g(k)
        if x<=0:return
        self.T[k]=(g*self.T[k]+temp*x)/(g+x);self.pools[k]+=v
        if k=='Bowl':
            self.solid+=v[5];self.crystals+=v[4]
            self.foodDelta*=g/(g+x)
            for trial in self.controls.values():trial.add(k,v,temp)
        self.mound[k]+=x*.00039
    def take(self,k,m,retain=False):
        v=self.pools[k].copy()
        if retain:v[:2]=0;v[11]=0
        w=v*cap(m/max(mass(v),1e-12));self.pools[k]-=w
        return w
    def send(self,k,x,v,T,speed=.14):
        if mass(v)<1.e-10:return
        self.air.append([k,A(x).copy(),v.copy(),T,speed,0.])
        self.flow[k]=self.flow.get(k,0.)+mass(v)
        return self.air[-1]
    def scatter(self,k,point,v,T,speed,drift):
        if mass(v)<1.e-10:return
        row=self.send(k,point,v,T,speed)
        row.extend([drift,self.packet]);self.packet+=1
    def fly(self,p,h):
        live=[]
        rims={j:p[j][2]+vessels[j][2] for j in ('Sieve','Jug','Jar')}
        for row in self.air:
            k,x,v,T,speed,age=row[:6];old_z=x[2]
            row[4]+=9.81*h; x[2]-=h*(speed+4.905*h);row[5]+=h
            if len(row)>6 and k!='Bowl':x[:2]+=row[6]*h
            if k=='Bowl':
                # Free fall from the lip. Capture the first upright opening
                # crossed from above. Follow the parcel to the bed before
                # transferring any mass, heat, or momentum to the receiver.
                if len(row)==6:
                    row.append(None)
                if row[6] is None:
                    for cup in sorted(rims, key=rims.get, reverse=True):
                        r=vessels[cup][1]
                        rim=rims[cup]
                        # Suspension displaces the rim between substeps.
                        # Compare each endpoint to its own rim plane.
                        prior=self.previous_rims.get(cup,rim) if age>0 else rim
                        if (x[2]<=rim and prior<=old_z and abs(p[cup][3])<.02 and
                                norm(p[cup][:2]-x[:2])<=r):
                            row[6]=cup
                            break
                into=row[6]
                if into is None:
                    if x[2]<.89:
                        self.add('Spill',v,T)
                        self.landings.append((k,'Spill',mass(v),sum(v[:2]),T,x.copy(),row[4]))
                    else:live.append(row)
                    continue
            else:
                into=('Zest' if k=='rasp' else 'Egg' if k.startswith('shell') else 'Juice' if k.startswith('press') else
                      'Jug' if k=='Sieve' else 'Jar' if k=='Jug' else 'Bowl')
            q=p[into]
            pat=self.pats[row[7]] if k=='Butter' else None
            bottom=pat.half_extent()[2] if pat else 0.
            if x[2]-bottom<=q[2]+self.top(into) or x[2]<.89:
                if norm(q-x if len(q)==3 else q[:3]-x)>vessels[into][1] or x[2]<.885:into='Spill'
                self.add(into,v,T);self.stress+=mass(v)*speed
                if k in ('Bowl','Jug','Sieve'):
                    self.landings.append((k,into,mass(v),sum(v[:2]),T,x.copy(),row[4]))
                if pat:pat.land(self,p,into,np.r_[row[6],-row[4]])
                if into in self.red:
                    impulse=mass(v)*.001*speed
                    self.red[into][2]-=impulse/h
                    if len(row)>6 and k!='Bowl':self.red[into][:2]+=row[6]*(.001*mass(v)/h)*(.62 if pat else 1.)
                    self.impact[into]=self.impact.get(into,0.)+impulse
            else:live.append(row)
        self.air=live
        self.previous_rims=rims
    def tilt(self,p,h,k):
        q=p[k];t=-q[3];g=self.g(k)
        if g<1e-5 or t<.05:return
        if k in ('Zest','Sugar'):
            friction={'Sugar':.88,'Zest':1.1}[k]
            excess=g if t>friction else 0
        else:excess=g*cap(1-retention(k,q[3])/max(1e-8,self.ml(k)))
        viscosity=1.+(self.gel*6.0 if k in ('Bowl','Jug') else 0.)
        film=.55*viscosity if k in ('Bowl','Jug') else .06
        # Gravity head flux with an adhesive wall remainder and a narrow jug lip.
        rate=(28 if k=='Jug' else 56)*sqrt(excess)/sqrt(viscosity)
        if k=='Jug':rate=min(71,rate,excess*6)
        if k=='Zest':rate=15
        if excess>0:
            dm=min(excess,max(0.,g-film),rate*h)
            if k in ('Zest','Sugar'):
                # Distributed gravity discharge over the active sector of the lip.
                grain=k=='Sugar'
                n=7 if grain else 4
                r,b=vessels[k][1:]
                for a in self.grains.uniform(-.32,.32,n):
                    w=transform(q,[-r*cos(a),r*sin(a),b])
                    drift=self.grains.normal([-.027,.13*sin(a)],.029,2)
                    self.scatter(k,w,self.take(k,dm/n),self.T[k],self.grains.uniform(.14,.28),drift)
                return
            self.send(k,lip(q,k),self.take(k,dm),self.T[k],
                      .078+.0012*rate if k=='Jug' else .14)
    def kitchen(self,p,h,scale):
        b=self.pools['Bowl'];m=self.g('Bowl');T=self.T['Bowl']
        seated=norm(p['Bowl'][:3]-H)<.008 and abs(p['Bowl'][2]-H[2])<.006
        eggs=sum(b[6:10]);acid=sum(b[2:4])*.055/max(m,1.)
        self.acid=acid
        detached=eggs>0 and self.source!='bath'
        if detached and self.source=='direct_unstirred':self.shear=0.
        if self.controls and self.on:
            for trial in self.controls.values():
                trial.shear=self.shear;trial.beat=self.beat;trial.on=self.on
                trial.kitchen(p,h,scale)
        # Transfers cannot occur inside the heat integrator. Only the bowl,
        # vapour and bath masses vary between its 1/120 s iterations.
        cooling=[k for k in ('Jug','Jar','Sieve','Bread','Spoon') if self.g(k)>0]
        self.hob=cap(90+260*(97.-self.bath),1350) if self.on else 0.
        # Hot water/steam, glass, and stirred bulk exchange energy. Energy in J.
        for _ in range(scale):
            dt=h;self.heat_s+=dt
            flux=(self.bath-self.W)*13. if seated and self.water>5 and not detached else 0.
            direct=min(720.,max(0.,(113.-self.W)*18.)) if detached and self.source.startswith('direct') and self.on else 0.
            self.bathLink=flux
            self.directJ+=direct*dt;self.bathJ+=flux*dt
            food=(self.W-T)*(5.7+9*cap(self.shear/.18)) if m>.5 else 0.
            self.boil=cap((self.bath-94.)/3.)*64 if self.water>0 else 0
            # Central burner input, annular convective losses and central
            # vapor contact. The interzone flux cancels in the bulk balance.
            Cw=4.18*max(2,self.water)+205
            self.bathDelta+=dt*2*(.49*self.hob-.64*flux+.44*(self.bath-21)-82*self.bathDelta)/Cw
            self.bath+=dt*(self.hob-flux-.44*(self.bath-21)-self.boil)/(4.18*max(2,self.water)+205)
            d=min(self.water,dt*self.boil/2257);self.water-=d;self.steam+=d
            self.W+=dt*(direct+flux-food-.38*(self.W-21))/340
            if m>.5:
                self.foodDelta+=dt*2*(.49*food-.24*(T-21)-(6.+124*self.shear)*self.foodDelta)/(max(m,5)*3.15)
                melt=min(self.solid,dt*.155*max(0,T-31)*(.45+3*self.shear))
                self.solid-=melt
                juice=sum(b[2:4])
                self.crystals-=min(self.crystals,dt*max(0.,juice*2-b[4]+self.crystals)*(.019+.25*self.shear)*cap((T-15)/27))
                evap=min(b[2]*.2,dt*max(0.,T-46)*.00025)
                self.pools['Vapour'][2:4]+=evap*b[2:4]/max(juice,.0001)
                b[2:4]*=1-evap/max(juice,.0001)
                T+=dt*(food-.91*(T-21)-melt*86-evap*2257)/(max(m,5)*3.15)
                self.peakT=max(T,self.peakT)
                if eggs>1:
                    rate=cap((T-64+acid*235)/13)*cap(eggs/87)
                    self.mix+=(1-self.mix)*dt*min(.95,self.shear*1.55)*cap(acid*135)*self.beat
                    self.gel+=(1-self.gel)*dt*.012*rate*self.mix
                    self.fleck+=dt*max(0,T-85)*.0015*cap(1-3*self.shear)
                    self.paste=.055+4.5*self.gel**2+1.1*self.mix
            for k in cooling:
                self.T[k]-=(self.T[k]-21)*dt*(.014 if k in ('Spoon','Bread') else .0024)
        self.T['Bowl']=T
    def interact(self,p,v,h,scale):
        self.jarGap=clearance(p['Jug'],p['Jar'])
        self.minJarGap=min(self.minJarGap,self.jarGap)
        self.t+=h;self.red={k:np.zeros(3) for k in keys};self.shear=0.
        def contact(k,j,f,at=None):
            self.red[k]+=f
            if j in self.red:self.red[j]-=f
            self.contacts.append((k,j,list(f),(p[k][:3] if at is None else at).tolist(),h))
        for i,r in enumerate(radius):
            (a,_),(b,_)=halves(i);x=.5*(p[a][:3]+p[b][:3]);u=.5*(v[a]+v[b])
            if i<2:
                gap=x-p['Grate'][:3]
                if abs(gap[0])<.067 and abs(gap[1])<.040 and -.003<gap[2]<r+.002:
                    fn=cap(490*(r+.002-gap[2]),3.4)
                    friction=.52*fn*math.tanh(80*u[0])
                    contact(a,'Grate',np.array([-.5*friction,0.,fn*.5]));contact(b,'Grate',np.array([-.5*friction,0.,fn*.5]))
                    work=friction*u[0]*h;self.work+=work
                    dz=min(2.7+.26*i-self.zest[i],work*18)
                    self.zest[i]+=dz
                    if dz>1.e-10:
                        # Shavings fall clear of the nearest row of rasp teeth.
                        g=p['Grate'][:3]
                        root=g+np.array([.006*round((gap[0]+.003)/.006)-.003,
                            .004*round((gap[1]+.002)/.004)-.002,-.0024])
                        self.scatter('rasp',root,lot(i,dz),21,.09,
                            .08*u[:2]+self.grains.normal(0,.022,2))
                sec=self.sections[i]
                before=sec.work.copy()
                sec.cut(a,b,p,v,contact,h)
                self.damage[i]=sec.fraction()
                if sec.work.sum()>before.sum():
                    self.sliceLoads.append([i,sec.tip,sec.front,sec.work-before,sec.area])
                def release(src,point,dm,T):
                    self.extracted[i]+=dm
                    self.send(src,point,lot(i+2,dm),T,.21)
                for k,d in halves(i):
                    sec.squeeze(k,d,p,v,h,contact,release)
                if sec.load.max()>0:
                    self.pressLoads.append([i,sec.load.copy(),sec.strain.copy(),sec.drained.copy()])
            else:
                rim=p['Egg'][:3]+[0,-.048,.049]
                gap=x-rim
                if norm(gap)<.013 and 0<gap[2]<r and self.damage[i]<1:
                    f=cap((r-gap[2])*1700,5)
                    contact(a,'Egg',np.array([0.,0.,f/2]));contact(b,'Egg',np.array([0.,0.,f/2]))
                    self.damage[i]=cap(self.damage[i]+h*f/.027)
                self.shells[i-2].drain(self,p,v,h,halves(i),lot)
        for pat in self.pats:pat.advance(self,p,v,h,lot)
        self.entering=self.flow.get('Egg',0)
        for k in ['Juice','Zest','Sugar','Egg','Bowl','Jug']:self.tilt(p,h,k)
        for k in ('Whisk','Wood'):
            for bowl in ('Egg','Bowl'):
                rel=p[k][:3]-p[bowl][:3]
                if norm(rel)>=vessels[bowl][0] or rel[2]<=-.005:continue
                depth=self.top(bowl)-rel[2]
                if depth>0 and self.g(bowl)>1:
                    speed=norm(v[k]);c=cap(depth/.009)
                    drag=-v[k][:3]*(.26+.31*self.paste)*c
                    contact(k,bowl,drag)
                    if bowl=='Egg':self.beat+=(1-self.beat)*min(.9,10*speed*h*c)
                    else:
                        self.shear+=c*speed
                        if k=='Whisk':
                            self.whiskDist+=speed*h;self.strokes+=h
                            if self.flow.get('Egg',0)>self.entering:self.eggwhisk+=h
        if self.flow.get('Egg',0)>self.entering:self.eggTime+=h
        # mesh pressure drop. Peel and aggregates exceed the 0.85 mm opening.
        free=sum(self.pools['Sieve'][2:11])
        if free>1.8:
            rate=980*sqrt(self.top('Sieve'))/(1+.16*self.paste)
            self.send('Sieve',p['Sieve'][:3],self.take('Sieve',min(free-1.8,h*rate),True),self.T['Sieve'])
        self.fly(p,h)
        self.kitchen(p,h,scale)
        settle(self,p,h)
        for k in self.mound:self.mound[k]*=exp(-h/(.075+.05*self.paste))
        self.serve(p,v,h,contact)
    def serve(self,p,v,h,contact):
        q=p['Spoon'][:3];r=q-p['Jar'][:3];d=self.top('Jar')-r[2]
        if norm(r)<.005 and d>DEPTH and r[2]>.02 and self.g('Jar')>25:
            # displaced spoon volume and viscous entrainment. No fill assignment.
            capg=14.5*cap(self.paste/4.5)
            dm=min(max(0,capg-self.g('Spoon')),h*90*cap((d-DEPTH)/.007))
            if dm>0:
                self.add('Spoon',self.take('Jar',dm),self.T['Jar'])
                contact('Spoon','Jar',-v['Spoon'][:3]*self.paste*.24);self.scoop=True
        # The plate has a separate inertial body and suspension. There is no
        # vertical grip or weight compensation for a released piece of toast.
        if self.g('Spoon')>0:
            energy=(self.T['Spoon']-self.spoonT)*1.1*h
            self.spoonT+=energy/(52*.39)
            self.T['Spoon']-=energy/(self.g('Spoon')*3.15)
        self.breadZ=p['Bread'][2]
        if not self.plated:return
        rel=p['Bread'][:3]-p['Plate'][:3]
        u=v['Bread'][:3]-v['Plate'][:3]
        self.support=cap(-414*rel[2]-4.2*u[2],2.) if rel[2]<0 else 0.
        if self.support:
            # Static friction in the footprint supports small spreading reactions.
            shear=-rel[:2]*135-u[:2]*2.4
            shear*=min(1.,.56*self.support/max(1e-8,norm(shear)))
            contact('Bread','Plate',np.r_[shear,self.support])
        if self.scoop:
            dq=p['Spoon']-p['Bread']
            self.slice.normal=0.;self.slice.gap=None
            if norm(dq)<.042 and dq[2]<.064:
                self.slice.touch(dq,v['Spoon']-v['Bread'],h,self,contact)
            self.slice.relax(h)
            if self.g('Bread')>0:
                energy=(self.T['Bread']-self.slice.temp)*h*1.4*cap(self.g('Bread')/10)
                self.slice.temp+=energy/(36*1.9)
                self.T['Bread']-=energy/(self.g('Bread')*3.15)
    def account(self):
        total=sum(map(mass,self.pools.values()))+sum(mass(x[2]) for x in self.air)
        remain=np.array([119,131,56,61])-self.extracted
        remain[:2]-=self.zest
        return dict(remaining_fruit_shell_g=remain,net_jar_g=self.g('Jar'),ml_jar=self.ml('Jar'),capacity_ml=vol('Jar',.088),
            sample_g=self.g('Bread'),net_error_g=total+sum(remain)+self.water+self.steam-998,
            lots_g=self.pools,flight_g=sum(mass(x[2]) for x in self.air),steam_g=self.steam,water_g=self.water)
class Controller:
    """All tracks are spring equilibria, in world m and rad. Only PhysX advances the bodies."""
    def forces(self,X,V,p,h):
        q=self.go-X; active=np.array([k in self.held for k in keys])
        # Cradles on the rack have a preload and damped support. Jar scale resolves
        # static displacement relative to tare. Contents exert gravity on each carrier.
        w=np.where(active,48.,39.)
        m=np.array([self.f.g(k)*.001 if k in self.f.pools else 0. for k in keys])
        for i in range(2):
            for j,(k,d) in enumerate(halves(i)):
                m[idn[k]]=-.001*(self.f.zest[i]*.5+self.f.sections[i].drained[j])
        # Mass of discharged whites and yolk leaves the individual shell.
        # The receiving cup carries it only after impact, once per parcel.
        egg_ids=[]
        for shell in self.f.shells:
            for j,(k,d) in enumerate(halves(shell.i)):
                m[idn[k]]=-shell.used[j]*.001
                egg_ids.append(idn[k])
        self.load=m.copy()
        z=idn['Jar']; w[z]=49.;w[idn['Plate']]=65.
        moving=M.copy()
        moving[egg_ids]+=m[egg_ids]
        for k in ('Juice','Bowl','Egg','Sugar','Butter','Zest','L0a','L0b','L1a','L1b'):
            j=idn[k];moving[j]+=m[j]
        force=(q[:,:3]*w[:,None]**2-1.66*w[:,None]*V[:,:3])*moving[:,None]
        force[:,2]+=9.81*(M+m*active)
        # Feed forward the resting carrier weight on the stationary bowl stand.
        for k in ('Bowl','Jug','Sieve','Egg','Sugar','Butter','Bread','Juice','Zest','Spoon','L0a','L0b','L1a','L1b'):
            j=idn[k]
            if not active[j]:force[j,2]+=9.81*m[j]
        for j in egg_ids:
            if not active[j]:force[j,2]+=9.81*m[j]
        if self.f.plated:force[idn['Bread']]=0.
        # Independent scale observables from the two load-cell reactions.
        self.plate=force[idn['Plate'],2]*1000/9.81
        self.reading=(force[z,2]/9.81-M[z])*1000
        force*=np.minimum(1.,28/np.maximum(np.linalg.norm(force,axis=1),1.e-6))[:,None]
        torque=np.clip(I*(q[:,3]*46**2-1.65*46*V[:,3]),-.86,.86)
        # Scale both angular inertia and physical grip torque on the shells.
        torque[egg_ids]*=moving[egg_ids]/M[egg_ids]
        # No cradle or angular servo on a released shell or rind.
        for k in self.loose:
            j=idn[k];force[j]=0.;torque[j]=0.
        self.energy+=((force*V[:,:3]).sum(1)+torque*V[:,3])*h
        self.effort[:,:3]=force;self.effort[:,3]=torque
        force[:,2]-=9.81*m
        force+=np.array([self.f.red[k] for k in keys])
        # The rigid API has constant reference inertia. Reduce the loaded
        # translational equation (M+m)*a=F-(M+m)g to the reference mass.
        force[:,2]-=M*9.81
        force*= (M/moving)[:,None]
        force[:,2]+=M*9.81
        torque[egg_ids]*=M[egg_ids]/moving[egg_ids]
        for k,body in self.loose.items():
            j=idn[k]
            ax,az,alpha=body.step(k,X[j],V[j],float(moving[j]),h,self.f)
            force[j]=[M[j]*ax,M[j]*body.lateral/moving[j],M[j]*az]
            torque[j]=I[j]*alpha
            self.effort[j]=[body.horizontal,body.lateral,body.normal,body.moment]
        return force,torque
