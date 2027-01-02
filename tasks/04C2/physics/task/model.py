"""Reduced-order mechanics. SI, degrees Celsius. Local right/up/out of worktop."""
from math import pi,sin,cos,sqrt,hypot,exp
import numpy as np
from dataclasses import dataclass,field
from functools import lru_cache

G=9.81
BOWL=(.159,.006)
PAN=(.853,.024)
PLATE=(.488,-.006)
FLOOR=.0636
BOARD=.016
N=12
DT=.01
SEED=402
# name, empty mass, work point (lower surface or cutting point)
REST={'Knife':(.14,(-.307,.184,0)),'Fork':(.045,(.030,.164,0)),
      'Whisk':(.083,(.11,.175,0)),'Ladle':(.107,(.234,.171,0)),
      'Turner':(.108,(.359,.177,0)),'Sieve':(.074,(.512,.206,0)),
      'Cup':(.052,(.603,.168,0)),'Mint':(.00048,(.657,.118,0))}
def xyz(xy,z): return (*xy,z)
def norm(a):return sqrt(float(a@a))
def limit(a,r):return a*min(1,r/(1.e-12+norm(a)))
def bearing_force(m1,m2,delta,relative_velocity,h,limit_N):
    reduced=m1*m2/(m1+m2)
    stiffness=reduced*95.**2
    damping=2*.84*95.*reduced
    return limit((stiffness*delta+(damping+h*stiffness)*relative_velocity)/
                 (1.+h*(damping+h*stiffness)/reduced),limit_N)
def rot(t):return np.array([[cos(t),0,sin(t)],[0,1,0],[-sin(t),0,cos(t)]])
def world(p):return (1.76+p[1],-p[0],.927+p[2])
def axis(i,t):
    return (-.152+(.199-.009*i)*(t-.5)+.005*i,
            -.061+.097*i+(.036-.010*i)*(2*t-1)**2+(.006-.016*i)*(2*t-1)+.003*i*np.sin(7*t))
# Radius and height of the actual 112-sided inner glass surface.
BOWL_WALL=((.066,.006),(.085,.022),(.097,.041),(.105,.065),(.107,.084))
BOWL_AREA=56*sin(2*pi/112)
FLOUR_DENSITY=560.   # kg/m3 bulk density for the external dry-flour challenge
FLOUR_SLOPE=.675     # tangent of the dry pile's angle of repose

@lru_cache(32)
def charge_height(m):
    volume=max(0.,m)/1030.
    for (r0,z0),(r1,z1) in zip(BOWL_WALL,BOWL_WALL[1:]):
        slab=BOWL_AREA*(z1-z0)*(r0*r0+r0*r1+r1*r1)/3
        if volume<=slab:
            slope=(r1-r0)/(z1-z0)
            radius=(r0**3+3*slope*volume/BOWL_AREA)**(1/3)
            # Avoid loss of precision in the height of the final ladle residue.
            return z0-.006+3*volume/(BOWL_AREA*(r0*r0+r0*radius+radius*radius))
        volume-=slab
    raise ValueError('bowl capacity exceeded')
def length2(p,q):return hypot(p[0]-q[0],p[1]-q[1])
def food_weight(i):return [.103,.099][i]
def rind_weight(i):return [.052,.049][i]
def interior(i):return [.053,.0513][i]
def yolk_mass(i):return 1030.*4*pi/3*(.0152-.00035*i)**3
def seat(i):return [.0146,.0142][i]
def profile(i,u):
    # Asymmetric tapered neck and rounded floral tip share pulp and rind coordinates.
    return seat(i)*(.981+.019*np.sin(pi*u)+.011*i*np.sin(8*u))*(1-.62*(1-u)**12-.795*u**17)
def shell_height(i):
    return .02210-.0004*i
@lru_cache(2*N)
def portion(i,j):
    v=[profile(i,(k+.5)/N)**2 for k in range(N)]
    return food_weight(i)*v[j]/sum(v)

@dataclass
class Body:
    name:str
    mass:float
    start:tuple
    temp:float=21.
    def __post_init__(self):
        self.p=np.array(self.start,float)
        self.v=np.zeros(3)
        self.angle=self.rate=self.load=self.impulse=0.
        self.floor=self.p[2]
        self.support='counter'
        self.reaction=np.zeros(3)
        self.reaction_torque=0.
        self.yaw=self.yaw_rate=self.roll_load=0.
        self.chip=self.name.startswith(('B0c','B1c'))
    def measure(self):
        return [*self.p,*self.v,self.angle,self.rate,self.mass,self.temp,self.support]
    def step(self,s,goal,floor,support,weight=0.,drag=0.,lift_mass=0.):
        h=s.h
        m=self.mass+weight
        I=m*(.010 if self.chip else .065 if self.name=='Turner' else .043)**2
        f=np.zeros(3)
        tau=0.
        if goal is not None:
            dest,angle,speed=goal
            vel=limit((np.asarray(dest)-self.p)*22,speed)
            f=(vel-self.v)*m*48
            f[2]+=G*(m+lift_mass)
            f=limit(f,min(16.,.006+90*m))
            bound=.029*m*G if self.chip else .42
            tau=np.clip(I*41*(np.clip((angle-self.angle)*19,-6.,6.)-self.rate),-bound,bound)
        pre=self.v.copy()
        old=self.p.copy()
        a0=self.angle
        torque=tau+self.reaction_torque+self.roll_load
        if self.chip:
            self.rate=(self.rate+h*torque/I)/(1.+h*1.8)
            if self.p[2]<=floor+.00015:
                friction=.0014*m*G*h/I
                self.rate-=np.clip(self.rate,-friction,friction)
        else:
            self.rate+=(torque/I-1.8*self.rate)*h
        self.angle+=self.rate*h
        self.v+=(f+self.reaction)*(h/m)
        self.reaction[:]=0.
        self.reaction_torque=0.
        self.v[2]-=G*h
        self.v*=exp(-h*drag)
        self.p+=self.v*h
        self.impulse=0.
        self.support='free'
        self.floor=floor
        if self.p[2]<=floor+1e-9 and self.v[2]<=0:
            self.impulse=-self.v[2]*m
            tang=limit(-self.v[:2]*m,.39*self.impulse)
            self.v[:2]+=tang/m
            self.v[2]=0.
            self.p[2]=floor # unilateral normal constraint
            self.support=support
            if self.impulse>0 and (goal is not None or abs(pre[2])>.001):
                point=self.p
                if self.name=='Fork' and support=='Bowl' and length2(self.p,BOWL)<.054:
                    from .utensil import glass_contact
                    point=glass_contact(self,s.tilts['Fork'])
                s.hit(self.name,support,point,self.impulse,norm(tang),
                      .5*m*pre[2]**2 if pre[2]<-.02 else 0.,'glass' if support=='Bowl' else 'impact')
        if goal is not None:
            axis=(-sin(self.yaw)*tau,cos(self.yaw)*tau,0.) if self.chip else (0.,tau,0.)
            s.force(self.name,old,f,axis,float(f@(self.p-old)+tau*(self.angle-a0)))
        self.load=self.impulse/h

@dataclass
class Round:
    id:int
    p:np.ndarray
    temp:np.ndarray
    m:float=0.
    radius:float=.012
    set:np.ndarray=field(default_factory=lambda:np.zeros((2,3)))
    dose:np.ndarray=field(default_factory=lambda:np.zeros((2,2)))
    dwell:np.ndarray=field(default_factory=lambda:np.zeros(2))
    water:float=0.
    oil:float=0.
    vapor:float=0.
    theta:float=0.
    bend:float=0.
    vz:float=0.
    vxy:np.ndarray=field(default_factory=lambda:np.zeros(2))
    omega:float=0.
    carrier:object=None
    support:str='Pan'
    cut:float=0.
    sources:np.ndarray=field(default_factory=lambda:np.zeros(4))
    @property
    def face(self):return int(cos(self.theta)<0)
    @property
    def thickness(self):return self.m/(1010*pi*self.radius**2+1e-12)
    @property
    def brown(self):return 1-np.exp(-self.dose)
    def data(self):
        return dict(id=self.id,p=self.p.tolist(),r=self.radius,m=self.m,h=self.thickness,theta=self.theta,
                    bend=self.bend,support=self.support,T=self.temp.tolist(),gel=self.set.tolist(),
                    exposure=self.dwell.tolist(),brown=self.brown.tolist(),water=self.water,oil=self.oil,
                    vapor=self.vapor,cut=self.cut,sources=self.sources.tolist(),vz=self.vz,
                    vxy=self.vxy.tolist(),angular_velocity=self.omega)
    def heat(self,s):
        # Two parallel conduction paths, centre and thinner edge, each with two surface skins.
        if self.m<.0005:return
        h=s.h
        pan=self.support=='Pan'
        down=self.face
        j=2*down
        A=pi*self.radius**2
        a=A*np.array([.72,.28])
        thickness=max(.0035,self.thickness)*np.array([1.085,.78])
        g=.46*a/(thickness*.39)
        cap=self.m*3470*np.array([.78,.22])[:,None]*np.array([.13,.74,.13])
        T=self.temp
        q=(21-T)*a[:,None]*np.array([13.,2.,13.])
        for k in (0,2):
            x=g*(T[:,k]-T[:,1])
            q[:,1]+=x
            q[:,k]-=x
        lateral=.018*(T[1]-T[0])
        q[0]+=lateral
        q[1]-=lateral
        if pan:
            self.dwell[down]+=h
            wet=s.oil_contact(self)
            conductance=(300+wet*min(240,s.film*22000))*np.array([1.,.94])
            flux=conductance*a*(s.pan-T[:,j])
            # Cap transfer in the very first thin deposit.
            flux=np.minimum(flux,(s.pan-T[:,j]).clip(0)*cap[:,j]*.55/h)
            q[:,j]+=flux
            s.qpan-=float(flux.sum())
            oil=min(s.film,wet*h*A*.00084*min(1,s.film/.002))
            s.film-=oil
            self.m+=oil
            self.oil+=oil
        elif self.support=='Plate':
            loss=24*a*(T[:,j]-s.plate)
            q[:,j]-=loss
            s.plate+=float(loss.sum())*h/495
        # Surface mass transport and vaporisation in a saturated porous core.
        # A positive enthalpy surplus at atmospheric boiling goes to latent heat.
        # Both core paths draw down the same finite water inventory as the skins.
        evaporation=np.zeros_like(T)
        evaporation[:,::2]=(T[:,::2]-94).clip(0)*a[:,None]*.000077*min(1,self.water/max(.001,self.m*.55))
        L=2257000.
        evaporation[:,1]=np.maximum(0.,q[:,1]+(T[:,1]-100.)*cap[:,1]/h)/L
        possible=float(evaporation.sum())*h
        ev=min(self.water,possible)
        if possible>0:q-=evaporation*(L*ev/possible)
        self.water-=ev
        self.vapor+=ev
        self.m-=ev
        if pan:s.steam[self.id]=s.steam.get(self.id,0.)+ev
        T+=h*q/cap
        self.set+=h*(1-self.set)*((T-61).clip(0,44)*.0045)
        self.dose+=h*((T[:,::2]-110).clip(0)/30)**1.8*.012
        if pan and self.set[0,j]<.9:
            equilibrium=sqrt(self.m/(pi*1010*(.0075+.00028*sin(self.id*17))))
            self.radius+=h*(equilibrium-self.radius)*2.6*(1-self.set[0,j])
    def landing(self,s,incoming_vz):
        if length2(self.p,PLATE)<.12:
            support,floor='Plate',s.stack(self.p,self)
        elif length2(self.p,PAN)<.10:
            support,floor='Pan',FLOOR
        else:
            support,floor='counter',0.
        edge=abs(sin(self.theta))*self.radius-(1-abs(cos(self.theta)))*self.thickness*.5
        floor+=max(0.,edge)
        if self.p[2]>floor or self.vz>0:return None
        normal=-self.m*self.vz
        tangent=limit(-self.m*self.vxy,.36*normal)
        energy=.5*self.m*min(0.,incoming_vz)**2 if incoming_vz<-.02 else 0.
        self.vxy+=tangent/self.m
        self.vz=0.
        self.p[2]=floor
        s.hit(self.id,support,self.p,normal,norm(tangent),energy,'impact')
        return support
    def motion(self,s):
        t=s.b['Turner']
        h=s.h
        incoming_vz=self.vz
        gap=length2(t.p,self.p)
        if self.carrier is None and self.support=='Pan' and gap<self.radius+.038 and abs(t.p[2]-self.p[2])<.004:
            depth=self.radius+.038-gap
            force=min(3.,depth*72)
            self.bend+=h*24*(min(.011,force/(130+235*self.set[1,1]))-self.bend)
            s.hit('Turner',self.id,self.p,h*force,h*.19*force,force*h*norm(t.v)*.06,'scrape')
            if gap<.003 and self.set[1,2*self.face]>.68 and abs(t.angle)<.08:
                self.carrier=(self.theta,t.angle,self.p[:2].copy()-t.p[:2])
                self.support='Turner'
        else:self.bend*=exp(-h*9)
        if self.carrier is not None:
            base,initial,offset=self.carrier
            arm=rot(t.angle)@np.array([*offset,.0015+self.thickness*.5])
            centre=self.p+np.array([0.,0.,self.thickness*.5])
            gap=t.p+arm-centre
            target_v=t.v+t.rate*np.array([arm[2],0.,-arm[0]])
            v=np.array([*self.vxy,self.vz])
            f=bearing_force(self.m,t.mass,gap,target_v-v,h,4.5)
            I=self.m*(self.radius**2/4+self.thickness**2/12)
            blade_I=t.mass*.065**2
            reduced=I*blade_I/(I+blade_I)
            roll_error=base+t.angle-initial-self.theta
            torque=np.clip(reduced*(3000*roll_error+95*(t.rate-self.omega))/
                           (1.+95*h+3000*h*h),-.067,.067)
            t.reaction-=f
            t.reaction_torque-=torque+arm[2]*f[0]-arm[0]*f[2]
            v+=h*f/self.m
            v[2]-=G*h
            self.vxy[:]=v[:2]
            self.vz=v[2]
            self.p+=v*h
            self.omega+=h*torque/I
            self.theta+=h*self.omega
            s.bearing('Turner',self.id,t.p,f,torque,4.5,.067,h*(float(f@v)+torque*self.omega))
            self.bend+=h*15*(min(.010,(G+abs(t.rate))*self.m*.009)-self.bend)
            bearing=self.landing(s,incoming_vz)
            separation=norm(gap)
            released=separation>.021 or cos(t.angle-initial)<-.992 or bearing=='Plate'
            sound_work=0.
            if released:
                # Only stored compliance can ring when the loaded blade
                # separates. The force and torque use the same spring limits.
                stiffness=self.m*t.mass/(self.m+t.mass)*95.**2
                bend_work=.5*min(stiffness*separation,4.5)*separation
                twist_work=.5*min(3000.*reduced*abs(roll_error),.067)*abs(roll_error)
                sound_work=.06*(bend_work+twist_work)
                self.carrier=None
                self.support=bearing or 'air'
            s.hit('Turner',self.id,t.p,h*norm(f),h*abs(torque)/max(.01,self.radius),
                  sound_work,'scrape' if released else 'grip')
        elif self.support=='air':
            self.vz-=G*h
            self.p[:2]+=self.vxy*h
            self.p[2]+=self.vz*h
            self.theta+=self.omega*h
            self.support=self.landing(s,incoming_vz) or 'air'
        elif abs(self.omega)>1.e-7 or abs(sin(self.theta))>1.e-7 or norm(self.vxy)>1.e-7:
            # Two edges on a level support resist rocking. Resolve the roll
            # continuously and dissipate horizontal slip by Coulomb friction.
            angle=np.arctan2(sin(2*self.theta),cos(2*self.theta))*.5
            I=self.m*(self.radius**2/4+self.thickness**2/12)
            k=self.m*G*self.radius/.07
            c=1.8*sqrt(k*I)
            torque=np.clip((-k*angle-(c+h*k)*self.omega)/(1+h*(c+h*k)/I),
                           -self.m*G*self.radius,self.m*G*self.radius)
            self.omega+=h*torque/I
            self.theta+=h*self.omega
            self.vxy-=limit(self.vxy,.36*G*h)
            self.p[:2]+=h*self.vxy
            floor=s.stack(self.p,self) if self.support=='Plate' else FLOOR if self.support=='Pan' else 0.
            self.p[2]=floor+max(0.,abs(sin(self.theta))*self.radius-(1-abs(cos(self.theta)))*self.thickness*.5)
    def add(self,m,T,mix,point=None):
        if point is not None:
            self.p[:2]+=(point[:2]-self.p[:2])*(m/(self.m+m))
        self.temp+=(T-self.temp)*(m/(self.m+m))
        self.m+=m
        self.water+=.748*m
        self.sources+=mix

class Kitchen:
    def __init__(self):
        self.heat_round=Round.heat
        self.b={k:Body(k,*v) for k,v in REST.items()}
        from .utensil import Pitch,PROPERTIES
        self.tilts={k:Pitch(k) for k in PROPERTIES}
        for k,tilt in self.tilts.items():
            self.b[k].p[2]=tilt.park_height
        self.front=np.zeros((2,4))
        self.relax=np.zeros((2,4))
        self.cuts=np.zeros((2,N-1))
        self.damage=np.zeros((2,N))
        self.gaps=np.zeros(2)
        self.eggs=np.array([interior(i) for i in range(2)])
        self.yolks=np.array([yolk_mass(i) for i in range(2)])
        self.whites=self.eggs-self.yolks
        self.press=np.zeros(2)
        self.chunk_support={}
        self.chip_shapes={}
        self.chip_contact=None
        self.board_delta=np.zeros(3)
        self.board_gradient=np.zeros(2)
        self.board_load=0.
        self.last_board_delta=np.zeros(3)
        self.last_board_gradient=np.zeros(2)
        for i in range(2):
            for j in range(N):
                self.b[f'B{i}c{j}']=Body(f'B{i}c{j}',portion(i,j),xyz(axis(i,(j+.5)/N),BOARD+.004),22.)
            for k in range(4):
                key=f'B{i}p{k}'
                self.b[key]=Body(key,rind_weight(i)/4,xyz(axis(i,.5),BOARD+seat(i)+.004),22.)
            key=f'E{i}'
            self.b[key]=Body(key,[.059,.057][i],(.070+i*.081,-.132,shell_height(i)),12.+i)
        self.mix=np.zeros(4)
        self.scoop=np.zeros(4)
        self.batterT=21.
        self.scoopT=21.
        self.dispersion=0.
        self.egg_centres=np.zeros((2,2))
        self.white_centres=np.zeros((2,2))
        self.bowl_yolk=np.zeros(2)
        self.pulp=np.zeros((2*N,3))  # impact x, y and material mass for each section
        self.pulp_cache=None
        self.pan=self.plate=21.
        self.gas=self.qpan=0.
        self.cup=.0138
        self.film=self.wetted=0.
        self.oil_centre=np.array(PAN,float)
        self.powder=.003
        self.flour_input=self.flour=0.
        self.flour_centre=np.zeros(2)
        self.flour_temp=21.
        self.screen_v=np.zeros(2)
        self.shake=0.
        self.dust=[]
        from .sugar import Layer
        self.sugar_layer=Layer()
        self.sugar_emissions=0
        self.locations=[]
        self.fall=[]
        self.rounds=[]
        self.charge=None
        self.pours=[]
        self.landing=None
        self.pickup=None
        self.bite=None
        self.bite_icing=0.
        self.tick=0
        self.stable=0
        self.h=DT
        self.begin({})
    def begin(self,command):
        if self.landing:self.landing.samples.clear()
        if self.pickup:self.pickup.samples.clear()
        self.cmd=command
        self.goals=command.get('goals',{})
        self.contacts=[]
        self.forces=[]
        self.bearings=[]
        self.transfers=[]
        self.locations=[]
        self.steam={}
        self.offset=0.
    def force(self,name,p,f,tau,work):
        self.forces.append((self.offset,name,*world(p),f[1],-f[0],f[2],tau[1],-tau[0],tau[2],work))
    def bearing(self,tool,food,p,f,torque,limit_N,limit_Nm,work):
        self.bearings.append((self.offset,tool,food,*world(p),f[1],-f[0],f[2],torque,0.,0.,limit_N,limit_Nm,work))
    def hit(self,a,b,p,jn,jt,energy,kind):
        self.contacts.append((self.offset,a,b,*world(p),jn,jt,float(energy),kind))
    def flow(self,a,b,m):self.transfers.append((self.offset,a,b,float(m)))
    def stack(self,p,skip=None):
        # Resolve the base against the finite shoulder of the plate or supporting food.
        radius=skip.radius if skip is not None else .038
        edge=length2(p,PLATE)+radius
        floor=.009+max(0.,edge-.104)*.14
        for r in self.rounds:
            if r is skip or r.support!='Plate':continue
            dist=length2(p,r.p)
            if dist>=r.radius+radius:continue
            u=max(0.,dist-radius)/r.radius
            floor=max(floor,r.p[2]+r.thickness*(1.112-.33*u**4-.17*u**20))
        return floor
    def top(self,p):
        high=.009+max(0.,length2(p,PLATE)-.104)*.14
        for r in self.rounds:
            if r.support!='Plate':continue
            u=length2(p,r.p)/r.radius
            if u<1:
                if self.bite and self.bite.parent is r and p[0]>r.p[0]+.38*r.radius:continue
                high=max(high,r.p[2]+r.thickness*(1.105-.33*u**4-.17*u**20))
        return high
    def blend(self,j,m,T,source,point=None,kind=None):
        self.mix[j]+=m
        self.pulp_cache=None
        if point is not None and j<2:
            patch=self.pulp[j*N+int(source[3:])]
            patch[2]+=m
            patch[:2]+=(point[:2]-patch[:2])*(m/patch[2])
        if point is not None and j>=2:
            i=j-2
            if kind=='yolk':
                self.bowl_yolk[i]+=m
                amount=self.bowl_yolk[i]
                centre=self.egg_centres[i]
            else:
                amount=self.mix[j]-self.bowl_yolk[i]
                centre=self.white_centres[i]
            centre+=(point[:2]-centre)*(m/amount)
        self.batterT+=(T-self.batterT)*m/self.mix.sum()
        self.flow(source,'Bowl',m)
    def pulp_profile(self):
        if self.pulp_cache is None:
            patches=self.pulp[self.pulp[:,2]>1.e-12]
            centres=patches[:,:2]
            fraction=.88*(1.-self.dispersion)**1.4+.037*self.dispersion
            mass=patches[:,2]*fraction
            distance=np.linalg.norm(centres-np.asarray(BOWL),axis=1)
            radius=np.minimum(.019+.010*np.cbrt(patches[:,2]/.010)+.007*self.dispersion,
                              np.maximum(.008,.0655-distance))
            peak=3*mass/(1030.*pi*radius**2)
            base=.006+charge_height(max(0.,self.mix.sum()-mass.sum()))
            self.pulp_cache=base,centres,radius,peak,float(mass.sum())
        return self.pulp_cache
    def pulp_height(self,x,y):
        _,centres,radius,peak,_=self.pulp_profile()
        if not len(peak):return 0.
        if np.ndim(x)==0:
            shape=np.maximum(0.,1.-((x-centres[:,0])**2+(y-centres[:,1])**2)/radius**2)
            return float(peak@(shape*shape))
        height=0.
        for (cx,cy),r,h in zip(centres,radius,peak):
            height+=h*np.maximum(0.,1.-((x-cx)**2+(y-cy)**2)/r**2)**2
        return height
    def board_z(self,p):
        return BOARD+self.board_delta[2]+(p[0]+.15)*self.board_gradient[0]+(p[1]-.004)*self.board_gradient[1]
    def supported(self):
        # Tiny support deflections in the static friction regime, no rigid pose commands.
        d=self.board_delta-self.last_board_delta
        g=self.board_gradient-self.last_board_gradient
        if d.any() or g.any():
            for k,b in self.b.items():
                if not k.startswith('B') or b.mass<=0:continue
                if b.support not in ('counter','Board'):continue
                b.p+=d
                b.p[2]+=(b.p[0]+.15)*g[0]+(b.p[1]-.004)*g[1]
            self.last_board_delta=self.board_delta.copy()
            self.last_board_gradient=self.board_gradient.copy()
    def tools(self):
        for k in REST:
            b=self.b[k]
            p=b.p
            floor=0.
            support='counter'
            drag=0.
            if length2(p,PAN)<.112:
                floor=FLOOR
                support='Pan'
            elif length2(p,BOWL)<.074:
                floor=.006
                support='Bowl'
                if p[2]<self.pulp_profile()[0]+self.pulp_height(p[0],p[1]):drag=3.
            elif length2(p,PLATE)<.13:
                floor=.009 if k in ('Knife','Fork') else self.top(p)
                support='Plate'
            elif -.31<p[0]<.007 and -.112<p[1]<.122:floor,support=self.board_z(p),'Board'
            if k in self.tilts:
                target=self.cmd.get('pitch',{}).get(k,0.) if k in self.goals else None
                floor=self.tilts[k].step(self,b,floor,target)
            weight={'Ladle':sum(self.scoop),'Cup':self.cup,'Sieve':self.powder}.get(k,0.)
            carried=sum(r.m for r in self.rounds if r.carrier) if k=='Turner' else 0.
            if k=='Fork' and self.bite and self.bite.support=='Fork':carried=self.bite.mass
            if k in self.goals or norm(b.v)>1.e-6 or b.p[2]>floor+.00001 or b.support=='free' or b.reaction.any():
                b.step(self,self.goals.get(k),floor,support,weight,drag,carried)
                if k=='Knife' and b.support=='Board':self.board_load+=b.impulse
            if b.impulse and support in ('Pan','Bowl'):
                b.temp+=self.h*((21.-b.temp)*.001 if support=='Bowl' else (self.pan-b.temp)*.11)

    def bowl_contacts(self):
        """Find the bearing surface below each transferred banana section."""
        self.chunk_support.clear()
        if self.cuts.min()<1 or self.damage.min()>=1:return
        pieces=[]
        for i,j in zip(*np.where(self.damage<1)):
            body=self.b[f'B{i}c{j}']
            if length2(body.p,BOWL)<.072:
                pieces.append((body,i,j))
        if pieces:
            from .chip import supports
            supports(self,pieces)
    def fruit(self,i):
        h=self.h
        for k in range(4):
            b=self.b[f'B{i}p{k}']
            if self.front[i,k]<1:
                f=np.clip(self.cmd.get('pull',{}).get(b.name,0.),0,6)
                if f:
                    ds=min((1-self.front[i,k])*.21,max(0,f-1.6-.4*sin(41*self.front[i,k]))*h/19)
                    self.front[i,k]=min(1,self.front[i,k]+ds/.21)
                    self.force(b.name,xyz(axis(i,self.front[i,k]),b.p[2]),(f,0,0),(0,0,0),f*ds)
                    self.hit(b.name,'pith',xyz(axis(i,self.front[i,k]),b.p[2]),f*h,0,f*ds,'tear')
                continue
            if b.name in self.goals or b.support!='waste' or norm(b.v)>1.e-5:
                # A detached strip retains its bend until lifted clear. Overdamped
                # release of stored curvature against internal viscous drag.
                margin=self.board_z(b.p)+seat(i)+.004
                over=abs(b.p[0]+.15)<.269 and abs(b.p[1]-.004)<.164
                base=margin*(1-self.relax[i,k])+self.board_z(b.p)*self.relax[i,k] if over else 0.
                b.step(self,self.goals.get(b.name),base, 'Board' if over else 'waste')
                lift=np.clip((b.p[2]-margin)/.031,0.,1.)
                change=min(1-self.relax[i,k],h*lift*.24*(1-self.relax[i,k])/.034)
                self.relax[i,k]+=change
        if np.min(self.front[i])<1:return
        knife=self.b['Knife']
        fork=self.b['Fork']
        for j in range(1,N):
            if self.cuts[i,j-1]>=1:continue
            x,y=axis(i,j/N)
            if abs(knife.p[0]-x)<.003 and abs(knife.p[1]-y)<.031:
                dz=max(0,self.board_z(knife.p)+seat(i)*2-knife.p[2])
                a=min(1.,dz/(2*seat(i))+1e-12)
                delta=max(0,a-self.cuts[i,j-1])
                if delta:
                    self.cuts[i,j-1]+=delta
                    work=.055*delta
                    self.board_load+=h*1.9
                    # Lateral wedge reaction separates cut faces as the edge passes.
                    if self.cuts[i,j-1]>=1:
                        left=self.b[f'B{i}c{j-1}']
                        impulse=left.mass*.086
                        left.v[0]-=impulse/left.mass
                        self.hit('Knife',left.name,knife.p,impulse,0,.043*impulse,'cut')
                    self.hit('Knife',f'B{i}',knife.p,1.9*h,0,work,'cut')
                    knife.v[2]+=min(-min(knife.v[2],0)*.4,h*1.9/knife.mass)
        separated=self.cuts[i].min()==1
        for j in range(N):
            if self.damage[i,j]>=1:continue
            b=self.b[f'B{i}c{j}']
            if separated:
                inside=b.name in self.chunk_support
                level,support=self.chunk_support[b.name] if inside else (self.board_z(b.p),'Board')
                if b.name in self.goals or abs(b.p[2]-level)>1.e-7 or b.support!=support or norm(b.v)>.0001 or abs(b.rate)+abs(b.yaw_rate)>.00001 or b.roll_load:
                    from .chip import turn
                    turn(self,b,self.cmd.get('yaw',{}).get(b.name) if b.name in self.goals else None)
                    b.step(self,self.goals.get(b.name),level,support)
                if inside and b.support==support and abs(self.tilts['Fork'].angle)<.35 and length2(fork.p,b.p)<.020:
                    depth=b.p[2]+self.chip_shapes[b.name].under_tines(fork.p)-fork.p[2]
                    if depth>0:
                        load=min(6.,depth*620)
                        da=min(1-self.damage[i,j],max(0,load-.6)*h*2.35)
                        if self.damage[i,j]+da>=.90 and da>0:
                            # After structural collapse the remaining fibres
                            # enter the wet pulp under the same fork contact.
                            da=1.-self.damage[i,j]
                        self.damage[i,j]+=da
                        dm=da*portion(i,j)
                        if dm:
                            self.blend(i,dm,b.temp,b.name,b.p)
                            b.mass-=dm
                            self.hit('Fork',b.name,fork.p,h*load,.12*h*load,load*.022*da,'mash')
                            fork.v[2]+=min(.12,h*load/fork.mass)
            elif b.p[2]>self.board_z(b.p) or norm(b.v)>1.e-6:
                b.step(self,None,self.board_z(b.p),'Board')
    def egg(self,i):
        b=self.b['E'+str(i)]
        h=self.h
        floor=shell_height(i)+.0026*np.sin(7*self.gaps[i])
        if b.name in self.goals or b.p[2]>floor+.000001 or norm(b.v)>1e-6:
            b.step(self,self.goals.get(b.name),floor,'counter')
        load=np.clip(self.cmd.get('split',{}).get(b.name,0.),0.,14.)
        if load:
            d=min(.038-self.gaps[i],max(0,load-(8 if self.gaps[i]==0 else 1))*h*.012)
            if d>0:
                for sign in (-1,1):
                    self.force(b.name,b.p+np.array([sign*.016,0,0]),(sign*load,0,0),(0,0,0),load*d/2)
                self.hit(b.name,'shell',b.p,h*load,0,.026 if self.gaps[i]==0 else load*d*.025,'crack')
                self.gaps[i]+=d
        if self.gaps[i]>.001 and self.whites[i]>0:
            head=.025*(self.whites[i]/(interior(i)-yolk_mass(i)))**(1./3)
            dm=min(self.whites[i],(self.gaps[i]-.001)*.019*sqrt(2*G*head)*540*h)
            self.whites[i]-=dm
            b.mass-=dm
            self.drop('white',b.p-[0,0,.018],dm,b.temp,i+2)
        if self.yolks[i]>0:
            # The yolk membrane can squeeze under its own weight. It cannot
            # pass the shell before the aperture admits that loaded diameter.
            diameter=2*(.0152-.00035*i)
            if self.gaps[i]>=diameter-min(.2*diameter,self.yolks[i]*G/29.):
                self.drop('yolk',b.p.copy(),self.yolks[i],b.temp,i+2)
                b.mass-=self.yolks[i]
                self.yolks[i]=0.
        self.eggs[i]=self.whites[i]+self.yolks[i]
    def drop(self,kind,p,m,T,src=None):
        self.fall.append([kind,p.copy(),0.,float(m),T,src])
    def flour_radius(self):
        return (3*self.flour/(pi*FLOUR_SLOPE*FLOUR_DENSITY))**(1/3)
    def deposit_sugar(self,p,m):
        from .sugar import landing_cloud
        cell,xy,weights=landing_cloud(p)
        n=len(cell)
        distance=np.linalg.norm(xy-PLATE,axis=1)
        on_plate=distance<.153
        sites=np.where(on_plate,-1,-2)
        z=np.where(on_plate,np.interp(distance,[0.,.104,.111,.128,.147,.151,.153],
                                     [.009,.009,.010,.016,.024,.025,.024]),0.)
        material=np.zeros((n,7))
        for r in self.rounds:
            if r.support!='Plate':continue
            near=np.flatnonzero(np.linalg.norm(xy-r.p[:2],axis=1)<r.radius*1.13)
            if not len(near):continue
            inside,fields=self.sugar_layer.receiving_triangles(r,cell[near],xy[near])
            h=r.thickness*(fields[:,0]-.081*fields[:,1]*r.set[0,1])+r.bend*fields[:,2]+r.p[2]
            select=inside&(h>z[near])
            hit=near[select]
            z[hit]=h[select]
            sites[hit]=r.id
            material[hit]=fields[select]
        point=np.column_stack((xy,z))
        for site in np.unique(sites):
            member=sites==site
            where=point[member].mean(axis=0)
            share=m*float(weights[member].sum())
            if site>=0:
                point[member,:2]-=self.rounds[site].p[:2]
                target=f'Cake{site}'
            else:target='Plate' if site==-1 else 'counter'
            self.dust.append((where,share,target))
            self.locations.append([where.tolist(),share,target])
            self.flow('Sieve',target,share)
        self.sugar_layer.settle_cloud(cell,point,sites,material,m*weights,21.)
    def oil_contact(self,round_):
        if self.film<=0:return 0.
        a,b=self.wetted,round_.radius
        d=length2(self.oil_centre,round_.p)
        if d>=a+b:return 0.
        if d<=abs(a-b):return min(1.,(a/b)**2)
        angle_a=np.arccos(np.clip((d*d+a*a-b*b)/(2*d*a),-1.,1.))
        angle_b=np.arccos(np.clip((d*d+b*b-a*a)/(2*d*b),-1.,1.))
        lens=a*a*angle_a+b*b*angle_b-.5*sqrt(max(0.,(-d+a+b)*(d+a-b)*(d-a+b)*(d+a+b)))
        return float(lens/(pi*b*b))
    def liquids(self):
        h=self.h
        # Measured flux across the external feed boundary in the contamination
        # challenge. All mass falls through the scene before it can enter food.
        feed=min(.006-self.flour_input,h*min(.004,max(0.,self.cmd.get('flour_feed_kg_s',0.))))
        if feed>1.e-12:
            phi=2.39996*(self.tick*5+round(self.offset/h))
            p=np.array([BOWL[0]+.014+.0025*cos(phi),BOWL[1]-.008+.0025*sin(phi),.142])
            self.drop('flour',p,feed,21.)
            self.flour_input+=feed
            self.flow('ExternalFlour','in flight',feed)
        if self.flour>0 and self.mix.sum()>0:
            q=15.*pi*self.flour_radius()**2*(self.batterT-self.flour_temp)*h
            self.flour_temp+=q/(self.flour*1700.)
            self.batterT-=q/(sum(self.mix)*3500.)
        w=self.b['Whisk']
        if length2(w.p,BOWL)<.058 and abs(self.tilts['Whisk'].angle)<.4 and sum(self.mix[2:])>0 and w.p[2]<self.pulp_profile()[0]+self.pulp_height(w.p[0],w.p[1]):
            speed=norm(w.v)
            work=.87*speed*speed*h
            change=(1-self.dispersion)*(1-exp(-work/.13))
            self.dispersion+=change
            distance=self.pulp[:,:2]-w.p[:2]
            self.pulp[:,:2]-=distance*(change*np.exp(-np.sum(distance*distance,axis=1)/.0016))[:,None]
            self.pulp_cache=None
            self.hit('Whisk','batter',w.p,0,.87*speed*h,work,'whisk')
            self.batterT+=work/(sum(self.mix)*3500)
        c=self.b['Cup']
        if c.angle>1.05 and self.cup:
            dm=min(self.cup,h*(c.angle-1.05)*.033)
            self.cup-=dm
            self.drop('oil',c.p+rot(c.angle)@np.array([.021,0,.029]),dm,c.temp)
        if self.film:
            edge=.105-length2(self.oil_centre,PAN)
            self.wetted+=h*max(0.,edge-self.wetted)*(.71+.002*self.pan)
        l=self.b['Ladle']
        got=sum(self.scoop)
        avail=sum(self.mix)
        if length2(l.p,BOWL)<.04 and l.p[2]<.007+charge_height(avail) and abs(l.angle)<.12 and got<.0511 and avail>1e-9:
            m=min(.0511-got,avail,h*.106)
            q=self.mix*(m/avail)
            self.mix-=q
            self.bowl_yolk*=1.-m/avail
            self.pulp[:,2]*=1.-m/avail
            self.pulp_cache=None
            self.scoop+=q
            self.scoopT+=(self.batterT-self.scoopT)*m/(got+m)
            self.charge=None
            self.flow('Bowl','Ladle',m)
        if l.angle>1.06 and got>1e-9:
            dm=min(got,h*(l.angle-1.06)*.105)
            q=self.scoop*(dm/got)
            self.scoop-=q
            self.drop('batter',l.p+rot(l.angle)@np.array([.033,0,.025]),dm,self.scoopT,q)
        sieve=self.b['Sieve']
        # Excitation depends on grain motion relative to the shaking mesh.
        response=1-exp(-h/.076)
        self.screen_v+=response*(sieve.v[:2]-self.screen_v)
        self.shake=norm(self.screen_v-sieve.v[:2])
        if sieve.p[2]>.05 and self.powder>0:
            m=min(self.powder,max(0,self.shake-.122)*.010*h)
            if m:
                self.powder-=m
                j=self.sugar_emissions
                self.sugar_emissions+=1
                self.drop('sugar',sieve.p+[.021*cos(2.4*j),.018*sin(4.97*j),0],m,21.)
                self.hit('Sieve','powder',sieve.p,0,m*norm(sieve.v),m*.04,'sift')
        pending=[]
        for d in self.fall:
            kind,p,v,m,T,src=d
            v-=G*h
            p[2]+=v*h
            d[2]=v
            target='counter'
            floor=0.
            if length2(p,PAN)<.113:
                target='Pan'
                floor=FLOOR
                if kind=='batter':
                    wet=next((r for r in self.rounds if r.support=='Pan' and
                              length2(p,r.p)<r.radius and r.set[0,2*(1-r.face)]<.5),None)
                    if wet is not None:
                        target=f'Cake{wet.id}'
                        floor=wet.p[2]+wet.thickness
            elif length2(p,BOWL)<.085:
                target='Bowl'
                floor=self.pulp_profile()[0]+self.pulp_height(p[0],p[1])
                if kind=='flour' and self.flour:
                    floor+=FLOUR_SLOPE*max(0.,self.flour_radius()-length2(p,self.flour_centre))
            elif length2(p,PLATE)<.135:
                target='Plate'
                floor=self.top(p)
            if p[2]>floor:
                pending.append(d)
                continue
            p[2]=floor
            self.hit(kind,target,p,-v*m,0,.5*m*v*v,'flow')
            if kind in ('white','yolk') and target=='Bowl':
                self.blend(src,m,T,'E'+str(src-2)+kind.title(),p,kind)
            elif kind=='flour' and target=='Bowl':
                self.flour+=m
                self.flour_centre+=(p[:2]-self.flour_centre)*(m/self.flour)
                self.flour_temp+=(T-self.flour_temp)*(m/self.flour)
                self.flow('in flight','flour on batter',m)
            elif kind=='oil' and target=='Pan':
                self.film+=m
                self.oil_centre+=(p[:2]-self.oil_centre)*(m/self.film)
                self.wetted=max(self.wetted,min(.016,sqrt(self.film/(920*pi*.003))))
                self.flow('Cup','Pan',m)
            elif kind=='batter' and (target=='Pan' or target.startswith('Cake')):
                if self.charge is None:
                    if target=='Pan':
                        self.charge=Round(len(self.rounds),np.array([p[0],p[1],FLOOR]),np.full((2,3),T,float))
                        self.rounds.append(self.charge)
                    else:
                        self.charge=wet
                    self.pours.append(dict(tick=self.tick+1,receiving_surface=target,round=self.charge.id,
                                           first_hit=p.tolist(),mass_kg=0.))
                self.charge.add(m,T,src,p)
                self.pours[-1]['mass_kg']+=m
                self.flow('Ladle',self.charge.id,m)
            elif kind=='sugar':
                self.deposit_sugar(p,m)
            else:raise RuntimeError(('spill',kind,target,p,m))
        self.fall=pending
    def service(self):
        for r in self.rounds:
            k=self.b['Knife']
            if r is not self.rounds[-1] or r.support!='Plate' or self.bite or length2(k.p,r.p)>.026:continue
            penetration=r.p[2]+r.thickness-k.p[2]
            if penetration<=0:continue
            d=max(0,min(1,penetration/r.thickness+1e-9)-r.cut)
            if d:
                r.cut+=d
                self.hit('Knife',r.id,k.p,self.h*2.4,.002,d*r.thickness*2.4,'cut')
                if r.cut>=1:
                    frac=(np.arccos(.38)-.38*sqrt(1-.38**2))/pi
                    cake_mass=r.m*frac
                    bed=self.sugar_layer
                    attached=(bed.sites[:bed.count]==r.id)&(bed.fields[:bed.count,4]>.38)
                    self.bite_icing=float(bed.mass[:bed.count][attached].sum())
                    self.bite=Body('Bite',cake_mass+self.bite_icing,tuple(r.p),float(r.temp[0,1]))
                    self.bite.parent=r
                    self.bite.support='Plate'
                    self.flow(r.id,'Bite',cake_mass)
                    if self.bite_icing:self.flow('IcingOnCake'+str(r.id),'IcingOnBite',self.bite_icing)
        if self.bite:
            b=self.bite
            r=b.parent
            f=self.b['Fork']
            if self.landing:
                self.landing.advance(self,b,f)
            elif self.pickup:
                self.pickup.advance(self,b,f)
            b.temp+=(21-b.temp)*self.h*.006
    def substep(self,h=DT):
        if not 0<h<=.010001:raise ValueError(h)
        self.h=h
        self.board_load=0.
        self.supported()
        self.tools()
        self.bowl_contacts()
        for i in range(2):
            if self.damage[i].min()<1 or any(f'B{i}p{k}' in self.goals for k in range(4)):self.fruit(i)
            self.egg(i)
        self.liquids()
        self.gas=min(.49,max(0,self.cmd.get('gas',0.)))
        self.qpan=2010*self.gas*.72-2.05*(self.pan-21)
        for r in self.rounds:
            r.motion(self)
            self.heat_round(r,self)
        self.pan+=self.qpan*h/(.94*890+2000*self.film)
        self.plate+=h*(21-self.plate)*.002
        self.batterT+=h*(21-self.batterT)*.0018
        self.service()
        self.sugar_layer.contact(self,h)
        self.offset+=h
    def end(self):
        if abs(self.offset-.05)>1e-7:raise ValueError('missing physics interval')
        self.tick+=1
        released=not(self.forces or self.gas or self.fall or any(r.support in ('air','Turner') for r in self.rounds))
        still=(max(norm(b.v) for b in self.b.values())<.001 and
               all(abs(t.rate)*.15<.001 for t in self.tilts.values()) and
               all(abs(r.vz)+norm(r.vxy)+r.radius*abs(r.omega)<.001 for r in self.rounds) and
               (not self.bite or (self.bite.support==(self.landing.name if self.landing else 'Plate')
                and norm(self.bite.v)<.001 and (not self.landing or norm(self.landing.rate)*self.bite.parent.radius<.001))))
        self.stable=self.stable+1 if released and still else 0
    def state(self):
        return dict(tick=self.tick,board_delta=self.board_delta.tolist(),board_gradient=self.board_gradient.tolist(),board_impulse=self.board_load,bodies={k:v.measure() for k,v in self.b.items()},front=self.front.tolist(),rind_relaxation=self.relax.tolist(),cuts=self.cuts.tolist(),damage=self.damage.tolist(),
            gap=self.gaps.tolist(),eggs=self.eggs.tolist(),mix=self.mix.tolist(),egg_centres=self.egg_centres.tolist(),
            whites=self.whites.tolist(),yolks=self.yolks.tolist(),bowl_yolk=self.bowl_yolk.tolist(),white_centres=self.white_centres.tolist(),
            pulp_centres_xy_mass=self.pulp.tolist(),
            dispersion=self.dispersion,scoop=self.scoop.tolist(),batterT=self.batterT,scoopT=self.scoopT,
            flour_input_kg=self.flour_input,flour_on_batter_kg=self.flour,flour_centre=self.flour_centre.tolist(),flour_C=self.flour_temp,
            gas=self.gas,pan=self.pan,plate=self.plate,cup=self.cup,film=self.film,wetted=self.wetted,oil_centre=self.oil_centre.tolist(),screen_slip_mps=self.shake,powder=self.powder,dust=sum(d[1] for d in self.dust),fall_g=sum(d[3]*1000 for d in self.fall),
            local_deposition=self.locations,sugar_layer=self.sugar_layer.state(),in_flight=[[k,p.tolist(),v,m,T] for k,p,v,m,T,_ in self.fall],
            tool_pitch={k:[t.angle,t.rate,t.clearance,t.bearing] for k,t in self.tilts.items()},
            section_yaw={k:[b.yaw,b.yaw_rate] for k,b in self.b.items() if b.chip},
            rounds=[r.data() for r in self.rounds],pours=[dict(row) for row in self.pours],
            preload_m=self.pickup.preload if self.pickup else None,
            pickup=self.pickup.samples if self.pickup else None,
            landing=self.landing.samples if self.landing else None,
            bite=self.bite.measure() if self.bite else None,stable=self.stable,
            **({'bite_icing_kg':self.bite_icing} if self.bite else {}))
