"""Bowl in SI units. Finite-rate free discharge with a moving lip.
Local +X runs downhill. CVs in flight remain separate from the skillet.
"""
import math
import numpy as np

Z=np.array([0.,.006,.025,.047,.083])
R=np.array([.030,.045,.058,.066,.069])
RIM=np.array([.071,0.,.0825])
# Horizontal circular slices of the inner profile, linear taper per section.
dz=.083/128
z=(np.arange(128)+.5)*dz
r=np.interp(z,Z,R)
G=np.array([0.,0.,-9.81])
MIX_M3=.000239  # 166 g shelled egg, 84 g rubbed cheese and first pepper dose

def rotation(angle):
    c,d=math.cos(angle),math.sin(angle)
    return np.array([[c,0.,-d],[0.,1.,0.],[d,0.,c]])

def capacity(a,level):
    # Integrate wetted circular segments below a horizontal gravity plane.
    f=np.clip((z*math.cos(a)-level)/(r*max(math.sin(a),1.e-8)),-1,1)
    return (r*r*(np.arccos(f)-f*np.sqrt(1.-f*f))).sum()*dz

def level(a,volume):
    if abs(a)<.001:
        return np.interp(volume,np.cumsum(math.pi*r*r*dz),z+dz/2)
    low,high=-.125,.125
    for _ in range(17):
        mid=(low+high)*.5
        if capacity(a,mid)<volume:low=mid
        else:high=mid
    return .5*(low+high)

def plane(a,volume):
    # Radial fan on a horizontal section clipped to every wall and rim.
    h=level(a,volume)
    c,d=math.cos(a),math.sin(a)
    # Find all crossings of the section in the axial meridian.
    xs=[]
    for wall in [R,-R]:
        u=Z*c-wall*d-h
        for i in np.flatnonzero(u[:-1]*u[1:]<=0):
            t=u[i]/(u[i]-u[i+1]+1.e-16)
            xs.append((wall[i]*(1-t)+wall[i+1]*t)*c+(Z[i]*(1-t)+Z[i+1]*t)*d)
    if d>1.e-7:
        for k in [0,-1]:
            if abs(Z[k]*c-h)<R[k]*d:xs.append((Z[k]-c*h)/d)
    if len(xs)<2:return
    x0=(min(xs)+max(xs))*.5
    phi=np.arange(96)*2*math.pi/96
    co,si=np.cos(phi),np.sin(phi)
    lo=np.zeros_like(phi)
    hi=lo+.18
    for _ in range(15):
        m=(hi+lo)*.5
        x=x0+m*co
        zz=x*d+h*c
        inside=(zz>=0)&(zz<=Z[-1])&((x*c-h*d)**2+(m*si)**2<np.interp(zz,Z,R)**2)
        lo=np.where(inside,m,lo)
        hi=np.where(inside,hi,m)
    w=np.linspace(1,.001,16)[:,None]
    return np.stack([x0+w*lo*co,w*lo*si,h+.00045*w**12+0*lo],-1)

class Discharge:
    def __init__(self,p):
        self.angle=self.omega=self.torque=self.work=0.
        self.lip=p+RIM
        self.head=self.lost=self.impulse=self.outlet=self.delivered=0.
        self.parcels=[]
        self.strike=None
        self.lip_vel=np.zeros(3)
    def tip(self,goal,remaining):
        # Estimated inertia about the cradle axis. Gravity on a gripped bowl.
        moment=.0015+.0011*remaining
        for _ in range(12):
            gravity=(.32*.042+remaining*.25*.021)*9.81*math.sin(self.angle)
            self.torque=float(np.clip(moment*(580*(goal-self.angle)-46*self.omega)-gravity,-.55,.55))
            self.omega+=(self.torque+gravity)/moment/240
            self.angle+=self.omega/240
            self.work+=abs(self.torque*self.omega)/240
    def step(self,s):
        old=self.lip
        end=s.pose+RIM@rotation(self.angle)
        self.lip_vel=(end-old)*20
        self.lip=end
        self.head=0.
        x=s.p.x[s.p.loc==0].reshape(-1,3)
        # The viscosity-limited sheet crosses the low rim, narrows in flight,
        # then exchanges mass and momentum only on impact with food or pan.
        self.impulse=self.outlet=self.delivered=0.
        dt=.005
        for i in range(10):
            lip=old+(end-old)*((i+.5)/10)
            rest=max(0.,s.beat-self.lost-s.poured-sum(q[2] for q in self.parcels))
            if rest>1.e-10 and self.angle>.002:
                sill=(RIM@rotation(self.angle))[2]
                self.head=max(0.,level(self.angle,rest*MIX_M3)-sill)
                excess=max(0.,rest-capacity(self.angle,sill)/MIX_M3)
                # Orifice width grows with head. Finite gravity drainage of the film.
                velocity=math.sqrt(2*9.81*self.head)
                width=min(.041,2*math.sqrt(.071*self.head))
                rate=.53*width*self.head*velocity
                if self.angle>1.4:rate=max(rate,min(.000095,excess*MIX_M3/.016))
                m=min(excess,rate*dt/MIX_M3)
                if m>1.e-12:
                    v=self.lip_vel+np.array([.36*velocity,0.,-.27*velocity-.045])
                    self.parcels.append([lip.copy(),v,m])
                    self.outlet+=m
            free=[]
            for pos,v,m in self.parcels:
                pos+=dt*(v+.5*dt*G)
                v+=dt*G
                if pos[2]>s.pan[2]+.102:
                    free.append([pos,v,m])
                    continue
                near=(x[:,0]-pos[0])**2+(x[:,1]-pos[1])**2<.009**2
                top=max(s.pan[2]+.002,x[near,2].max(initial=0.)+.00145)
                if pos[2]>top:free.append([pos,v,m])
                elif np.linalg.norm(pos[:2]-s.pan[:2])>.13:
                    self.lost+=m
                else:
                    if not s.decision:
                        s.decision=dict(tick=s.tick,pan=s.pan.copy(),burner=s.knob[0],pan_C=s.panT,
                            garlic=s.gar.copy(),egg_C=s.eggT,angle_deg=math.degrees(self.angle),first_hit=pos.copy())
                    self.strike=pos.copy()
                    self.delivered+=m
                    s.poured+=m
                    self.impulse+=m*.25*abs(v[2])
                    s.contact+=m*.25*abs(v[2])/.05
            self.parcels=free
        s.flow=self.outlet*4.9
    def ribbon(self):
        if len(self.parcels)<2:return
        path=np.array([q[0] for q in self.parcels[::-1]])
        speeds=np.array([np.linalg.norm(q[1]) for q in self.parcels[::-1]])
        diam=np.sqrt(np.array([q[2] for q in self.parcels[::-1]])*MIX_M3/(.005*np.pi*np.maximum(.06,speeds)))
        if self.outlet>0:
            path=np.vstack((self.lip,path))
            diam=np.r_[diam[0],diam]
        return path,diam
    def report(self):
        return dict(tilt_deg=math.degrees(self.angle),torque_Nm=self.torque,work_J=self.work,lip=self.lip,
            lip_mps=self.lip_vel,head_m=self.head,sheet_g=self.outlet*250,inflight_g=sum(q[2] for q in self.parcels)*250,
            delivered_g=self.delivered*250,missed_g=self.lost*250,impact=self.strike)
