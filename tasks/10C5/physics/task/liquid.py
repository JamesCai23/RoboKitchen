"""Sliding bottom-fill measure, overflow at its low lip, Lagrangian jet and wall film.
SI except g, mL, Celsius. Absolute sensible heat has its datum at 0 C.
"""
import numpy as np
from math import cos, sin, tan, pi, sqrt, exp
from .model import DOSES, GRAMS, Z, SPOON, DISH, HOB, AMBIENT, DT, stock

WET=(0,1,2,3,5)
ML=np.array([15.,5.,15.,15.,0.,15.,0.,0.])
RHO=GRAMS/np.maximum(ML,1.)   # g/mL
CP=np.array([4.18,2.,3.7,3.7,0.,3.7,0.,0.])  # J/g/K; sauce shares Heat's mixture cp
RAD=.0183
BASE=.0014
RIM=.021
SEAL=.01940
FLOOR=.0018
AREA=pi*RAD**2
PISTON=pi*SEAL**2
# Quadrature across a round, flat-bottomed measure, with a horizontal free surface.
Y=((np.arange(128)+.5)/64-1)*RAD
W=2*np.sqrt(RAD**2-Y**2)
W*=AREA/W.sum()

def lip(theta):
    return np.array([0.,-SEAL*cos(theta)-RIM*sin(theta),RIM*cos(theta)-SEAL*sin(theta)])

def ease(x):
    u=max(0.,min(1.,x))
    return u*u*(3-2*u)

class Liquid:
    def __init__(self):
        self.flight=[]
        self.pool_g=np.zeros(8)
        self.pool_C=np.full(8,AMBIENT)
        self.xy=np.zeros((8,2))
        self.radius=np.zeros(8)
        self.water_C=AMBIENT
        self.spill=np.zeros(8)
        self.taken=np.zeros(8)
        self.sent=np.zeros(8)
        self.hits=np.zeros(8)
        self.impulse=np.zeros((8,3))
        self.air_J=np.zeros(8)
        self.hit_J=np.zeros(8)
        self.pan_J=np.zeros(8)
        self.mixed_J=np.zeros(8)
        self.mixed_g=np.zeros(8)
        self.theta=0.
        self.i=None
        self.time=0.
        self.seq=0
        self.press=0.
        self.bowl_force=np.zeros(3)
        self.reset_tick()

    def reset_tick(self):
        self.samples=[]
        self.contacts=[]
        self.launch=[]
        self.intake=[]

    def start_step(self):
        if len(self.samples)==12:self.reset_tick()
        self.samples.append([0.,0.,0.,0.])
        self.bowl_force.fill(0.)
        self.time+=DT/12

    def air_mass(self):
        return sum(a['g'] for a in self.flight)

    def depth(self,k,i):
        return k.cup[i]*1e-6/(RHO[i]*PISTON)

    def measure(self,k,i,dest,u,h):
        # Empty approach, axial stroke, vertical extraction, then transport.
        # Pivot about the low lip while tipping. Only the servo gets a target.
        p,v=k.p[SPOON],k.v[SPOON]
        source=stock(i)+Z*FLOOR
        hover=source+Z*.032
        water=i==0
        end=(k.p[DISH]+[.066,.004,.091]) if water else HOB+[-.031,-.074,.081]
        onset=.626 if water else .69
        theta=1.72*ease((u-onset)/(.12 if water else .151))
        if u<.195:
            f=ease(u/.167)
            dest[SPOON]=k.start[SPOON]+(hover-k.start[SPOON])*f+Z*.101*sin(pi*f)
        elif u<.367:
            dest[SPOON]=hover-Z*.03245*ease((u-.195)/.111)
        else:
            # Delay lateral motion until the wiper has cleared the neck.
            t=(u-.367)/(onset-.375)
            base=source+Z*(end[2]-RIM-source[2]+.036)*ease(t/.5)
            travel=ease((t-.26)/.74)
            base[:2]+=(end[:2]-lip(0.)[:2]-source[:2])*travel
            dest[SPOON]=base-Z*.036*ease((t-.58)/.42)+lip(0.)-lip(theta)
        self.i=i
        k.spoon_tilt=theta
        offset=p-source
        # Compliant wiper in the matching bore. The annular non-return
        # diaphragm opens only as the shoe displaces the moving surface.
        immersion=self.depth(k,i)-offset[2]
        self.press=0.
        if np.linalg.norm(offset[:2])<.00052 and immersion>0 and theta<.01:
            g=min(k.cup[i],immersion*PISTON*1.e6*RHO[i],
                  max(0.,AREA*(RIM-BASE)*1.e6*RHO[i]-k.spoon_g))
            if g>0:
                k.cup[i]-=g
                k.spoon_g+=g
                self.taken[i]+=g
                self.samples[-1][0]=g/h
                # Intake momentum and hydraulic resistance at the valve.
                speed=(g/h)*1.e-6/(RHO[i]*.58*PISTON)
                self.press=min(.5,.5*1000*RHO[i]*PISTON*speed**2)
                k.reaction[SPOON]+=self.press*Z-.001*g*v/h
                self.intake.append(dict(t=self.time,g=g,inlet_m=p.tolist(),immersed_m=immersion,
                                        head_after_m=self.depth(k,i),valve_N=self.press))
            if offset[2]<0:
                normal=max(0.,min(2.,-880*offset[2]-3.3*v[2]))
                k.reaction[SPOON]+=normal*Z
                k.contactN=normal

        # Integrate the volume under the lowest point of the rotating rim.
        # Finite hydraulic conductance leaves a transient head above the weir.
        if theta>0 and k.spoon_g>0:
            retained=0. if theta>=pi/2 else W@np.maximum(0.,RIM-BASE-(Y+RAD)*tan(theta))
            excess=max(0.,k.spoon_g/RHO[i]*1.e-6-retained)
            if excess>0.:
                speed=sqrt(19.62*excess/AREA)
                flow=(.00026 if water else .000183)*speed
                g=min(k.spoon_g,1.e6*RHO[i]*min(excess,h*flow))
                if g>0:
                    at=p+lip(theta)
                    relative=(lip(theta)-lip(self.theta))/h+np.array([0.,-.118,-.19-.63*speed])
                    vel=v+relative
                    k.reaction[SPOON]-=relative*(.001*g/h)
                    k.spoon_g-=g
                    self.sent[i]+=g
                    k.flow=g/h
                    self.samples[-1][1]=k.flow
                    self.seq+=1
                    a=dict(seq=self.seq,i=i,g=g,x=at.copy(),v=vel.copy(),C=AMBIENT,age=0.)
                    self.flight.append(a)
                    self.launch.append(dict(seq=self.seq,t=self.time-h,lip_m=at.tolist(),
                         speed_m_s=vel.tolist(),g=g,C=AMBIENT,retained_ml=retained*1.e6))
        self.theta=theta
        k.mass[SPOON]=.022+.001*k.spoon_g

    def level(self,k,i):
        if i==0:return k.p[DISH,2]+.00364+k.water*1.e-6/(pi*.091**2)
        # The local fresh film meets the hot, mixed film at its base.
        return HOB[2]+(k.sauce+k.oil)*1.e-6/(pi*.106**2)+self.thickness(i)

    def thickness(self,i):
        return self.pool_g[i]*1.e-6/(RHO[i]*pi*max(.003,self.radius[i])**2)

    def advance(self,k,h):
        keep=[]
        for a in self.flight:
            i=a['i'];g=a['g'];x=a['x'];v=a['v']
            # Solve the first crossing inside this 240 Hz substep, never
            # sample a landing point from the destination controller.
            level=self.level(k,i)
            dz=max(0.,x[2]-level)
            dt=min(h,(sqrt(v[2]**2+19.62*dz)+v[2])/9.81)
            x[0]+=dt*v[0]
            x[1]+=dt*v[1]
            x[2]+=dt*(v[2]-4.905*dt)
            v[2]-=9.81*dt
            a['age']+=dt
            # Free-jet convection to the rising hot boundary layer.
            dx=x[0]-HOB[0];dy=x[1]-HOB[1]
            r=sqrt(dx*dx+dy*dy)
            # Retain NumPy dot rounding where a contact could be marginal.
            if abs(r-.122)<1.e-12 or abs(r-.112)<1.e-12:r=np.linalg.norm(x[:2]-HOB[:2])
            air=AMBIENT+.39*(k.panC-AMBIENT)*exp(-max(0.,x[2]-HOB[2])/.065) if r<.122 else AMBIENT
            dC=(air-a['C'])*(1-exp(-.047*dt))
            self.air_J[i]+=CP[i]*g*dC
            a['C']+=dC
            if dt>=h:
                keep.append(a)
                continue
            bowl=i==0 and np.linalg.norm(x[:2]-k.p[DISH,:2])<.091
            pan=i!=0 and r<.112
            if not (pan or bowl):
                self.spill[i]+=g
                continue
            support=k.v[DISH] if bowl else np.zeros(3)
            dp=.001*g*(v-support)
            self.impulse[i]+=dp
            self.hits[i]+=g
            k.issued[i]+=g
            J=CP[i]*g*a['C']
            self.hit_J[i]+=J
            self.samples[-1][2]+=g/h
            self.samples[-1][3]+=.5*.001*g*np.sum((v-support)**2)/h
            if bowl:
                self.bowl_force+=dp/h
                self.water_C=(self.water_C*k.water+g*a['C'])/(k.water+g)
                k.water+=g
                k.mass[DISH]=.19+.001*k.water
            else:
                old=self.pool_g[i]
                self.xy[i]=(self.xy[i]*old+x[:2]*g)/(old+g)
                self.pool_C[i]=(self.pool_C[i]*old+g*a['C'])/(old+g)
                self.pool_g[i]+=g
                # Momentum-driven sheet with finite thickness at first contact.
                self.radius[i]=max(self.radius[i],sqrt(self.pool_g[i]*1.e-6/(RHO[i]*pi*.003)))
            self.contacts.append(dict(seq=a['seq'],t=self.time-h+dt,flight_s=a['age'],xyz_m=x.tolist(),
                receiver='bowl' if bowl else 'skillet',g=g,C=a['C'],sensible_J=J,
                impulse_Ns=dp.tolist(),v_m_s=v.tolist()))
        self.flight=keep

    def spread(self,k,h):
        # A finite local patch first contacts metal, then drains to the
        # shared pan film. Both exchanges carry their actual sensible heat.
        for i in (1,2,3,5):
            m=self.pool_g[i]
            if m<=0:continue
            cap=m*CP[i]
            radius=self.radius[i]
            G=pi*radius**2*1320.
            dQ=cap*(k.panC-self.pool_C[i])*(1-exp(-G*h/cap))
            dQ=min(dQ,cap*(98.-self.pool_C[i])) if i!=1 else dQ
            self.pool_C[i]+=dQ/cap
            k.panC-=dQ/455.
            self.pan_J[i]+=dQ
            dm=m*min(1.,h*4.7) if m>.0001 else m
            self.pool_g[i]-=dm
            self.mixed_g[i]+=dm
            self.mixed_J[i]+=dm*CP[i]*self.pool_C[i]
            if i==1:
                # Oil joins the metal's lumped thermal node.
                k.panC+=(self.pool_C[i]-k.panC)*(dm*CP[i])/(455.+(k.oil+dm)*CP[i])
                k.oil+=dm
            else:k.add_stock(i-2,dm,self.pool_C[i])
            self.radius[i]=min(.032,radius+h*sqrt(9.81*self.thickness(i))*.62)
            self.xy[i]+=(HOB[:2]-self.xy[i])*min(1.,h*.67)

    def observe(self,k):
        return dict(order=list(DOSES),source_g=k.cup.tolist(),taken_g=self.taken.tolist(),emitted_g=self.sent.tolist(),
            landed_g=self.hits.tolist(),missed_g=self.spill.tolist(),airborne_g=self.air_mass(),
            supported_liquid_g=float((self.taken-self.sent).sum()),native_spoon_target_g=1000*k.mass[SPOON],
            added_weight_N=float((self.taken-self.sent).sum()*.00981),
            spoon_C=AMBIENT,water_C=self.water_C,lip_m=(k.p[SPOON]+lip(k.spoon_tilt)).tolist(),
            intake=self.intake,emission=self.launch,impacts=self.contacts,
            samples_gps_and_W=self.samples,impulse_Ns=self.impulse.tolist(),
            airborne=[dict(a,x=a['x'].tolist(),v=a['v'].tolist()) for a in self.flight],
            air_heat_J=self.air_J.tolist(),impact_J=self.hit_J.tolist(),wall_heat_J=self.pan_J.tolist(),
            fresh_film_g=self.pool_g.tolist(),fresh_film_xy_m=self.xy.tolist(),fresh_film_C=self.pool_C.tolist(),
            mixed_g=self.mixed_g.tolist(),mixed_sensible_J=self.mixed_J.tolist())
