"""07C5. SI mechanics. Material nodes in g, J, degC, seconds."""
import numpy as np
import json
from pathlib import Path

A=np.array
def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def write(path,obj):
    Path(path).write_text(json.dumps(obj,default=encode,indent=1,allow_nan=False))

lots=dict(floury_potato=[117,104,128,109,119,95,126,112,131,115,103,122,119],
          garlic_clove=[4.6,4.1,5.2,4.3],rosemary_sprig=[1.2,1.5,1.3],vegetable_oil=[55.2],sea_salt=[2.])
M=A(lots['floury_potato'],float)
assert sum(M)==1500
class Tuber:
    """A continuous transverse section field. All potential interfaces are bonded at reset."""
    def __init__(self,i):
        self.i=i
        r=np.random.default_rng(7050+i)
        self.p=r.uniform(0,6.28,5)
        self.b=r.uniform(.025,.028)
        self.h=r.uniform(.023,.026)
        self.a=.036
        self.z0=0.
        u=np.linspace(-1,1,401)
        # radial correction for density including asymmetric lobes and pits
        yz=self.ring(u[:,None],np.linspace(0,2*np.pi,160,endpoint=False))
        y,z=yz
        area=.5*(y*np.roll(z,-1,axis=1)-z*np.roll(y,-1,axis=1)).sum(1)
        self.a=M[i]*1e-6/1.08/(area.sum()*.005)
        self.z0=-z.min()
        self.height=z.max()+self.z0
        self.width=max(abs(y.min()),y.max())
        self.yaw=r.uniform(-.18,.18)
        n=round(self.a*1.45/.0039)
        self.sites=np.linspace(-.718,.718,n)*self.a+r.uniform(-.00028,.00028,n)
        self.top=self.section(self.sites)[1]
        self.bottom=self.section(self.sites)[0]
        keep=self.bottom<.0086
        self.sites,self.top,self.bottom=(v[keep] for v in (self.sites,self.top,self.bottom))
        self.front=self.top.copy()
        self.work=self.front*0
        self.strikes=self.front*0
        self.flex=self.front*0
        self.set_angle=self.front*0
        self.shear_J=self.front*0
        # Local variations in fibre compliance and cut pitch.
        pitch=np.gradient(self.sites)
        self.rigidity=(.0042/pitch)**1.4*r.uniform(.72,1.35,len(pitch))
        self.rigidity[r.integers(1,len(pitch)-1)]*=.49
    def ring(self,u,t):
        c=np.cos(t); s=np.sin(t)
        r=np.maximum(0,1-abs(u)**2.34)**.47
        a,b,d,e,f=self.p
        m=1+.052*np.sin(3*u+a)+.031*np.cos(t*3+u*3+b)+.024*np.sin(5*t-u+d)+.012*np.cos(11*u+4*t+f)+.008*np.cos(13*t+10*u+e)
        y=self.b*(r*m*c+.07*np.sin(3*u+d))
        z=self.h*(r*m*s+.055*np.cos(4*u+e)+u*.04)+self.z0
        return y,z
    def section(self,x):
        y,z=self.ring(np.atleast_1d(x)[:,None]/self.a,np.linspace(0,2*np.pi,96,endpoint=False))
        return z.min(1),z.max(1)
    def damage(self):
        return (self.top-self.front)/(self.top-self.bottom)
    def stiffness(self,soft):
        # Rotational stiffness in Nm/rad. Intact web bending scales with I.
        bridge=np.maximum(0.,self.front-self.bottom)
        return self.rigidity*(.29+1.3*(bridge/.0115)**3)*(1-.64*soft)
    def load_pair(self,x,shear,travel,dt):
        # Equal opposite shear loads open only intervening cuts, resisted
        # by each remaining ligament. A small plastic set survives release.
        lever=np.maximum(0.,self.top-self.front)
        window=np.clip((x+.004-abs(self.sites))/.007,0,1)
        moment=shear*window*lever
        target=np.minimum(.118,moment/self.stiffness(0))
        self.flex+=(target-self.flex)*(1-np.exp(-dt/.042))
        self.shear_J+=window*abs(shear*travel)/max(1,window.sum())
        self.set_angle+=np.maximum(0.,self.flex-.022)*abs(travel)*4.
        self.set_angle=np.minimum(.022,self.set_angle)
    def gap(self,heat):
        # Shrinkage of the dry crown relative to the moist core exerts a
        # bending moment on each hinge. Oil access and steam reduce adhesion.
        i=self.i
        lever=np.maximum(0.,self.top-self.front)
        d=heat.dry[i]
        soft=heat.gel[i]
        wet=heat.channel[i]/(heat.channel[i]+.8)
        strain=d*(.24+.76*soft)*(.64+.55*wet)
        # Only a fraction of the rim tensile load opens the web. Neighbouring
        # lamellae remain in wet adhesion except at compliant or worked cuts.
        # Estimated dry pull in N, varied with local cork and plastic strain.
        pull=.21*(1+.31*np.sin(self.sites*275+self.p[3])+.16*np.cos(self.sites*513+self.p[0]))
        pull+=.18*np.clip(self.set_angle/.006,0,1)**2
        moment=pull*strain*lever
        bend=moment/self.stiffness(soft)
        return self.damage()*(.0038+self.flex+self.set_angle+.147*np.tanh(bend/.147))
    def shift(self,x,z,index,heat):
        # cumulative differential bending above each fracture tip. Neutral axis at intact central base
        g=self.gap(heat)
        if np.ptp(self.front)>1.e-6:
            dx=np.zeros_like(z)
            for j in np.flatnonzero(g):
                dx+=g[j]*np.maximum(z-self.front[j],0)*((index>j).astype(float)-float(j<len(g)//2))
            return dx
        k=np.r_[0,np.cumsum(g)]
        q=np.r_[0,np.cumsum(g*self.front)]
        mid=len(self.front)//2
        dx=(k[index]-k[mid])*z-(q[index]-q[mid])
        return np.where(z>self.front[0],dx,0.)
    def result(self,h):
        return dict(mass_g=M[self.i],axes_m=[self.a,self.b,self.h],slit_x_m=self.sites,top_m=self.top,
                    tip_m=self.front,remaining_m=self.front-self.bottom,
                    cut_J=self.work,stop_Ns=self.strikes,opening_rad=self.gap(h),opening_mm=1000*self.gap(h)*(self.top-self.front)*(1-.044*h.dry[self.i]),
                    shear_J=self.shear_J,plastic_rad=self.set_angle,hinge_Nm_per_rad=self.stiffness(h.gel[self.i]))

class Roast:
    """Conservative network per tuber. Thin dryable rind, wet cut walls, basal bridge and core."""
    def __init__(self,food):
        self.food=food
        self.air=self.pan=self.poolT=21.
        self.rim,self.wall,self.core,self.base=np.full((4,13),21.)
        self.gel,self.brown,self.evap,self.dry,self.film,self.channel,self.basted,self.salt,self.qin,self.flux=np.zeros((10,13))
        self.oilT=np.full(13,21.)
        self.pool=self.spoon=0.
        self.spoonT=self.steelT=21.
        self.reserve=55.2
        self.shaker=2.
        self.aroma=np.full(7,21.)
        self.aroma_loss=np.zeros(7)
        self.bulk=np.zeros(13)
        self.mat=self.assigned=0.
        self.exposure=0.
        self.airJ=0.
        self.oven_on=False
    def load(self):
        self.cut=A([p.damage().mean() for p in self.food])
        self.access=self.cut**2
        self.area=(M/115)**.667
    def put(self,i,g,T,basting):
        if i<0:
            self.poolT=(self.pool*self.poolT+g*T)/(self.pool+g)
            self.pool+=g
            return
        oil=self.film[i]+self.channel[i]
        self.oilT[i]=(oil*self.oilT[i]+g*T)/(g+oil)
        self.film[i]+=g
        if basting:self.basted[i]+=g
    def wick(self,i,load,dt):
        penetration=self.food[i].damage().mean()
        aperture=np.mean(self.food[i].gap(self))
        f=self.film[i]*(1-np.exp(-dt*load*.54*penetration**2*min(1.5,aperture/.021)))
        self.film[i]-=f
        self.channel[i]+=f*.56
        if f:self.put(-1,f*.44,self.oilT[i],False)
    def integrate(self,dt,power,opened,inside,ontray,garnish,roast=False):
        # Oven thermostat, load and asymmetric losses. Outside holds these are real seconds.
        if roast:
            self.mat+=dt
            self.assigned+=dt/5
        self.oven_on=power>.5
        setpoint=21+179*min(1.,power/.94)
        airW=min(3400.,max(0.,(setpoint-self.air)*1100))
        loss=(self.air-21)*(3.1+opened*20)
        self.airJ+=airW*dt
        air=self.air if inside else 21.
        qpan=(air-self.pan)*(8.8 if inside else 3.1)
        if not hasattr(self,'cut'):
            self.air+=dt*(airW-loss-qpan*inside)/1450.
            return
        if inside:self.exposure+=dt
        contact=ontray*(self.pan-self.base)*.23*self.area
        film=self.film+self.channel
        # heat capacity of oil in bound film, evaporation from locally available water
        kw=(.036+.107*self.access)*self.area
        # Oil in the cut mouths wets both lips. Additional exposed
        # area around the lips also contributes to convective drying.
        rim_oil=self.film+.36*self.channel*self.cut
        kr=(.092+.024*np.minimum(rim_oil,2))*self.area
        qr=(air-self.rim)*kr
        qw=(air-self.wall)*kw
        rc=(self.rim-self.core)*.093*self.area
        wc=(self.wall-self.core)*(.15+.56*self.access)*self.area
        bc=(self.base-self.core)*.22*self.area
        qf=(self.oilT-self.rim)*np.minimum(.36,film*.15)
        # latent flux limited by free water and bound-water diffusion, J/g
        drycap=.068*M
        latent=np.minimum(np.maximum(0.,(self.rim-75)*.29)*np.maximum(0,1-self.dry),
                          np.maximum(0,drycap-self.evap)*2257/dt)
        steam=np.maximum(0,self.wall-97.)*2.6
        internal=np.maximum(0,self.core-98.5)*5.8
        bottom=np.maximum(0,self.base-98.)*1.7
        self.evap+=latent*dt/2257.
        self.flux=(latent+steam+internal+bottom)/2257.
        self.bulk+=dt*(steam+internal+bottom)/2257.
        self.dry[:]=np.minimum(1,self.evap/drycap)
        self.rim+=dt*(qr-rc-latent+qf)/(M*.091*3.45-self.evap*3.2)
        self.wall+=dt*(qw-wc-steam)/(M*.22*3.55)
        self.core+=dt*(wc+bc+rc-internal)/(M*.53*3.55)
        self.base+=dt*(contact-bc-bottom+(air-self.base)*.014)/(M*.159*3.55)
        self.oilT-=dt*qf/np.maximum(.001,2*film)
        self.gel+=dt*(1-self.gel)*np.clip((self.core-70)/25,0,1)**2/340
        self.brown+=dt*(1-self.brown)*np.maximum(0,self.rim-112)*self.dry*(.65+.3*np.minimum(2,rim_oil))/35000
        self.qin+=dt*(qr+qw+contact+(air-self.base)*.014)
        # draining film, capillary migration at opened cut faces
        flow=np.maximum(0,self.film-1.28)*ontray*(1-np.exp(-dt*.015))
        w=.32*self.cut*flow
        self.channel+=w
        self.film-=flow
        if flow.sum()>0:self.put(-1,(flow-w).sum(),np.average(self.oilT,weights=flow-w),False)
        qp=(self.pan-self.poolT)*min(.85,self.pool*.08)
        if self.pool>0:self.poolT+=dt*qp/(self.pool*2)
        exchange=(self.spoonT-self.steelT)*min(.18,self.spoon*.43)
        if self.spoon>0:self.spoonT-=dt*exchange/(2*self.spoon)
        self.steelT+=dt*(exchange+.15*(21-self.steelT))/32.
        ga=A(lots['garlic_clove']+lots['rosemary_sprig'])
        qa=garnish*(self.pan-self.aroma)*.022
        vent=np.maximum(0,self.aroma-92)*.045*np.maximum(0,1-self.aroma_loss/(ga*.36))
        self.aroma_loss+=dt*vent/2257
        self.aroma+=dt*(qa+(air-self.aroma)*.011-vent)/(ga*3.2)
        self.pan+=dt*(qpan-contact.sum()-qp-qa.sum())/523.
        self.air+=dt*(airW-loss-inside*(qpan+qr.sum()+qw.sum()))/1450.
    def read(self):
        return dict(oven_C=self.air,pan_C=self.pan,core_C=self.core,rim_C=self.rim,cut_C=self.wall,
                    base_C=self.base,gel=self.gel,dry=self.dry,maillard=self.brown,water_lost_g=self.evap+self.bulk,
                    in_J=self.qin,heater_J=self.airJ,oil_skin_g=self.film,oil_C=self.oilT,oil_gap_g=self.channel,
                    basted_g=self.basted,pool_g=self.pool,pool_C=self.poolT,spoon_g=self.spoon,spoon_C=self.spoonT,
                    steel_C=self.steelT,cup_g=self.reserve,salt_g=self.salt,salt_left_g=self.shaker,aromatic_C=self.aroma,
                    aromatic_evap_g=self.aroma_loss,assigned_s=self.assigned,material_s=self.mat)
