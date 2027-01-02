"""Reduced plate contact, crack coordinates, gravity drainage and syrup flow."""
import numpy as np

def tear(y,z):
    # Coordinates in the unbroken pastry. The ligament curves round inclusions
    # and joins the vent at the top. Both lips use the same material boundary.
    low=np.clip((.024-z)/.005,0.,1.)
    away=np.clip((abs(y)-.006)/.009,0.,1.)
    return (low+(1-low)*away)*(-.0038+.0021*np.sin(410*y+160*z)+.0011*np.sin(1160*y-510*z)
            +.00071*np.cos(2210*y+1260*z)+.00041*np.sin(4800*y-3380*z))

def deform(x,y,z):
    return x+tear(y,z)*np.maximum(0,1-abs(x)/.018)**2

class Plate:
    """Fixed table support, 192 mm glazed stoneware, 7 mm flat crockery bed."""
    tare=342.
    dx=.001
    rho=1.24e6
    def __init__(self,center):
        self.center=center
        self.target=center+np.array([.015,0.,0.])
        self.T=21.
        self.rng=np.random.default_rng(6249)
        self.X,self.Y=np.meshgrid(np.arange(-56,10)*self.dx,np.arange(-33,34)*self.dx)
        self.lip=tear(self.Y,0.)
        self.bed=self.rng.normal(0,2.5e-5,self.X.shape)
        self.pin=.000055+.000049*np.sin(468*self.X+371*self.Y)*np.cos(173*self.X-805*self.Y)
        self.pin+=self.rng.uniform(0,.000056,self.X.shape)
        self.film=np.zeros(self.X.shape)
        self.tm=np.zeros_like(self.film)
        self.drops=[]
        self.crumbs=[]
        self.impulse=0.
        self.drag=0.
        self.work=0.
        self.area=0.
        self.air=0.
        self.dry=0.
        self.capacity=None
        self.part=0.
    def mass(self):
        return float(self.film.sum()+self.dry)
    def state(self):
        return dict(center_m=self.center,tare_g=self.tare,plate_C=self.T,
                    pool_g=self.film.sum(),airborne_g=self.air,crumb_g=self.dry,
                    wet_area_mm2=self.area,peak_mm=1000*self.depth().max(),
                    pool_C=self.tm.sum()/max(self.film.sum(),1.e-15) if self.film.any() else None,
                    syrup_capacity_g=self.capacity,fracture_work_J=self.work,friction_N=self.drag,
                    shear_Ns=self.impulse,crumbs=len(self.crumbs),fracture_fraction=self.part)
    def depth(self):
        return self.film/(self.rho*self.dx**2)
    def emit(self,p,T,water,h):
        if self.capacity is None:
            # Remaining mobile sweet liquor is a fraction of hot aqueous phase.
            self.capacity=min(.055*p.fruit,.125*water)
        aperture=np.clip((p.crack-.002)/.014,0.,1.)
        if aperture<=0:return
        remaining=max(0.,self.capacity-p.juice)
        rate=3.6*aperture**1.5*np.exp(.037*(T-68))
        dm=remaining*(-np.expm1(-rate*h))
        if dm>.00020:  # smaller beads cling to the cut face
            y=self.rng.choice([-.010,.003,.012],p=[.51,.35,.14])+self.rng.normal(0,.0012)
            x=tear(y,.005)-min(.66*p.crack,.004+self.rng.uniform(0,.006))
            self.drops.append([np.array([x,y,.005]),np.array([-.018,.0,-.04]),dm,T,False])
            p.juice+=dm
        # Breaking the remaining sidewall sheds grains of baked pastry and sugar.
        if p.crack>.010 and self.rng.random()<.71 and p.crumb<.085 and self.drag>.015:
            for _ in range(3):
                side=self.rng.choice([-1,1])
                y=side*self.rng.uniform(.022,.030)
                z=self.rng.uniform(.006,.023)
                x=tear(y,z)-self.rng.random()*p.crack
                vel=np.array([self.rng.uniform(-.22,.09),side*self.rng.uniform(.04,.22),self.rng.uniform(0,.17)])
                mass=self.rng.uniform(.00025,.0033)
                self.drops.append([np.array([x,y,z]),vel,mass,p.skin,True])
                p.crumb+=mass
    def drain(self,p,b):
        if not p.half:return
        if p.slot!='plate':raise RuntimeError('fork or runoff outside plate')
        p.skin=b.heat.T[1,p.i]
        dt=.0125
        for _ in range(4):
            self.emit(p,b.heat.T[4,p.i],b.heat.water[3:,p.i].sum(),dt)
            flying=[]
            for item in self.drops:
                x,v,m,T,crumb=item
                x+=v*dt
                x[2]-=.5*9.81*dt**2
                v[2]-=9.81*dt
                if x[2]>0:
                    flying.append(item)
                    continue
                if np.linalg.norm(x[:2]+[.015,0.])>.069:raise RuntimeError('missed dish')
                b.drive[2]+=m
                b.drive[0]+=-v[2]*m*.001
                if crumb:
                    self.dry+=m
                    x[2]=.76*(m/3.6e6)**(1/3)
                    self.crumbs.append([x,m,T])
                    continue
                i,j=np.rint(x[1::-1]/self.dx).astype(int)+[33,56]
                self.film[i,j]+=m
                self.tm[i,j]+=m*T
            self.drops=flying
            if self.film.any():self.spread(p,dt)
        self.air=sum(k[2] for k in self.drops)
        self.area=float((self.depth()>2e-5).sum()*1e6*self.dx**2)
        for c in self.crumbs:c[2]+=(self.T-c[2])*.011
        assert abs(self.air+self.mass()-p.juice-p.crumb)<1e-8
    def spread(self,p,dt):
        # Conservative finite volumes. Lateral flux from hydraulic head on
        # wettable ceramic. Cold syrup slows and contact lines pin as it thins.
        film=self.film
        temp=self.tm/np.maximum(film,1e-20)
        depth=self.depth()
        lip=self.lip
        free=(self.X<lip-.00025)&(self.X>lip-p.crack+.00025)
        head=depth+self.bed
        dh=np.zeros_like(film)
        energy=np.zeros_like(film)
        mobility=np.minimum(.21,dt*20*np.clip(depth/.00084,0,1)**1.5*np.exp(.03*(temp-62)))
        for a in (0,1):
            l,r=(slice(1,None),slice(None,-1)) if a==0 else ((slice(None),slice(1,None)),(slice(None),slice(None,-1)))
            delta=head[l]-head[r]
            flux=np.maximum(0,abs(delta)-self.pin[l])*self.dx**2*self.rho
            flux=np.where(delta>0,np.minimum(film[l]*.21,flux*mobility[l])*free[r],
                    -np.minimum(film[r]*.21,flux*mobility[r])*free[l])
            adv=flux*np.where(flux>0,temp[l],temp[r])
            dh[l]-=flux
            dh[r]+=flux
            energy[l]-=adv
            energy[r]+=adv
        film+=dh
        self.tm+=energy
        exchange=(self.tm-film*self.T)*np.minimum(.15,dt*.46/np.maximum(.12,depth/.001))
        self.tm-=exchange
        self.T+=exchange.sum()*3.4/(.84*self.tare)
