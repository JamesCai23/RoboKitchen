"""Unincorporated whites on an equal-area polar mesh above the continuous phase.

Each patch carries grams, ambient mL of bubbles and sensible enthalpy (J).
The same surface coordinates are used for the blade, appearance and depth probes.
Exchange and breakup coefficients are estimates for a wet protein foam.
"""
import math
import numpy as np
from .material import ROOM, CP, WHITE, SUGAR, CACAO, DENSITY
from .service import radius, depth, BOWL_R


class Films:
    nr,na=32,112

    def __init__(self):
        self.q=np.zeros((4,self.nr,self.na)) # egg, sugar, air, sensible enthalpy
        self.u=np.sqrt((np.arange(self.nr)[:,None]+.5)/self.nr)
        a=(np.arange(self.na)[None,:]+.5)*(2*math.pi/self.na)
        self.x=self.u*np.cos(a)
        self.y=self.u*np.sin(a)
        self.bulk_C=ROOM
        self.to_foam_J=self.to_wall_J=self.escaped_ml=self.strain=0.
        self.rate_W=0.
        self.r=.06
        self.mass=0.
        self.revision=0

    def update(self,v):
        self.r=radius(depth(v.ml,BOWL_R),BOWL_R)-.00035
        self.revision+=1
        egg,sugar,air,H=self.q
        self.cap=egg*CP[WHITE]+sugar*CP[SUGAR]
        self.mass=float(egg.sum()+sugar.sum())
        self.bulk_cap=max(0.,float(v.g@CP-self.cap.sum()))
        v.mixed=1.-self.mass/max(1.e-10,float(v.g[WHITE]+v.g[SUGAR]))
        self.T=np.divide(H,self.cap,out=np.full_like(H,self.bulk_C),where=self.cap>1.e-12)
        self.area=math.pi*self.r**2/(self.nr*self.na)
        self.thickness=(egg/DENSITY[WHITE]+sugar/DENSITY[SUGAR]+air)*1.e-6/self.area
        # Thin filaments become translucent as the emulsion wets the foam.
        self.cover=-np.expm1(-self.thickness/.009)
        self.skin=self.bulk_C+(self.T-self.bulk_C)*self.cover
        v.core=self.bulk_C
        v.skin=float(self.skin.mean())

    def deposit(self,v,parcel,xy):
        if not self.revision:self.bulk_C=v.core
        self.r=radius(depth(v.ml+parcel.ml,BOWL_R),BOWL_R)-.00035
        dx=self.x*self.r-xy[0]
        dy=self.y*self.r-xy[1]
        # Footprint spreads as more light foam is heaped up on the same patch.
        width=.011+.010*min(1.,self.mass/65.)
        w=np.exp(-.5*((dx+.004*np.sin(145*dy))**2+(dy*.87)**2)/width**2)
        if self.revision:w/=1.+self.thickness/.018
        q=np.array([parcel.g[WHITE],parcel.g[SUGAR],parcel.air,parcel.skin*float(parcel.g@CP)])
        self.q+=q[:,None,None]*(w/w.sum())
        dm=parcel.give(v,parcel.g.sum())
        self.update(v)
        return dm

    def shear(self,v,xy,velocity,dip,work,dt):
        if work<=0:return
        # Conservative azimuthal transport by the measured blade sweep, varying
        # with radius. Fractional shifts split a cell between its two neighbours.
        speed=float(np.linalg.norm(velocity))
        turn=xy[0]*velocity[1]-xy[1]*velocity[0]
        sweep=dt*dip*turn/max(.0004,float(xy@xy))
        d=(self.u*self.r-np.linalg.norm(xy))
        twist=sweep*(.11+.46*np.exp(-(d/.019)**2))*(self.na/(2*math.pi))
        j=np.arange(self.na)[None,:]-twist
        k=np.floor(j).astype(int)
        i=np.arange(self.nr)[:,None]
        self.q=self.q[:,i,k%self.na]*(1-(j-k))+self.q[:,i,(k+1)%self.na]*(j-k)
        # Fold-over stretches and turns the film inward near the blade face.
        dist2=(self.x*self.r-xy[0])**2+(self.y*self.r-xy[1])**2
        local=np.exp(-dist2/.00115)
        flux=(self.q[:,1:]-self.q[:,:-1])*np.minimum(.32,120*work*local[1:])
        self.q[:,1:]-=flux
        self.q[:,:-1]+=flux
        # Matrix entrainment including subsurface circulation. No work, no breakup.
        strain=work*(12.+76.*local)
        self.strain+=float(strain.mean())
        dq=self.q*(-np.expm1(-strain))
        self.q-=dq
        cap=dq[0].sum()*CP[WHITE]+dq[1].sum()*CP[SUGAR]
        self.bulk_C=(self.bulk_cap*self.bulk_C+dq[3].sum()+work)/(self.bulk_cap+cap)
        # Shear rupture is stronger in the fast pass and on overheated surfaces.
        bulk_air=max(0.,v.air-self.q[2].sum())
        lost=bulk_air*(-math.expm1(-work*(.18+1.65*speed**2+.35*max(0.,self.bulk_C-39.))))
        self.escaped_ml+=lost
        v.air-=lost
        self.update(v)
        goal=.031*v.phi**1.35*(1.-.47*min(1.,speed))
        v.peak+=(goal-v.peak)*(-math.expm1(-work*14.))

    def exchange(self,v,dt):
        if self.bulk_cap<=1.e-7:return
        # J/K * K, paired fluxes are debited and credited at the same step.
        conduct=68.*self.area*self.cover
        q=(self.bulk_C-self.T)*np.minimum(.3*self.cap,conduct*dt)
        air=10.*self.area*dt*(ROOM-self.skin)
        to_wall=.45*(self.bulk_C-v.wall)*dt
        from_room=.095*(ROOM-v.wall)*dt
        self.q[3]+=q+air*self.cover
        self.bulk_C+=(np.sum(air*(1.-self.cover)-q)-to_wall)/self.bulk_cap
        v.wall+=(to_wall+from_room)/180.
        v.rejected_J-=float(from_room+air.sum())
        self.to_wall_J+=to_wall
        self.to_foam_J+=float(q.sum())
        self.rate_W=float(q.sum()/dt)
        self.update(v)

    def withdraw(self,v,dest,grams):
        # A through-depth scoop draws the same fraction of dispersed and free film.
        # Use its enthalpy temperature for the detached portion only.
        frac=min(1.,grams/v.g.sum())
        mean=(self.bulk_cap*self.bulk_C+self.q[3].sum())/(v.g@CP)
        dm=v.give(dest,grams,mean)
        self.q*=1.-frac
        self.update(v)
        return dm

    def sample(self,field,x,y):
        ri=np.clip((x*x+y*y)/self.r**2*self.nr-.5,0,self.nr-1.00001)
        aj=np.arctan2(y,x)*(self.na/(2*math.pi))-.5
        i=np.floor(ri).astype(int)
        j=np.floor(aj).astype(int)
        f=aj-j
        def row(k):return (1-f)*field[k,j%self.na]+f*field[k,(j+1)%self.na]
        return row(i)*(1.-(ri-i))+row(i+1)*(ri-i)

    def record(self):
        if not self.revision:return {}
        return dict(free_foam_g=self.mass,free_air_ml=self.q[2].sum(),bulk_C=self.bulk_C,
                    surface_C_range=[self.skin.min(),self.skin.max()],coverage=self.cover.mean(),
                    spatial_std=self.cover.std(),bulk_to_foam_J=self.to_foam_J,
                    bulk_to_foam_W=self.rate_W,bulk_to_wall_J=self.to_wall_J,
                    bubble_loss_ml=self.escaped_ml,shear_strain=self.strain)
