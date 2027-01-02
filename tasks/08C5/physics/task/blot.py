"""Pan-local contact of the wrinkled sheet with a replenishing drippings film."""
import numpy as np

FLOOR=.007
RIM=.107
# Same sampled sheet for pressure, contact integration, stain and rendering.
Y,X=np.mgrid[-1:1:39j,-1:1:33j]
REST=np.c_[.026*X.ravel(),.034*Y.ravel(),
           (.002+.0016*np.sin(13*X+5*Y)+.003*Y*Y).ravel()]
Q=np.arange(X.size).reshape(X.shape)
FACES=np.stack([Q[:-1,:-1],Q[:-1,1:],Q[1:,1:],Q[1:,:-1]],axis=-1).reshape(-1,4)
AREA=np.zeros(len(REST))
np.add.at(AREA,FACES,.052*.068/(4*len(FACES)))
LOTS=('oil','rendered','juice')
# Top is flat to .92r then linear to the contact line. Integral of this profile.
FACTOR=(1+.92+.92**2)/3

def film(lots):
    volume=lots['oil']/906.+lots['rendered']/910.+lots['juice']/1000.
    r=np.clip(np.sqrt(volume/(.001*np.pi*FACTOR)),.012,.102)
    return r,volume/(np.pi*FACTOR*r*r)

def surface(rad,r,d):
    return np.clip((r-rad)/(.08*r),0,1)*d

def footprint(pos,rot):
    basis=rot['Saute'].T@rot['Paper']
    q=(pos['Paper']-pos['Saute'])@rot['Saute']+REST@basis.T
    depth=np.where((q[:,0]**2+q[:,1]**2)<RIM**2,
                   np.maximum(FLOOR-q[:,2],0.),0.)
    return q,depth,basis

def traction(pos,rot,vel):
    q,depth,_=footprint(pos,rot)
    n=rot['Saute'][:,2]
    v=vel['Paper'][:3]-vel['Saute'][:3]
    slide=v-n*(v@n)
    # Through-thickness compliance of a folded wad. Damping acts in contact only.
    load=np.clip(7.5e5*(AREA@depth)-1.8*min(0.,v@n)*(depth.max()>0),0,.95)
    return load*(n-.24*slide/(.018+np.linalg.norm(slide)))

class Blot:
    def __init__(self):
        self.points=REST.copy()
        self.stain=np.zeros(len(REST))
        self.T=np.full(len(REST),21.)
        self.obs={}
        self.work=0.

    def step(self,p,dt,pos,rot,vel):
        q,indent,basis=footprint(pos,rot)
        self.points=REST+indent[:,None]*basis[2]
        q[:,2]+=indent
        r,d=film(p.pan)
        rr=np.linalg.norm(q[:,:2]-p.liquid_xy,axis=1)
        height=surface(rr,r,d)
        gap=q[:,2]-FLOOR-height
        # Only wet fibres can wick. Hydrostatic/capillary redistribution of
        # drippings between ticks, never take more than the contacting columns.
        inside=(rr<r)&(height>0)&(gap<=0)
        overlap=np.where(inside,np.minimum(-gap,height),0)
        total=sum(p.pan[k] for k in LOTS)
        rho=total/max(1e-15,d*np.pi*FACTOR*r*r)
        speed=np.linalg.norm((rot['Saute'].T@(vel['Paper'][:3]-vel['Saute'][:3]))[:2])
        cells=rho*AREA*overlap*min(1.,dt*(15.+27*speed))
        # Fast in-plane wicking into the dry folds is limited by sheet capacity.
        cells*=min(1.,max(0.,.052-p.paperload)/max(1e-16,cells.sum()),total/max(1e-16,cells.sum()))
        take=float(cells.sum())
        old=self.stain
        self.T+=(p.T-self.T)*cells/(old+cells+.008*AREA/AREA.sum())
        self.T+=(21.-self.T)*(1-np.exp(-dt*.027))
        self.stain=old+cells
        p.absorb_rate=take/dt
        p.paperload+=take
        for k in LOTS:
            removed=p.pan[k]*take/max(1e-15,total)
            p.paper[k]+=removed
            p.pan[k]-=removed
        if take:
            p.reaction['Paper']=take*(vel['Saute'][:3]-vel['Paper'][:3])/dt
        force=traction(pos,rot,vel)
        self.work+=dt*abs(force@(vel['Paper'][:3]-vel['Saute'][:3]))
        i=int(np.argmin(gap))
        self.obs=dict(wetted_nodes=int(inside.sum()),wet_area_m2=float(AREA@inside),
            film_radius_m=r,depth_before_m=d,min_gap_m=gap[i],contact_point_pan_m=q[i],
            film_z_at_point_m=FLOOR+height[i],indent_m=indent.max(),force_N=force,
            relative_work_J=self.work,absorbed_kg=take,remaining_kg=total-take,
            hottest_C=self.T.max(),total_kg=p.paperload)
        return self.obs

    def draw(self,k):
        from geometry import arr
        # step() assigns new arrays for both indentation and uptake.
        if getattr(self,'drawn_points',None) is self.points and self.drawn_stain is self.stain:return
        self.drawn_points,self.drawn_stain=self.points,self.stain
        k.paper.GetPointsAttr().Set(arr(self.points))
        wet=1-np.exp(-self.stain/(AREA*1.35))
        k.paper_color.Set(arr(np.array([.91,.88,.8])-wet[:,None]*[.41,.565,.662]))
