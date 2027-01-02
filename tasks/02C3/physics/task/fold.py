"""Lagrangian pieces of muscle in a yielding bed. Coordinates relative to the pot floor."""
from .model import POT, Z, HALF, A, clip, m, np, offset, seams


class Muscle:
    def __init__(self, c):
        self.ids = [(i, k) for i in range(3) for k in range(12)]
        # Start at the measured support positions of the stripped loins.
        # The individual seam intervals, including their irregular widths,
        # apportion the drained mass of each loin.
        self.x = np.array([b.p - POT + A(0, y, c.drops[i][k])
                           for i, b in enumerate(c.fish)
                           for k, y in enumerate(seams(i, centers=True))])
        self.g = np.concatenate([b.g*np.diff(np.r_[-.077, seams(i), .077])/.154
                                 for i,b in enumerate(c.fish)])
        self.C = np.repeat([(.93*s+2.63*t)/3.56 for s,t,_,_ in c.cod],12)
        self.v = np.zeros_like(self.x)
        self.spin = np.zeros(len(self.x))
        self.strain = np.zeros(len(self.x))
        self.start = self.x.copy()
        self.top=c.bed.patch(*self.x[:,:2].T)
        self.blade = np.zeros(2)
        self.owner = self.slot = None
        self.work = np.zeros(4)
        self.weights = self.thermal_weights()
        self.source_g = self.g.sum()
        if abs(self.source_g-c.qty('cod','food'))>1e-6:
            raise ValueError('cod transfer mismatch')

    def thermal_weights(self):
        # Exchange with nearby mash, without assigning the flake to a cake.
        x,y = np.clip(.5 + self.x[:,:2].T/.070,0.,1.)
        return np.column_stack(((1-x)*(1-y),x*(1-y),(1-x)*y,x*y))

    def exchange(self,c,dt):
        core = np.array([p.core for p in c.parts])
        Q = (.52*dt)*self.weights*(core-self.C[:,None])
        self.C += Q.sum(axis=1)/(3.56*self.g)
        for p,q in zip(c.parts,Q.sum(axis=0)):
            p.core -= q/294.

    def surface(self,c,tip):
        # Upper contact envelope of starch and overlapping fish lobes.
        top=c.bed.patch(*tip[:2])
        d=(self.x[:,:2]-tip[:2])/A(.032,.013)
        cover=np.sum(d*d,axis=1)
        return max(top,np.max(np.where(cover<1,self.x[:,2]+.010*np.sqrt(np.maximum(0,1-cover)),0.)))

    def move(self,c,dt,N,W):
        tip=c.d.p-POT
        v=c.d.v
        xy=self.x[:,:2]
        delta=xy-tip[:2]
        dist=np.linalg.norm(delta,axis=1)
        d=delta/.023
        r2=(d*d).sum(axis=1)
        # Finite shear footprint through the yielding starch. The wall is
        # at the actual pan, not a square spring around the future cakes.
        reach=np.maximum(0.,1.-(dist/.071)**2)**2
        vertical=np.clip((self.x[:,2]+.034-tip[2])/.023,0,1)
        near=reach*np.exp(-.33*r2)*vertical
        coupling=near/max(1.,near.sum())
        speed=np.linalg.norm(v[:2])
        traction=.36*N*speed/(speed+.02)
        flow=near[:,None]*((1-r2[:,None])*v[:2]+d*(d@v[:2])[:,None])
        mass=self.g*.001
        shear=mass[:,None]*(flow-self.v[:,:2])/.074
        slip=W*coupling*dt
        self.strain+=slip
        c.bed.load(tip,W*dt)
        # A folded lobe yields against its immediate neighbours. Local
        # friction limits pressure transfer even when two pieces coincide.
        rel=xy[:,None]-xy[None,:]
        gap=np.sqrt((rel*rel).sum(axis=2)+((self.x[:,None,2]-self.x[None,:,2])*.72)**2+1.e-12)
        pressure=(rel*(4*np.maximum(0,.017-gap)/gap)[:,:,None]).sum(axis=1)
        load=clip(N/1.4)
        # Inward drag from the lifting fork only mobilises material where
        # it reaches. No attraction to a prescribed future portion.
        drag=-mass[:,None]*reach[:,None]*xy*36*load
        force=shear+load*reach[:,None]*pressure+drag
        limit=np.minimum(traction*coupling,mass*3.1)
        force*=np.minimum(1,limit/(np.linalg.norm(force,axis=1)+1e-12))[:,None]
        self.v[:,:2]+=dt*force/mass[:,None]
        self.v[:,:2]/=1+dt*(7+42*(1-load*reach[:,None]))
        xy+=dt*self.v[:,:2]
        curl=(d[:,0]*v[1]-d[:,1]*v[0])/.023
        self.spin-=dt*load*near*curl*.72
        self.settle(c,dt,near*load*12*v[2])
        self.weights=self.thermal_weights()
        arms=np.array([p.b.p[:2]-POT[:2]-tip[:2] for p in c.parts])
        local=np.maximum(0.,1-(arms*arms).sum(axis=1)/.071**2)**2
        self.work+=dt*W*local/max(1.e-12,local.sum())
        for p,work in zip(c.parts,self.work):
            p.fold=clip(work/.14)
            p.b.h=.016+(HALF-.016)*p.fold
            p.b.halfwidth=.033+.002*p.fold
            p.b.p[2]=p.b.floor+p.b.h
        c.tool_contact=dict(tines_m=c.d.p,normal_N=N,friction_limit_N=.36*N,
            tangential_N=traction,flake_force_N=force,near_ids=np.flatnonzero(near>.3),
            distance_m=dist,reach_m=.071,support_m=self.top,local_work_J=self.work,contact_W=W)
        c.support_reaction={'pot':N}

    def settle(self,c,dt,lift):
        xy=self.x[:,:2]
        self.top=c.bed.patch(xy[:,0],xy[:,1])
        if min(self.top)<.010:raise RuntimeError('flake left supported bed')
        # Initially the belly rests on the top. Gradual entrainment follows
        # only from accumulated local work. Drag damps lift after release.
        yield_J=.004*self.g/11.5
        depth=.039*(1-np.exp(-np.maximum(0.,self.strain-yield_J)/.025))
        target=np.maximum(.009,self.top+.0115-depth)
        self.v[:,2]+=dt*(np.clip(145*(target-self.x[:,2])+lift,-2.,2.)-21*self.v[:,2])
        self.x[:,2]+=dt*self.v[:,2]

    def arrest(self,c,dt):
        # The bed arrests horizontal slip as the fork rises. The vertical
        # response still follows deformed support and viscous damping.
        v=self.v[:,:2]
        speed=np.linalg.norm(v,axis=1)
        v*=np.maximum(0.,1.-dt*4.4/(speed+1.e-12))[:,None]
        self.x[:,:2]+=dt*v
        self.settle(c,dt,0.)
        self.weights=self.thermal_weights()

    def zones(self):
        pos = self.x[:,:2] >= self.blade
        return pos[:,0].astype(int)+2*pos[:,1]

    def divide(self,c):
        # Freeze membership only after both measured knife passes open.
        if c.split < .999 or self.owner is not None:
            raise ValueError('invalid separation')
        self.owner = self.zones()
        self.slot = np.empty(len(self.ids),int)
        for p in c.parts:
            ids = np.flatnonzero(self.owner==p.i)
            self.slot[ids] = np.arange(len(ids))
            p.flakes = [self.ids[k] for k in ids]
            p.fish_g = self.g[ids]
            p.fish_C = self.C[ids]
            p.b.g += p.fish_g.sum()+c.pepper_fish[ids].sum()
            p.b.normal = p.b.g*.00981
            # Positions in the undeformed insert frame. Follow the wedge
            # displacement on either axis, then the press and both turns.
            p.fish_local = self.x[ids]-offset(p.i,.035)-Z*HALF
            p.fish_angles = self.spin[ids]
        if abs(sum(p.fish_g.sum() for p in c.parts)-self.source_g)>1e-6:
            raise ValueError('lost flake')

    def obs(self):
        return dict(ids=self.ids,drained_g=self.g,initial_m=self.start,bed_m=self.x,
                    velocity_m_s=self.v,angle_rad=self.spin,local_J=self.strain,
                    support_m=self.top,region_J=self.work,cut_m=self.blade,owner=self.owner,slot=self.slot,
                    bed_C=self.C if self.owner is None else None)
