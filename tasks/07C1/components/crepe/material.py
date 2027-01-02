import ctypes as C
import math
from . import shell
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .design import *

from .heat import Thermal

class Sheet(Thermal):
    def __init__(self):
        # Thermal columns retain their material coordinates through the turn.
        self.n,self.m=41,71
        self.u=np.linspace(-1,1,self.n)
        self.v=np.linspace(-1,1,self.m)
        u,v=np.meshgrid(self.u,self.v,indexing='ij')
        self.q=v*np.sqrt(np.maximum(.0004,1-u*u))
        self.rad=np.sqrt(u*u+self.q**2)
        self.y0=HOB[1]
        rng=np.random.default_rng(701)
        # Sample on a metric domain. Noise on the strip's rectangular
        # index lattice would pinch into streaks at both extreme stations.
        def field(s):
            f=gaussian_filter(rng.normal(size=(281,281)),s)
            return f/f.std()
        macro=.63*field(8.2)+.46*field(3.1)+.24*field(1.4)
        self.pores=np.clip(map_coordinates(macro, [140+134*u,140+134*self.q],order=1),-1.85,1.85)
        self.ripple=.00035*(1.+np.sin(33*u+11*self.q))*self.rad**6
        self.edge=1+.003*np.sin(9*u+18*self.q)*self.rad**4
        # Higher-resolution quadrature for the wet skin and microblisters.
        self.nu,self.nv=181,161
        su,sv=np.meshgrid(np.sin(np.linspace(-np.pi/2,np.pi/2,self.nu)),
                          np.linspace(-1,1,self.nv),indexing='ij')
        sq=sv*np.sqrt(np.maximum(.00004,1-su*su))
        self.uv=np.stack(((su+1)*(self.n-1)/2,(sv+1)*(self.m-1)/2))
        self.sr=np.hypot(su,sq)
        self.su=su
        xy=[140+134*su,140+134*sq]
        tex=lambda sigma: map_coordinates(field(sigma),xy,order=1)
        self.fleck=tex(.52)
        self.fine=tex(1.12)
        self.cells=tex(2.35)
        self.rim=np.clip((self.sr-.78)/.22,0.,1.)**2
        self.sq=sq*(1+np.clip(.006*tex(7)+.003*self.cells,-.02,.003)*self.rim)
        self.ruffle=(.00063+.00048*np.tanh(tex(5))+.00011*self.fine)*self.rim
        self.blisters=np.clip((.74*self.fine+.48*self.cells-.55)*.73,0,1)
        self.surface=None
        self.weight=np.sqrt(np.maximum(.001,1-u*u)).copy()
        self.weight[[0,-1]]*=.5
        self.weight[:,[0,-1]]*=.5
        self.weight/=self.weight.sum()
        self.gel=np.zeros_like(u)
        self.brown=np.zeros((2,self.n,self.m))
        self.drymass=0.
        self.vapour=0.
        self.mass_in=0.
        self.radius=.0
        self.liquid_x=0.
        self.yawless=False
        self.x=np.zeros(self.n); self.z=self.x.copy()
        self.vx=self.x.copy(); self.vz=self.x.copy()
        self.supports=self.x.copy(); self.load=np.zeros(3)
        self.gripped=False; self.grasped_once=False
        self.face_s=np.zeros(2)
        self.bond=self.x.copy()
        self.blade_active=False;self.stick_multiplier=1.
        self.toughness=0.;self.peel_peak=self.lip_peak=0.
        self.blade_min=None;self.blade_gap=None
        self.force_max=0.;self.grip_time=0.;self.carry_offset=0.
        self.sizzle=0.
        from .kernel import load
        dll=load()
        self.setup_heat(dll)
        self.fine_surface=dll.surface
        self.fine_surface.restype=None
        self.fine_surface.argtypes=[C.c_int]*3+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*9
        self.skin_tex=np.stack([*self.uv,self.cells,self.fine,self.fleck,self.blisters,self.ruffle,self.sr,self.rim])
        self.native=dll.advance
        self.native.argtypes=[C.c_int]*3+[C.c_double]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*14
        self.xy,tri,tree,self.edges,self.bends=shell.net()
        self.count=len(self.xy)
        self.P=np.zeros((self.count,3))
        self.V=self.P.copy()
        self.reactions=self.P.copy()
        self.idmap=tree.query(np.stack([u,self.q*self.edge],axis=-1))[1]
        self.quad=shell.weights(tri,np.stack([u,self.q*self.edge],axis=-1))
        self.skin_map=shell.weights(tri,np.stack([su,self.sq],axis=-1))
        self._midrow=self.quad[self.m//2::self.m]
        self._mapped_thickness=None
        self.centre=tree.query(np.c_[self.u,np.zeros_like(self.u)])[1]
        self.density=np.bincount(self.idmap.ravel(),weights=self.portion.ravel())
        self.stat=np.zeros(19)
        self.rupture=self.xy[:,0]>.825
        cutedges=self.edges[:,:2].astype(int)
        self.links=cutedges[self.rupture[cutedges[:,0]]!=self.rupture[cutedges[:,1]]]
        self.site=np.zeros((self.count,4))
        self.active_sites=np.zeros(self.count)
        self.ports=np.full((self.count,2),np.nan)
        self.shell_heat=np.zeros(self.gel.shape)
        self.reach=np.zeros(self.count)
        self.drape_rms=0.
        self.max_drape=0.
        self.surfaces=None
        self.native.restype=None

    def deposit(self,g,local_x,oil,Tpan):
        old=self.mass_in
        self.mass_in+=g
        self.liquid_x=(old*self.liquid_x+g*local_x)/self.mass_in
        self.receive(g,oil,Tpan)
        if old==0: self.radius=.006

    @property
    def mass(self): return self.mass_in+self.oil_g-self.vapour

    def coords(self,fine):
        shape=self.sq.shape if fine else self.q.shape
        if self.yawless:
            xyz=((self.skin_map if fine else self.quad)@self.P).reshape(*shape,3)
        else:
            u=(self.su if fine else np.broadcast_to(self.u[:,None],shape))
            interp=lambda x:np.interp(u,self.u,x)
            xyz=np.stack((interp(self.x),self.y0+self.radius*(self.sq if fine else self.q*self.edge),interp(self.z)),axis=-1)
        return xyz,shell.normals(xyz,None)

    def geometry(self):
        xyz,n=getattr(self,"_heat_grid",None) or self.coords(False)
        half=.5*self.thickness()[...,None]
        return [xyz-n*half,xyz+n*half]

    def planes(self):
        # Recover the physical face and local support at every heat column.
        if self.yawless:
            if getattr(self,'_heat_grid',None) is None:
                self._heat_grid=self.coords(False)
                self.shell_heat[:]=self._heat_grid[1][...,2]
            return self.shell_heat,self.active_sites[self.idmap]
        dx=np.gradient(self.x)
        return (dx/np.maximum(1e-10,np.hypot(dx,np.gradient(self.z))))[:,None],self.supports[:,None]

    def contact_skin(self,g):
        # Recover the outer skin of the compressible sheet at a finer
        # quadrature than the neutral surface. Project the asperities
        # against the same measured obstacles as the shell nodes.
        if self.surfaces is None:return g
        pan,a,blade,ba=self.surfaces
        c,s=math.cos(a),math.sin(a)
        d=g-pan
        u=c*d[...,0]-s*d[...,2]
        h=s*d[...,0]+c*d[...,2]
        r=np.hypot(u,d[...,1])
        top=.004+np.maximum(0,np.minimum(.1282,r)-.10891)*.944
        push=np.where((r<.12955)&(h>-.011),np.maximum(0,top+.000023-h),0.)
        g+=np.max(push,axis=0,keepdims=True)[...,None]*[s,0.,c]
        r=np.linalg.norm(g[...,:2]-PLATE[:2],axis=-1)
        top=PLATE[2]+.005+.438*np.clip(r-.10691,0,.0357)
        g[...,2]+=np.max(np.where(r<.1445,np.maximum(0,top+.00002-g[...,2]),0.),axis=0)
        if self.blade_active:
            c,s=math.cos(ba),math.sin(ba)
            d=g-blade
            u=c*d[...,0]-s*d[...,2]
            h=s*d[...,0]+c*d[...,2]
            near=(abs(d[...,1])<.0304)&(u>HEEL-.00035)&(u<TIP+.00035)&(h>-.032)
            g+=np.max(np.where(near,np.maximum(0,GAUGE+.000038-h),0.),axis=0)[...,None]*[s,0.,c]
        return g

    def sample(self,grid):
        return map_coordinates(grid,self.uv,order=1,mode='nearest')

    def skin(self):
        xyz,normal=self.coords(True)
        backed=(self.active_sites[self.idmap]!=0).astype(float) if self.yawless else np.ones_like(self.gel)
        wet=self.water[:2]/np.maximum(1e-10,self.portion*.087*.66*self.mass_in)
        fields=np.stack([self.gel,self.thickness(),backed,*self.brown,*wet,*self.temp])
        pan,a,blade,b=self.surfaces or (HOB,0.,PARK['Turner'],0.)
        tool=np.array([*pan,a,*blade,b,*PLATE,self.blade_active,HEEL,TIP,GAUGE,self.surfaces is not None])
        positions=np.empty((2,self.nu,self.nv,3))
        colors=np.empty_like(positions)
        rough=np.empty(positions.shape[:-1])
        temp=np.empty_like(rough)
        self.fine_surface(self.nu*self.nv,self.n,self.m,self.skin_tex,fields,
                          np.ascontiguousarray(xyz),np.ascontiguousarray(normal),tool,
                          positions,colors,rough,temp)
        return list(zip(positions,colors,rough,temp))

    def reference_skin(self):
        # Fine material coordinates move with the same mechanical stations.
        # Interpolate heat and local retained water, then resolve blisters,
        # pale wet pores, rim curl, and browned high-contact spots.
        xyz,normal=self.coords(True)
        nz=normal[...,2]
        gel=self.sample(self.gel)
        skin=self.sample(self.thickness())
        bubbles=self.blisters*gel
        mid=gel*np.maximum(0.,self.ruffle)
        out=[]
        for i,sign in enumerate((-1,1)):
            b=self.sample(self.brown[i])
            wet=self.sample(self.water[i]/np.maximum(1e-10,self.portion*.087*.66*self.mass_in))
            ctemp=self.sample(self.temp[i])
            # Retained film is glossier than the crust. Tiny pockets receive
            # less contact heat and stay paler than the intervening ridges.
            moisture=np.clip(wet*(1-.48*b),0,1)
            texture=.115*self.cells+.145*self.fine+.089*self.fleck-.32*bubbles
            dose=np.clip(b*(.87+texture)*np.clip(1.17-.80*self.sr**2-.24*self.rim,.14,1),0,1)
            base=np.array([.82,.686,.417])+gel[...,None]*np.array([.044,.066,.073])
            col=base-dose[...,None]*np.array([.548,.616,.455])
            col+=(.020*self.fleck+.024*self.fine+.015*self.cells)[...,None]*(.27+.73*gel[...,None])
            rough=np.clip(.58-.39*moisture+.042*self.cells+.032*self.fine,.145,.61)
            relief=(.00010*self.fine+.000062*self.fleck)*(.18+.82*gel)
            relief+=bubbles*(.00031 if i else .00019)*(1-.6*b)
            # A contacting face flattens under the backing surface.
            backed=self.sample((self.active_sites[self.idmap]!=0).astype(float)) if self.yawless else np.ones_like(gel)
            relief*=1-.84*backed*np.clip(-nz*sign,0,1)
            d=mid*(1-backed*np.clip(-nz,0,1))+sign*(.5*skin+np.clip(relief,-.12*skin,.00055 if i else .00021))
            out.append((xyz+normal*d[...,None],np.clip(col,.015,1),rough,ctemp))
        outer=self.contact_skin(np.stack([o[0] for o in out]))
        return [(outer[i],*o[1:]) for i,o in enumerate(out)]

    def thickness(self):
        # Only the set sheet has fixed radius. receive() (including oil
        # uptake) and thermal() each invalidate this material-only chart.
        if self.yawless and self._thickness is not None:return self._thickness
        area=math.pi*max(.004,self.radius)**2
        # A set lattice retains part of the volume vacated by steam.
        local=(self.solids+self.water).sum(0)
        pores=self.gel*.63*((self.mass_in+self.oil_g)*self.portion-local)
        thick=np.clip((local+pores)*.001/(1040*area*self.weight),.00030,.014)
        if self.yawless:self._thickness=thick
        return thick

    def mechanics(self,dt,pan,blade,grip,case,oil):
        if not self.mass_in:return
        self.surfaces=(pan.p.copy(),pan.a,blade.p.copy(),blade.a)
        if not self.yawless:
            # Viscous gravity current. The pressure head and pan slope drive the
            # moving contact line, which stops at the wall or on local setting.
            h=self.mass*.001/(1040*math.pi*self.radius**2)
            speed=1040*9.81*h*h/(3*.058)*(h/max(.005,self.radius)+.94*abs(math.sin(pan.a)))
            self.radius+=min(.16,speed)*(1-self.gel.mean())**2*dt
            self.radius=min(self.radius,.109+min(.009,max(0,h-.001)))
            self.liquid_x+=dt*np.clip(9.81*1040*h*h*math.sin(pan.a)/(.28*3),-.06,.06)
            self.liquid_x=np.clip(self.liquid_x,-max(0,.111-self.radius),max(0,.111-self.radius))
            loc=self.u*self.radius+self.liquid_x
            self.x[:]=pan.p[0]+np.cos(pan.a)*loc+np.sin(pan.a)*(.004+h*.5)
            self.z[:]=pan.p[2]-np.sin(pan.a)*loc+np.cos(pan.a)*(.004+h*.5)
            self.y0=pan.p[1];self.supports.fill(1)
            self.load[0]=self.mass*.00981
            if self.gel.mean()>.72:
                self.yawless=True
                self.lengths=np.ascontiguousarray(np.hypot(np.diff(self.x),np.diff(self.z)))
                self.P[:,0]=np.interp(self.xy[:,0],self.u,self.x)
                self.P[:,1]=self.y0+self.radius*self.xy[:,1]
                self.P[:,2]=np.interp(self.xy[:,0],self.u,self.z)
                self.active_sites.fill(1)
                self.shell_heat.fill(1.)
            return
        thick=self.thickness()
        if self._mapped_thickness is not thick:
            self.reach.fill(0.)
            np.maximum.at(self.reach,self.idmap,.5*thick+.000034)
            self._mapped_thickness=thick
        self.blade_active=bool(abs(blade.p[1]-self.y0)<.031 and
            (self.gripped or (not self.grasped_once and -.02<blade.a<1.05 and
             blade.p[0]+TIP*math.cos(blade.a)>pan.p[0]-.113 and
             blade.p[2]-TIP*math.sin(blade.a)<pan.p[2]+(.060 if grip else .010))))
        sn,cs=math.sin(blade.a),math.cos(blade.a)
        if grip and self.blade_active and not self.gripped and not self.grasped_once:
            dx,dy,dz=(self.P-blade.p).T
            along=dx*cs-dz*sn
            height=dx*sn+dz*cs
            good=(along>-.055)&(along<.039)&(abs(dy)<.027)&(abs(height-GAUGE-self.reach)<.00115)
            if good.sum()>=9:
                self.carry_offset=float(np.clip(np.mean(along),-.027,.027))
                self.ports[good]=np.c_[along[good],dy[good]]
                self.gripped=True;self.grasped_once=True
        if not grip:self.gripped=False
        wet=self.water.sum()/(.66*self.mass_in)
        self.toughness=3.4*(2*self.radius*np.sqrt(1-self.u[-4]**2))*thick[-4].mean()
        side=1. if self.x[-1]>self.x[0] else -1.
        cfg=np.array([*pan.p,pan.a,*pan.v,pan.w,*blade.p,blade.a,*PLATE,self.radius,
                     self.mass*.001,float(self.gel.mean()),.254*wet/(1+12*oil),
                     self.stick_multiplier,GAUGE,HEEL,TIP,self.blade_active,self.gripped,self.toughness,side])
        self.native(self.count,len(self.edges),len(self.bends),dt,self.P,self.V,self.edges,self.bends,cfg,
                    self.xy,self.reach,self.density,self.active_sites,self.load,self.stat,self.site,
                    self.ports,self.reactions)
        self.bond=self.site[:,0]
        self.supports=self.active_sites
        self.vx[:],self.vz[:]=self.V[self.centre][:,[0,2]].T
        # The centre row used for summary spans has 41 legacy stations.
        self.x[:],self.z[:]=(self._midrow@self.P)[:,[0,2]].T
        # Heat is integrated once per material step. Defer coarse face
        # normals until the solver has completed the last contact substep.
        self._heat_grid=None
        dev=self.P-self.P.mean(0)
        self.drape_rms=math.sqrt(max(0.,np.linalg.eigvalsh(dev.T@dev)[0]/self.count))
        self.max_drape=max(self.drape_rms,self.max_drape)
        self.peel_peak=max(self.peel_peak,self.stat[0])
        self.lip_peak=max(self.lip_peak,self.stat[2])
        self.force_max=max(self.force_max,self.load[2])
        self.grip_time+=dt*self.gripped
        self.blade_gap=None
        if self.blade_active:
            dx,dy,dz=(self.P-blade.p).T
            along=dx*cs-dz*sn
            inside=(along>=HEEL)&(along<=TIP)&(abs(dy)<.030)
            if inside.any():
                self.blade_gap=float((dx*sn+dz*cs-GAUGE-self.reach)[inside].min())
                self.blade_min=self.blade_gap if self.blade_min is None else min(self.blade_min,self.blade_gap)

    def contact_record(self):
        a=self.stat
        cut=int(a[8])
        if cut:
            a0,b0=self.links.T
            opened=np.linalg.norm(self.P[a0]-self.P[b0],axis=1)-self.radius*np.linalg.norm(self.xy[a0]-self.xy[b0],axis=1)
        return dict(rms_plane_m=self.drape_rms,peak_rms_plane_m=self.max_drape,
            strain_range=[a[18],a[17]],max_point_speed_m_s=a[16],blade_sites=int(np.count_nonzero(self.active_sites==4)),
            bonds=int(np.isin(abs(self.bond),[1,2]).sum()),formed=int(a[3]),lip_formed=int(a[4]),
            separated=int(a[6]),lip_separated=int(a[13]),adhesion_N=a[0],lip_N=a[2],peak_N=self.peel_peak,
            lip_peak_N=self.lip_peak,work_J=a[5],lip_work_J=a[7],blade_N=self.load[2],
            blade_xz_N=a[9:11].tolist(),blade_normal_N=a[11],blade_peak_N=self.force_max,
            hold_s=self.grip_time,blade_clearance_m=self.blade_gap,min_blade_clearance_m=self.blade_min,
            edge_work_peak_J=a[14],edge_toughness_J=self.toughness,broken_at=cut or None,
            components=1+int(bool(cut)),intact=not cut,
            gap_m=float(max(0.,opened.max())) if cut else 0.,
            fragment_g=float((self.solids+self.water).sum(axis=0)[self.rupture[self.idmap]].sum()) if cut else 0.)
