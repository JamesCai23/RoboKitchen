"""Finite olive-oil film on the dish and capillary darkening on pastry-brush fibres."""
import numpy as np
from .anatomy import Mesh,triangles
from .objects import brush
from pxr import UsdGeom,UsdShade,Vt,Sdf
from .stage import write_geometry,attribute,FT,array,ints

def damp(m,kg):
    if kg<=1e-10:return m
    y=m.xyz[:,1]
    length=np.clip((y-.046)/.038,0.,1.)
    saturation=1-np.exp(-5.*kg/.0034125*length**1.8)
    tint=np.exp(-saturation[:,None]*[.18,.41,1.03])
    return Mesh(m.xyz,m.face,m.rgb*tint,np.maximum(.075,m.rough*(1-.72*saturation)))

class Film:
    rho=910.
    dx=.0025
    def __init__(self):
        X=np.arange(-54,55)*self.dx
        Y=np.arange(-40,41)*self.dx
        self.x,self.y=np.meshgrid(X,Y,indexing='ij')
        # Use the same fired-glaze profile as the visible dish. The floor
        # ends 129 and 94 mm off centre. The first 5 mm of the wall rises
        # by .8 mm and is accessible to shallow olive-oil pools. Invert
        # the family of 17 mm rounded corners at fixed x,y.
        def inside(t):
            u=np.maximum(abs(self.x)-(.112+t),0.)
            v=np.maximum(abs(self.y)-(.077+t),0.)
            return u*u+v*v<=.017**2
        lo,hi=np.zeros_like(self.x),np.full_like(self.x,.005)
        for _ in range(17):
            mid=.5*(lo+hi); wet=inside(mid)
            lo[~wet]=mid[~wet];hi[wet]=mid[wet]
        self.basin=inside(.005)
        self.bed=np.where(inside(0.),0.,.16*hi)
        # A shallow wetting meniscus. Capillary rise derives from the
        # slope change and falls over a capillary length on this glaze.
        edge=np.hypot(np.maximum(abs(self.x)-.112,0.),np.maximum(abs(self.y)-.077,0.))-.017
        self.distance=np.abs(edge-.0013)
        # Spatial variation of departure angle on the fired glaze. A contact
        # line that has pinned on a dry spot cannot cross at infinitesimal head.
        self.tangent=.023+.008*np.sin(208*self.x+19*self.y)*np.cos(170*self.y)+.004*np.sin(67*self.x-313*self.y)
        self.faces=[(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]
        self.face=triangles(*self.x.shape)
        self.face=self.face[np.all(self.basin.ravel()[self.face],axis=1)]
        self.thickness=np.zeros_like(self.x)
        self.received=0.
        self.unresolved=0.
        self.last=None
        self.velocity=np.zeros(3)
        self.points=None
        self.original=None
        self.last_brush=0.
        self.latest_faces=None
        self.active_wet=None
        self.apparent=np.zeros(3)
        self.limiter=0
    def bind_flux(self,lib):
        import ctypes
        self.flux=lib.tray_flux
        self.flux.argtypes=[ctypes.c_int]*2+[ctypes.c_double]*5+[ctypes.c_void_p]*7
        self.flux.restype=ctypes.c_int
        self.scratch=np.empty((3,*self.x.shape))
        arrays=(self.basin,self.bed,self.tangent,self.distance,self.thickness,self.scratch)
        assert all(q.flags.c_contiguous for q in arrays)
        assert self.basin.dtype==np.bool_ and all(q.dtype==np.float64 for q in arrays[1:])
        self.pointers=[q.ctypes.data for q in arrays]
    def step(self,h,loads,dt):
        origin=h.get('dish')
        R=h.R('dish')
        if self.last is not None:
            v=(origin-self.last)/dt
            acceleration=(v-self.velocity)/dt
            self.velocity=v
            self.apparent=R.T@(np.array([0.,0.,-9.81])-acceleration)
        self.last=origin
        for i,f in enumerate(h.kitchen.fish):
            amount=f.edge_flow.sum()
            if amount<=0:continue
            if loads[i]<=.1:
                self.unresolved+=amount
                f.edge_flow.fill(0.)
                continue
            for side,j in zip(*np.nonzero(f.edge_flow)):
                edge=f.top[0 if side==0 else -1,j].copy()
                edge[0]+=(1 if side else -1)*.009
                edge[2]=0.
                q=h.local('dish',h.world(f.key,edge))
                # Oil drains down the nearest flank into a narrow wetted footprint.
                weights=np.exp(-.5*((self.x-q[0])/.0035)**2-.5*((self.y-q[1])/.006)**2)
                weights*=self.basin
                if weights.sum()<=1.e-20:
                    self.unresolved+=f.edge_flow[side,j]
                    continue
                mass=f.edge_flow[side,j]
                self.thickness+=weights*(mass/(self.rho*self.dx**2*weights.sum()))
                self.received+=mass
            f.edge_flow.fill(0.)
        if self.received==0.:return
        # Conservative lubrication flow over the flat interior with no-flux ceramic
        # boundaries. Tilt and tray acceleration drive the same film under transport.
        nu=(.015+.065*np.exp(-.018*max(0.,h.kitchen.tray_C-21.)))/self.rho
        z=self.thickness
        # Explicit conservative capillary pressure with no-flux boundaries.
        # Laplace pressure is -surface_tension * curvature. The normal stress
        # and velocity both change with the actual thermoviscous state.
        sigma=max(.021,.033-.000066*(h.kitchen.tray_C-21.))
        if hasattr(self,'flux'):
            self.limiter+=self.flux(*z.shape,self.dx,dt,self.rho,nu,sigma,
                                    self.apparent.ctypes.data,*self.pointers)
        else:
            stress=np.zeros_like(z)
            for a,b in self.faces:
                increment=(z[b]-z[a])*(self.basin[b]&self.basin[a])
                stress[a]+=increment
                stress[b]-=increment
            length=np.sqrt(sigma/(self.rho*9.81))
            lift=length*np.maximum(.0,.16-self.tangent)*np.exp(-self.distance/length)
            # Bed elevation enters the hydrostatic head. Curvature of the
            # thickness departure supplies the remaining capillary pressure.
            potential=self.apparent[2]*(z+self.bed-lift)+sigma*stress/(self.rho*self.dx**2)
            mass_rate=np.zeros_like(z)
            for axis,(a,b) in enumerate(self.faces):
                grad=self.apparent[axis]+(potential[b]-potential[a])/self.dx
                # A genuinely advancing contact line has to overcome adhesion.
                receiver=np.where(grad>0,z[b],z[a])
                slope=np.where(grad>0,self.tangent[b],self.tangent[a])
                threshold=9.81*slope*np.maximum(0,1-receiver/.000074)
                drive=np.sign(grad)*np.maximum(0,abs(grad)-threshold)
                speed=(.5*(z[a]+z[b]))**2*drive/(3.*nu)
                move=speed*(dt/self.dx)*(self.basin[b]&self.basin[a])
                self.limiter+=int(np.sum(abs(move)>.21))
                transfer=np.clip(move,-.21,.21)*np.where(move>=0,z[a],z[b])
                mass_rate[a]-=transfer
                mass_rate[b]+=transfer
            z+=mass_rate
        if z.min() < -1.e-13:raise ArithmeticError('negative oil height')
        if abs(z.sum()*self.rho*self.dx**2-self.received)>1.e-11:
            raise ArithmeticError('oil redistribution does not close')
        self.points=None
    def reading(self):
        return dict(ceramic_kg=float(self.thickness.sum()*self.rho*self.dx**2),
                    received_kg=self.received,unsupported_kg=self.unresolved,
                    max_mm=float(self.thickness.max()*1000),apparent_m_s2=self.apparent.tolist(),
                    limited_fluxes=self.limiter,
                    area_mm2=float(np.count_nonzero(self.thickness>3.e-6)*1.e6*self.dx**2),
                    stain_mm2=float(np.count_nonzero(self.thickness>.00008)*1.e6*self.dx**2))
    def mesh(self):
        if self.points is not None:return self.points
        h=self.thickness.ravel()
        active=h>3.e-6
        wet=active[self.face[:,0]]|active[self.face[:,1]]|active[self.face[:,2]]
        if not wet.any():return None
        # The film is a single-valued height field. Its grid already supplies
        # unique vertices, so build the visible index map without sorting.
        if self.active_wet is None or not np.array_equal(wet,self.active_wet):
            self.active_wet=wet
            selected=self.face[wet]
            live=np.zeros(len(h),bool)
            live[selected]=True
            self.visible=np.flatnonzero(live)
            self.faces_visible=(np.cumsum(live,dtype=np.int32)-1)[selected]
        indices,reverse=self.visible,self.faces_visible
        depth=h[indices]
        pos=np.stack([self.x.ravel()[indices],self.y.ravel()[indices],.006+self.bed.ravel()[indices]+np.maximum(depth,3.e-6)],1)
        # Approximate transmission down to the actual white glaze and back up.
        base=np.array([.91,.89,.84])*(1+.004*np.sin(32*pos[:,0:1]+49*pos[:,1:2]))
        rgb=base*np.exp(-2*depth[:,None]*[35.,95.,665.])
        self.points=Mesh(pos,reverse.reshape(-1,3),rgb,(.074+.104*np.exp(-depth/.000044)))
        return self.points
    def publish(self,stage,host):
        kg=host.kitchen.brush
        if self.last_brush!=kg:
            if self.original is None:self.original=brush()['bristles']
            m=damp(self.original,kg)
            g=UsdGeom.Mesh.Get(stage,'/Salmon/brush/bristles')
            attribute(g,'displayColor',FT.Color3fArray,array(m.rgb))
            rough=np.ascontiguousarray(np.broadcast_to(m.rough,len(m.xyz)),np.float32)
            attribute(g,'roughness',FT.FloatArray,Vt.FloatArray.FromNumpy(rough))
            self.last_brush=kg
        if self.received==0.:return
        m=self.mesh()
        if m is None:return
        path='/Salmon/dish/runoff'
        dst=UsdGeom.Mesh.Get(stage,path)
        if not dst:
            dst=UsdGeom.Mesh.Define(stage,path)
            mat=UsdShade.Material.Get(stage,'/Salmon/Looks/Nonmetal')
            UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)
        sensor=getattr(host,'sink',None)
        if self.latest_faces is None or not hasattr(sensor,'fields'):
            write_geometry(dst,m,host.kitchen.tray_C)
            self.latest_faces=self.faces_visible
            return
        # The visible footprint and sampled temperature change independently.
        lib=next(iter(sensor.fields.visible.values())).lib
        normal=np.empty_like(m.xyz,np.float32)
        args=(np.ascontiguousarray(m.face,np.int32),np.ascontiguousarray(m.xyz,np.float32),
              np.arange(len(m.xyz),dtype='i4'),normal)
        lib.smooth(len(m.xyz),len(m.face),*[v.ctypes.data for v in args])
        with Sdf.ChangeBlock():
            if self.latest_faces is not self.faces_visible:
                dst.GetFaceVertexCountsAttr().Set(ints(np.full(len(m.face),3,np.int32)))
                dst.GetFaceVertexIndicesAttr().Set(ints(m.face))
                self.latest_faces=self.faces_visible
            dst.GetPointsAttr().Set(array(m.xyz))
            dst.GetNormalsAttr().Set(array(normal))
            dst.GetExtentAttr().Set(array([[float(q(t))for t in m.xyz.T] for q in (np.min,np.max)]))
            dst.GetPrim().GetAttribute('primvars:displayColor').Set(array(m.rgb))
            dst.GetPrim().GetAttribute('primvars:roughness').Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(m.rough,'f4')))
            dst.GetPrim().GetAttribute('primvars:temperature_C').Set(
                Vt.FloatArray.FromNumpy(np.full(len(m.xyz),host.kitchen.tray_C,'f4')))
