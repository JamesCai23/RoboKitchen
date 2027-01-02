"""Conservative skin film and runoff on the curved ceramic. SI units."""
import numpy as np
from stations import PLATE,RHO
import ctypes as ct, os
rho=RHO['sauce']
_transport=ct.CDLL(os.environ['CHART_LIB']).skin_transport
_transport.argtypes=[ct.c_double]*2+[ct.c_void_p]*10
_transport.restype=None

def coat(t,dt,rot):
    mass=t.coat['sauce']
    if not mass.any():return
    # Glaze pins to flour and pores. Pressure head and gravity redistribute
    # the remainder together with entrained herb and its sensible heat.
    terrain=np.dstack((t.plan,t.skin-t.sag))
    z=terrain@rot[2]
    area=t.surface_area
    retain=.00019+.00043*t.brown+.00028*np.tanh(t.coat['flour']/(.32*area))
    # Order-of-magnitude pinning stress for the discontinuous film on
    # blistered skin. Surface tension (N/m) times contact angle hysteresis
    # over the characteristic spacing of ridges (m). An estimate, not a
    # fitted mass allocation. Smooth, unbrowned cells lose liquid sooner.
    hysteresis=.12+.32*t.brown+.11*np.tanh(t.coat['flour']/(.32*area))
    # Characteristic contact radius from the skin relief in ThighMesh:
    # 2.5 texels Gaussian sigma at 2200 texels/m, half-maximum radius.
    # Use a conservative single advancing front per contact radius.
    radius=np.sqrt(2*np.log(2.))*2.5/2200.
    pin=.030*hysteresis/radius
    interval=dt/3.
    faces=[(a,b,np.linalg.norm(terrain[a]-terrain[b],axis=2)) for a,b,_ in t.links]
    # Only the three local redistribution passes are fused. Pinning,
    # real drape, lateral distances and plate runoff use the live fields.
    fields=(area,retain,pin,z,faces[0][2],faces[1][2],mass,t.herb,t.T,t.capacity)
    shapes=((9,13),)*4+((8,13),(9,12),(9,13),(9,13),(9,13,5),(9,13,5))
    if any(a.shape!=shape or a.dtype!=np.float64 or not a.flags.c_contiguous
           for a,shape in zip(fields,shapes,strict=True)):
        raise ValueError('Unexpected coating grid')
    if not (mass.flags.writeable and t.herb.flags.writeable and t.T.flags.writeable):
        raise ValueError('Cannot update frozen coating')
    _transport(rho,interval,*(a.ctypes.data for a in fields))
    runoff=None
    if t.on_plate is not None:
        excess=np.maximum(0.,mass-rho*area*(retain+.0031))
        excess[1:-1,1:-1]=0.
        dm=excess*(1-np.exp(-.48*dt))
        if dm.sum()>1.e-12:
            fraction=dm/np.maximum(mass,1.e-15)
            t.herb*=1-fraction
            mass-=dm
            pos,basis=t.on_plate
            # Excess wraps around the nearest exposed edge to the foot.
            foot=np.dstack([t.plan,t.flesh-t.sag])@basis.T+pos-PLATE
            ii,jj=np.nonzero(dm)
            di=np.clip(ii,1,len(dm)-2);dj=np.clip(jj,1,dm.shape[1]-2)
            direction=foot[ii,jj,:2]-foot[di,dj,:2]
            xy=foot[ii,jj,:2]+direction*.73
            runoff=(xy,dm[ii,jj],t.T[ii,jj,0])
    # Absorbed fraction remains in the crust, outside liquid has real depth.
    thick=mass/(rho*area)
    t.sauce_thickness=thick-.79*np.minimum(retain,thick)
    return runoff


class Porcelain:
    # Small, connected finite volumes. Only cells fed by overflow or impact
    # become wet. Dry cells have no visible face above the ceramic.
    def __init__(self):
        self.dx=.002
        i,j=np.mgrid[-70:71,-70:71]
        self.xy=np.dstack([i,j])*self.dx
        self.h=np.interp(np.linalg.norm(self.xy,axis=2),[.102,.132,.151],[0.,.008,.017])
        self.m=np.zeros_like(self.h)
        self.T=np.full_like(self.m,21.)
        self.g=None
        self.scale=rho*self.dx**2
        rng=np.random.default_rng(80553)
        self.pin=rng.uniform(.00007,.00025,self.h.shape)
        self.sediment=rng.normal(size=self.h.shape)
        self.tone=np.clip(.985+.062*self.sediment,.6,1.14)[...,None]
        self.leaf=self.sediment>1.45
        valid=np.linalg.norm(self.xy,axis=-1)<.150
        self.inside=valid[:-1,:-1]&valid[1:,:-1]&valid[1:,1:]&valid[:-1,1:]

    def add(self,xy,amount,T):
        ij=np.clip(np.rint(xy/self.dx).astype(int)+70,0,140)
        for (i,j),m,t in zip(ij,amount,T):
            self.T[i,j]+=(t-self.T[i,j])*m/(self.m[i,j]+m)
            self.m[i,j]+=m

    def step(self,dt):
        if not self.m.any():return
        rows,cols=np.nonzero(self.m)
        region=np.s_[max(0,rows.min()-3):rows.max()+4,max(0,cols.min()-3):cols.max()+4]
        m=self.m[region];T=self.T[region]
        head=self.h[region]+m/self.scale
        mobile=np.maximum(0.,m-self.pin[region]*self.scale)
        diff=np.zeros_like(m)
        heat=diff.copy()
        for a,b in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
            flux=np.clip(.19*(head[a]-head[b])*self.scale,-.21*mobile[b],.21*mobile[a])
            diff[a]-=flux;diff[b]+=flux
            heat[b]+=np.maximum(0.,flux)*(T[a]-T[b])
            heat[a]+=np.maximum(0.,-flux)*(T[b]-T[a])
        m+=diff
        T+=heat/np.maximum(m,1.e-14)+(21.-T)*(1-np.exp(-dt*.047))

    def active_faces(self):
        wet=self.m>0.
        touching=wet[:-1,:-1]|wet[1:,:-1]|wet[1:,1:]|wet[:-1,1:]
        return self.faces[touching & self.inside]

    def draw(self,k):
        from geometry import mesh,arr,material
        from pxr import UsdGeom as G, Vt
        if not self.m.any():return
        if self.g is None:
            q=np.arange(self.m.size).reshape(self.m.shape)
            self.faces=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],axis=-1)
            mat=material(k.stage,'drizzle',(.68,.36,.047),.097,vertex=True)
            self.g=mesh(k.stage,'/World/YellowPlate/Glaze',np.zeros((q.size,3)),[],mat)
            self.c=self.g.CreateDisplayColorPrimvar(G.Tokens.vertex)
            self.xyz=np.empty((*self.m.shape,3),np.float32)
            self.xyz[...,:2]=self.xy
            self.previous_xyz=self.previous_pigment=None
            self.previous_mask=None
            self.drawn_mass=None
            self.rgb32=np.empty((*self.m.shape,3),np.float32)
        # Exact mass comparison, including newly wet and newly dry cells.
        # Keep unchanged float32 values and recompute changed cells using
        # the same double-precision wetness, pigment and height expressions.
        dirty=None if self.drawn_mass is None else np.flatnonzero(self.drawn_mass.ravel()!=self.m.ravel())
        if dirty is not None and not dirty.size:return
        self.drawn_mass=self.m.copy()
        self.shade_changed(slice(None) if dirty is None else dirty)
        # Never render empty finite volumes beyond the circular dish.
        # Keep one edge of neighbouring samples for the wet meniscus.
        wet_cells=self.m>0.
        mask=(wet_cells[:-1,:-1]|wet_cells[1:,:-1]|wet_cells[1:,1:]|wet_cells[:-1,1:]) & self.inside
        if self.previous_mask is None or not np.array_equal(self.previous_mask,mask):
            active=np.ascontiguousarray(self.faces[mask],dtype=np.int32)
            if self.previous_mask is None or self.previous_count!=len(active):
                self.g.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(active),4,np.int32)))
            self.g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(active.ravel()))
            self.previous_mask=mask
            self.previous_count=len(active)
        xyz=self.xyz.reshape(-1,3)
        if self.previous_xyz is None or not np.array_equal(xyz,self.previous_xyz):
            value=arr(xyz)
            self.g.GetPointsAttr().Set(value)
            self.previous_xyz=np.asarray(value)
        colors=self.rgb32.reshape(-1,3)
        if self.previous_pigment is None or not np.array_equal(colors,self.previous_pigment):
            value=arr(colors)
            self.c.Set(value)
            self.previous_pigment=np.asarray(value)

    def shade_changed(self,dirty):
        depth=self.m.ravel()[dirty]/self.scale
        wet=1.-np.exp(-depth/.00058)
        z=self.h.ravel()[dirty]+depth-.00011*np.exp(-depth/.000059)
        self.xyz.reshape(-1,3)[dirty,2]=z
        pigment=np.array([.91,.602,.023])-wet[...,None]*[.42,.405,.009]
        pigment*=self.tone.reshape(-1,1)[dirty]
        pigment[self.leaf.ravel()[dirty]]=[.046,.142,.012]
        self.rgb32.reshape(-1,3)[dirty]=pigment

def skin_hit(t,a,b,cache=None):
    """Sweep one droplet against the triangulated, sauce-loaded skin in
    material coordinates. Distribute its impulse footprint across the three
    adjacent columns instead of snapping to a discontinuous height sample.
    """
    if np.any(np.minimum(abs(a[:2]),abs(b[:2]))>[.056,.086]):return None
    # In one airborne pass the receipts add mass, herbs and heat.
    # The skin heights change later in coat()/seat(). Do not share any
    # projected geometry between control steps.
    key=id(t)
    if cache is None:cache={}
    if key not in cache:
        if not hasattr(t,'film_faces'):
            q=np.arange(t.skin.size).reshape(t.skin.shape)
            ll=q[:-1,:-1].ravel()
            stride=q.shape[1]
            t.film_faces=np.concatenate((ll[:,None]+[0,1,stride+1],ll[:,None]+[0,stride+1,stride]))
        z=t.skin-t.sag-t.sauce_thickness
        v=np.dstack((t.plan,z)).reshape(-1,3)[t.film_faces]
        cache[key]=(z.min()-1.e-9,z.max()+1.e-9,v[:,0],v[:,1]-v[:,0],v[:,2]-v[:,0])
    low,high,origin,e,f=cache[key]
    if max(a[2],b[2])<low or min(a[2],b[2])>high:return None
    cross=np.cross(b-a,f)
    dot=lambda x,y:np.einsum('ij,ij->i',x,y)
    denom=dot(e,cross)
    nz=np.abs(denom)>1.e-15
    denom[~nz]=1.
    delta=a-origin
    r=np.cross(delta,e)
    u=dot(delta,cross)/denom
    w=(r@(b-a))/denom
    tau=dot(r,f)/denom
    valid=nz&(tau>=0.)&(tau<=1.)&(u>=0)&(w>=0)&(u+w<=1.)
    if not valid.any():return None
    k=np.argmin(np.where(valid,tau,np.inf))
    cells=np.unravel_index(t.film_faces[k],t.skin.shape)
    return cells,np.array([1.-u[k]-w[k],u[k],w[k]]),tau[k]
