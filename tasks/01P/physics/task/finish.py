"""Counter pads, feedback readouts and gravity-driven droplets on the contact stream."""
from .geometry import *
from pxr import Usd,UsdGeom as G,UsdShade as Sh,Gf,Vt,Sdf
from pathlib import Path
def arr(x):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x*.001,'f'))
def surface(s,name,p,f,material):
    mesh=G.Mesh.Define(s,'/Island/'+name)
    mesh.CreatePointsAttr(arr(p))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,'i4')))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.flatten(),'i4')))
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    Sh.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh
def shader(s,name,color,rough,metal=0.,alpha=1.):
    a='/Island/Looks/'+name
    mat=Sh.Material.Define(s,a);bs=Sh.Shader.Define(s,a+'/surface')
    bs.CreateIdAttr('UsdPreviewSurface')
    bs.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    bs.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    bs.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    bs.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(alpha)
    bs.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.337 if alpha<1 else 1.5)
    mat.CreateSurfaceOutput().ConnectToSource(bs.ConnectableAPI(),'surface')
    return mat
INK=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
ELECTRODES=((4.8,0,1.05,4.7),(2.4,3,3.55,1.05),(-2.4,3,3.55,1.05),(-4.8,0,1.05,4.7),
    (-2.4,-3,3.55,1.05),(2.4,-3,3.55,1.05),(0,0,1.05,4.7),(-4.8,0,1.5,1.45))
def digitmesh(j):
    # Twenty-nine fixed electrodes under one window. Measure in tenths.
    pos=V([A,B])[j]+[116,0,-7.29]
    p=[];f=[]
    for i in range(5):
        for x,y,w,d in (ELECTRODES[-1:] if i==3 else ELECTRODES[:7]):
            f.extend(V([[0,1,2],[0,2,3]])+len(p))
            p.extend(pos+V([-x,(i-2)*11+y,0])+V([[-w,-d,0],[w,-d,0],[w,d,0],[-w,d,0]])*.5)
    return V(p),V(f)
@lru_cache(maxsize=512)
def readout(number):
    val=('%5.1f'%number)[-5:]
    on=[]
    for i,k in enumerate(val):
        active=INK[int(k)] if k.isdigit() else 'g' if k=='-' else 'h' if k=='.' else ''
        on.extend(a in active for a in ('h' if i==3 else 'abcdefg'))
    palette=np.array([[.32,.50,.46],[.001,.0017,.0013]],'f')
    return Vt.Vec3fArray.FromNumpy(palette[np.repeat(on,4).astype('i')])
def droplets(n):
    a=np.arange(8)*2*pi/8
    t=np.linspace(-1.54,1.54,6)
    base=grid('Runoff',16,np.stack([np.stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),a*0+np.sin(b)],1) for b in t]),wrap=True,cap=True)
    return base.p,np.vstack([base.f+i*len(base.p) for i in range(n)])
class WetSurface:
    def __init__(self,s):
        self.s=s
        self.display=[G.Mesh.Get(s,'/Island/lcd%d/reading'%j).GetDisplayColorAttr() for j in range(2)]
        self.spray=G.Mesh.Get(s,'/Island/Runoff')
        self.beads={}
        for j,g in enumerate(model()):
            if g.mat!=10:continue
            mesh=G.Mesh.Get(s,'/Island/'+g.owner+'/dew')
            rand=np.random.default_rng(j+154)
            ids=rand.choice(np.flatnonzero(np.linalg.norm(g.n,axis=1)>.95),10)
            center=g.p[ids,None,:]
            shape=np.asarray(mesh.GetPointsAttr().Get()).reshape(10,48,3)*1e3-center
            self.beads[g.owner]=(mesh,center,shape)
        self.drops=droplets(144)[0]
        self.reset()
    def reset(self):
        self.rng=np.random.default_rng(123)
        self.pos=np.empty((0,3));self.vel=np.empty((0,3));self.size=np.empty(0)
        self.last=[None,None];self.wet={}
        for mesh,center,shape in self.beads.values():
            mesh.GetVisibilityAttr().Set('inherited')
        self.spray.GetVisibilityAttr().Set('inherited')
        self.spray.GetPointsAttr().Set(arr(np.tile(WATER,(144*48,1))))
        self.flowing=False
    def publish(self,h):
        for j,mesh in enumerate(self.display):
            value=round(h.loads[j]-(h.tare[j] or 0.),1)
            if self.last[j]!=value:
                mesh.Set(readout(value))
                self.last[j]=value
        # Individual caps swell from zero volume at their epidermal
        # anchors. Excess water above cap saturation forms the wet film.
        for o,(mesh,center,shape) in self.beads.items():
            fill=min(1.,h.film[o]/.006)
            if self.wet.get(o)!=fill:
                mesh.GetPointsAttr().Set(arr((center+np.cbrt(fill)*shape).reshape(-1,3)))
                self.wet[o]=fill
        self.integrate(h)
        self.write_spray()
    def integrate(self,h):
        if not len(self.size) and not getattr(h,'jet',0.):return
        # Ballistic runoff samples in mm, with the incident speed set by
        # volume flux and gravity from the measured outlet to first impact.
        self.pos+=self.vel*.05-[0,0,12.2625]
        self.vel[:,2]-=490.5
        keep=self.pos[:,2]>-152
        self.pos,self.vel,self.size=self.pos[keep],self.vel[keep],self.size[keep]
        if h.jet>1. and h.intercept:
            n=min(144-len(self.size),int(.195*h.jet))
            rng=self.rng
            speed=np.sqrt(2*9810*max(0,h.outlet[2]-h.impact_z)+(1000*h.jet/(pi*4**2))**2)
            sign=rng.choice([-1,1],n)
            fruit=h.intercept!='knife'
            r=17 if fruit else 3
            loc=np.tile(h.outlet,(n,1))
            loc[:,2]=h.impact_z-(r if fruit else rng.uniform(1,26,n))
            loc[:,1]+=sign*r
            v=np.column_stack([rng.normal(0,92,n),sign*rng.uniform(.01,.13,n)*speed,-speed*rng.uniform(.21,.67,n)])
            t=rng.uniform(0,.05,(n,1))
            loc+=t*v-t*t*[0,0,4905]
            v[:,2]-=9810*t[:,0]
            self.pos=np.vstack((self.pos,loc));self.vel=np.vstack((self.vel,v))
            self.size=np.r_[self.size,rng.uniform(.45,1.6,n)]
    def write_spray(self):
        if len(self.pos):
            p=self.drops[None,:,:]*[1,1,1.9]*self.size[:,None,None]+self.pos[:,None,:]
            pad=np.zeros((144,48,3))
            pad[:len(p)]=p
            pad[len(p):]=self.pos[-1]
            self.spray.GetPointsAttr().Set(arr(pad.reshape(-1,3)))
        elif self.flowing:
            self.spray.GetPointsAttr().Set(arr(np.tile(WATER,(144*48,1))))
        self.flowing=bool(len(self.pos))
