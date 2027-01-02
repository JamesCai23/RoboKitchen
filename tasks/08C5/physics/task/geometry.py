from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S, Sdf, Vt
from tissue import anatomy,cell_index,CENTER,DX,envelope

def vec(v): return Gf.Vec3d(*map(float,v))
def arr(x): return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype=np.float32))
def xf(stage,path,pos=(0,0,0)):
    node=G.Xform.Define(stage,path)
    node.AddTranslateOp().Set(vec(pos))
    return node.GetPrim()

def material(stage,name,color,rough=.4,metal=0.,vertex=False):
    path='/World/TaskLooks/'+name
    m=S.Material.Define(stage,path)
    s=S.Shader.Define(stage,path+'/Surface')
    s.CreateIdAttr('UsdPreviewSurface')
    c=s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
    c.Set(Gf.Vec3f(*color))
    if vertex:
        reader=S.Shader.Define(stage,path+'/Pigment')
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        c.ConnectToSource(reader.ConnectableAPI(),'result')
    s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    return m

def bind(g,mat):
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)

def mesh(stage,path,points,faces,mat):
    g=G.Mesh.Define(stage,path)
    g.CreatePointsAttr(arr(points))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    if mat:bind(g,mat)
    return g

def box(stage,path,center,half,mat=None):
    g=G.Cube.Define(stage,path);g.CreateSizeAttr(2.)
    g.AddTranslateOp().Set(vec(center));g.AddScaleOp().Set(vec(half))
    if mat:bind(g,mat)
    return g

def ellipsoid(stage,path,center,radii,mat):
    g=G.Sphere.Define(stage,path);g.CreateRadiusAttr(1.)
    g.AddTranslateOp().Set(vec(center));g.AddScaleOp().Set(vec(radii));bind(g,mat)
    return g

def collider(g,hidden=False):
    from pxr import PhysxSchema as X
    P.CollisionAPI.Apply(g.GetPrim())
    a=X.PhysxCollisionAPI.Apply(g.GetPrim())
    a.CreateContactOffsetAttr(.0008);a.CreateRestOffsetAttr(0.)
    if hidden:g.CreateVisibilityAttr('invisible')

def body(stage,path,pos,mass,inertia):
    from pxr import PhysxSchema as X
    p=xf(stage,path,pos);P.RigidBodyAPI.Apply(p)
    m=P.MassAPI.Apply(p);m.CreateMassAttr(float(mass))
    m.CreateCenterOfMassAttr(Gf.Vec3f(0));m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,inertia)))
    m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    a=X.PhysxRigidBodyAPI.Apply(p);a.CreateLinearDampingAttr(.04);a.CreateAngularDampingAttr(.3)
    return p

def profile(stage,path,rings,mat,n=96):
    a=np.arange(n)*2*np.pi/n
    points=np.concatenate([np.stack([r*np.cos(a),r*np.sin(a),np.full(n,z)],axis=1) for r,z in rings])
    faces=[[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j] for i in range(len(rings)-1) for j in range(n)]
    return mesh(stage,path,points,faces,mat)

def tube(stage,path,line,radii,mat,n=10):
    line=np.asarray(line,float); dirs=np.gradient(line,axis=0)
    dirs/=np.maximum(1e-10,np.linalg.norm(dirs,axis=1)[:,None])
    a=np.cross(dirs,[0,0,1.]); bad=np.linalg.norm(a,axis=1)<.01
    a[bad]=np.cross(dirs[bad],[0,1.,0]);a/=np.linalg.norm(a,axis=1)[:,None]
    b=np.cross(dirs,a);theta=np.arange(n)*2*np.pi/n
    points=line[:,None,:]+np.asarray(radii).reshape(-1,1,1)*(a[:,None,:]*np.cos(theta)[None,:,None]+b[:,None,:]*np.sin(theta)[None,:,None])
    faces=[[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j] for i in range(len(line)-1) for j in range(n)]
    faces.extend([list(range(n-1,-1,-1)),list(range((len(line)-1)*n,len(line)*n))])
    return mesh(stage,path,points.reshape(-1,3),faces,mat)

def reference(stage,path,pattern,refs,translation=(0,0,0),rot=(0,0,0),scale=(1,1,1)):
    f=next(refs.glob(pattern))
    p=G.Xform.Define(stage,path);p.GetPrim().GetReferences().AddReference(str(f))
    p.ClearXformOpOrder()
    x=G.XformCommonAPI(p);x.SetTranslate(vec(translation));x.SetRotate(Gf.Vec3f(*rot));x.SetScale(Gf.Vec3f(*scale))
    for c in Usd.PrimRange(p.GetPrim()):
        if c.HasAPI(P.RigidBodyAPI): c.RemoveAPI(P.RigidBodyAPI)
        if c.HasAPI(P.CollisionAPI): P.CollisionAPI(c).CreateCollisionEnabledAttr(False)
    return p

class ThighMesh:
    def __init__(self,stage,path,tissue,mats):
        self.t=tissue;s=tissue.side
        u,v=np.meshgrid(np.linspace(0,1,111),np.linspace(-1,1,171),indexing='ij')
        x=u*DX*s;y,b,h=anatomy(x,v)
        self.x,self.y=x.ravel(),y.ravel()
        self.lx=self.x-s*CENTER
        self.v=v.ravel()
        self.bot,self.top=b.ravel(),h.ravel()
        self.ix=cell_index(self.lx,self.y,s)
        nx,ny=tissue.mass.shape
        self.uv=np.stack([u.ravel()*nx-.5,(v.ravel()+1)*ny/2-.5])
        self.grid=u.shape
        from project import Projector,Surface
        self.project=Projector(self.uv)
        self.fields={}
        self.surfrough=None
        q=np.arange(x.size).reshape(x.shape)
        faces=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],axis=-1).reshape(-1,4)
        rim=np.r_[q[0,:],q[1:,-1],q[-1,-2::-1],q[-2:0:-1,0]]
        self.rim=rim
        r=np.arange(len(rim))
        walls=np.stack([r,np.roll(r,-1),np.roll(r,-1)+len(r),r+len(r)],axis=-1)
        self.section_levels=np.linspace(0.,1.,51)
        walls=np.vstack([walls+len(r)*j for j in range(len(self.section_levels)-1)])
        # Sample a single parent-coordinate field on both halves. Pores
        # and fat islands vary independently of the finite-volume grid.
        from scipy.ndimage import gaussian_filter,map_coordinates
        rng=np.random.default_rng(25085)
        def grain(u,v,sigma):
            a=gaussian_filter(rng.normal(size=(480,480)),sigma)
            return np.clip(map_coordinates(a,[240+2200*u,240+2200*v],order=1,mode='reflect')/a.std(),-3,3)
        X,Y=self.x,self.y
        self.lobe=grain(X,Y,20)
        self.noise=grain(X,Y,6.3)
        self.speck=grain(X,Y,1.15)
        self.pores=np.clip((grain(X,Y,1.65)-1.15)*.78,0,1)
        self.bubbles=np.clip((grain(X,Y,3.)-.7)*.65,0,1)
        self.folia=grain(X,Y,2.5)
        self.ridges=grain(X+.32*Y+.002*self.lobe,Y,(1.,11.))
        # Parent coordinates span the future cut. A continuous connective
        # sheet is thin, with fragmentary pale streaks along muscle fibres.
        septum=grain(X,Y,18.)
        lobule=grain(X,Y,15.)
        striation=np.clip(.45+.23*self.ridges+.21*self.noise+.06*self.speck,0.,1.)
        self.fascia=np.exp(-(septum/(.14+.12*striation))**2)*(.046+.32*striation**2)
        feather=np.clip((lobule+.19*self.ridges+.13*self.noise-.71)*.96,0.,1.)
        self.fat=feather**1.32*(.36+.48*striation)
        # Cut anatomy lives in the uncontracted parent frame and remains
        # matched on either side of the blade. Fibre bundles meet at fascia.
        Y=self.y[rim][None,:]+np.zeros((len(self.section_levels),1))
        Z=self.bot[rim]+self.section_levels[:,None]*(self.top-self.bot)[rim]
        warp=grain(Y,Z,11)
        self.fibre=grain(Y,Z+.28*Y+.0012*warp,(6.,.85))
        self.juice=grain(Y,Z,1.3)
        from scipy.spatial import cKDTree
        centers=np.c_[rng.uniform(-.07,.075,78),rng.uniform(-.034,.043,78)]
        dist,ix=cKDTree(centers).query(np.stack([Y+.001*warp,(Z+.0006*warp)*1.55],axis=-1),k=2)
        self.bundle=rng.uniform(-1,1,len(centers))[ix[:,:,0]]
        self.partition=np.exp(-((dist[:,:,1]-dist[:,:,0])/.0011)**2)
        self.surface=Surface(self)
        self.last_inputs=None
        self.published={}
        self.relief=self.top+.0004*self.fascia+.00017*self.ridges
        self.bumps=.00093*self.bubbles+.00026*self.speck+.0004*self.noise
        self.wetrough={}
        self.clearance={}
        for part,f in [('muscle',faces if s>0 else faces[:,::-1]),('skin',faces[:,::-1] if s>0 else faces),('section',walls if s<0 else walls[:,::-1])]:
            n=x.size if part!='section' else len(self.section_levels)*len(r)
            g=mesh(stage,path+'/'+part,np.zeros((n,3)),f,mats[part])
            colors=g.CreateDisplayColorPrimvar(G.Tokens.vertex)
            self.fields[part]=(g,colors)
            if part in ('skin','section'):
                self.wetrough[part]=G.PrimvarsAPI(g).CreatePrimvar('surfaceRoughness',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)
                mat=mats[part];sh=S.Shader.Get(stage,mat.GetPath().AppendChild('Surface'))
                reader=S.Shader.Define(stage,mat.GetPath().AppendChild('Roughness'))
                reader.CreateIdAttr('UsdPrimvarReader_float');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('surfaceRoughness')
                sh.GetInput('roughness').ConnectToSource(reader.ConnectableAPI(),'result')
                if part=='skin':
                    self.coat=G.PrimvarsAPI(g).CreatePrimvar('butterCoat',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)
                    gloss=S.Shader.Define(stage,mat.GetPath().AppendChild('Coating'))
                    gloss.CreateIdAttr('UsdPrimvarReader_float')
                    gloss.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('butterCoat')
                    sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).ConnectToSource(gloss.ConnectableAPI(),'result')
                    sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.085)
        # Actual shape, chamfered by the variable anatomical envelope.
        points=envelope(s)
        from scipy.spatial import ConvexHull
        hull=ConvexHull(points)
        g=mesh(stage,path+'/contact_envelope',points,hull.simplices,None)
        P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull');collider(g,True)
        self.update()

    def update(self):
        self.publish(self.compute())

    def compute(self):
        t=self.t
        # Local mesh only. Rigid transforms and all measured layers are
        # still refreshed on every exposure. A peak field strictly below
        # 38 C or above 73 C is wholly inside one flat part of cut_face's
        # clamped (peak - 39) / 33 curve, including after interpolation.
        peaks=0 if t.peak.max()<38 else 1 if t.peak.min()>73 else t.peak.tobytes()
        plate=None if t.on_plate is None else tuple(a.tobytes() for a in t.on_plate)
        inputs=(t.width,t.length,getattr(t,'separated',False),plate,peaks,
                *(a.tobytes() for a in (t.set_fraction,t.brown,t.coat['flour'],t.area,
                t.sag,t.sauce_thickness,t.recession,t.damage,t.curl,t.puncture,
                t.coat['pepper'],t.herb,t.mobile,t.mass)))
        if inputs==self.last_inputs:return None
        field=self.project.cached
        cooked=field('set',t.set_fraction)
        br=field('brown',t.brown)
        flour=field('flour',t.coat['flour']/t.area)
        sag=field('sag',t.sag)
        mx,sk,glaze=self.surface.shape(self,br,sag,field('film',t.sauce_thickness))
        if t.on_plate is not None:
            from stations import PLATE
            pos,rot=t.on_plate
            # Enforce the non-penetration constraint also between coarse
            # quadrature points on the curved porcelain.
            from project import lib,pointers
            def gap(q):
                w=self.surface.world
                np.matmul(q,rot.T,out=w)
                lib.dish_gap(len(q),*pointers(w,pos,PLATE,self.surface.gaps))
                return self.surface.gaps
            clearance=gap(mx)
            delta=np.maximum(0.,-clearance)/(-rot[2,2])
            mx[:,2]-=delta;sk[:,2]-=delta
            after=gap(mx)
            self.clearance=dict(min_flesh_gap_m=float(after.min()),
                within_025mm=int(np.count_nonzero(after<.00025)),vertices=len(mx))
        else:self.clearance={}
        self.surface.shade(self,mx,sk,cooked,br,flour,glaze)
        self.last_inputs=inputs
        s=self.surface
        # Compare the exact USD precision, including in-place C++ outputs.
        # Only the camera thread creates Vt objects and edits the stage.
        values=(s.coat,s.rough,s.cutrough,mx,s.flesh32,
                sk,s.tint32,s.xyz,s.col)
        changes=[]
        for i,a in enumerate(values):
            v=np.ascontiguousarray(a,dtype=np.float32)
            if i not in self.published or not np.array_equal(v,self.published[i]):
                changes.append((i,v))
        return changes

    def publish(self,changes):
        # USD edits stay on the camera thread and finish before Fabric sync.
        if not changes:return
        if not self.published:
            self.attrs=[self.coat,self.wetrough['skin'],self.wetrough['section']]
            for part in ('muscle','skin','section'):
                mesh,color=self.fields[part]
                self.attrs.extend((mesh.GetPointsAttr(),color))
        # One change notification for this half. No stage reads or
        # prim creation inside the block.
        with Sdf.ChangeBlock():
            for i,v in changes:
                data=(Vt.FloatArray if i<3 else Vt.Vec3fArray).FromNumpy(v.ravel())
                self.attrs[i].Set(data)
                self.published[i]=np.asarray(data)
