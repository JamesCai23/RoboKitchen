"""SI geometry for the assigned island. All food colliders are in material coordinates."""
from pathlib import Path
import math
import kernels
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom as G, UsdPhysics as P, UsdShade, Vt
try:
    from pxr import PhysxSchema as X
except ImportError:
    X=None # OpenUSD geometry preflight only

REF = Path.cwd().parent / "references"
from plan import BASE,NAMES,HOME,RIM,MASS,xyz
from food import Batch
rng = np.random.default_rng(704)
PALETTE = {
    "china": ((.79,.78,.74), .19, 0), "blush": ((.72,.47,.45), .21, 0),
    "steel": ((.59,.61,.63), .21,.86), "wood": ((.32,.16,.072),.42,0),
    "glass": ((.72,.82,.78),.085,0), "stock": ((.79,.46,.055),.12,0),
    "broth": ((.76,.432,.069),.085,0),
    "semolina": ((.78,.55,.21),.47,0), "curd": ((.93,.88,.73),.42,0),
    "pesto": ((.10,.18,.022),.22,0), "pepper": ((.72,.042,.009),.22,0),
    "pepperwall": ((.86,.23,.054),.43,0), "rind": ((.023,.114,.035),.28,0),
    "flesh": ((.49,.67,.31),.29,0), "seeds": ((.72,.76,.42),.29,0),
    "leaf": ((.11,.34,.068),.30,0), "pith": ((.64,.74,.45),.40,0),
    "nut": ((.66,.49,.26),.49,0)}
def vec(p): return Gf.Vec3f(*map(float,p))
def dvec(p): return Gf.Vec3d(*map(float,p))

def expand_fork_corners(mesh):
    # Hydra can interpret the study's per-corner normals as vertex data.
    # Keep each face and each normal verbatim, using independent corners
    # only for this render mesh in the session layer. Colliders are separate.
    points=np.asarray(mesh.GetPointsAttr().Get())
    index=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    normal=np.asarray(mesh.GetNormalsAttr().Get())
    if len(normal)==len(points):return
    if len(index)!=len(normal) or mesh.GetNormalsInterpolation()!=G.Tokens.faceVarying:
        raise RuntimeError('Unexpected fork normal layout')
    corners=points[index]
    with Sdf.ChangeBlock():
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(corners))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(len(index),dtype='i')))
        mesh.SetNormalsInterpolation(G.Tokens.vertex)
    if mesh.GetNormalsInterpolation()!=G.Tokens.vertex or not np.array_equal(mesh.GetNormalsAttr().Get(),normal):
        raise RuntimeError('Fork normals differ from the authored study')

class Kitchen(Batch):
    def __init__(self,s,cut_inventory=False):
        super().__init__(cut_inventory)
        self.s=s
        self.mats={}; self.surfaces=[]; self.colors=[]; self.kernels=[]
        for name,(col,rough,metal) in PALETTE.items():
            path="/World/SaladMaterials/"+name
            mat=UsdShade.Material.Define(s,path)
            sh=UsdShade.Shader.Define(s,path+"/Surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            for attr,typ,val in [("diffuseColor",Sdf.ValueTypeNames.Color3f,vec(col)),
                                 ("metallic",Sdf.ValueTypeNames.Float,metal),
                                 ("roughness",Sdf.ValueTypeNames.Float,rough)]:
                sh.CreateInput(attr,typ).Set(val)
            if name in ("stock","broth"):
                sh.CreateInput("ior",Sdf.ValueTypeNames.Float).Set(1.337)
                sh.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(.70 if name=="stock" else .58)
            if name=="glass": sh.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(.24)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),"surface")
            self.mats[name]=mat
        self.friction=UsdShade.Material.Define(s,"/World/SaladMaterials/Contact")
        a=P.MaterialAPI.Apply(self.friction.GetPrim())
        a.CreateStaticFrictionAttr(.42); a.CreateDynamicFrictionAttr(.32); a.CreateRestitutionAttr(0.)
        # The installed UsdPrimvarReader_float3 definition expects
        # string inputs:varname and float3 outputs:result. Leaving the
        # result implicit authored color3f on the reader in older builds.
        # Keep original per-vertex colors and wet roughness throughout.
        for name,rough in (("cut_leaf",.21),("cut_pulp",.21),("cut_pepper",.21),
                           ("brine",.46),("toast",.37),("peel",.17)):
            path="/World/SaladMaterials/"+name
            mat=UsdShade.Material.Define(s,path)
            sh=UsdShade.Shader.Define(s,path+"/BRDF");sh.CreateIdAttr("UsdPreviewSurface")
            reader=UsdShade.Shader.Define(s,path+"/Albedo")
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname",Sdf.ValueTypeNames.String).Set("displayColor")
            result=reader.CreateOutput("result",Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).ConnectToSource(result)
            sh.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(rough)
            mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface",Sdf.ValueTypeNames.Token))
            self.mats[name]=mat
    def bind(self,obj,material):
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(self.mats[material])
    def collide(self,obj):
        prim=obj.GetPrim()
        P.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if X is None:return
        a=X.PhysxCollisionAPI.Apply(prim); a.CreateContactOffsetAttr(.00022); a.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.friction,materialPurpose="physics")
    def mesh(self,path,points,faces,material):
        m=G.Mesh.Define(self.s,path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype='f')))
        indices=np.asarray(faces,dtype='i')
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),indices.shape[1],dtype='i')))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.flatten()))
        m.CreateSubdivisionSchemeAttr("none");m.CreateDoubleSidedAttr(True)
        self.bind(m,material)
        return m
    def surface(self,idx,label,points,faces,mat,colors=None,smooth=False):
        path=self.food[idx]["path"] if idx>=0 else "/World/Guide_"+NAMES[-idx-1]
        p=np.array(points,dtype='f')
        if mat=='cut':
            if label.startswith('Sheath'):mat='cut_leaf'
            elif label=='JuicyFlesh':mat='cut_pulp'
            elif label in ('Mesocarp','WetSection'):mat='cut_pepper'
            else:raise ValueError(label)
        m=self.mesh(path+"/"+label,p,faces,mat)
        normals=None
        if smooth:
            f=np.asarray(faces);t=p[f]
            normals=np.zeros_like(p)
            for j in range(f.shape[1]):
                v=t[:,(j+1)%f.shape[1]]-t[:,j];u=t[:,j-1]-t[:,j]
                cross=np.cross(v,u);np.add.at(normals,f[:,j],cross/np.maximum(np.linalg.norm(cross,axis=1)[:,None],1.e-12))
            normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-9)
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals));m.SetNormalsInterpolation("vertex")
        self.surfaces.append((idx,m,p,normals))
        if colors is not None:
            c=m.CreateDisplayColorPrimvar("vertex")
            self.colors.append((idx,c,np.asarray(colors,dtype='f'),rng.uniform(.4,2.,(len(p),1)).astype('f')))
        return m
    def prepare(self):
        # One local frame per physical carrier. Preserve the triangulation,
        # cut faces and smooth normals, including the original mm kernel basis.
        self.carriers=[]
        for idx in sorted(set(row[0] for row in self.surfaces)):
            path=self.food[idx]['path'] if idx>=0 else '/World/Guide_'+NAMES[-idx-1]
            self.carriers.append((idx,G.Xform.Define(self.s,path).AddTransformOp().GetAttr()))
        self.ops=[m[1] for m in self.kernels]+[a for _,a in self.carriers]
        self.order=np.array([m[0] for m in self.kernels]+[i if i>=0 else len(self.food)-i-1 for i,a in self.carriers])
        self.last=None
        self.fabric=None
        self.fabric_colors=None
        self.color_probes=()
        kernels.palette(self)
        # Batch exactly the same fp32 vertex math. One slice per original
        # displayColor, in the same face and vertex ordering as before.
        self.ids=np.array([x[0] for x in self.colors],dtype=int)
        lengths=np.array([len(x[2]) for x in self.colors])
        self.bounds=np.r_[0,lengths.cumsum()]
        self.base_color=np.concatenate([x[2] for x in self.colors])
        self.toward_pesto=np.array([.125,.238,.027],dtype='f')-self.base_color
        self.dither=np.concatenate([x[3] for x in self.colors])
        self.color_attrs=[c.GetAttr() for idx,c,o,d in self.colors]
        self.last_glaze=np.full(len(self.ids),-1,dtype=np.int64)
        self.least_dither=np.minimum.reduceat(self.dither[:,0],self.bounds[:-1])
        self.rgb_buffer=np.empty_like(self.base_color)
        # Same library and non-fused float arithmetic as the contact build.
        from ctypes import c_int64
        from dynamics import lib
        integer=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
        floats=np.ctypeslib.ndpointer(dtype='float32',flags='C_CONTIGUOUS')
        self.shade=lib.coat_vertices
        self.shade.restype=None
        self.shade.argtypes=[integer,c_int64,integer,floats,floats,floats,floats,floats]
    def attach_fabric(self):
        # Called once, after the render product has populated the live stage.
        # Only render carriers belong here. The two native bodies are owned
        # exclusively by PhysX, and never appear in self.ops.
        import omni.usd
        from usdrt import Usd, Gf as FG, Rt, hierarchy
        stage=Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        stage.SynchronizeToFabric()
        tree=hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            stage.GetFabricId(),stage.GetStageIdAsStageId())
        holders=[Rt.Xformable(stage.GetPrimAtPath(str(a.GetPrim().GetPath()))) for a in self.ops]
        local=[h.GetFabricHierarchyLocalMatrixAttr() for h in holders]
        world=[h.GetFabricHierarchyWorldMatrixAttr() for h in holders]
        if not all(a.IsValid() for a in local+world):
            print('Carrier hierarchy incomplete, retaining USD transform writes',flush=True)
            return
        self.matrix=FG.Matrix4d
        self.fabric=stage,tree,local,world
        print('Fabric render carriers',len(local),flush=True)
        # Vertex data is transient, just like local transforms. A legacy
        # delegate may not populate primvars. In that case stay on USD.
        from usdrt import Vt as FV
        try:
            attrs=[stage.GetPrimAtPath(str(a.GetPrim().GetPath())).GetAttribute('primvars:displayColor')
                   for a in self.color_attrs]
            if not all(a.IsValid() and np.array_equal(np.asarray(a.Get()),self.rgb_buffer[lo:hi])
                       for a,lo,hi in zip(attrs,self.bounds,self.bounds[1:])):
                raise ValueError('missing or different populated primvars')
            # Test the first array without changing a single vertex.
            probe=self.rgb_buffer[:self.bounds[1]]
            if not attrs[0].Set(FV.Vec3fArray(probe.copy())) or not np.array_equal(np.asarray(attrs[0].Get()),probe):
                raise ValueError('displayColor write/read unsupported')
        except (ValueError,TypeError,RuntimeError,AttributeError) as exc:
            print('Color publication via USD',exc,flush=True)
            return
        self.fabric_colors=attrs
        self.color_array=FV.Vec3fArray
        print('Fabric vertex colors',len(attrs),flush=True)
    def check_render(self):
        if self.fabric is None:return 'USD'
        # Test the largest movement in each class after Hydra has consumed
        # the stage. Never deliver a frame with a stale transform.
        world=self.fabric[3]
        for i in self.probes:
            m=world[i].Get()
            for r in range(4):
                v=m.GetRow(r)
                if any(abs(v[c]-self.last[i,r,c])>1.e-7 for c in range(3)):
                    raise RuntimeError(('Fabric transform mismatch',str(self.ops[i].GetPath()),m,self.last[i]))
        for i in self.color_probes:
            if not np.array_equal(np.asarray(self.fabric_colors[i].Get()),
                                  self.rgb_buffer[self.bounds[i]:self.bounds[i+1]]):
                raise RuntimeError(('Fabric vertex color mismatch',str(self.color_attrs[i].GetPath())))
        return 'Fabric'
    def publish(self,dyn):
        if not hasattr(self,'ops'):self.prepare()
        poses=np.concatenate((dyn.fp,dyn.tp))
        T=np.zeros((len(poses),4,4),dtype='d')
        T[:,:3,:3]=Rotation.from_quat(poses[:,3:]).as_matrix().transpose(0,2,1)
        T[:,3,:3]=poses[:,:3];T[:,3,3]=1
        n=len(self.kernels)
        T[:n,:3,:3]*=(.001*np.cbrt(1+.805*dyn.stock.water[:n]/dyn.stock.mass[:n]))[:,None,None]
        coat=dyn.stock.glaze/(dyn.stock.mass+dyn.stock.water)
        mats=T[self.order]
        changed=np.arange(len(mats)) if self.last is None else np.flatnonzero((mats!=self.last).any(axis=(1,2)))
        # Fixed-point BRDF input only. Maximum absolute error in vertex
        # coverage is 1/256 (dither < 2). Never quantize any material,
        # physical, thermal or pose state. Re-evaluate every exposure.
        tint=np.rint(256*5.6*coat).astype(np.int64)
        # Compare shader inputs per mesh. Once even the least coated
        # vertex has reached the existing 0.87 clamp, further saturation
        # does not change any displayColor value. Preserve the actual mass.
        weights=tint[self.ids].astype('f')/np.float32(256)
        visual=np.where(weights*self.least_dither>=np.float32(.87),-2,tint[self.ids])
        indices=np.flatnonzero(visual!=self.last_glaze)
        color_updates=len(indices)
        if color_updates:
            colors=self.rgb_buffer
            self.shade(indices,color_updates,self.bounds,weights,self.dither,
                       self.base_color,self.toward_pesto,colors)
        with Sdf.ChangeBlock():
            if self.fabric is None:
                xforms=Vt.Matrix4dArray.FromNumpy(mats[changed])
                for i,x in zip(changed,xforms):self.ops[i].Set(x)
            rebound=kernels.publish(self,dyn,coat)
            if self.fabric_colors is None:
                for i in indices:
                    part=colors[self.bounds[i]:self.bounds[i+1]]
                    if not self.color_attrs[i].Set(Vt.Vec3fArray.FromNumpy(part)):
                        raise RuntimeError('Color publication failed')
        if self.fabric is not None:
            stage,tree,local,_=self.fabric
            # Publish USD material and liquid edits first, then update
            # every carrier on the same hierarchy, including parents of
            # cut faces and re-bound endosperm meshes.
            stage.SynchronizeToFabric()
            if self.fabric_colors is not None and color_updates:
                for i in indices:
                    # Never share a mutable scratch buffer with Hydra.
                    part=colors[self.bounds[i]:self.bounds[i+1]].copy()
                    if not self.fabric_colors[i].Set(self.color_array(part)):
                        raise RuntimeError(('Fabric color publication failed',int(i)))
                self.color_probes=indices[[0,color_updates//2,-1]]
            # After a camera prime the same live state is exposed again.
            # Avoid rewriting the hierarchy for stationary carriers, while
            # refreshing every material whose USD binding has just changed.
            writes=np.union1d(changed,rebound) if len(rebound) else changed
            # Bound transient Python list allocations instead of materializing
            # ~1,200 tracked lists per exposure. Keep a single hierarchy sync.
            for lo in range(0,len(writes),64):
                part=writes[lo:lo+64]
                for i,values in zip(part,mats[part].reshape(-1,16).tolist()):
                    if local[i].Set(self.matrix(*values)) is False:
                        raise RuntimeError('Fabric transform write failed')
            if len(writes):tree.update_world_xforms()
            shift=np.sum((mats[:,3,:3]-self.last[:,3,:3])**2,axis=1)
            guides=n+len(self.carriers)-sum(i>=0 for i,a in self.carriers)
            self.probes=[shift[:n].argmax(),n+shift[n:guides].argmax(),guides+shift[guides:].argmax()]
        self.last=mats
        self.last_glaze=visual
        return dict(changed=len(changed),colors=color_updates)
    def hull(self,idx,name,pts,mat):
        pts=np.array(pts);h=ConvexHull(pts)
        faces=orient(pts,h)
        return self.surface(idx,name,pts,faces,mat)
    def lathe(self,i,name,profile,mat,n=112):
        t=np.arange(n)*2*np.pi/n
        p=np.vstack([np.c_[r*np.cos(t),r*np.sin(t),np.full(n,z)] for r,z in profile])
        self.surface(i,name,p,sleeve(n,len(profile)),mat,smooth=True)
    def tools(self):
        for name,(r0,r1,h) in RIM.items():
            i=-NAMES.index(name)-1
            profile=[(.00001,0),(.96*r0,0),(r0+.001,.0007),(r0+.003,.0025),
                     (r1+.002,h-.002),(r1+.0017,h-.0006),(r1+.0006,h+.0002),
                     (r1-.0004,h),(r1-.001,h-.0012),(r0+.0015,.006),(r0-.001,.0045),(r0-.004,.004),(.00001,.004)]
            self.lathe(i,"Glaze",profile,"glass" if name=="jug" else "china")
            if name=="plate":self.lathe(i,"Rim",[(r1+.0016,h-.0001),(r1+.0005,h+.00033),(r1-.00065,h)],"nut")
            if name=="jug":
                for j in range(1,9):
                    level=.004+j*.00005/(np.pi*r0*r0)
                    self.lathe(i,"Measure%d"%j,[(r0+.0029,level),(r0+.0029,level+.00045)],"steel")
                for j,(y,z,hgt,dep) in enumerate([(-.054,.08,.005,.03),(-.067,.055,.05,.006),(-.054,.03,.005,.03)]):
                    self.hull(i,"Handle%d"%j,prism([0,y,z],[.011,dep,hgt]),"glass")
        self.lathe(-11,"Lid",[(.0001,.001),(.123,.001),(.137,0),(.141,.001),(.142,.003),(.14,.005),(.12,.007),(.0001,.007)],"blush")
        self.hull(-12,"Blade",[(x,y,z) for x,z in [(-.00013,0),(.00013,0),(.0011,.036),(-.0011,.036)] for y in [-.09,.09]],"steel")
        self.hull(-12,"Tang",[(x,y,z) for y in [.09,.185] for x in [-.008,.008] for z in [.017,.036]],"wood")
        for i in range(6,10):
            # Side grain and bevel follow the outer contour of each paddle.
            p=[];n=12
            for z,rr in [(0,.008),(.001,.009),(.011,.009),(.012,.008)]:
                for j in range(4):
                    u=np.arange(n)*np.pi/(2*(n-1))+j*np.pi/2
                    p.extend(np.c_[.1005*np.sign(np.cos(u.mean()))+rr*np.cos(u),
                                   .0675*np.sign(np.sin(u.mean()))+rr*np.sin(u),np.full(n,z)])
            p=np.array(p);faces=sleeve(4*n,4)
            self.surface(-i-1,"Edge",p,faces,"wood")
            for side,off in enumerate([0,12*n]):
                # Light maple surface with long sinuous fibres.
                x=np.linspace(-.1005,.1005,115);y=np.linspace(-.0755,.0755,181)
                xx,yy=np.meshgrid(x,y);zz=.012*side
                out=np.c_[xx.ravel(),yy.ravel(),np.full(xx.size,zz)]
                ends=p[off:off+4*n];out=np.vstack([out,ends])
                from scipy.spatial import Delaunay
                f=Delaunay(out[:,:2]).simplices
                x,y=out[:,:2].T
                grain=np.sin(y*1420+2*np.cos(x*18+y*51))*.09+np.sin(y*296+np.cos(x*35))*.12
                col=np.array([.46,.241,.105])*(1+grain[:,None]+rng.normal(0,.03,(len(x),1)))
                m=self.mesh('/World/Guide_'+NAMES[i]+'/Plank%d'%side,out,f,'brine')
                m.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(col.astype('f')))
                self.surfaces.append((-i-1,m,out.astype('f'),None))
        for i,name in enumerate(["fork","spoon"],12):
            path="/World/T_"+name
            b=G.Xform.Define(self.s,path);b.AddTranslateOp().Set(dvec(xyz(name,.00825)))
            P.RigidBodyAPI.Apply(b.GetPrim()).CreateRigidBodyEnabledAttr(True)
            mass=P.MassAPI.Apply(b.GetPrim())
            mass.CreateMassAttr(MASS[i]);mass.CreateCenterOfMassAttr(vec([0,0,0]))
            if X is not None:
                rb=X.PhysxRigidBodyAPI.Apply(b.GetPrim())
                # Keep both docked tools in the native active-transform set
                # between sparse USD publications. Gravity and contacts stay on.
                rb.CreateSleepThresholdAttr(0.)
                rb.CreateAngularDampingAttr(8.);rb.CreateMaxDepenetrationVelocityAttr(.12)
                if hasattr(rb,"CreateLockedRotAxesAttr"):rb.CreateLockedRotAxesAttr(7)
            # Use the actual study mesh. Local Y is along the handle and -Z
            # maps to Y in the guide. Centre the working end at the contact origin.
            from pxr import Usd
            ref=next((REF/"visual_studies/objects/blenderkit").glob("*/isaaclab_split/model/"+name+".usda"))
            st=Usd.Stage.Open(str(ref))
            child=next(pr for pr in st.Traverse() if pr.IsA(G.Mesh) and pr.GetName().startswith("Plane_"))
            visual=G.Xform.Define(self.s,path+"/Steel")
            visual.AddTranslateOp().Set(dvec([0,.0175 if i==12 else .00895,.089505 if i==12 else .072455]))
            visual.AddRotateXOp().Set(90.)
            asset=G.Xform.Define(self.s,path+"/Steel/Form")
            asset.GetPrim().GetReferences().AddReference(str(ref))
            for pr in Usd.PrimRange(asset.GetPrim()):
                if name=="fork" and pr.GetName()=="Plane_824":expand_fork_corners(G.Mesh(pr))
                if pr.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(pr).CreateRigidBodyEnabledAttr(False)
                if pr.HasAPI(P.CollisionAPI):P.CollisionAPI(pr).CreateCollisionEnabledAttr(False)
                if pr.GetName()=="CollisionProxies":G.Imageable(pr).MakeInvisible()
            def contact_box(p,size,pos,visible=False):
                c=G.Cube.Define(self.s,p);c.CreateSizeAttr(1)
                c.AddTranslateOp().Set(dvec(pos));c.AddScaleOp().Set(vec(size));self.collide(c)
                if visible:self.bind(c,"wood")
                else:c.MakeInvisible()
            # Counter support at the tine/scoop tips, separate handle guide.
            contact_box(path+"/Foot",[.017,.004,.003],[0,0,.0015])
            contact_box(path+"/Shank",[.008,.003,.098],[0,.01,.096])
            contact_box("/World/Dock"+name,[.064,.063,.008],xyz(name,.004),True)
            for j in [-1,1]:
                contact_box("/World/Guide"+name+str(1+j),[.005,.04,.041],xyz(name,.0285)+[.025*j,.005,0],True)
def sleeve(n,l):
    return [(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(l-1) for j in range(n)]
def prism(p,size):
    return np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*size/2+p
def orient(p,h):
    f=h.simplices.copy();q=p[f]
    reverse=np.sum(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])*h.equations[:,:3],axis=1)<0
    f[reverse]=f[reverse,::-1];return f
