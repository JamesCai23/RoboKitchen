"""Composition, optical material networks and solver-owned render meshes."""
from .surfaces import *
from pathlib import Path
import ctypes as ct
from pxr import Usd, UsdGeom as Gm, UsdShade, UsdPhysics
ROOT=Path(__file__).resolve().parent
from pxr import Gf,Vt,Sdf,UsdLux
import os
def mdl_output(stage,path,name):
    shader=UsdShade.Shader.Define(stage,path)
    mdl=ROOT/'materials'/(name+'.mdl')
    layer=stage.GetEditTarget().GetLayer().realPath
    asset=os.path.relpath(mdl,Path(layer).parent) if layer else str(mdl)
    shader.SetSourceAsset(Sdf.AssetPath(asset),'mdl')
    shader.SetSourceAssetSubIdentifier(name,'mdl')
    return shader,shader.CreateOutput('out',Sdf.ValueTypeNames.Token)

def surface(stage,path):
    m=UsdShade.Material.Define(stage,path)
    sh=UsdShade.Shader.Define(stage,path+'/BRDF')
    sh.CreateIdAttr('UsdPreviewSurface')
    names=['diffuseColor','roughness','metallic','opacity']
    for i,n in enumerate(names):
        p=UsdShade.Shader.Define(stage,path+'/'+n)
        p.CreateIdAttr('UsdPrimvarReader_float' if i else 'UsdPrimvarReader_float3')
        p.CreateInput('varname',Sdf.ValueTypeNames.String).Set(n if i else 'displayColor')
        t=Sdf.ValueTypeNames.Float if i else Sdf.ValueTypeNames.Float3
        sh.CreateInput(n,t if i else Sdf.ValueTypeNames.Color3f).ConnectToSource(p.CreateOutput('result',t))
    sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.48)
    m.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',Sdf.ValueTypeNames.Token))
    _,out=mdl_output(stage,path+'/Food','FoodSurface')
    m.CreateSurfaceOutput('mdl').ConnectToSource(out)
    return m

def clear_glass(stage):
    """Use solid glass for the joined inner and outer walls of the two vessels."""
    path='/Kitchen/ClearGlass'
    material=UsdShade.Material.Get(stage,path)
    if material:
        return material
    material=UsdShade.Material.Define(stage,path)
    shader,out=mdl_output(stage,path+'/Glass','VesselGlass')
    shader.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(1.49)
    material.CreateSurfaceOutput('mdl').ConnectToSource(out)
    material.CreateVolumeOutput('mdl').ConnectToSource(out)
    return material

def fluid_material(stage,name,ior):
    path='/Kitchen/'+name
    existing=UsdShade.Material.Get(stage,path)
    if existing:return existing
    material=UsdShade.Material.Define(stage,path)
    sh,out=mdl_output(stage,path+'/Fluid','FluidSurface')
    sh.CreateInput('fluid_ior',Sdf.ValueTypeNames.Float).Set(ior)
    material.CreateSurfaceOutput('mdl').ConnectToSource(out)
    material.CreateVolumeOutput('mdl').ConnectToSource(out)
    return material

class MeshDelta:
    def __init__(self,library):
        import ctypes as ct
        self.lib=ct.CDLL(str(Path(library).resolve()))
        self.diff=self.lib.mesh_changes
        self.diff.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
        self.diff.restype=ct.c_uint
        self.crystal=self.lib.crystal_changes
        self.crystal.argtypes=self.diff.argtypes
        self.crystal.restype=ct.c_uint
        self.project=self.lib.mesh_world
        self.project.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.project.restype=None
    def changes(self,a,b):
        return self.diff(a.ctypes.data,b.ctypes.data,len(a))
    def world(self,a):
        points=np.empty((len(a),3),'f4')
        extent=np.empty((2,3),'f4')
        self.project(a.ctypes.data,len(a),points.ctypes.data,extent.ctypes.data)
        return points,extent

class Mirror:
    def __init__(self,stage,library=None,thermal_in_sensor=False):
        self.stage=stage
        self.thermal_in_sensor=thermal_in_sensor
        self.delta=MeshDelta(library) if library else None
        self.cache={}
        self.immutable={}
        self.optical_sources={}
        self.fixture_temperature={}
        self.local_shapes={}
        self.transform_ops={}
        self.written_poses={}
        self.fixed_bed=None
        self.external=set()
        for p in stage.GetPrimAtPath('/Kitchen').GetChildren():
            if p.HasAPI(UsdPhysics.RigidBodyAPI):self.external.add(p.GetName())
            # MDL has no degC input. In native mode the calibrated meter
            # reads the actual immutable vertex/cell fields, including the
            # moving board. Block old stock values on this render layer.
            if thermal_in_sensor:
                attr=p.GetAttribute('primvars:degC')
                if attr:attr.Block()
        self.mat=UsdShade.Material.Get(stage,'/Kitchen/Optics') or surface(stage,'/Kitchen/Optics')
        self.glass=clear_glass(stage)
        self.oil=fluid_material(stage,'OilMaterial',1.47)
        self.white=fluid_material(stage,'WhiteMaterial',1.35)
        self.previous={p.GetName() for p in stage.GetPrimAtPath('/Kitchen').GetChildren() if p.IsA(Gm.Mesh)}
    def update(self,meshes):
        stage=self.stage
        # Read USD and construct all edit values outside the change block. Batch notifications.
        edits=[]
        def queue(attr,v):
            edits.append((attr,v))
        def temperature(primvar,field,uniform=False):
            constant=uniform or np.all(field==field[0])
            mode='constant' if constant else 'vertex'
            if primvar.GetInterpolation()!=mode:primvar.SetInterpolation(mode)
            values=Vt.FloatArray([float(field[0])]) if constant else Vt.FloatArray.FromNumpy(np.ascontiguousarray(field))
            queue(primvar,values)
        for name in self.previous-set(meshes):Gm.Imageable(stage.GetPrimAtPath('/Kitchen/'+name)).MakeInvisible()
        for key,m in meshes.items():
            if key in self.external:continue
            fixture=key in ('Pan','Plate')
            if key in self.previous and self.immutable.get(key) is m:
                if fixture and not self.thermal_in_sensor and self.fixture_temperature[key]!=m.a[0,6]:
                    temperature(self.cache[key][2][0],m.a[:,6],True)
                    self.fixture_temperature[key]=float(m.a[0,6])
                continue
            self.immutable[key]=m
            if fixture:self.fixture_temperature[key]=float(m.a[0,6])
            if key not in self.cache:
                g=Gm.Mesh.Define(stage,'/Kitchen/'+key)
                g.CreateSubdivisionSchemeAttr('none')
                g.CreateDoubleSidedAttr(key not in ('Bowl','Cup'))
                material=self.mat
                if key in ('Bowl','Cup'):material=self.glass
                elif key in ('Oil','CupFill') or key.startswith('OilDrop'):material=self.oil
                elif key.endswith('White') or key.startswith('EggWhiteStream'):material=self.white
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material)
                attrs=[None if n=='degC' and self.thermal_in_sensor else
                       Gm.PrimvarsAPI(g).CreatePrimvar(n,Sdf.ValueTypeNames.FloatArray,'vertex')
                       for n in ('degC','roughness','metallic','opacity')]
                c=g.CreateDisplayColorPrimvar('vertex')
                self.cache[key]=(g,c,attrs,[None,None])
            g,c,attrs,old=self.cache[key]
            if key not in self.previous:g.MakeVisible()
            if hasattr(m,'cell_C'):
                if self.fixed_bed is m.geometry and key in self.previous:
                    if not self.thermal_in_sensor:queue(attrs[0],Vt.FloatArray.FromNumpy(m.cell_C))
                    continue
                self.fixed_bed=m.geometry
            a=m.geometry.a if self.thermal_in_sensor and hasattr(m,'cell_C') else m.a
            if old[0] is None or old[0].shape!=a.shape or len(old[1])!=len(m.faces) or (old[1] is not m.faces and not np.array_equal(old[1],m.faces)):
                queue(g.CreateFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(m.faces),3,'i4')))
                queue(g.CreateFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(m.faces.ravel()))
                old[0]=None
            if self.delta and old[0] is not None:
                if key in ('Powder','PowderContact'):
                    if len(a)%14 or not a.flags.c_contiguous:raise ValueError('Unexpected sugar shape')
                    difference=self.delta.crystal(a.ctypes.data,old[0].ctypes.data,len(a))
                else:difference=self.delta.changes(a,old[0])
                if self.thermal_in_sensor:difference &= ~(1<<2)
                if difference==0 and m.placement is None:
                    old[:]=a.copy() if a.flags.writeable else a,m.faces
                    continue
            else:difference=None
            def changed(bit,sl):
                if difference is not None:return difference & (1<<bit)
                return old[0] is None or not np.array_equal(a[:,sl],old[0][:,sl])
            placed=m.placement is not None and (key in REST and key!='Turner' or key.startswith(('B0','B1','E0','E1','Cake')))
            if placed:
                shape,translation,linear=m.placement
                if key not in self.transform_ops:
                    xf=Gm.Xformable(g)
                    ops=xf.GetOrderedXformOps()
                    if ops and (len(ops)!=1 or ops[0].GetOpName()!='xformOp:transform:placement'):
                        raise RuntimeError(('unexpected food transform',key))
                    self.transform_ops[key]=ops[0] if ops else xf.AddTransformOp(opSuffix='placement')
                transform=np.eye(4)
                if linear is not None:
                    basis=np.array([[0,1,0],[-1,0,0],[0,0,1]])
                    transform[:3,:3]=(basis@linear@basis.T).T
                transform[3,:3]=world(translation)
                signature=transform.tobytes()
                if self.written_poses.get(key)!=signature:
                    queue(self.transform_ops[key].GetAttr(),Gf.Matrix4d(transform.tolist()))
                    self.written_poses[key]=signature
                previous=self.local_shapes.get(key)
                # For locally stored surfaces the native delta already compared
                # the actual deformed coordinates in the same material frame.
                if isinstance(m,PlacedSurface) and previous is not None and difference is not None and old[0] is previous.a:
                    geometry_changed=bool(difference&1)
                else:
                    geometry_changed=previous is None or (previous is not shape and
                                     not np.array_equal(previous.a[:,:3],shape.a[:,:3]))
                self.local_shapes[key]=shape
            else:
                geometry_changed=changed(0,slice(0,3))
            if geometry_changed:
                if placed:
                    v=shape.a[:,:3]
                    p=coords(v[:,1],-v[:,0],v[:,2])
                elif self.delta:
                    p,limits=self.delta.world(a)
                else:
                    p=coords(1.76+a[:,1],-a[:,0],.927+a[:,2])
                queue(g.CreatePointsAttr(),Vt.Vec3fArray.FromNumpy(p))
                if placed or self.delta is None:
                    limits=np.array([(axis.min(),axis.max()) for axis in p.T],dtype='f4').T.copy()
                queue(g.CreateExtentAttr(),Vt.Vec3fArray.FromNumpy(limits))
                if key in ('Bowl','Cup'):
                    # Shared directions across the lathe seam, independent
                    # normals on the outer and cavity faces of the glass wall.
                    triangles=p[m.faces]
                    area=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                    _,weld=np.unique(np.round(p,6),axis=0,return_inverse=True)
                    n=np.zeros((weld.max()+1,3),'f4')
                    for col in m.faces.T:
                        np.add.at(n,weld[col],area)
                    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-16)
                    g.SetNormalsInterpolation('vertex')
                    queue(g.CreateNormalsAttr(),Vt.Vec3fArray.FromNumpy(n[weld]))
            if key in ('Powder','PowderContact'):
                # Every vertex of one closed crystal aggregate has the same
                # measured temperature. Index its value once through USD.
                from .sugar import VERTICES_PER_CELL
                stride=VERTICES_PER_CELL
                if old[0] is None:
                    indices=np.repeat(np.arange(len(a)//stride,dtype='i4'),stride)
                    indexed=Vt.IntArray.FromNumpy(indices)
                    if not self.thermal_in_sensor:queue(attrs[0].CreateIndicesAttr(),indexed)
                    queue(c.CreateIndicesAttr(),indexed)
                if not self.thermal_in_sensor:queue(attrs[0],Vt.FloatArray.FromNumpy(a[::stride,6].copy()))
                colour=a[::stride,3:6]
                if changed(1,slice(3,6)):
                    queue(c,Vt.Vec3fArray.FromNumpy(colour.clip(0,1)**2.2))
                if key not in self.optical_sources:
                    for col,var in enumerate(attrs[1:],7):
                        var.SetInterpolation('constant')
                        queue(var,Vt.FloatArray([float(a[0,col])]))
                    self.optical_sources[key]='crystalline sucrose'
                old[:]=a,m.faces
                continue
            same_optics=(old[0] is not None and m.optical_source is not None and
                         self.optical_sources.get(key) is m.optical_source)
            if not same_optics and changed(1,slice(3,6)):queue(c,Vt.Vec3fArray.FromNumpy(a[:,3:6].clip(0,1)**2.2))
            for i,v in enumerate(attrs,6):
                if i==6 and not self.thermal_in_sensor and changed(i-4,i):temperature(v,a[:,i])
                elif i!=6 and not same_optics and changed(i-4,i):queue(v,Vt.FloatArray.FromNumpy(np.ascontiguousarray(a[:,i])))
            self.optical_sources[key]=m.optical_source
            old[:]=a.copy() if a.flags.writeable else a,m.faces
        with Sdf.ChangeBlock():
            for attr,value in edits:attr.Set(value)
        self.previous=set(meshes)
