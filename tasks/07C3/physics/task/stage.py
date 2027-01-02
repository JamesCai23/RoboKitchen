"""Kitchen 07, surface deltas from the coupled solver, and native counter supports."""
from pathlib import Path
from .cook import *
from pxr import Usd,UsdGeom as U,UsdShade as S,UsdPhysics as Ph,Vt,Sdf,Gf
import os

path0=Path(__file__).resolve().parents[2]
scene=path0.parent/'references/runtime/scenes/kitchen_07/scene.usda'
paths=['/World/ScaleBody%d'%i for i in range(5)]
def author(root):
    # Build as a local overlay to preserve the kitchen materials, camera transforms,
    # lights, cabinet mechanisms, cooktop, countertop and their contact geometries.
    path=root.resolve()/'kitchen.usda'
    s=Usd.Stage.CreateNew(str(path))
    s.GetRootLayer().subLayerPaths=[os.path.relpath(scene,path.parent)]
    U.SetStageMetersPerUnit(s,1.)
    U.SetStageUpAxis(s,U.Tokens.z)
    s.SetDefaultPrim(s.GetPrimAtPath('/World'))
    for key in ['Crepe','Saucier','OffsetTurner','ParingKnife']:
        s.GetPrimAtPath('/World/'+key).SetActive(False)
    assert all(s.GetPrimAtPath('/World/'+x) for x in ['Waterfall/Stone0Contact','Flex/BlackGlassContact','FieldNear/joint'])
    phy=Ph.Scene.Define(s,'/World/physics')
    phy.CreateGravityDirectionAttr((0.,0.,-1.))
    phy.CreateGravityMagnitudeAttr(9.81)
    for i,name in enumerate(paths):
        # Rigid vessel base. The cavity and interior are boundaries for the material solver.
        x=U.Xform.Define(s,name)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float,places[i])))
        rb=x.GetPrim()
        Ph.RigidBodyAPI.Apply(rb)
        mass=Ph.MassAPI.Apply(rb)
        mass.CreateMassAttr(float(tare[i]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,.004))
        foot=U.Cube.Define(s,name+'/foot')
        foot.CreateSizeAttr(1.)
        foot.AddTranslateOp().Set((0,0,.003))
        width=.133 if i==0 else .082
        foot.AddScaleOp().Set((width,width,.006))
        foot.CreateVisibilityAttr('invisible')
        Ph.CollisionAPI.Apply(foot.GetPrim())
    cam=U.Camera.Define(s,'/World/SoupCamera')
    cam.CreateClippingRangeAttr((.012,40.))
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateVerticalApertureAttr(20.25)
    cam.AddTransformOp()
    s.GetRootLayer().Save()
    return path

class Skin:
    def __init__(self,s):
        self.s=s
        self.mesh={}
        self.cam=U.Camera.Get(s,'/World/SoupCamera')
        self.tm=self.cam.GetPrim().GetAttribute('xformOp:transform')
        for name,rough,metallic in [('steel',.255,.87),('china',.214,.03),('film',.122,0),('wood',.54,0),('element',.49,.57),
                    ('dough',.62,0),('rind',.54,0),('curd',.445,0),('molten',.198,0),('soft',.173,0),('layer',.292,0),('matte',.59,.06)]:
            mat=S.Material.Define(s,'/World/SoupMaterials/'+name)
            reader=S.Shader.Define(s,mat.GetPath().AppendChild('reader'))
            reader.CreateIdAttr('UsdPrimvarReader_float3')
            reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
            reader.CreateOutput('result',Sdf.ValueTypeNames.Float3)
            sh=S.Shader.Define(s,mat.GetPath().AppendChild('surface'))
            sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
            sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
            if name in ('soft','layer'):
                sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.67 if name=='soft' else .87)
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.38)
            if name=='molten':
                gloss=S.Shader.Define(s,mat.GetPath().AppendChild('roughness'))
                gloss.CreateIdAttr('UsdPrimvarReader_float')
                gloss.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('curdRoughness')
                gloss.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(rough)
                gloss.CreateOutput('result',Sdf.ValueTypeNames.Float)
                sh.GetInput('roughness').ConnectToSource(gloss.ConnectableAPI(),'result')
                sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.23)
                sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.15)
            if name=='element':self.emissive=sh.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            mesh=U.Mesh.Define(s,'/World/Soup/'+name)
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateSubdivisionSchemeAttr('none')
            S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            col=mesh.CreateDisplayColorPrimvar(U.Tokens.vertex)
            if name=='molten':
                self.rough=U.PrimvarsAPI(mesh).CreatePrimvar('curdRoughness',Sdf.ValueTypeNames.FloatArray,U.Tokens.vertex)
                mesh.SetNormalsInterpolation(U.Tokens.vertex)
            mesh.CreateVisibilityAttr('invisible')
            self.mesh[name]=mesh,col
        self.last={}
        from .sensor import native_arrays
        self.lib=native_arrays()
        self.visible=set()
        self.previous={}
        self.camera_pose=None
        self.glow=None
    def buffers(self,row,pv,pc,faces):
        # Prepare ordinary arrays off thread. USD reads and writes are made
        # only by the main thread inside the current exposure.
        key,v,f,c,t,i,rough=row
        v,f=np.ascontiguousarray(v),np.ascontiguousarray(f)
        moved=pv is None or not np.array_equal(v,pv)
        topology=f is not faces and (faces is None or not np.array_equal(f,faces))
        bounds=normals=color=None
        if moved:
            bounds=np.empty((2,3),'f')
            self.lib.extent_native(len(v),v.ctypes.data,bounds.ctypes.data)
        if pc is None or not np.array_equal(c,pc):
            color=np.ascontiguousarray(c.clip(.001,1))
        if rough is not None and (moved or topology):
            normals=np.zeros_like(v)
            self.lib.normals_native(len(v),len(f),v.ctypes.data,f.ctypes.data,normals.ctypes.data)
        # Vt buffers have their own storage. No scene operation runs here.
        vec=Vt.Vec3fArray.FromNumpy
        return (key,v,f,c,None if rough is None else Vt.FloatArray.FromNumpy(rough),
                None if bounds is None else (vec(v),vec(bounds)),
                None if normals is None else vec(normals),
                None if color is None else vec(color),
                None if not topology else (Vt.IntArray.FromNumpy(np.full(len(f),3,'i')),
                                            Vt.IntArray.FromNumpy(f.ravel())))
    def prepare(self,row):
        key=row[0]
        return self.buffers(row,*self.previous.get(key,(None,None)),self.last.get(key))
    def set(self,g,pose,coil,ready=None):
        from .surfaces import _workers
        if ready is None:
            jobs=[_workers.submit(self.prepare,row) for row in g]
            ready={r[0]:r for r in (job.result() for job in jobs)}
        eye,right,up,fw,K,_=pose
        if self.camera_pose is None or not np.array_equal(self.camera_pose,pose[-1]):
            transform=Gf.Matrix4d(1.)
            for j,v in enumerate((right,up,-fw,eye)):
                transform.SetRow(j,Gf.Vec4d(*map(float,v),float(j==3)))
            self.tm.Set(transform)
            self.cam.GetFocalLengthAttr().Set(float(K[0,0]*36/1152))
            self.camera_pose=pose[-1]
        glow=clip((coil-410)/315)
        if glow!=self.glow:
            self.emissive.Set((glow*4,glow*.43,glow*.029))
            self.glow=glow
        shown=set()
        with Sdf.ChangeBlock():
            for row in g:
                key,v,f,c,rough,bounds,normals,color,topology=ready[row[0]]
                mesh,col=self.mesh[key]
                shown.add(key)
                if key not in self.visible:mesh.GetVisibilityAttr().Set('inherited')
                if bounds is not None:
                    mesh.GetPointsAttr().Set(bounds[0])
                    mesh.GetExtentAttr().Set(bounds[1])
                if topology is not None:
                    mesh.GetFaceVertexCountsAttr().Set(topology[0])
                    mesh.GetFaceVertexIndicesAttr().Set(topology[1])
                self.last[key]=f
                if color is not None:col.Set(color)
                self.previous[key]=v,c
                if rough is not None:
                    self.rough.Set(rough)
                    if normals is not None:mesh.GetNormalsAttr().Set(normals)
            for key in self.visible-shown:self.mesh[key][0].GetVisibilityAttr().Set('invisible')
        self.visible=shown

class Scales:
    def __init__(self,s):
        from pxr import PhysxSchema as PS,UsdUtils
        import omni.physx,omni.physics.tensors as tensors
        phy=PS.PhysxSceneAPI.Apply(s.GetPrimAtPath('/World/physics'))
        phy.CreateEnableGPUDynamicsAttr(False)
        phy.CreateBroadphaseTypeAttr('MBP')
        phy.CreateSolverTypeAttr('TGS')
        for name in paths:
            b=s.GetPrimAtPath(name)
            PS.PhysxContactReportAPI.Apply(b).CreateThresholdAttr(0.)
            body=PS.PhysxRigidBodyAPI.Apply(b)
            body.CreateSleepThresholdAttr(0.)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
            col=PS.PhysxCollisionAPI.Apply(s.GetPrimAtPath(name+'/foot'))
            col.CreateContactOffsetAttr(.0003)
            col.CreateRestOffsetAttr(0.)
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.t=0.
        for _ in range(96):self.sub()
        self.view=tensors.create_simulation_view('numpy',self.sid)
        self.globalView=self.view.create_rigid_body_view('/World/*')
        # Allocate and fetch complete arrays first. No sliced-out force buffer.
        self.prime=self.globalView.get_transforms().copy()
        self.globalView.get_velocities()
        self.globalView.get_masses()
        self.all_paths=list(map(str,self.globalView.prim_paths))
        self.ind=A([self.all_paths.index(x) for x in paths],dtype=np.uint32)
        self.f=np.zeros((len(self.prime),3),'f')
        self.cells=[self.view.create_rigid_contact_view(path) for path in paths]
        assert all(cell.sensor_count==1 for cell in self.cells)
        self.p0=self.prime[self.ind,:3].copy()
        assert np.max(abs(self.p0-places))<.003,(self.p0,places)
    def sub(self,dt=H):
        self.sim.simulate(dt,self.t)
        self.sim.fetch_results()
        self.t+=dt
    def tick(self,s,steps=12):
        self.f[self.ind,2]=-s.force
        for _ in range(steps):
            self.globalView.apply_forces(self.f,self.ind,True)
            self.sub(.05/steps)
        all_poses=self.globalView.get_transforms()
        poses=all_poses[self.ind].copy()
        s.base[:]=poses[:,:3]
        reaction=A([float(v.get_net_contact_forces(.05/steps).reshape(-1,3)[0,2]) for v in self.cells])
        assert np.max(abs(s.base-self.p0))<.003,('support drift',s.base,self.p0)
        return dict(support_steps=steps,physx_N=reaction,expected_N=tare*G+s.force,physx_pose=poses)
