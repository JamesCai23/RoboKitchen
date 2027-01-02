from .kitchen import *
from .form import tools,exposed,liquid
from .surface_cpu import same_points,front_hits
from pxr import Usd,UsdGeom as G,UsdPhysics as U,Sdf,Gf,Vt,UsdShade as M
from scipy.spatial import cKDTree
stations=['pan']+['bowl%d'%i for i in range(4)]
origins=np.vstack([P,B])
dry_kg=A([1.03,.28,.28,.28,.28])
# Use an upright body basis turned pi about Z for the pitch guides. For
# Y motion this keeps the published quaternion's real component at zero.
# Near +1/-1 even a Quatd widened from PhysX float can lose the whole
# angle in USD's axis-angle conversion. The inverse is fixed on every
# shape at construction. No per-step pose writes or changes to world axes.
TIP_FRAME=Gf.Quatd(0.,0.,0.,1.).GetNormalized()
TIP_LOCAL=TIP_FRAME.GetConjugate()
def actor(k):return '/World/RK_'+k
def vec(a):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype='f').reshape(-1))
def ints(a):return Vt.IntArray.FromNumpy(np.ascontiguousarray(a,dtype='i').reshape(-1))
def drive_shape(stage,path,pos,dims,physx=None,tip=False):
    cu=G.Cube.Define(stage,path)
    cu.CreateSizeAttr(1.)
    cu.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    if tip:
        # The shoe centre is on Z, invariant under the body basis.
        assert pos[0]==pos[1]==0.
        cu.AddOrientOp(G.XformOp.PrecisionDouble).Set(TIP_LOCAL)
    cu.AddScaleOp().Set(Gf.Vec3f(*map(float,dims)))
    cu.MakeInvisible()
    U.CollisionAPI.Apply(cu.GetPrim())
    if physx:
        x=physx.PhysxCollisionAPI.Apply(cu.GetPrim())
        x.CreateContactOffsetAttr(.0003)
        x.CreateRestOffsetAttr(0.)
    return cu
class Scene:
    def __init__(self,stage,s,physx=None):
        self.stage=stage
        self.mats={}
        self.mesh={}
        self.attrs={}
        self.last_inputs={}
        self.extents={}
        self.reverse_faces={}
        self.specs={}
        self.edits=[]
        self.layer=stage.GetEditTarget().GetLayer()
        self.flames=[(stage.GetPrimAtPath('/World/flame'+str(i)).GetAttribute('visibility'),None)
                     for i in range(4)]
        self.trees={}
        self.rays={}
        self.coverage={}
        self.curr={}
        self.fixed={}
        self.poses={}
        self.crust_weights={}
        self.visible=set()
        self.moving=set()
        self.dynamic=False
        self.removed=[]
        # Park unrelated scene clutter. Static appliance and countertop colliders stay in place.
        for k in ['frypan','prepBoard','turner','chefKnife','wipe','bowl2']:
            stage.GetPrimAtPath('/World/'+k).SetActive(False)
            self.removed.append(k)
        for p in list(stage.Traverse()):
            if p.IsA(U.Joint):p.SetActive(False)
            elif p.HasAPI(U.RigidBodyAPI):
                U.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        # Keep contact generation local on both sides of the shoe. The table
        # collision planes are at z=.910, the range support at z=.945.
        for path in ['cabinetry/p376','cabinetry/p101']+['range/p%d'%n for n in (1386,1393,1400,1407)]:
            plane=stage.GetPrimAtPath('/World/'+path)
            if physx:
                collision=physx.PhysxCollisionAPI.Apply(plane)
                collision.CreateContactOffsetAttr(.0003)
                collision.CreateRestOffsetAttr(0.)
        scene=U.Scene.Define(stage,'/World/physics')
        scene.CreateGravityDirectionAttr((0,0,-1))
        scene.CreateGravityMagnitudeAttr(9.81)
        if physx:
            ps=physx.PhysxSceneAPI.Apply(scene.GetPrim())
            ps.CreateEnableGPUDynamicsAttr(False)
            ps.CreateBroadphaseTypeAttr('MBP')
            ps.CreateSolverTypeAttr('TGS')
            ps.CreateTimeStepsPerSecondAttr(240)
        for i,k in enumerate(keys+stations):
            fixed=i>=len(keys)
            j=i-len(keys)
            start=origins[j] if fixed else home[i]
            path=actor(k)
            body=G.Xform.Define(stage,path)
            body.AddTranslateOp().Set(Gf.Vec3d(*map(float,start)))
            body.AddOrientOp(G.XformOp.PrecisionDouble).Set(TIP_FRAME if k in tips else Gf.Quatd(1.))
            p=body.GetPrim()
            U.RigidBodyAPI.Apply(p).CreateRigidBodyEnabledAttr(True)
            ma=U.MassAPI.Apply(p)
            ma.CreateMassAttr(float(dry_kg[j] if fixed else tare[i,0]))
            ma.CreateCenterOfMassAttr((0.,0.,0.))
            ma.CreateDiagonalInertiaAttr((float(.006 if fixed else inertia[i]),)*3)
            if physx:
                ph=physx.PhysxRigidBodyAPI.Apply(p)
                ph.CreateLockedRotAxisAttr(5 if k in tips else 7)
                if fixed:ph.CreateLockedPosAxisAttr(3)
                ph.CreateAngularDampingAttr(0.)
                ph.CreateLinearDampingAttr(0.)
                ph.CreateSleepThresholdAttr(0.)
                ph.CreateSolverPositionIterationCountAttr(8)
                ph.CreateSolverVelocityIterationCountAttr(3)
            if fixed:
                if j:
                    drive_shape(stage,path+'/foot',(0,0,-.006),(.075,.075,.012),physx)
                    drive_shape(stage,'/World/pad%d'%j,start-[0,0,.0145],(.116,.116,.005),physx)
                else:
                    drive_shape(stage,path+'/base',(0,0,-.0035),(.172,.167,.007),physx)
                continue
            rad=.014 if i<14 else .036
            drive_shape(stage,path+'/shoe',(0,0,.006),(2*rad,rad*1.45,.012),physx,k in tips)
        # Supports under the stock kettle, reserve bowl, warming plate, and four bread boards.
        for i in (5,9):
            drive_shape(stage,'/World/plinth'+str(i),home[i]-[0,0,.004],(.061,.062,.008),physx)
        drive_shape(stage,'/World/iron',[-.601,-.795,.9535],[.266,.700,.017],physx)
        for i,b in enumerate(board):drive_shape(stage,'/World/breadboard'+str(i),b-[0,0,.0065],[.236,.13,.013],physx)
        G.Xform.Define(stage,'/World/Food')
        G.Scope.Define(stage,'/World/SoupLooks')
        self.s=s
        tools(self.put)
        self.dynamic=True
        self.update(s)
    def material(self,typ):
        if typ in self.mats:return self.mats[typ]
        stage=self.stage
        path='/World/SoupLooks/'+typ
        mat=M.Material.Define(stage,path)
        sh=M.Shader.Define(stage,path+'/pbr')
        sh.CreateIdAttr('UsdPreviewSurface')
        reader=M.Shader.Define(stage,path+'/read')
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
        reader.CreateInput('fallback',Sdf.ValueTypeNames.Float3).Set((.54,.35,.21))
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.CreateOutput('result',Sdf.ValueTypeNames.Float3))
        for key,val in [('metallic',.81 if typ=='metal' else 0.),('roughness',dict(metal=.26,ceramic=.25,wet=.205,film=.105,dry=.62,satin=.37)[typ])]:
            sh.CreateInput(key,Sdf.ValueTypeNames.Float).Set(val)
        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',Sdf.ValueTypeNames.Token))
        self.mats[typ]=mat
        return mat
    def put(self,name,shape,c,mat='ceramic',k=None,temp=21):
        if not self.dynamic and not k:
            if name=='pot' or name.startswith(('handle','rivet')):k='pan'
            if name.startswith(('bowl','line')):k='bowl'+name[-1]
            if k in stations:shape=(shape[0]-origins[stations.index(k)],shape[1])
        path=(actor(k) if k else '/World/Food')+'/'+name
        v,face=shape
        if not len(v):return
        # Reverse top grids, formed in increasing radius. Lathed bowls already wind outward.
        if (name=='surface' or name.startswith(('soup','crumb','swirl')) or name.endswith(('Lot','Bulk')) and len(v) in (19*60,28*72)):
            pair=self.reverse_faces.get(path)
            if pair is None or pair[0] is not face:
                pair=self.reverse_faces[path]=(face,face[:,::-1])
            face=pair[1]
        if path not in self.mesh:
            mesh=G.Mesh.Define(self.stage,path)
            if k in tips:mesh.AddOrientOp(G.XformOp.PrecisionDouble).Set(TIP_LOCAL)
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(True)
            pv=mesh.CreateDisplayColorPrimvar(G.Tokens.vertex)
            self.mesh[path]=[mesh,pv,None,None]
            self.attrs[path]=[mesh.CreateFaceVertexCountsAttr(),mesh.CreateFaceVertexIndicesAttr(),
                              mesh.CreatePointsAttr(),mesh.CreateExtentAttr(),None,None]
        mesh,pv,previous,old=self.mesh[path]
        if path not in self.visible:
            mesh.CreateVisibilityAttr().Set(G.Tokens.inherited)
            self.visible.add(path)
        if previous!=mat:
            M.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.material(mat))
            self.mesh[path][2]=mat
        counts,indices,points,extent,last_v,last_c=self.attrs[path]
        specs=self.specs.get(path)
        def assign(index,value):
            if specs is None:
                (counts,indices,points,extent,pv)[index].Set(value)
            else:
                self.edits.append((specs[index],value))
        if old is not face and (old is None or not np.array_equal(old,face)):
            if old is None or len(old)!=len(face):
                assign(0,ints(np.full(len(face),4,dtype='i')))
            assign(1,ints(face))
            self.mesh[path][3]=face
        # Suppress only writes that would set an identical float32 USD
        # attribute. Heat always uses the new double precision state.
        # Form emits immutable arrays. Keep strong references only for the
        # reusable inputs. A constant colour also depends on vertex count.
        old_v,old_c,n=self.last_inputs.get(path,(None,None,0))
        if v is not old_v and not (len(v)>=2048 and same_points(v,last_v)):
            vv=np.ascontiguousarray(v,dtype='f')
            if last_v is None or not np.array_equal(vv,last_v):
                assign(2,Vt.Vec3fArray.FromNumpy(vv.reshape(-1)))
                bounds=tuple((a.min(),a.max()) for a in vv.T)
                if bounds!=self.extents.get(path):
                    assign(3,vec(np.asarray(bounds).T))
                    self.extents[path]=bounds
                self.attrs[path][4]=vv
        if c is not old_c or len(v)!=n:
            cc=np.asarray(c,dtype='f')
            if len(v)!=n or last_c is None or not np.array_equal(cc,last_c):
                assign(4,vec(cc if cc.shape==v.shape else np.broadcast_to(cc,v.shape)))
                self.attrs[path][5]=cc
        self.last_inputs[path]=(v,c,len(v))
        if self.dynamic:
            if specs is None:
                # Cache only specs authored in the live session. Prim and
                # material creation stay on the high-level USD path.
                attrs=counts,indices,points,extent,pv.GetAttr()
                entries=tuple(self.layer.GetAttributeAtPath(a.GetPath()) for a in attrs)
                if all(entries):self.specs[path]=entries
            self.curr[path]=(v,temp)
            self.moving.add(path)
        else:
            self.fixed[path]=(k,v,temp)
            if k and k.startswith('naan'):
                self.crust_weights[path]=np.clip(abs(v[:,2]-.008)/.007,0,1)
    def world(self,path,v,pos,pitch=None):
        # Local tool vertices are immutable. Old snapshots can hold the
        # previous world array while a changed pose creates a new one.
        key=(*pos,pitch)
        item=self.poses.get(path)
        if item is None or item[0]!=key:
            points=v+pos if pitch is None else rotate(v,pitch)+pos
            self.poses[path]=key,points
            return points
        return item[1]
    def update(self,s):
        self.curr={}
        self.s=s
        for path,(k,v,temp) in self.fixed.items():
            if k in stations:
                j=stations.index(k)
                pos=s.rig.native.station_xyz[j] if s.rig.native else origins[j]
                if j:temp=s.cup[j-1]
                elif path.endswith('/pot'):
                    # Retain the exact scalar inputs to the wall gradient at
                    # publication. The writer evaluates it at the front hit.
                    temp=(float(pos[2]),float(s.pan))
                else:temp=21+.38*(s.pan-21)
                self.curr[path]=(self.world(path,v,pos),temp)
            elif k:
                pos=s.rig.pos(k)
                if k.startswith('naan'):
                    i=int(k[-1])
                    temp=s.br[i]+(s.crust[i]-s.br[i])*self.crust_weights[path]
                elif k in ('blender','paddle','scoop'):
                    inpot=np.linalg.norm(pos[:2]-P[:2])<R
                    temp=np.where((v[:,2]+pos[2]<P[2]+max(.003,s.depth()))&inpot,(s.pan if k=='scoop' else s.bulk),21.)
                else:temp=21.+.81*(s.T(k)-21.)
                self.curr[path]=(self.world(path,v,pos,s.rig.pitch[keys.index(k)]),temp)
            else:
                if path.endswith('/pot'):temp=s.pan-(s.pan-21.)*.17*np.maximum(v[:,2]-P[2],0)/.13
                elif '/bowl' in path:temp=s.cup[int(path[-1])]
                elif '/handle' in path or '/rivet' in path:temp=21+.38*(s.pan-21)
                elif path.endswith('/griddle'):temp=max(21,s.crust.mean())
                self.curr[path]=(v,temp)
        exposed(self.put,s)
        liquid(self.put,s)
        # Coalesce changed array defaults into one USD notice. Only Sdf
        # operations are legal within this block. Publish before PhysX sync.
        if self.edits:
            with Sdf.ChangeBlock():
                for spec,value in self.edits:spec.default=value
            self.edits.clear()
        for path in self.moving-self.curr.keys():
            if path in self.visible:
                self.mesh[path][0].CreateVisibilityAttr().Set(G.Tokens.invisible)
                self.visible.remove(path)
        for i,on in enumerate([s.stockheat,s.burn,s.warm,s.warm]):
            attr,previous=self.flames[i]
            if bool(on)!=previous:
                attr.Set('inherited' if on else 'invisible')
                self.flames[i]=(attr,bool(on))
    def snapshot(self):
        # Immutable world points can be shared across exposures. Only
        # mutable bowl grids are copied for the asynchronous thermal pass.
        import copy
        bowls=[]
        for f in self.s.skins:
            clone=copy.copy(f)
            clone.cell_g=f.cell_g.copy()
            clone.T=f.T.copy()
            bowls.append(clone)
        return self.curr,bowls

    def heat(self,depth,labels,idmap,eye,basis,focal,snapshot=None):
        curr,bowls=snapshot or (self.curr,self.s.skins)
        if depth.shape==(648,1152):
            depth=depth[2::4,2::4]
            idmap=idmap[2::4,2::4]
        z=depth.ravel()
        ids=idmap.ravel()
        out=np.zeros(len(z),'<u2')
        matched={}
        # Group front hits once. No table indexed by max ID because the
        # renderer can use UINT_MAX as a background ID.
        # Intrinsics and axes determine directions only. Depth, ID, visibility
        # and all material fields are evaluated from this exposure.
        key=(focal,basis.tobytes())
        rays=self.rays.get(key)
        if rays is None:
            r,c=np.indices((162,288)).reshape(2,-1)
            rays=np.column_stack(((c*4+2.5-576)/focal,(324-r*4-2.5)/focal,np.ones(len(r))))@basis
            self.rays[key]=rays
        for index,idx in front_hits(z,ids):
            path=labels.get(str(index),labels.get(index,''))
            if not isinstance(path,str) or path not in curr:continue
            v,temp=curr[path]
            err=None
            if path=='/World/RK_pan/pot':
                base,pan=temp
                height=np.maximum(eye[2]+rays[idx,2]*z[idx]-base,0.)
                temp=pan-(pan-21.)*.17*height/.13
            elif not np.isscalar(temp) and np.min(temp)==np.max(temp):
                temp=np.ravel(temp)[0]
            elif not np.isscalar(temp):
                xyz=eye+rays[idx]*z[idx,None]
                if path.startswith('/World/Food/soup'):
                    i=int(path[-1])
                    xy=xyz[:,:2]-B[i,:2]
                    temp=bowls[i].temperature(xy[:,0],xy[:,1])
                else:
                    # Immutable exact vertex positions can reuse the search
                    # tree across thermal updates, including resting naan.
                    tree=self.trees.get(path)
                    if tree is None or (tree.data is not v and not np.array_equal(tree.data,v)):
                        tree=cKDTree(v,balanced_tree=False,compact_nodes=False)
                        self.trees[path]=tree
                    distances,nearest=tree.query(xyz)
                    err=float(np.median(distances))
                    temp=np.asarray(temp)[nearest]
            if np.isscalar(temp) and np.isfinite(temp):
                out[idx]=min(65535,max(1,int(np.rint((temp+273.15)*100))))
                matched[path]=[len(idx),float(temp),float(temp),err]
                continue
            out[idx]=np.clip(np.rint((temp+273.15)*100),1,65535).astype('uint16')
            matched[path]=[len(idx),float(np.min(temp)),float(np.max(temp)),err]
        return out.reshape(depth.shape),matched

def rows(ids):
    # The runtime may permute actors. Slice only proven contiguous blocks.
    start=int(ids[0])
    return slice(start,start+len(ids)) if np.array_equal(ids,np.arange(start,start+len(ids))) else ids

class Native:
    def __init__(self,stage,s):
        import omni.physics.tensors as tensors
        import omni.physx
        from pxr import UsdUtils
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        import carb.settings
        from omni.physxfabric.bindings import _physxFabric as fb
        self.settings=carb.settings.get_settings()
        self.fabric_key=fb.SETTING_FABRIC_ENABLED
        self.eng.set_thread_count(0)
        self.sim.attach_stage(self.sid)
        self.t=0.
        self.sim.simulate(.00001,0.)
        self.sim.fetch_results()
        self.t=.00001
        self.view=tensors.create_simulation_view('numpy',self.sid)
        self.b=self.view.create_rigid_body_view('/World/RK_*')
        # Initialise each backend buffer for the entire scene before deriving the actor map.
        trans=self.b.get_transforms().copy()
        vel=self.b.get_velocities().copy()
        self.mass=self.b.get_masses().copy()
        self.paths=list(self.b.prim_paths)
        self.xforms=[G.Xformable(stage.GetPrimAtPath(p)) for p in self.paths]
        self.tensor_step=getattr(self.view,'step',None)
        self.publish_switch=False
        self.scene_n=self.tensor_n=0
        self.ids=np.asarray([self.paths.index(actor(k)) for k in keys],np.uint32)
        self.stations=np.asarray([self.paths.index(actor(k)) for k in stations],np.uint32)
        self.all_ids=np.r_[self.ids,self.stations]
        if len(np.unique(self.all_ids))!=len(keys)+5:raise RuntimeError('native view mismatch')
        self.tools=rows(self.ids)
        self.bases=rows(self.stations)
        self.mass_rows=rows(self.all_ids)
        self.kg=np.empty(len(self.all_ids),'f')
        self.station_xyz=trans[self.stations,:3].astype(float)
        self.station_v=vel[self.stations,:3].astype(float)
        self.support=np.zeros(5)
        self.zero=np.zeros((len(trans),3),'f')
        self.force=self.zero.copy()
        self.xyz=trans[:,:3].copy()
        if np.max(abs(self.mass[self.ids].reshape(-1,1)-tare))>.0001:raise ValueError('task inertia mismatch')
        s.rig.x=trans[self.ids,:3].astype(float)
        s.rig.v=vel[self.ids,:3].astype(float)
        s.rig.native=self
        self.loads(s,s.load())
        print('PHYSX',len(self.paths),'actors',self.ids,flush=True)
    def loads(self,s,load):
        # Full-view buffer, write just the bodies whose inventory changed.
        kg=self.kg
        kg[:len(keys)]=tare[:,0]+.001*load
        kg[len(keys)]=dry_kg[0]+.001*s.pot.sum()
        kg[len(keys)+1:]=dry_kg[1:]+.001*s.plate.sum(1)
        ids=self.mass_rows
        changed=self.all_ids[self.mass.reshape(-1)[ids]!=kg]
        if changed.size:
            self.mass.reshape(-1)[ids]=kg
            self.b.set_masses(self.mass,changed)
            self.mass[:]=self.b.get_masses()
            if np.max(abs(self.mass.reshape(-1)[ids]-kg))>1e-5:raise ValueError('vessel load')
        self.force[self.bases]=s.last_momentum/.05
        self.force[self.stations[0]]-=s.reaction[10:14].sum(0)
    def observation(self):
        return dict(ids=stations,tare_kg=dry_kg,kg=self.mass.reshape(-1)[self.stations].copy(),
            xyz=self.station_xyz.copy(),support_N=self.support.copy(),v=self.station_v.copy(),
            impulse_load_N=self.force[self.stations].copy())
    def __call__(self,force,twist,dt):
        self.force[self.tools]=force
        self.zero[self.tools,1]=-twist
        self.b.apply_forces_and_torques_at_position(self.force,self.zero,self.xyz,self.all_ids,True)
        # Only the last substep must notify the scene. The intervening
        # tensor steps still use PhysX, including contact and per-step feedback.
        self.remaining-=1
        if self.remaining and self.tensor_step is not None:
            if self.tensor_step(dt) is False:raise RuntimeError('PhysX tensor step failed')
            self.tensor_n+=1
        else:
            self.sim.simulate(dt,self.t)
            self.sim.fetch_results()
            self.scene_n+=1
        self.t+=dt
        tr=self.b.get_transforms()
        self.xyz[:]=tr[:,:3]
        vel=self.b.get_velocities()
        self.station_xyz=self.xyz[self.bases].astype(float)
        nxt=vel[self.bases,:3].astype(float)
        self.support=self.mass.reshape(-1)[self.bases]*(9.81+(nxt[:,2]-self.station_v[:,2])/dt)-self.force[self.bases,2]
        self.station_v=nxt
        # Pitch is the direction of the actual local +Z in world XZ.
        # Right multiplication by TIP_FRAME maps xyzw to (y,-x,w,-z)
        # and leaves both products below invariant, including q -> -q.
        q=tr[self.tools,3:7].astype(float)
        a=np.arctan2(-2*(q[:,1]*q[:,3]+q[:,0]*q[:,2]),1-2*(q[:,1]**2+q[:,0]**2))
        return self.xyz[self.tools].astype(float),vel[self.tools,:3].astype(float),a,-vel[self.tools,4].astype(float)
    def published(self):
        return np.asarray([x.GetLocalTransformation() for x in self.xforms])
    def sync(self):
        # One explicit PhysX publication at observation time. No actor pose
        # is ever authored by the controller. Compare rotations too.
        tr=self.b.get_transforms().copy()
        if not np.array_equal(tr[:,:3],self.xyz):raise RuntimeError('uncontrolled step')
        q=tr[:,3:].astype(float)
        from scipy.spatial.transform import Rotation
        expected=Rotation.from_quat(q).as_matrix().transpose(0,2,1)
        key='/physics/updateToUsd'
        previous=self.settings.get_as_bool(key)
        try:
            for switch in ((True,) if self.publish_switch else (False,True)):
                if switch:self.settings.set_bool(key,True)
                self.eng.update_transformations(False,True,False)
                published=self.published()
                self.error_m=float(np.max(abs(published[:,3,:3]-tr[:,:3])))
                self.error_R=float(np.max(abs(published[:,:3,:3]-expected)))
                if self.error_m<2.e-6 and self.error_R<2.e-5:
                    self.publish_switch=switch
                    break
            else:
                i=int(np.argmax(np.max(abs(published[:,:3,:3]-expected),axis=(1,2))))
                raise RuntimeError(('PhysX publication mismatch',self.error_m,self.error_R,
                    self.paths[i],q[i].tolist(),published[i].tolist(),expected[i].tolist()))
            self.sim.flush_changes()
        finally:
            # A one-off explicit export must not enable USD writes during
            # every subsequent fetch or serialize all later camera requests.
            if self.settings.get_as_bool(key)!=previous:self.settings.set_bool(key,previous)
        self.parallel=not any(self.settings.get_as_bool(key) for key in
            (self.fabric_key,'/physics/updateToUsd','/physics/updateVelocitiesToUsd'))
        return published
    def close(self):
        self.sim.detach_stage()
