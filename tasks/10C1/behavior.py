"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,set):return sorted(plain(v) for v in obj)
    if isinstance(obj,(tuple,list,np.ndarray)):return [plain(v) for v in obj]
    if isinstance(obj,np.generic):obj=obj.item()
    if isinstance(obj,float) and not math.isfinite(obj):raise ValueError('nonfinite sensor value')
    return obj

class Base:
    spatial_paths=()
    substeps=1
    def __init__(self,h):
        self.host=h
        if (h.task,h.station["revision"])!=(TASK,REVISION):
            raise ValueError("Incorrect physical model")
        self.source=h.payload
        self.root=h.root.parent
        directory=self.source/'task'
        self.module='_behavior_'+h.task
        if self.module not in sys.modules:
            if (directory/'__init__.py').is_file():
                spec=importlib.util.spec_from_file_location(self.module,directory/'__init__.py',submodule_search_locations=[str(directory)])
                package=importlib.util.module_from_spec(spec)
                sys.modules[self.module]=package
                spec.loader.exec_module(package)
            else:
                import types
                package=types.ModuleType(self.module)
                package.__path__=[str(directory)]
                sys.modules[self.module]=package
        if Path(sys.modules[self.module].__path__[0])!=directory:raise RuntimeError('mixed task modules')
        self.tick=0
        self.display=-1
        self.rows=[]
        self.pending=False
        self.packet=self.pcm=self.meter=None
    def native(self,name):
        return importlib.import_module(self.module+'.'+name)
    def dynamic(self,paths):
        self.tracked=set()
        for path in paths:
            body=P.RigidBodyAPI.Get(self.host.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing movable body '+path)
            self.tracked.add(path.rsplit('/',1)[1])
    def probe_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.probe)
        if not tr['ret_val']:raise RuntimeError(self.probe)
        return [float(tr['position'][i]) for i in range(3)]+[float(tr['rotation'][i]) for i in range(4)]
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def loads(self):
        out={}
        for pair,(impulse,point) in self.host.hits.items():
            if impulse<=0 or not any(k.startswith('robot_') for k in pair):continue
            for k in pair:
                if k in self.tracked:out[k]=out.get(k,0.)+20*float(impulse)
        return out
    def snapshot(self,values,**extras):
        loads=self.loads()
        self.packet=plain(dict(tick=self.tick,values=values,robot_force_N=sum(loads.values()),robot_loads_N=loads,
                               ears_m=self.ears(),substeps=len(self.rows),**extras))
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.tick!=self.host.tick:raise RuntimeError('incomplete interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no sound interval')
        return self.pcm
    def durations(self):yield from (1/(20*self.steps_per_tick),)*self.steps_per_tick
    def before(self,dt):
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected physics call')
        self.pre(dt)
        self.pending=True
    def after(self,dt):
        if not self.pending:raise RuntimeError('missing solve')
        self.rows.append(self.post(dt))
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=self.steps_per_tick:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.commit()
        self.rows.clear()
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.paint()
            self.display=self.tick
    def close(self):
        if self.meter is not None:
            for key in ('subscription','joint_subscription','sub'):
                if hasattr(self.meter,key):setattr(self.meter,key,None)
        self.meter=None

TASK='10C1'
REVISION='soup105'
class Adapter(Base):
    """Feed the actual four independent PhysX slices to one 50 ms Batch.integrate."""
    steps_per_tick=12
    probe='/World/BurnerCtrl1'
    spatial_paths=('/World/Reset_10C1/Group000_satin',)
    def install(self):
        src=self.source/'task';sys.path.insert(0,str(src))
        import process,sound
        if Path(process.__file__).parent!=src:raise RuntimeError('foreign Batch')
        self.proc=process
        self.state=b=process.Batch(verify=False)
        self.sound=sound.Sound()
        self.paths=['/World/Loaf'+str(i) for i in range(4)]
        for path in self.paths:
            p=self.host.stage.GetPrimAtPath(path)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        config=json.loads((self.host.room/'interaction.json').read_text())['burners']
        i,cell=min(enumerate(config),key=lambda z:np.linalg.norm(np.array(z[1]['center'])-process.P))
        if i!=1 or np.linalg.norm(np.array(cell['center'])-process.P)>.01:raise ValueError('unregistered soup pan')
        self.watts=cell['watts']
        self.fire=self.host.stage.GetPrimAtPath(cell['visual']).GetAttribute('visibility')
        self.valve='BurnerCtrl'+str(i)
        path='/World/'+self.valve
        valve=self.host.stage.GetPrimAtPath(path)
        P.RigidBodyAPI(valve).CreateKinematicEnabledAttr(False)
        X.PhysxContactReportAPI.Apply(valve).CreateThresholdAttr(0.)
        joint=P.RevoluteJoint.Get(self.host.stage,path+'/joint')
        joint.CreateJointEnabledAttr(True)
        self.stop=-math.radians(float(joint.GetLowerLimitAttr().Get()))
        if self.stop<=0 or joint.GetAxisAttr().Get()!='Z':raise ValueError('unverified valve geometry')
        self.dynamic(self.paths+[path])
        self.angle=0.
        self.reheated=0.
        # Resolve the original pan and handle vertices against the selected
        # shared satin mesh. Keep other instruments' reset temperatures intact.
        from scipy.spatial import cKDTree
        import surfaces
        pan=surfaces.Scene()
        pan.pan(b)
        prim=self.host.stage.GetPrimAtPath(self.spatial_paths[0])
        points=np.array(prim.GetAttribute('points').Get())
        self.static_K=np.array(prim.GetAttribute('primvars:sourceTemperature').Get(),float)+273.15
        self.kdtree=cKDTree(points)
        verts=np.concatenate([q[0] for q in pan.bins['satin']])
        dist,idx=self.kdtree.query(verts)
        if max(dist)>2.e-6 or len(points)!=len(self.static_K):raise ValueError('satin geometry')
        self.thermo=np.zeros(len(points),np.uint8)
        self.thermo[idx]=1
        for sl in pan.handle_slices:self.thermo[idx[sl]]=2
        b.bexternal=self.solve_slices
        self.counts=np.zeros(3,dtype=np.int64)
        # Original surfaces.py defines both loaf meshes as ambient crumb (id 70+j and 80+j).
        import re
        definitions=re.findall(r"(?:70|80)\+j,([\d.]+),'crumb'",(src/'surfaces.py').read_text())
        if len(definitions)!=2 or definitions[0]!=definitions[1]:raise ValueError('check crumb surface definitions')
        self.crumb_K=273.15+float(definitions[0])
    def start(self):
        import omni.physics.tensors as tensor
        self.world=tensor.create_simulation_view('numpy',self.host.sid)
        self.body=self.world.create_rigid_body_view('/World/Loaf*')
        self.order=np.array([self.paths.index(str(p)) for p in self.body.prim_paths])
        assert sorted(self.order)==list(range(4))
        self.read()
        if np.max(abs(self.state.bpos-self.proc.bstart))>1e-5:raise ValueError('loaf reset')
        self.observe()
    def read(self):
        b=self.state
        x=self.body.get_transforms()
        b.bpos[self.order]=x[:,:3];b.bquat[self.order]=x[:,3:7]
        b.bvel[self.order]=self.body.get_velocities()[:,:3]
    def solve_slices(self,b):
        h=self.host
        if b.bgoal is not None or b.bforce.any():raise ValueError('unexpected bread target')
        for _ in range(12):
            h.sim.simulate(1/240,h.t);h.sim.fetch_results();h.t+=1/240
            self.read()
            self.rows.append(b.bpos.copy())
    def durations(self):
        b=self.state
        if b.active or b.jet or b.pan.any() or b.bed.present.any():raise ValueError('unbound ingredient delivery')
        R=self.host.read(self.valve)[1]
        self.angle=-math.atan2(R[1,0],R[0,0])
        # Native continuous-flow control, measured clockwise opening.
        b.power=self.watts*min(1.,self.angle/self.stop) if self.angle>math.radians(.001) else 0.
        b.limit=132. if b.power else 21.
        before=b.heat
        b.audio[:]=0.
        b.integrate(1)
        if b.bladeJ>0 and b.pan.sum()>0:self.reheated+=b.heat-before
        self.counts+=[b.power>0 and np.min(b.gpresent[9:])>.99 and not b.pan[8],
                      b.power>0 and b.pan[0]>0 and not b.pan[4] and b.lid,
                      b.power>0 and b.pan[4]>0 and b.boil>.25 and b.lid and not b.bladeJ]
        b.tick+=1
        return ()
    def commit(self):
        b=self.state
        b.audio[0]+=sum(self.loads().values())
        self.pcm=self.sound.sample(b)
        self.observe()
    def observe(self):
        b=self.state;m=self.proc
        if abs(b.t-b.tick/20)>1.e-7 or abs(b.balance()).max()>1.e-6:raise ValueError('balance')
        lots={}
        for j,(key,spec) in enumerate(m.lots.items()):
            qty=spec['issued'];used=qty*(1-b.reserve[j]/m.mass[j])
            if j==6:used=np.sum(b.portion[:,6]>0)
            lots[key.replace('_',' ')]=dict(unit=spec['unit'],issued=qty,used=used,remaining=qty-used)
        soup=b.portion.sum(1)-b.portion[:,6]-b.portion[:,5]
        hot=np.where(b.T>60,soup,0.)
        bread=(np.linalg.norm(b.bpos-m.bdest,axis=1)<.022)&(abs(b.bpos[:,2]-m.Z-.011)<1.e-6)
        served=['bowl%d/bread%d'%(j,j) for j in range(4) if bread[j] and soup[j]>0 and not b.jet and not b.inflight and b.cup.sum()<=1.e-6]
        peeled=b.skins[:len(m.tom)]
        cuts=b.cuts[:len(m.tom),:2].min(1)>.999
        # Empty powered intervals are not cooking. Remaining instruments need
        # an actual inlet event. Heating the empty pan cannot count as puree reheat.
        if b.t>0 and (b.bladeJ or b.hits or b.stirwork or b.film[0].size or any(len(f) for f in b.film)):
            raise RuntimeError('unbound cooking instruments')
        values=dict(cored_tomatoes=np.sum(peeled>0),blended_soup_ml=b.pan.sum()*int(b.bladeJ>0 and max(b.chunk)<.9),
            tomato_wash_ml=b.rinsed.sum(),quartered_tomato_g=(m.tom-peeled)[cuts].sum(),removed_core_g=peeled.sum(),
            diced_vegetables_g=b.bed.delivered[1:4].sum() if b.front.min()>.999 else 0.,
            puree_g=b.pan[8],immersion_blade_J=b.bladeJ,soften_s=self.counts[0]/20,covered_stew_s=self.counts[1]/20,stock_cook_s=self.counts[2]/20,
            soften_stirs=b.stirs,stock_stirs=b.stirs,stock_pour_stir_J=b.stirwork,hot_stock_ml=b.pan[4],
            bay_in_blender_g=b.bay_in_blade,puree_reheat_J=self.reheated,min_hot_soup_g=hot.min(),min_cream_g=b.portion[:,5].min(),
            bread_slices=bread.sum(),bay_on_plate_g=b.portion[:,10].sum(),hot_bowls=np.sum(hot>0),cream_swirls=sum(len(f)>0 for f in b.film))
        self.snapshot(values,lots=lots,served_ids=served,assist_N=sum(self.loads().values())+np.linalg.norm(b.bforce),
            min_support_N=min(min(soup),min(m.bread*bread))*.00981,max_speed_m_s=max(np.linalg.norm(b.bvel,axis=1).max(),np.linalg.norm(b.cream_v,axis=1).max()),
            slice_centres_m=b.bpos,slice_velocity_m_s=b.bvel,slice_q=b.bquat,slice_drives_N=b.bforce,
            power_W=b.power,input_J=b.heat,angle_deg=math.degrees(self.angle),soup_C=b.bulk,bowl_C=b.T,hotplate_C=b.hotplate,material_s=b.t,remaining_g=b.reserve)
    def paint(self):
        self.fire.Set('inherited' if self.state.power>0 else 'invisible')
        # The four Loaf prims are invisible collision proxies. Move each island in the
        # original crust and crumb mesh by its measured rigid transform. Preserve
        # points, topology, individual profile, colors and inherited USD bindings.
        from pxr import UsdGeom,Vt
        from scipy.spatial.transform import Rotation
        if not hasattr(self,'crumb_mesh'):
            self.crumb_path='/World/Reset_10C1/Group007_crumb'
            self.crumb_mesh=UsdGeom.Mesh.Get(self.host.stage,self.crumb_path)
            if not self.crumb_mesh:raise ValueError('missing crumb surface')
            initial=np.asarray(self.crumb_mesh.GetPointsAttr().Get()).astype(float)
            index=np.asarray(self.crumb_mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
            centers=np.asarray(self.proc.bstart,float)
            vertex=np.linalg.norm(initial[:,None]-centers[None],axis=2).argmin(axis=1)
            initial_temperature=np.asarray(self.crumb_mesh.GetPrim().GetAttribute('primvars:sourceTemperature').Get())
            if initial_temperature.shape!=(len(initial),) or not np.all(initial_temperature==self.crumb_K-273.15):raise ValueError('crumb source mismatch')
            if list(np.bincount(vertex))!=[15229]*4 or np.any(np.ptp(vertex[index],axis=1)):raise ValueError('not exactly four separate slices')
            self.indices=[np.flatnonzero(vertex==j)for j in range(4)]
            self.local=[initial[x]-centers[j]for j,x in enumerate(self.indices)]
            self.vertices=np.empty_like(initial,dtype=np.float32)
            self.last_bread=None
        b=self.state
        if self.last_bread is not None and np.array_equal(self.last_bread[0],b.bpos) and np.array_equal(self.last_bread[1],b.bquat):return
        rot=Rotation.from_quat(b.bquat).as_matrix()
        for j,x in enumerate(self.indices):
            self.vertices[x]=self.local[j]@rot[j].T+b.bpos[j]
        self.crumb_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self.vertices))
        self.last_bread=(b.bpos.copy(),b.bquat.copy())
    def surface(self):
        return {'/World/Reset_10C1/Group007_crumb':self.crumb_K,self.spatial_paths[0]:self.state.hotplate+273.15}
    def surface_at(self,ref,xyz):
        if ref!=self.spatial_paths[0]:raise KeyError(ref)
        _,i=self.kdtree.query(xyz)
        plate=self.state.hotplate
        return np.where(self.thermo[i]==1,plate+273.15,
                        np.where(self.thermo[i]==2,.77*plate+5+273.15,self.static_K[i]))
