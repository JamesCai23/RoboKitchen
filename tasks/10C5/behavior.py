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

TASK='10C5'
REVISION='roll110'
class Adapter(Base):
    """44 native translational actors with the selected solver and passive tool mounts.
    The native 36 translational tissue bodies receive physical ALOHA contacts.
    """
    steps_per_tick=12
    probe='/World/Lot_07_pork_7'
    def install(self):
        from pxr import UsdGeom as G, Gf
        self.m=m=self.native('model')
        self.state=k=self.native('physics').Kitchen()
        k.begin(m.Action('interactive',m.DT))
        self.spec=json.loads((self.source/'amounts.json').read_text())['lots']
        self.paths=[];self.render=[]
        stage=self.host.stage
        for i,key in enumerate(k.names):
            path=f'/World/Lot_{i:02d}_{key}'
            if stage.GetPrimAtPath(path):raise RuntimeError('duplicate actor '+path)
            self.paths.append(path)
            x=G.Xform.Define(stage,path)
            x.AddTranslateOp().Set(Gf.Vec3d(*k.p[i]))
            obj=x.GetPrim()
            P.RigidBodyAPI.Apply(obj).CreateRigidBodyEnabledAttr(True)
            mass=P.MassAPI.Apply(obj)
            mass.CreateMassAttr(float(k.mass[i]));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(float(k.mass[i]*.0007)))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
            rigid=X.PhysxRigidBodyAPI.Apply(obj)
            rigid.CreateSleepThresholdAttr(0.);rigid.CreateLinearDampingAttr(0.)
            if i>=36:rigid.CreateDisableGravityAttr(True)
            if i>=36:continue
            # The native kitchen solves translations. Do not introduce rotations
            # that would not be observed by its layer and winding equations.
            rigid.CreateLockedRotAxisAttr(7)
            X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
            if i<8:
                cap=G.Cube.Define(stage,path+'/sheet')
                cap.CreateSizeAttr(1.)
                cap.AddTranslateOp().Set(Gf.Vec3d(0,m.SHEET_L[i]/2,.5*m.THICK[i]-.012))
                cap.AddScaleOp().Set(Gf.Vec3f(float(m.SHEET_W[i]),float(m.SHEET_L[i]),float(m.THICK[i])))
            elif i<16 or i>=32:
                # Axial lengths, stalk and root diameters come from the same
                # material coordinates as the 8 halves and 4 connected trims.
                j=(i-8)//2 if i<16 else i-32
                cap=G.Cylinder.Define(stage,path+'/stalk')
                cap.CreateRadiusAttr(float(m.RADII[j]))
                cap.CreateAxisAttr('X')
                cap.CreateHeightAttr(float((m.STALKS[j]-.006)/2 if i<16 else .006))
            else:
                cap=G.Cube.Define(stage,path+'/segment')
                cap.CreateSizeAttr(1.)
                # Nominal cells in the continuous 4x4 xylem section.
                cap.AddScaleOp().Set(Gf.Vec3f(.090,.008,.008))
            cap.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(cap.GetPrim())
            X.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(.0001)
            if i>=8:
                # Selected stage already has the correct bind pose. Report
                # measured displacement only, with no reset-pose substitution.
                xf=G.Xformable(stage.GetPrimAtPath('/World/Recipe/'+key))
                if not xf:raise RuntimeError('missing vegetable '+key)
                M=xf.GetLocalTransformation()
                if np.linalg.norm(np.asarray(M.ExtractTranslation())-k.reset[i])>1e-4:
                    raise ValueError(('vegetable frame',key,M.ExtractTranslation(),k.reset[i]))
                self.render.append(xf.AddTranslateOp(opSuffix='measured656'))
                continue
            xf=G.Xformable(stage.GetPrimAtPath('/World/Recipe/'+key+'/loin'))
            self.render.append(xf.AddTranslateOp(opSuffix='solver644'))
        # The uncut interiors already carry k.targets' tissue bonds. Avoid
        # parallel forces between nominal subcells of one intact vegetable.
        for ids in [list(range(16,32))]+[[8+2*j,9+2*j,32+j] for j in range(4)]:
            for pos,i in enumerate(ids[:-1]):
                pairs=P.FilteredPairsAPI.Apply(stage.GetPrimAtPath(self.paths[i]))
                pairs.CreateFilteredPairsRel().SetTargets([self.paths[j] for j in ids[pos+1:]])
        self.dial='BurnerCtrl0'
        knob='/World/'+self.dial
        obj=stage.GetPrimAtPath(knob)
        P.RigidBodyAPI(obj).CreateKinematicEnabledAttr(False)
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        joint=P.RevoluteJoint.Get(stage,knob+'/joint')
        joint.CreateJointEnabledAttr(True)
        drive=P.DriveAPI.Apply(joint.GetPrim(),'angular')
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(math.radians(.03))  # 0.03 N m s/rad in degree-based drive units
        drive.CreateTargetVelocityAttr(0.)
        drive.CreateMaxForceAttr(3.5)
        self.dynamic([*self.paths,knob])
        import types,textwrap,inspect
        # Same −85° full opening as kitchen 10's interaction mapping. The
        # physical dial modulates the existing temperature-dependent thermostat.
        heat=self.native('heat')
        raw=textwrap.dedent(inspect.getsource(heat.Heat.material))
        cut=' if self.pan_on else 0.'
        if raw.count(cut)!=1:raise ValueError('unknown native thermostat')
        ns={}
        exec(compile(raw.replace(cut,'*self.opening'+cut),str(heat.__file__),'exec'),vars(heat),ns)
        k.material=types.MethodType(ns['material'],k)

        from scipy.signal import lfilter
        src=(self.source/'task/sensors.py').read_text()
        ns=dict(vars(m),math=math,lfilter=lfilter,NAMES=self.native('crystals').NAMES)
        exec(src[src.index('class Microphone:'):src.index('def plan(')],ns)
        self.sound=ns['Microphone']()
        self.heated=np.zeros_like(k.inner,dtype=bool);self.skin=self.heated.copy()
        self.seam_first={};self.sections={}
    def start(self):
        import omni.physics.tensors as ts
        self.world=ts.create_simulation_view('numpy',self.host.sid)
        self.body=self.world.create_rigid_body_view('/World/Lot_*')
        self.order=np.array([self.paths.index(str(p)) for p in self.body.prim_paths])
        if sorted(self.order)!=list(range(44)):raise ValueError('native actor order')
        self.ids=np.arange(44,dtype=np.int32)
        self.null=np.zeros((44,3),'f')
        self.sites=self.null.copy()
        self.read()
        if abs(self.state.p-self.state.reset).max()>1.e-5:raise ValueError('invalid reset')
        self.read_knob()
        self.observe()
    def read_knob(self):
        _,R=self.host.read(self.dial)
        self.deg=math.degrees(math.atan2(R[1,0],R[0,0]))
        self.state.opening=float(np.clip(-self.deg/85.,0.,1.))
        if self.state.opening<.002:self.state.opening=0.
        self.state.pan_on=self.state.opening>0.
    def read(self):
        k=self.state
        self.sites[:]=self.body.get_transforms()[:,:3]
        k.p[self.order]=self.sites
        k.v[self.order]=self.body.get_velocities()[:,:3]
    def pre(self,dt):
        k=self.state
        if k.action.name!='interactive' or k.scale!=1 or k.blade is not None:raise RuntimeError('unbound process')
        f=k.targets(0.,dt).copy()
        # No tool can be operated by its recipe target. The eight unconnected
        # holders are gravity compensated and receive no drive force.
        f[36:]=0.
        self.body.apply_forces_and_torques_at_position(f[self.order].astype('f'),self.null,self.sites,self.ids,True)
    def post(self,dt):
        self.read()
        k=self.state
        return (k.p[7].copy(),k.v[7].copy(),float(k.normal[7]))
    def commit(self):
        k=self.state
        self.read_knob()
        k.integrate()
        if abs(k.clock_s-self.tick/20)>1e-7:raise RuntimeError('unexpected material clock')
        if np.linalg.norm(k.reaction) or k.touch or k.issued.any():raise ValueError('unsupported tool or seasoning')
        loads=self.loads()
        k.contactN+=sum(loads.values())
        tag=k.tool_id
        food={a:f for a,f in loads.items() if a.startswith('Lot_')}
        if food:k.tool_id=int(max(food,key=food.get).split('_')[1])
        self.pcm=self.sound.sample(k,(self.tick-1)*.05)
        k.tool_id=tag
        self.observe()
    def observe(self):
        k=self.state;m=self.m
        x=k.observe()
        self.heated|=k.inner>=65.
        self.skin|=k.temp>=65.
        mass=k.food_g[:8]-k.evaporated*1000.
        if k.attached.any() or k.wound.any() or k.breakpoints.any():
            raise RuntimeError('cuts, seasoning and winding paths not yet bound')
        b=k.breakpoints
        loose=np.ones(36,bool)
        loose[k.edges[b[k.edges[:,2]]<=.99,:2].ravel()]=False
        inside=np.asarray(x['contained'])
        complete=(k.bond>.35)&(k.wound>2*math.pi)
        packed=complete&inside.all(1)
        served=['/'.join(k.names[i] for i in (j,*m.IDS[j])) for j in np.flatnonzero(packed&x['plate_supported'])]
        used=dict(zip(m.DOSES,k.issued))
        used.update(pork_loin=((k.grains.sum(0)>0)|(k.wound>0)).sum(),asparagus=np.sum(loose[8:16:2]),carrot=k.food_g[16:32][loose[16:32]].sum())
        lots={}
        for key,q in self.spec.items():
            u=used[key] if key not in m.DOSES else q['issued']*used[key]/q['total_g']
            lots[key.replace('_',' ')]=dict(unit=q['unit'],issued=q['issued'],used=u,remaining=q['issued']-u)
        vals=dict(whole_asparagus=(~loose[8:16:2]&(b[0]==0)&(b[1]==0)).sum(),raw_pork_slices=(~self.heated.any(1)&(k.wound==0)).sum(),
            formed_rolls=complete.sum(),asparagus_halves=loose[8:16].sum(),carrot_batons=loose[16:32].sum(),microwave_W_at_load=k.microwave_W,
            microwave_s=k.micro_s,drain_ml=k.drained,seasoned_slices=(k.grains>0).all(0).sum(),seam_first=len(self.seam_first),
            shortest_roll_fry_s=k.hot_s.min(),longest_roll_fry_s=k.hot_s.max(),min_brown_g=(mass*.32*k.brown.mean(1)).min(),
            raw_pork_g=(mass*(.68*(~self.heated).mean(1)+.32*(~self.skin).mean(1))).sum(),min_sauce_g=k.coat.min(),
            section_area_mm2=sum(self.sections.values()),
            rolls_with_one_half_and_two_batons=packed.sum(),intact_rolls=complete.sum(),enclosed_carrot_batons=inside[:,1:].sum(),enclosed_asparagus_halves=inside[:,0].sum())
        self.snapshot(vals,lots=lots,served_ids=served,assist_N=k.contactN,min_support_N=min(k.normal[:8]),
            max_speed_m_s=np.linalg.norm(k.v[:32],axis=1).max(),p_m=k.p,v_m_s=k.v,normal_N=k.normal[:36],
            material_s=k.clock_s,pork_C=k.temp,vegetable_C=k.vegetable,pan_C=k.panC,dial_deg=self.deg,heater_W=k.watt,heater_J=k.incident_J,target_samples=self.rows)
    def paint(self):
        from pxr import Gf
        for j,xf in enumerate(self.render):xf.Set(Gf.Vec3d(*(self.state.p[j]-self.state.reset[j])))
    def surface(self):
        fields={'/World/Recipe/skillet':273.15+self.state.panC}
        for j,C in enumerate(self.state.vegetable):fields['/World/Recipe/'+self.state.names[8+j]]=273.15+C
        return {**fields,**{'/World/Recipe/pork_'+str(i)+'/loin':273.15+row.mean() for i,row in enumerate(self.state.temp)}}
