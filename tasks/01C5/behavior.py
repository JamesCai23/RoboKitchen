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

TASK='01C5'
REVISION='falafel114'
class Adapter(Base):
    """Suspended paper press. True contact reaction drives the native 114 moisture model."""
    steps_per_tick=12
    probe='/World/paper644'
    def _hand656(self,side):
        names=['robot_'+side+'_link'+j for j in ('7','8')]
        (u,R),(v,S)=[self.host.read(n) for n in names]
        a=u+.000985*R[:,1]
        b=v-.000985*S[:,1]
        return names,np.array([a,b]),R,float((b-a)@R[:,2])
    def _push656(self,names,points,reaction):
        import carb
        h=self.host
        for n,p in zip(names,points):
            h.sim.apply_force_at_pos(h.sid,T.sdfPathToInt('/World/'+n),
                    carb.Float3(*map(float,reaction*.5)),carb.Float3(*map(float,p)),'Force')
    def _stock656(self,h):
        from scipy.spatial.transform import Rotation
        f=self.state;m=self.M
        self.force=np.zeros(3)
        for side in ('fr','fl'):
            if self.held and self.held[0]!=side:continue
            names,pts,R,gap=self._hand656(side)
            mid=pts.mean(0)-m.base
            if not self.held:
                q=pts-m.base-f.nozzle
                if np.any(q[:,2]<-.022) or np.any(q[:,2]>.015):continue
                if max(np.linalg.norm(q[:,:2],axis=1))>.030 or q[0,:2]@q[1,:2]>=0.:continue
                self.held=side,f.nozzle-mid,R.copy()
            _,off,U=self.held
            target=mid+off
            if gap>.061 or gap<.001 or np.linalg.norm(target-f.nozzle)>.040:
                if np.linalg.norm(f.nozzle-self.dock)>.005:raise ValueError('unsupported dropped cup')
                self.held=None
                break
            tilt=float(np.clip(Rotation.from_matrix(R@U.T).as_rotvec()@U[:,1],0.,2.5))
            self.pour(f,self.host.t,h,m.M['sunflower_oil'],target,tilt,m.grip,m.D)
            self._push656(names,pts,-f.hand_force)
            self.force=f.hand_force
            return


    def install(self):
        import textwrap
        from pxr import UsdGeom as G,Gf
        h=self.host;s=h.stage
        os.environ['EN26_TRIAL_ROOT']=str(h.out)
        self.M=m=self.native('mill')
        self.state=f=m.Recipe()
        self.held=None
        self.dock=f.nozzle.copy()
        self.force=np.zeros(3)
        import inspect
        oil=self.native('oil')
        source=inspect.getsource(oil.pour)
        source=source.replace("dose,path,grip","dose,target,angle,grip")
        source=source[:source.index("    target=path")] + source[source.index("    held="):]
        source=source[:source.index("    angle=path")] + "    m.hand_force=f.copy()\n" +source[source.index("    inertia="):]
        bindings=dict(vars(oil))
        exec(compile(source,oil.__file__,'exec'),bindings)
        self.pour=bindings['pour']
        self.sound=self.native('sound').Sound()
        self.initial=f.liquid
        self.start_m=m.base+f.towel
        self.bed=m.base+m.col+[0,0,.030]
        self.paper=G.Mesh.Get(s,'/World/Falafel/paper')
        bbox=G.BBoxCache(0,['default','render']).ComputeWorldBound(self.paper.GetPrim()).ComputeAlignedRange()
        if np.linalg.norm(np.array(bbox.GetMidpoint())-self.start_m)>.003:raise ValueError('authored paper origin')
        dims=np.array(bbox.GetSize())
        self.paint_op=self.paper.AddTranslateOp(opSuffix='sensor644')
        def cube(path,center,extent):
            a=G.Cube.Define(s,path);a.CreateSizeAttr(1.)
            a.AddTranslateOp().Set(Gf.Vec3d(*center))
            a.AddScaleOp().Set(Gf.Vec3f(*np.array(extent).tolist()))
            p=a.GetPrim()
            P.CollisionAPI.Apply(p)
            X.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(.00012)
            a.MakeInvisible()
            return p
        self.tare=.032
        p=cube(self.probe,self.start_m,dims)
        P.RigidBodyAPI.Apply(p)
        P.MassAPI.Apply(p).CreateMassAttr(self.tare)
        X.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.)
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        # Colander support is the authored bed under the native 30 mm pressing surface.
        self.support='/World/bed644'
        cube(self.support,self.bed-[0,0,.5*dims[2]+.002],[.15,.15,.004])
        joint=P.PrismaticJoint.Define(s,'/World/PaperGuide')
        joint.CreateBody1Rel().SetTargets([self.probe])
        joint.CreateAxisAttr('Z')
        joint.CreateLocalPos0Attr(Gf.Vec3f(*self.start_m.tolist()))
        joint.CreateLowerLimitAttr(-.12);joint.CreateUpperLimitAttr(.006)
        self.dynamic([self.probe])
        self.id=T.sdfPathToInt(self.probe)
        self.wet_N=0.
        self.sub=h.sim.subscribe_contact_report_events(self.contacts)
        raw=(self.source/'task/mill.py').read_text()
        a=raw.index('        flow=self.liquid*');b=raw.index('        target=path(t,',a)
        i=raw.index('                water=self.liquid*');j=raw.index('            else:self.wick',i)
        ns=dict(vars(m))
        exec('def absorb(self,t,h):\n'+textwrap.indent(textwrap.dedent(raw[a:b]+raw[i:j].replace('                ','        ')),'    ')+'    return flow\n',ns)
        self.moisture=ns['absorb']
    def start(self):
        self.last=self.probe_pose()[2]
        self.state.flow=self.state.oil_out=self.state.impact=0.
        self.observe()
    def contacts(self,headers,data):
        for h in headers:
            names={str(T.intToSdfPath(k)) for k in (h.actor0,h.actor1)}
            if self.probe not in names or self.support not in names:continue
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                self.wet_N+=abs(data[i].impulse[2])*240
    def pre(self,dt):
        pos=np.asarray(self.probe_pose()[:3]);f=self.state
        self.wet_N=0.
        self._stock656(dt)
        self.load=(self.tare*9.81+5.*(self.start_m[2]-pos[2])-.79*f.tv[2])
        self.host.sim.apply_force_at_pos(self.host.sid,self.id,(0.,0.,self.load),tuple(pos))
    def post(self,dt):
        f=self.state
        pos=np.array(self.probe_pose()[:3])
        f.tv[2]=(pos[2]-self.last)/dt
        self.last=pos[2];f.towel=pos-self.M.base
        f.wick=self.wet_N
        f.flow=self.moisture(f,self.host.t-dt,dt)
        return (pos[2],f.wick,f.absorb,self.load,f.liquid,f.runoff)
    def commit(self):
        f=self.state
        f.tick=self.tick;f.nsub=len(self.rows)
        f.wick=np.mean([r[1] for r in self.rows])
        self.pcm=self.sound.render(f)
        self.observe()
    def observe(self):
        f=self.state;m=self.M;assy=f.observations()
        closed=assy['through_lip']&(f.normal>0)&f.fill
        ids=['pitta'+str(i) for i in np.flatnonzero(closed)]
        actual=(f.side_support>0)&f.served
        served={name:float(f.side_mass[i,actual[i]].sum()) for i,name in enumerate(m.sides)}
        val=dict(filled_pittas=len(ids),empty_pittas=len(f.fill)-f.fill.sum(),
            formed_burgers=np.sum(f.comp>.97),formed_patties=np.sum(f.comp>.97),min_face_fry_s=f.dwell.min(),
            min_golden_fraction=f.brown.min(),drained_ml=f.runoff,paper_gain_g=f.absorb,blend_work_J=f.crush,
            toasted_pitta_g=np.array(m.data['pitta']['body_masses_g'])[f.toast>0].sum(),salsa_g=served['tomato_salsa'],
            plated_salad_g=served['salad'],plated_cucumber_g=served['cucumber'],plated_olives_g=served['green_olives'],plated_hummus_g=served['hummus'],
            burgers=np.sum(np.asarray(getattr(f,'bond',f.comp))>.46))
        lots={}
        for name,d in m.data.items():
            if name=='canned_chickpeas':used=f.runoff+f.absorb
            elif name=='sunflower_oil':used=f.poured.mean()*d['total_g']
            elif name=='pitta':used=val['toasted_pitta_g']
            elif name in served:used=served[name]
            elif name in f.lot:used=f.m[(f.lot==name)&(f.groups>=0)].sum() if f.groups is not None else 0.
            else:raise ValueError(name)
            q=d['issued'];u=used*q/d['total_g']
            lots[name.replace('_',' ')]=dict(unit=d['unit'],issued=q,used=u,remaining=q-u)
        if abs(f.liquid+f.runoff+f.absorb-self.initial)>1.e-8:raise RuntimeError('moisture loss')
        self.snapshot(val,lots=lots,served_ids=ids,oil_m=m.base+f.nozzle,grip=self.held is not None,tilt=f.tilt,emitted=f.emitted,poured=int(f.poured.sum()),film_g=f.film,assist_N=np.linalg.norm(self.force)+sum(self.loads().values())+np.linalg.norm(assy['hand_reaction_N']),
            min_support_N=max(0.,min(f.normal.min(),f.side_support.min())),max_speed_m_s=max(np.linalg.norm(f.sv,axis=-1).max(),np.linalg.norm(f.V,axis=1).max()),
            bed_pressure=self.rows,water_g=f.liquid,dry_chickpeas_g=f.m[f.lot=='canned_chickpeas'].sum(),bed_z_m=self.bed[2],pan_C=f.panT)
    def surface(self):
        f=self.state
        return {'/World/Falafel/panwall':273.15+f.panT,'/World/Falafel/induction':273.15+f.toaster}
    def paint(self):
        from pxr import Gf
        self.paint_op.Set(Gf.Vec3d(*(self.M.base+self.state.towel-self.start_m)))
    def close(self):
        self.sub=None;super().close()
