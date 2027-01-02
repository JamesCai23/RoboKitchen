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

TASK='04P'
REVISION='scale105'
class Adapter(Base):
    probe='/World/LidA'
    steps_per_tick=3
    def install(self):
        h=self.host
        self.scene=self.native('scene')
        st=self.native('station')
        ref=self.root/'references'
        # Recompute native inertias, local hulls and break planes from the current assets.
        # This independent composition is never attached to PhysX.
        s,m=self.scene.build(h.out/'geometry.usda',ref)
        st.build(s,m,ref,h.out)
        self.dynamic(self.scene.path(k) for k in st.LOADS)
        from pxr import Usd,UsdGeom
        for k,expected in st.LOADS.items():
            path=self.scene.path(k)
            a,b=[stage.GetPrimAtPath(path) for stage in (h.stage,s)]
            if abs(a.GetAttribute('physics:mass').Get()-expected)>1e-6:raise ValueError(k+' mass')
            if not np.allclose(*[np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)) for p in (a,b)]):raise ValueError(k+' pose')
        del s,m
        for prim in h.stage.Traverse():
            path=str(prim.GetPath())
            if path.startswith('/World/robot_') or not path.startswith(('/World/','/Kitchen/ColdWall/')):continue
            if prim.HasAPI(P.CollisionAPI):
                c=X.PhysxCollisionAPI.Apply(prim);c.CreateRestOffsetAttr(0.);c.CreateContactOffsetAttr(.00022)
                if prim.GetName()=='Proxy0' and prim.GetParent().GetName().startswith('Meat'):
                    X.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(220)
            if prim.HasAPI(P.RigidBodyAPI):
                X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                b=X.PhysxRigidBodyAPI.Apply(prim);b.CreateSleepThresholdAttr(0.);b.CreateLinearDampingAttr(.02)
                b.CreateAngularDampingAttr(.8)
                b.CreateSolverPositionIterationCountAttr(24 if prim.GetName().startswith('Meat') else 12)
                b.CreateSolverVelocityIterationCountAttr(4)
        self.draw=self.native('display').Display(h.stage)
    def start(self):
        h=self.host
        self.meter=self.native('contacts').Contacts(h.sim)
        self.state=self.native('physics').Plant(h.stage,h.sid,h.sim,h.eng,self.meter)
        self.sound=self.native('instruments').Audio()
        self.history={L:[] for L in 'AB'}
        self.read()
    def durations(self):
        p=self.state
        self.gross=np.zeros(2)
        for _ in range(self.steps_per_tick):
            p.pre({},{})
            self.rows.append(p.physics())
            self.gross+=p.weight
            self.host.t+=1/60
        return ()
    def read(self):
        p=self.state
        contents=p.contents()
        tracks={}
        loads=self.loads()
        for i,L in enumerate('AB'):
            key='Box'+L
            lid='Lid'+L
            pad=p.contact_force(key,'Pan'+L)
            base=p.contact_force(key,'PrepCart')
            covered=lid in p.seals
            parts={k:p.mass[k]*1000 for k in contents[key]}
            forced=any(k in loads for k in [key,lid,'Pan'+L,*parts])
            g=float(p.control_weights[i])
            tracks[key]=dict(gross_g=g,empty_g=1000*p.mass[key],forced=forced,lid_bound=covered,
                mat_N={k:p.contact_force(k,'Mat') for k in p.core if k[4]==L},pad_N=pad,base_N=base,parts_g=parts)
            # Four-sample window stable for three consecutive readings. Never take a reading under load.
            q=self.history[L]
            if pad<=.06 or covered or forced or np.linalg.norm(p.velocity(key))>=.008 or g<=8:q.clear();continue
            if q and sorted(parts)!=q[-1][1]:q.clear()
            q.append((g,sorted(parts)))
            del q[:-6]
            if len(q)==6 and all(np.ptp([g for g,_ in q[j:j+4]])<.8 for j in range(3)):
                grams=float(np.mean([g for g,_ in q[-4:]]))
                if not parts and L not in p.tare:p.tare[L]=grams
                elif parts and L in p.tare:p.mass_read[L]=grams-p.tare[L]
        self.snapshot(p.values(contents),goals={},press_N=loads,contents=contents,scale_tracks=tracks,
                      tissue_origin_g=p.origin_g,weights_g=p.control_weights,temperature_C=p.T)
    def commit(self):
        p=self.state
        p.control_weights=self.gross.copy()/3.
        p.scale_error=p.control_weights-np.mean([r['scale_reference_g'] for r in self.rows],axis=0)
        self.pcm=self.sound.make(self.rows,p)
        self.read()
    def paint(self):self.draw.publish(self.state,self.state.control_weights)
    def surface(self):
        out={'/World/'+k:v+273.15 for k,v in self.state.T.items()}
        out.update({'/Kitchen/ColdWall':self.state.T['ColdCabinet']+273.15,'/Kitchen':self.state.T['Kitchen']+273.15})
        return out
