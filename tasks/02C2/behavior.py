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
        self.packet["controls652"]=plain(self.controls652())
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

TASK='02C2'
REVISION='ramen125'
# Candidate 652. Change only actuation and publication, never a scored field.
class _Inline:
    """Run mesh work on the physics thread, bounded by the same exposure."""
    def __init__(self,*a,**kw):pass
    def submit(self,fn,*a,**kw):
        from concurrent.futures import Future
        future=Future()
        future.set_result(fn(*a,**kw))
        return future
    def shutdown(self,*a,**kw):pass

class _Publish:
    """Copy authored, changing native render attributes only. No pose or collider writes."""
    allowed={'points','widths','visibility','normals','extent','faceVertexCounts','faceVertexIndices',
             'primvars:displayColor','primvars:displayOpacity','inputs:roughness','inputs:opacity'}
    def __init__(self,src,dst):
        from pxr import Tf,Usd
        self.dst=dst; self.src=src;self.changed=set();self.writes=0
        self.listener=Tf.Notice.Register(Usd.Notice.ObjectsChanged,self.notice,src)
        for p in src.Traverse():
            if p.GetTypeName() not in ('Mesh','Points') or p.HasAPI(P.CollisionAPI):continue
            if dst.GetPrimAtPath(p.GetPath()):continue
            # Omitted reset-only liquid/foam primitives are visible at runtime.
            # Only graphics with a real matching parent in the locked scene.
            if not dst.GetPrimAtPath(p.GetParent().GetPath()) or p.GetChildren():continue
            if not any(x in str(p.GetPath()) for x in ('/Dish_','/Cooking/','/Ramen/','/Food/')):continue
            from pxr import Sdf
            layer=dst.GetEditTarget().GetLayer()
            Sdf.CreatePrimInLayer(layer,p.GetParent().GetPath())
            if not Sdf.CopySpec(src.GetRootLayer(),p.GetPath(),layer,p.GetPath()):raise RuntimeError(str(p.GetPath()))
    def notice(self,n,s):
        for path in [*n.GetChangedInfoOnlyPaths(),*n.GetResyncedPaths()]:
            if path.IsPropertyPath() and path.name in self.allowed:self.changed.add(path)
    def publish(self):
        from pxr import Sdf
        pending=[]
        for path in self.changed:
            visual=str(path.GetPrimPath()).replace('/Ramen/Exposure/','/Ramen/Bodies/')
            b=self.dst.GetPrimAtPath(visual);a=self.src.GetAttributeAtPath(path)
            if not b or not a:raise RuntimeError('Missing live surface '+str(path))
            if b.HasAPI(P.CollisionAPI):raise RuntimeError('Refusing collider edit '+str(path))
            attr=b.GetAttribute(path.name) or b.CreateAttribute(path.name,a.GetTypeName(),custom=False)
            value=a.Get()
            if value is not None and attr.Get()!=value:pending.append((attr,value))
        with Sdf.ChangeBlock():
            for a,v in pending:
                if not a.Set(v):raise RuntimeError(str(a.GetPath()))
        self.writes+=len(pending)
        self.changed.clear()

class _Dial:
    """Free the authored revolute joints. Signed twist is measured after PhysX fetch."""
    def __init__(self,owner,names):
        self.host=owner.host;self.items={};self.positions={}
        for name in names:
            path='/World/'+name
            body=self.host.stage.GetPrimAtPath(path)
            self.host.stage.GetPrimAtPath(path+'/pivot').SetActive(True)
            joint,=[c for c in body.GetChildren() if c.IsA(P.RevoluteJoint)]
            j=P.RevoluteJoint(joint)
            P.RigidBodyAPI(body).CreateKinematicEnabledAttr(False)
            j.CreateJointEnabledAttr(True)
            if not j.GetLowerLimitAttr().Get()<=0<j.GetUpperLimitAttr().Get():raise ValueError('dial range')
            axis='XYZ'.index(j.GetAxisAttr().Get())
            self.items[name]=(axis,float(j.GetUpperLimitAttr().Get()))
            owner.tracked.add(name)
        self.deg={k:0. for k in self.items}
        self.zero={}
    def reset(self):
        for k in self.items:
            self.positions[k],self.zero[k]=self.host.read(k)
    def read(self):
        from scipy.spatial.transform import Rotation
        for k,(axis,hi) in self.items.items():
            p,R=self.host.read(k)
            if np.linalg.norm(p-self.positions[k])>.01:raise RuntimeError('dial hinge displaced')
            deg=math.degrees(Rotation.from_matrix(R@self.zero[k].T).as_rotvec()[axis])
            if not math.isfinite(deg):raise ValueError('angle')
            self.deg[k]=float(np.clip(deg,0.,hi))
        return self.deg
    def opening(self,k,deadband=.5,full=None):
        span=self.items[k][1] if full is None else full
        return float(np.clip((self.deg[k]-deadband)/(span-deadband),0.,1.))

class Adapter(Base):
    steps_per_tick=6
    probe='/World/Ramen/Bodies/carrot_00'
    def install(self):
        from pxr import Usd
        import types
        h=self.host;src=self.source/'task'
        sys.path.insert(0,str(src))
        import scene,process,stations,endpoint
        for mod in (scene,process,stations,endpoint):
            if Path(mod.__file__).parent!=src:raise RuntimeError('wrong module')
        self.sc=scene;self.st=stations;self.endpt=endpoint
        meta=Usd.Stage.CreateInMemory();meta.DefinePrim('/World','Xform')
        for x in ('Steamer0','Steamer1','Lid0','Lid1','tool0','tool1','tool2','Oil0','Oil1','Trivet0','Trivet1','RibbedVase'):
            meta.DefinePrim('/World/'+x,'Xform')
        self.meta=meta;self.k=k=scene.Kitchen(meta)
        import seat_jobs
        seat_jobs.workers=lambda *args,**kw:_Inline()
        self.p=p=process.Process(k)
        k.s=h.stage
        paths=[scene.B+n for n in k.pose_ops]
        for path in paths:
            b=h.stage.GetPrimAtPath(path)
            P.RigidBodyAPI(b).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(b).CreateThresholdAttr(0.)
        self.dynamic(paths)
        self.src=m=types.ModuleType('native_drive')
        raw=(src/'drive.py').read_text().replace('from robokitchen.backends.isaacsim.physics import Solver','')
        i=raw.index('        self.solver=Solver(');j=raw.index('        self.steps=self.reports=0')
        raw=raw[:i]+"""        self.solver=live_solver;self.eng=omni.physx.get_physx_interface()
        self.scene_id=scene_id
"""+raw[j:]
        raw='\n'.join(l for l in raw.splitlines() if 'self.attrs=[Rt.' not in l)
        exec(compile(raw,str(src/'drive.py'),'exec'),vars(m))
        raw=(src/'evidence.py').read_text()
        ns=dict(vars(process))
        exec(raw[raw.index('class Sound:'):raw.index('class Sensor:')],ns)
        self.mic=ns['Sound']()
        self.origins={}
        self.publish652=_Publish(meta,h.stage)
        self.wallpaths={key:self.k.paths[key] for key in self.p.power}
        self.dial652=_Dial(self,['valve0', 'valve1'])
    def start(self):
        self.dial652.reset()
        import types,omni.physics.tensors as ts
        h=self.host
        self.src.live_solver=types.SimpleNamespace(sim=h.sim,sid=h.sid,view=ts.create_simulation_view('numpy',stage_id=h.sid),t=0.)
        self.src.scene_id=T.sdfPathToInt(str(next(p.GetPath() for p in h.stage.Traverse() if p.IsA(P.Scene))))
        self.state=w=self.src.Drive(self.k)
        self.p.scene_gate=w.scene_gate
        w.targets.clear()
        self.observe()
    def durations(self):
        w=self.state;p=self.p
        if w.targets:raise RuntimeError('active fixture')
        before=w.steps
        w.tick(p)
        self.dial652.read()
        # Selected 125 has two actual gas knobs but four explicit heat channels.
        # Connect only the two pans on the hob. The two auxiliary vessels are
        # not on that hob. Do not deliver energy to them at a distance.
        for key,dial in (('extract','valve0'),('fry','valve1')):
            g=self.dial652.opening(dial)
            limit=1800. if key=='fry' else 3100.
            aim=183. if key=='fry' else 166. if p.temp[key]<94 else 109. if p.cover['seated'] and p.temp[key]<99 else 107. if p.cover['seated'] else 106.
            p.power[key]=min(g*limit,max(0.,(aim-p.wall[key])*95.))
        p.step(w.pos,w.rot,w.vel,w.hits)
        self.host.t=w.solver.t
        self.rows.extend(range(before,w.steps))
        return ()
    def commit(self):
        self.pcm=self.mic.tick(self.state,self.p)
        self.observe()
    def observe(self):
        w=self.state;p=self.p;k=self.k
        inv=p.ledger();loc=inv['locations_g'];flow=inv['delivered_g']
        if max(map(abs,inv['residual_g'].values()))>1e-6:raise ValueError('unbalanced')
        unit={'pak_choi':('count',112.),'spring_onion':('count',12.),'carrot':('count',68.),
              'garlic_clove':('count',4.),'vegan_stock':('ml',1.),'noodle_water':('ml',1.),
              'cornflour':('tbsp',8.1),'white_miso':('tbsp',17.7),'soy_sauce':('tbsp',17.4),
              'sunflower_oil':('tbsp',13.8),'sesame_oil':('tsp',4.6),'sesame_paste':('tbsp',15.6)}
        lots={}
        for name,q in inv['issued_g'].items():
            if not self.tick:self.origins[name]=next(key for key,x in loc.items() if abs(x[name]-q)<1e-6)
            left=loc.get(self.origins[name],{}).get(name,0.)
            if abs(left-q)<1e-8:left=q
            u,s=unit.get(name,('g',1.))
            lots[name.replace('_',' ')]=dict(unit=u,issued=q/s,used=(q-left)/s,remaining=left/s)
        bowls=self.endpt.bowls(k,p,w)
        ids=[b for b,t in bowls.items() if t['lots_g']['ramen']>0 and t['lots_g']['vegan_stock']>0 and t['liquid_ml']>0]
        support=[9.81*(k.kg[b]+.001*sum(loc[b].values())) for b in bowls]
        food=p.food
        def mass(n):return food[n]['lots'].sum()
        tofu=[a for a in food if a.startswith('firm_tofu_')]
        if len(tofu)!=24:raise ValueError('missing tofu')
        def served(labels):return sum(mass(a) for b in bowls for a in bowls[b]['pieces'] if a.startswith(labels))
        vals=dict(softened_mushrooms=sum(f['soft']>0 for a,f in food.items() if a.startswith('dried_shiitake')),
            cooked_noodles_g=sum(mass(a) for a,f in food.items() if a.startswith('ramen') and f['soft']>0),
            mixed_broth_ml=p.f['extract'].sum(),covered_broth_s=p.simmer,green_reheat_s=p.wilt_s,
            crushed_garlic_g=sum(mass(a) for a,f in food.items() if a.startswith('garlic_clove') and f['crush']>0),
            sieved_stock_g=flow.get('sieve to clean',0.),discarded_solids_g=sum(loc['discard'][a] for a in ('dried_shiitake','garlic_clove','ginger')),
            cornflour_on_tofu_g=sum(food[a]['coat'] for a in tofu),
            min_tofu_face_brown_fraction=min(min(food[a]['brown'][4:6]) for a in tofu),noodle_drain_ml=flow.get('sieve to drain',0.),
            filled_bowls=len(ids),bowls_with_broth_and_noodles=len(ids),intact_tofu_g=sum(loc[b]['firm_tofu']for b in bowls),
            plated_greens_g=served(('onion_white_','pak_choi_')),plated_toppings_g=served(('ginger_stick_','onion_green_','beansprouts_','crushed_peanuts_','chopped_coriander_','carrot_')))
        self.snapshot(vals,lots=lots,served_ids=ids,assist_N=sum(self.loads().values()),min_support_N=min(support),
            max_speed_m_s=max(b['max_speed_m_s'] for b in bowls.values()),balance_g=inv['residual_g'],stock_C=p.temp['stock'],
            servings=bowls,food_count=len(food),poses=w.tf,actor_names=w.names,material_ticks=p.material_ticks)
    def controls652(self):
        p=self.p
        return dict(degrees=self.dial652.deg,request_W=p.power,plate_C={k:p.wall[k] for k in p.power},
                   input_J={k:p.energy.get(k,0.) for k in p.power})
    def paint(self):
        if self.tick:
            self.p.visuals()
            self.publish652.publish()
    def surface(self):
        p=self.p
        out={self.sc.B+n:T+273.15 for n,T in {**p.temp,**{k:v['T'] for k,v in p.food.items()}}.items() if self.sc.B+n in self.k.paths.values()}
        for k,path in self.wallpaths.items():
            out[path]=p.wall[k]+273.15
            out[path+'/contents']=p.temp[k]+273.15
        return out
    def close(self):
        if hasattr(self,'state'):self.state.sub=None
        super().close()
