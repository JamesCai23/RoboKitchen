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

TASK='03C5'
REVISION='apple110'
class Adapter(Base):
    """Preheat from physical joints. Recipes and their command generators are not run."""
    steps_per_tick=12
    probe='/World/Dial3'
    door='/World/OvenDoor'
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
    def _salt656(self):
        from scipy.spatial.transform import Rotation
        b=self.state
        body=b.b['salt']
        m=self.m
        rad,h=m.cups['salt'][1:]
        self.force=np.zeros(3)
        for side in ('fr','fl'):
            if self.link and self.link[0]!=side:continue
            names,pts,R,gap=self._hand656(side)
            mid=pts.mean(0)-m.O
            if not self.link:
                q=pts-m.O-body.x[:3]
                if min(q[:,2])<0. or max(q[:,2])>h:continue
                if max(np.linalg.norm(q[:,:2],axis=1))>rad or q[0,:2]@q[1,:2]>=0:continue
                self.link=side,body.x[:3]-mid,R.copy()
                self.grasp_t=b.t
            _,off,base=self.link
            target=mid+off
            if gap>rad*2+.003 or gap<=0. or np.linalg.norm(target-body.x[:3])>.05:
                self.link=None
                break
            pitch=float(np.clip(Rotation.from_matrix(R@base.T).as_rotvec()@base[:,1],0.,2.2))
            b.command656=m.pose(target,0.,pitch)
            b.impulse656=np.zeros(3)
            self.discharge(b,'salt',(b.t-self.grasp_t+1)/48.,0,48.)
            self.force=b.impulse656/.05
            self.pair=names,pts
            return
        self.pair=None
        if b.L['salt'].free.any():
            for j in range(12):self.flow.dry_fall(b,'salt','salt','mix',j)


    def install(self):
        s=self.host.stage
        for path in (self.probe,self.door):
            p=s.GetPrimAtPath(path+'/joint')
            P.Joint(p).CreateJointEnabledAttr(True)
            drv=P.DriveAPI.Apply(p,'angular')
            drv.CreateStiffnessAttr(0.)
            drv.CreateDampingAttr(0.)
            drv.CreateMaxForceAttr(0.)
        self.bolt=self.native('catch').Catch(s,drv)
        self.dynamic([self.probe,self.door,'/World/GravityBolt'])
        sys.path.insert(0,str(self.source/'task'))
        import model
        self.m=model
        self.state=model.Batch()
        self.state.commands=lambda _:None
        import inspect,types,flow
        self.link=self.pair=None
        self.force=np.zeros(3)
        self.flow=flow
        source=inspect.getsource(flow.discharge)
        old='cmd=route(min(t,1-t)/.36,body.home,transit,over,tip)'
        assert source.count(old)==1
        source=source.replace(old,'cmd=b.command656')
        assert source.count('body.step(cmd)')==1
        source=source.replace('body.step(cmd)','body.step(cmd);b.impulse656+=body.f[:3]*dt')
        bindings=dict(vars(flow))
        exec(compile(source,flow.__file__,'exec'),bindings)
        self.discharge=bindings['discharge']
        raw=inspect.getsource(model.Batch.step)
        import textwrap
        raw=textwrap.dedent(raw)
        assert raw.count('self.passive()')==1
        raw=raw.replace('self.passive()', 'self.arm656()\n    self.passive()')
        bindings=dict(vars(model))
        exec(compile(raw,model.__file__,'exec'),bindings)
        self.state.step=types.MethodType(bindings['step'],self.state)
        self.state.arm656=self._salt656
        src=(self.source/'task/native.py').read_text()
        ns={'np':np,'plates':model.plates,'pi':math.pi,'length':np.linalg.norm}
        exec(src[src.index('class Microphone:'):src.index('def observe_control(')],ns)
        self.sound=ns['Microphone']()
    def joints(self):
        def angle(path,i):
            tr=self.host.eng.get_rigidbody_transformation(path)
            if not tr['ret_val']:raise ValueError(path)
            q=tr['rotation']
            return (2*math.atan2(q[i],q[3])+math.pi)%(2*math.pi)-math.pi
        return angle(self.probe,0),angle(self.door,1)
    def start(self):
        b=self.state
        b.dial,b.door=self.joints()
        self.observe()
    def pre(self,dt):
        if self.pair:self._push656(*self.pair,-self.force)
    def post(self,dt):return self.joints()
    def commit(self):
        b=self.state
        b.step('interactive',1,2,0,joints=self.rows[-1])
        if b.driven-{"salt"} or b.service is not None:raise RuntimeError('unsupported command')
        self.pcm=self.sound.audio(b)
        self.observe()
    def observe(self):
        b=self.state;h=b.h
        title={'bramley apple':('apple','g',1),'plain flour':('flour','g',1),'rolled oats':('oats','tbsp',5.4),
            'double cream':('cream','ml',.99),'apple caster sugar':('sweet','tbsp',12.6),'crumb caster sugar':('sugar','g',1),
            'butter':('butter','g',1),'salt':('salt','g',1)}
        lots={}
        for label,(key,unit,scale) in title.items():
            l=b.L[key];origin='board' if key in ('apple','butter') else key
            issued=l.m.sum()/scale
            spent=l.m[l.owner!=origin].sum()/scale
            lots[label]=dict(unit=unit,issued=issued,used=spent,remaining=issued-spent)
        def mass(keys,support):
            return sum(b.mass(k)[np.isin(b.L[k].owner,support)].sum() for k in keys)
        plates=['plate'+str(i) for i in range(4)]
        served=[p for p in plates if mass(['apple'],[p])>0 and mass(b.crumbs,[p])>0]
        peeled=b.peel.min(1)>.001;cored=peeled&(b.core>.064);sliced=cored&(b.slices.min(1)>.065)
        apple=b.mass('apple').reshape(3,-1).sum(1)
        cooked=b.mass('apple')@h.soft
        vals=dict(peeled_apples=peeled.sum(),peeled_apple_g=apple[peeled].sum(),removed_cores_g=np.array([20,19,21])[cored].sum(),
           sliced_apple_g=apple[sliced].sum(),mixed_crumb_g=mass(b.crumbs,['mix','dish']) if b.rub.sum()>0 else 0.,
           butter_crumb_g=mass(['butter'],['mix','dish']) if b.rub.sum()>0 else 0.,
           cooked_apple_g=cooked,soft_apple_g=cooked,knife_probe_N=b.resistance,bake_s=h.bake/20,cool_s=h.rest/20,
           oats_on_top_g=mass(['oats'],['dish']),golden_crumb_g=np.concatenate([b.mass(k) for k in b.crumbs])@h.gold,
           fork_press_N=sum(n for k,n in b.cont.items() if k=='fork press'),cream_on_filling_g=mass(['cream'],served),plated_apple_g=mass(['apple'],plates),plated_crumb_g=mass(b.crumbs+['oats'],plates),servings=len(served))
        if b.service is not None:raise RuntimeError('serving instrumentation required')
        self.snapshot(vals,lots=lots,served_ids=served,assist_N=sum(self.loads().values())+np.linalg.norm(self.force),grip=self.link is not None,cup=b.b['salt'].x,owners=b.L['salt'].owner.tolist(),salt_g=mass(['salt'],['mix']),
           min_support_N=min(mass(list(b.L),[p]) for p in plates)*.00981,
           max_speed_m_s=max(np.linalg.norm(l.v,axis=1).max() for l in b.L.values()),
           dial_rad=b.dial,door_rad=b.door,heater_fraction=b.heatOn,oven_C=b.air,front_C=b.front_C,
           joint_samples_rad=self.rows,oven_pin_C=b.pin_C)
    def paint(self):pass
    def surface(self):
        b=self.state
        return {self.probe:273.15+b.pin_C,self.door:273.15+b.front_C}
