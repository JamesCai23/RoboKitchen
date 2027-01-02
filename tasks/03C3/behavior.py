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
        if self._report_error is not None:raise self._report_error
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

TASK='03C3'
REVISION='shak108'
_REPORT_MODULE = r'''
// Only public CPython interfaces into the SDK vector objects.
// Compiled with -ffp-contract=off -fno-fast-math.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>
#include <exception>
namespace {
struct Error {};
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"03C3 malformed contact");throw Error{};}}
struct Own {
    PyObject* v;
    explicit Own(PyObject* p):v(p){ok(p!=nullptr);}
    ~Own(){Py_DECREF(v);}
    Own(const Own&)=delete;
    operator PyObject*()const{return v;}
};
struct Field {
    Own key;
    Field(const char* k):key(PyUnicode_FromString(k)){}
    PyObject* attr(PyObject* o)const{return PyObject_GetAttr(o,key);}
    long get(PyObject* o)const{Own a(attr(o));auto x=PyLong_AsLong(a);ok(!PyErr_Occurred());return x;}
};
PyObject* at(PyObject* t,int j){auto p=PyTuple_GetItem(t,j);ok(p!=nullptr);return p;}
double num(PyObject* p){auto d=PyFloat_AsDouble(p);ok(!PyErr_Occurred());return d;}
PyObject* lookup(PyObject* d,PyObject* k){auto p=PyDict_GetItemWithError(d,k);ok(!PyErr_Occurred());return p;}
struct Vec {
    Field x{"x"},y{"y"},z{"z"};
    PyObject* fast;
    void read(PyObject* obj,double* r){
        if(fast!=Py_None && Py_TYPE(obj)==(PyTypeObject*)fast){
            Own tuple(PyObject_CallMethod(obj,"__getstate__",NULL));
            for(int i=0;i<3;++i)r[i]=num(at(tuple,i));
        }else{
            Own a(x.attr(obj)),b(y.attr(obj)),c(z.attr(obj));r[0]=num(a);r[1]=num(b);r[2]=num(c);
        }
    }
};
// One complete SDK vector feeds the complete robot contact reduction.
// Traverse headers and points in native order, including repeated pairs.
PyObject* collect(PyObject*,PyObject* args)try{
    PyObject *headers,*data,*cache,*resolve,*host,*touch,*vector;
    if(!PyArg_ParseTuple(args,"OOOOOOO",&headers,&data,&cache,&resolve,&host,&touch,&vector))return nullptr;
    Field size("num_contact_data"),offset("contact_data_offset"),a("actor0"),b("actor1"),imp("impulse"),pos("position");
    Own it(PyObject_GetIter(headers)),points(PyObject_GetIter(data));
    Vec vec;vec.fast=vector;
    long count=PyObject_Length(data),cursor=0;
    ok(count>=0);

    while(auto next=PyIter_Next(it)){
        Own hdr(next);
        long n=size.get(hdr);if(!n)continue;
        long start=offset.get(hdr);ok(n>0&&start>=0&&start<=count-n);
        Own i(a.attr(hdr)),j(b.attr(hdr)),key(PyTuple_Pack(2,i.v,j.v));
        auto desc=lookup(cache,key);
        if(!desc){
            Own x(PyObject_CallFunctionObjArgs(resolve,i.v,j.v,NULL));
            desc=lookup(cache,key);ok(desc!=nullptr);
        }
        auto pair=at(desc,0),robot=at(desc,1);
        if(robot!=Py_None)ok(PySet_Add(touch,robot)==0);
        auto old=pair==Py_None?nullptr:lookup(host,pair);
        auto where=old?at(old,1):Py_None;
        double total=old?num(at(old,0)):0.,xyz[3]{};
        bool changed=false;
        for(long k=start;k<start+n;k++){
            Own pt(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));
            if(k==cursor)++cursor;
            Own u(imp.attr(pt));double v[3],p[3];vec.read(u,v);
            const double mag=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
            const bool change=pair!=Py_None&&(mag>total||(!changed&&where==Py_None));
            total+=mag;
            if(change){
                Own loc(pos.attr(pt));vec.read(loc,p);
                std::copy_n(p,3,xyz);changed=true;
            }
        }
        if(pair!=Py_None){
            Own loc(changed?Py_BuildValue("(ddd)",xyz[0],xyz[1],xyz[2]):Py_NewRef(where));
            Own value(Py_BuildValue("(dO)",total,loc.v));ok(PyDict_SetItem(host,pair,value)==0);
        }
    }
    ok(!PyErr_Occurred());Py_RETURN_NONE;
}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}
PyMethodDef methods[]={{"collect",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm03C3648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm03C3648(){return PyModule_Create(&module);}
'''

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
            b=self.dst.GetPrimAtPath(path.GetPrimPath());a=self.src.GetAttributeAtPath(path)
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
    steps_per_tick=12
    probe='/World/Action_Bread1'
    def install(self):
        from pxr import Usd
        import types,subprocess,textwrap
        h=self.host;src=self.source/'task'
        out=h.out/'kit_runtime';out.mkdir(exist_ok=True)
        os.environ['EN26_TRIAL_ROOT']=str(h.out)
        subprocess.run(['g++','-shared','-fPIC','-std=c++17','-O3','-march=native','-ffp-contract=off',
            *map(str,sorted(src.glob('*.cpp'))),'-o',str(out/'smooth.so')],cwd=out,check=True)
        sys.path.insert(0,str(src))
        import plan,food,native,geometry,contact
        for mod in (plan,food,native,geometry,contact):
            if Path(mod.__file__).parent!=src:raise RuntimeError(mod)
        self.plan=plan;self.contact=contact;self.n=native
        self.f=f=food.Food()
        meta=Usd.Stage.CreateInMemory();meta.DefinePrim('/World','Xform')
        geometry.ThreadPoolExecutor=_Inline
        self.scene=sc=geometry.Scene(meta,f)
        self.metadata=meta
        self.publish652=_Publish(meta,h.stage)
        # Keep thermal integration, heat exchange, evaporation and phase changes.
        # A physical induction dial supplies the thermostat setpoint.
        import inspect
        K=type(f).heat
        block=textwrap.dedent(inspect.getsource(K))
        i=block.index("    if label in ('raw'")
        j=block.index("    bulk=on",i)
        block=block[:i]+'''    target=AMBIENT+(148.-AMBIENT)*self.valve652
    power=np.clip((target-self.panT)*95,0.,1550.) if self.valve652>0 else 0.
    self.power652=float(power)
    self.in652+=power*dt
'''+block[j:]
        ns=K.__globals__.copy()
        exec(compile(block,inspect.getfile(K),'exec'),ns)
        f.heat=types.MethodType(ns['heat'],f)
        f.in652=f.power652=f.valve652=0.
        sc.s=h.stage;sc.physics_path=str(next(p.GetPath() for p in h.stage.Traverse() if p.IsA(P.Scene)))
        self.paths={name:'/World/Action_'+name for name in sc.home}
        for path in self.paths.values():
            p=h.stage.GetPrimAtPath(path)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(.000001)
        self.dynamic(self.paths.values())
        raw=(src/'evidence.py').read_text()
        ns=dict(np=np,DT=plan.DT)
        exec(raw[raw.index('class Sound:'):],ns)
        self.sound=ns['Sound']()
        # Keep the stock fracture, mass, reaction and contact block. No plan or pose target.
        raw=(src/'native.py').read_text()
        init=raw[raw.index('        self.f.events=[]'):raw.index('        # Previous post-fetch pose')]
        pair=raw[raw.index('            for idx,(l,r)'):raw.index('    def fence(')]
        code='def live(self):\n    label="raw";scale=1.;self.wait_s=0.\n'+textwrap.indent(textwrap.dedent(init),'    ')+"""
    for j in range(6):
        drive=np.zeros_like(self.force)
        torque=np.zeros_like(self.torque)
        contact_torque=torque.copy()
        contact_torque[self.spoon]=np.clip(food.moment,-.090,.090)
        contact_torque[bread]=np.clip(food.bread_moment,-.016,.016)
"""+textwrap.indent(textwrap.dedent(pair),'        ')
        ns=dict(vars(native));exec(code,ns);self.live=ns['live']
        self.wells=set();self.landed={};self.bread_mass=np.array([28.,31.,27.,30.])
        self.clocks=dict(aromatics_s=0.,tomato_bubble_s=0.,covered_egg_s=0.)
        self.dial652=_Dial(self,['Dial1'])
    def start(self):
        self.dial652.reset()
        self._setup_reports()
        import types,omni.physics.tensors as ts
        n=self.n;sc=self.scene;f=self.f;h=self.host
        self.state=m=n.Mechanics.__new__(n.Mechanics)
        m.f=f;m.sim=h.sim;m.sid=h.sid;m.eng=h.eng;m.scene=sc
        m.world=ts.create_simulation_view('numpy',stage_id=h.sid)
        paths,action=n.rigid_paths(sc)
        m.view,m.action_paths=n.checked_view(m.world,'/World/Action_*',action)
        m.names=[action[p] for p in m.action_paths]
        m.ids=np.arange(m.view.count,dtype=np.uint32);m.steps=0;m.t=0.;m.scene_id=T.sdfPathToInt(sc.physics_path)
        m.controller(sc)
        def integrate_pair(w,force,torque,h):
            for _ in range(2):
                if not w.view.apply_forces_and_torques_at_position(force.astype('f'),torque.astype('f'),None,w.ids,True):
                    raise RuntimeError('reaction submission')
                w.advance(h);w.steps+=1
        m.integrate_pair=types.MethodType(integrate_pair,m)
        m.read()
        if not np.allclose(m.pos,[sc.home[k] for k in m.names],atol=1.e-6,rtol=0):raise RuntimeError('reset mismatch')
        f.issue(m.body);self.observe()
    def durations(self):
        m=self.state;f=self.f
        bed=f.base&(f.support==0)
        traces=[self.contact.WellTrace(f,self.tick,j) for j in range(4)] if bed.any() else []
        before=m.steps
        self.dial652.read()
        f.valve652=self.dial652.opening('Dial1')
        self.live(m)
        if m.steps!=before+12 or np.any(m.force) or np.any(m.torque):raise RuntimeError('driver drift')
        self.rows.extend(range(before,m.steps));self.host.t=m.t
        for trace in traces:
            trace.update(f,self.tick)
            if trace.contact.any():
                w=trace.finish(f,self.tick);i=trace.i
                if w['before']['depth_m'][i]>w['after']['depth_m'][i] and w['before']['within_20mm_g'][i]>w['after']['within_20mm_g'][i] and w['moved_over_2mm_g']>0:
                    self.wells.add(i)
        return ()
    def commit(self):
        self.pcm,self.sources=self.sound.block(self.f,self.state)
        self.observe()
    def observe(self):
        f=self.f;m=self.state
        r=f.state();g=r['lots'];L={}
        def lot(name,unit,issue,rem):
            if rem<-1e-6 or rem>issue+1e-6:raise ValueError(name)
            if abs(rem-issue)<1e-11:rem=issue
            rem=np.clip(rem,0.,issue);L[name]=dict(unit=unit,issued=issue,remaining=rem,used=issue-rem)
        for name,u,scale,fields in [('red onion','count',107.5,'onionA onionB'),('cherry tomato can','count',400,'tomatoA tomatoB juiceA juiceB'),
            ('olive oil','tbsp',13.65,'oil'),('red chilli','count',12.,'chilli'),('coriander','g',1,'stalk leaf'),
            ('garlic clove','count',5.1,'garlic'),('caster sugar','tsp',4.1,'sugar'),('salt','g',1,'salt'),('black pepper','g',1,'pepper')]:
            lot(name,u,*[sum(g[s][k+'_g'] for s in fields.split())/scale for k in ('issued','remaining')])
        cracked=r['broken']&(r['fracture_work_J']>0)
        lot('egg','count',len(cracked),np.sum(~cracked))
        soles=self.contact.bread_gaps(m)
        slices=[q['max_radius_m']<=.123 and q['min_plate_gap_m'] is not None and abs(q['min_plate_gap_m'])<.001 for q in soles]
        lot('bread slice','count',len(slices),len(slices)-sum(slices))
        support=r['yolk_support'];plates=[]
        for i,j in enumerate(support):
            if j==0 and cracked[i] and i not in self.landed:
                dist=np.linalg.norm(self.plan.WELLS-r['yolk_xyz'][i,:2],axis=1)
                self.landed[i]=int(dist.argmin()) if dist.min()<.02 else None
        for j in (1,2):
            if (support==j).sum()==2 and r['plate_food_load_N'][j-1]>0:plates.append('plate'+str(j))
        tomatoes=('tomatoA','tomatoB','juiceA','juiceB')
        herbs=('onionA','onionB','stalk','chilli','garlic')
        if self.tick:
            prev=self.prior
            cooked=lambda fields:all(g[x]['pan_g']>0 and g[x]['remaining_g']<1e-6 and prev['lots'][x]['pan_g']>0 for x in fields)
            if cooked(herbs+('oil',)) and all(g[x]['remaining_g']>0 for x in tomatoes) and all(g[x]['soft']>prev['lots'][x]['soft'] for x in herbs):self.clocks['aromatics_s']+=.05
            if cooked(tomatoes+('sugar',)) and not np.any(cracked) and all(g[x]['evaporated_g']>prev['lots'][x]['evaporated_g'] for x in tomatoes):
                if f.evap_power/3>sum(g[x]['issued_g'] for x in herbs)*.00040*2257:self.clocks['tomato_bubble_s']+=.05
            if np.all(support==0) and np.all(prev['yolk_support']==0) and m.lid_support_Ns>0 and min(np.subtract(r['white_set'],prev['white_set']))>0:self.clocks['covered_egg_s']+=.05
        self.prior=r
        leaves=np.array(g['leaf']['plate_g'])
        vals=dict(self.clocks,uncracked_eggs=np.count_nonzero(~cracked&(support==4)),
            eggs_in_sauce=np.count_nonzero(cracked&(support==0)) if g['tomatoA']['pan_g']+g['tomatoB']['pan_g']>0 else 0,
            dips=len(self.wells),eggs_into_dips=len(set(self.landed.values())-{None}),sauce_reduction_g=sum(g[x]['evaporated_g'] for x in tomatoes),
            egg_set_g=np.dot(r['white_set'],[33,32,35,34])+np.dot(r['yolk_set'],r['yolk_remaining_g']),
            served_bread_g=self.bread_mass[slices].sum(),paired_plate_coriander_g=leaves.sum() if len(plates)==2 and min(leaves)>0 else 0.,servings=len(plates))
        self.snapshot(vals,lots=L,served_ids=plates,assist_N=sum(self.loads().values())+np.linalg.norm(m.force,axis=1).sum(),
            min_support_N=min(r['plate_food_load_N']),max_speed_m_s=np.linalg.norm(m.vel[:,:3],axis=1).max(),
            loads_N=r['plate_food_load_N'],pan_C=r['pan_C'],yolk_support=support,broken=cracked,
            cumulative_s=sum(f.clocks.values()),body_pose=m.pose,body_names=m.names,parcels=len(f.mass),residual_g=r['residual_g'])
    def controls652(self):
        f=self.f
        return dict(degrees=self.dial652.deg,request_W=f.power652,plate_C=f.panT,input_J=f.in652)
    def paint(self):
        self.scene.draw()
        self.publish652.publish()
    def surface(self):
        f=self.f
        out={self.paths[n]:v+273.15 for n,v in [('Spoon',f.spoonT),('Lid',f.lidT)]}
        out.update({self.paths['Bread'+str(i)]:v+273.15 for i,v in enumerate(f.breadT)})
        out['/World/Cookstation']=f.panT+273.15
        for key,ids in f.packing.groups.items():
            if len(ids):out[self.paths[key]]=273.15+np.average(f.T[ids],weights=f.mass[ids])
        for key,mesh in self.scene.surfaces.items():
            if mesh.temperature is not None and np.size(mesh.temperature):
                out[str(key)]=273.15+float(np.mean(mesh.temperature))
        return out

    def _setup_reports(self):
        import subprocess,sysconfig,tempfile
        h=self.host;self._report_error=None
        if not (h.independent and h.subscription is not None and
                h.food is None and h.microphone is None and
                getattr(h._contacts, '__qualname__', '')=='ArmKitchen._contacts'):
            return
        try:
            with tempfile.TemporaryDirectory(dir=h.out) as tmp:
                src=Path(tmp)/'fold.cpp'
                src.write_text(_REPORT_MODULE)
                lib=Path(tmp)/'_arm03C3648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm03C3648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('03C3 original ordered reports',exc,flush=True)
            return
        self._v3=None
        try:
            from carb import Float3
            tests=[Float3(*x)for x in ((0.,0.,0.),(1e-10,-.05,.05))]
            if all(v.__getstate__()==(v.x,v.y,v.z)for v in tests):self._v3=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
        self._pairs={}
        # Keep all SDK events in their original order, including static objects.
        sub=h.sim.subscribe_contact_report_events(self._ordered)
        if sub is None:raise RuntimeError("failed to subscribe to contacts")
        h.subscription=sub
        print('03C3 ordered arm traversal',self._v3 is not None,flush=True)

    def _resolve(self,i,j):
        h=self.host
        paths=set()
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            paths.add(h.actor_paths[a])
        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in paths))
        tag=next((p.rsplit('/',1)[1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        self._pairs[i,j]=pair if len(pair)==2 else None,tag

    def _ordered(self,headers,data):
        h=self.host
        try:
            self._reports.collect(headers,data,self._pairs,self._resolve,h.hits,h.touch,self._v3)
        except BaseException as exc:
            self._report_error=exc
            raise
