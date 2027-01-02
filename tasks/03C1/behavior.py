"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,np.ndarray) and obj.dtype.kind in 'biuf':
        if obj.dtype.kind=='f' and not np.isfinite(obj).all():raise ValueError('nonfinite sensor value')
        return obj.tolist()
    if type(obj) in (int,bool,str) or obj is None:return obj
    if type(obj) is float:
        if not math.isfinite(obj):raise ValueError('nonfinite sensor value')
        return obj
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

TASK='03C1'
REVISION='tofu110'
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
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"03C1 malformed contact");throw Error{};}}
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
    Field x{"x"},y{"y"},z{"z"},state{"__getstate__"};
    PyObject* fast;
    void read(PyObject* obj,double* r){
        if(fast!=Py_None && Py_TYPE(obj)==(PyTypeObject*)fast){
            Own tuple(PyObject_CallMethodNoArgs(obj,state.key));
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
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm03C1648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm03C1648(){return PyModule_Create(&module);}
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
    """Live rest supports and native 240 Hz cutting, tipping and liquid balances."""
    steps_per_tick=12
    probe='/World/Dish_knife'
    def install(self):
        from pxr import Usd
        import textwrap
        h=self.host
        self.scene=m=self.native('scene')
        self.d=d=self.native('dynamics')
        refs=self.root/'references'
        self.metadata=Usd.Stage.CreateInMemory();self.metadata.DefinePrim('/World','Xform')
        self.sc=sc=m.Scene(self.metadata,refs)
        self.state=w=d.Dynamics.__new__(d.Dynamics)
        w.cook=d.Cook(sc,'interactive');w.sc=sc;w.case='interactive'
        paths=[m.ROOT+k for k in sc.mass]+[m.FIX+'/Pan']
        for path in paths:
            p=h.stage.GetPrimAtPath(path)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(.00001)
        P.Joint.Get(h.stage,m.FIX+'/servingHinge').CreateJointEnabledAttr(True)
        pairs=P.FilteredPairsAPI.Apply(h.stage.GetPrimAtPath(m.ROOT+'knife')).CreateFilteredPairsRel()
        for n in m.TOFU+m.ONION:pairs.AddTarget(m.ROOT+n)
        self.dynamic(paths)
        src=(self.source/'task/dynamics.py').read_text()
        self.init=textwrap.dedent(src[src.index('        self.view=tensors.create_'):src.index('        if boundary is not None:')])
        src=(self.source/'task/evidence.py').read_text()
        self.sound=textwrap.dedent(src[src.index('        hits={};c_bowl='):src.index('        if not self.win:return',src.index('        hits={};c_bowl='))])
        self.sound=compile(self.sound,str(self.source/"task/evidence.py"),"exec")
        self.prior_beef=None;self.spent=set()
        self.publish652=_Publish(self.metadata,h.stage)
        # A manual induction controller. Preserve physical heat, the hot/covered
        # test and all native thermal coefficients. Do not run a demonstration
        # thermostat or stop advancing at its planned 480-second boundary.
        import inspect,types
        g=w.cook
        method=type(g).advance
        source=textwrap.dedent(inspect.getsource(method))
        begin=source.index("        if w.simmer and self.covered:")
        end=source.index("        delivered=self.watts",begin)
        source=source[:begin]+source[end:]
        term='mdt=min(dt*compress,480.-self.simmer_s) if hot else dt'
        assert source.count(term)==1
        source=source.replace(term,'mdt=dt')
        ns=method.__globals__.copy()
        exec(compile(source,inspect.getfile(method),'exec'),ns)
        g.advance=types.MethodType(ns['advance'],g)
        self.dial652=_Dial(self,['Dial2'])
    def start(self):
        self.dial652.reset()
        self._setup_reports()
        from robokitchen.renderers.audio.microphone import Microphone
        h=self.host;w=self.state
        w.sid=h.sid;w.sim=h.sim;w.engine=h.eng
        code='def tensor_reset(self,sc):\n'+''.join('    '+l+'\n' for l in self.init.splitlines())
        ns=dict(vars(self.d));exec(code,ns);ns['tensor_reset'](w,self.sc)
        w.targets.clear();w.prime_dt=0.
        self.micro=Microphone(seed=1902);self.previous=np.zeros_like(w.contact)
        self.ids=[w.index[n] for n in self.scene.FOOD]
        self.onions=w.pos[self.ids[8:20]].copy()
        w.cook.advance(w,0.,1.)
        self.initial=w.cook.ledger()['net_food_g']
        self.observe()
    def durations(self):
        w=self.state
        if w.targets or w.grip is not None or w.lift or w.compress!=1:raise RuntimeError('external controller')
        self.dial652.read()
        # 1390 W is the selected range rating. Only the actual hinge can request heat.
        w.cook.watts=1390.*self.dial652.opening('Dial2')
        w.simmer=0.<w.cook.watts<=695.
        w.cutting=True
        w.advance()
        self.host.t=w.t
        self.rows.extend([w.tick]*12)
        return ()
    def commit(self):
        self.eye=self.ears().mean(0)
        exec(self.sound,dict(np=np,w=self.state,self=self,ORIGIN=self.d.ORIGIN,PAN=self.d.PAN))
        self.pcm=self.micro.pcm[-1]
        self.observe()
    def observe(self):
        w=self.state;g=w.cook
        c=g.state();M=np.array(c['ledger']['net_food_g'])
        q=w.pos[self.ids]
        bowl=(np.linalg.norm(q[:,:2]-[.005,-.284],axis=1)<.119)&(q[:,2]>=.008)&(q[:,2]<.072)
        joined={a for z in np.flatnonzero(~w.broken[:10]) for a in self.sc.links[z][:2]}
        free=[i for i,x in enumerate(self.scene.TOFU) if x not in joined and M[i]>0]
        present=[self.scene.TOFU[i] for i in free if bowl[i]]
        if self.prior_beef is None and np.all(c['in_pan'][20:]):self.prior_beef=q[20:,:2].copy()
        moved=np.linalg.norm(q[20:,:2]-self.prior_beef,axis=1).mean()*1000 if self.prior_beef is not None else 0.
        left=bowl[20:]&(q[20:,1]<-.284)
        vals=dict(intact_tofu_blocks=int(not np.any(w.broken[:10])),browned_beef_g=np.dot(M[20:],g.brown[20:]),
            tofu_in_pan=np.count_nonzero(c['in_pan'][:8]),onion_mm=1000*np.abs(np.diff(self.onions[:,0])).mean() if w.broken[10:].all() else 0.,
            blot_gain_g=g.paper_g,fresh_tofu_pieces=len(free),skimmed_foam_g=g.foam_waste,beef_moved_mm=moved,
            covered_simmer_s=g.simmer_s,separate_beef_g=M[20:][left].sum() if np.all(bowl[:20]&(q[:20,1]>-.284)) else 0.,
            soft_onion_g=np.dot(M[8:20]*bowl[8:20],g.soft[8:20]),broth_in_dish_g=np.dot(g.bowl.lots,g.densities),
            intact_tofu_pieces=len(present))
        lots={}
        for i,name in enumerate(('oil','water','sake','sugar','triple concentrate mentsuyu')):
            scale=1 if name=='water' else 15
            lots[name]=dict(unit='ml' if scale==1 else 'tbsp',issued=g.issued[i]/scale,used=(g.issued[i]-g.left[i])/scale,remaining=g.left[i]/scale)
        self.spent.update(np.flatnonzero(bowl|c['in_pan']))
        for name,a,b in [('thin beef',20,32),('onion',8,20),('firm tofu',0,8)]:
            q0=sum(self.initial[a:b]);amount=sum(self.initial[i] for i in range(a,b) if i in self.spent)
            lots[name]=dict(unit='g',issued=q0,remaining=q0-amount,used=amount)
        N=w.contact[self.ids]
        self.snapshot(vals,lots=lots,served_ids=present,assist_N=sum(self.loads().values()),
            min_support_N=max(0.,N[:8,2].min()),max_speed_m_s=np.linalg.norm(w.vel[self.ids,:3],axis=1).max(),
            pos_m=w.pos,react_N=w.contact,core_C=g.core,pan_C=g.pan.temp,bowl_C=g.bowl.temp,
            plate_C=g.plate,cut_work_J=w.cutwork,broken=w.broken,food_g=M,meal_clock_s=g.material_s,
            pan_ml=g.pan.lots,bowl_ml=g.bowl.lots,backend_steps=getattr(w,'actual_substeps',0))
    def controls652(self):
        c=self.state.cook
        return dict(degrees=self.dial652.deg,request_W=c.watts,plate_C=c.plate,
                    liquid_C=c.pan.temp,input_J=c.input_J)
    def paint(self):
        c=self.state.cook
        c.publish(c.prepare_food())
        self.publish652.publish()
    def surface(self):
        c=self.state.cook;m=self.scene
        out={m.ROOT+n:c.surf[i]+273.15 for i,n in enumerate(m.FOOD)}
        out.update({m.FIX+'/Pan':c.plate+273.15,m.FIX+'/Pan/freeSurface':c.pan.temp+273.15,m.FIX+'/Bowl/freeSurface':c.bowl.temp+273.15,
            m.ROOT+'lid':c.lid_C+273.15})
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
                lib=Path(tmp)/'_arm03C1648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm03C1648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('03C1 original ordered reports',exc,flush=True)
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
        print('03C1 ordered arm traversal',self._v3 is not None,flush=True)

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
