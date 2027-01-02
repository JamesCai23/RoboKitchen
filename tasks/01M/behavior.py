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

TASK='01M'
REVISION='sink8'

_REPORT="// Only public CPython interfaces into the SDK vector objects.\n// Compiled with -ffp-contract=off -fno-fast-math -fno-builtin-pow.\n#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n#include <cmath>\n#include <algorithm>\n#include <exception>\nnamespace {\nstruct Error {};\nvoid ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,\"01M malformed contact\");throw Error{};}}\nstruct Own {\n    PyObject* v;\n    explicit Own(PyObject* p):v(p){ok(p!=nullptr);}\n    ~Own(){Py_DECREF(v);}\n    Own(const Own&)=delete;\n    operator PyObject*()const{return v;}\n};\nstruct Field {\n    Own key;\n    Field(const char* k):key(PyUnicode_FromString(k)){}\n    PyObject* attr(PyObject* o)const{return PyObject_GetAttr(o,key);}\n    long get(PyObject* o)const{Own a(attr(o));auto x=PyLong_AsLong(a);ok(!PyErr_Occurred());return x;}\n};\nPyObject* at(PyObject* t,int j){auto p=PyTuple_GetItem(t,j);ok(p!=nullptr);return p;}\ndouble num(PyObject* p){auto d=PyFloat_AsDouble(p);ok(!PyErr_Occurred());return d;}\nPyObject* lookup(PyObject* d,PyObject* k){auto p=PyDict_GetItemWithError(d,k);ok(!PyErr_Occurred());return p;}\nstruct Vec {\n    Field x{\"x\"},y{\"y\"},z{\"z\"},state{\"__getstate__\"};\n    PyObject* fast;\n    void read(PyObject* obj,double* r){\n        if(fast!=Py_None && Py_TYPE(obj)==(PyTypeObject*)fast){\n            Own tuple(PyObject_CallMethodNoArgs(obj,state.key));\n            for(int i=0;i<3;++i)r[i]=num(at(tuple,i));\n        }else{\n            Own a(x.attr(obj)),b(y.attr(obj)),c(z.attr(obj));r[0]=num(a);r[1]=num(b);r[2]=num(c);\n        }\n    }\n};\n\n\nPyObject* collect(PyObject*,PyObject* args)try{\n    PyObject *headers,*data,*cache,*resolve,*host,*touch,*vector,*records;\n    if(!PyArg_ParseTuple(args,\"OOOOOOOO\",&headers,&data,&cache,&resolve,&host,&touch,&vector,&records))return nullptr;\n    Field size(\"num_contact_data\"),offset(\"contact_data_offset\"),a(\"actor0\"),b(\"actor1\"),\n        ca(\"collider0\"),cb(\"collider1\"),imp(\"impulse\"),pos(\"position\"),normal(\"normal\"),sep(\"separation\");\n    Own it(PyObject_GetIter(headers)),points(PyObject_GetIter(data));\n    Vec vec;vec.fast=vector;\n    long count=PyObject_Length(data),cursor=0;\n    ok(count>=0);\n    while(auto next=PyIter_Next(it)){\n        Own hdr(next);\n        long n=size.get(hdr);if(!n)continue;\n        long start=offset.get(hdr);ok(n>0&&start>=0&&start<=count-n);\n        Own i(a.attr(hdr)),j(b.attr(hdr)),c1(ca.attr(hdr)),c2(cb.attr(hdr)),key(PyTuple_Pack(4,i.v,j.v,c1.v,c2.v));\n        auto desc=lookup(cache,key);\n        if(!desc){\n            Own x(PyObject_CallFunctionObjArgs(resolve,key.v,NULL));desc=lookup(cache,key);ok(desc);\n        }\n        auto pair=at(desc,0),touches=at(desc,1),body=at(desc,2),label=at(desc,3);\n        for(int j=0;j<PyTuple_GET_SIZE(touches);++j)ok(PySet_Add(touch,at(touches,j))==0);\n        auto old=pair==Py_None?nullptr:lookup(host,pair);\n        auto where=old?at(old,1):Py_None;\n        double total=old?num(at(old,0)):0.,xyz[3]{};\n        bool changed=false;\n        PyObject* row=nullptr;\n        double best=-1,penetration=0.;\n        if(body!=Py_None){\n            row=lookup(records,label);\n            if(!row){\n                Own init(Py_BuildValue(\"[[][]Odd]\",Py_None,-1.,0.));\n                ok(!PyDict_SetItem(records,label,init));row=init.v;\n            }\n            best=num(PyList_GetItem(row,3));penetration=num(PyList_GetItem(row,4));\n        }\n        for(long k=start;k<start+n;k++){\n            Own point(k==cursor?PyIter_Next(points.v):PySequence_GetItem(data,k));\n            cursor+=(k==cursor);\n            if(!row && pair==Py_None)continue;\n            Own force(imp.attr(point));double x[3];vec.read(force,x);\n            double location[3];bool have=false;\n            if(pair!=Py_None){\n                double mag=std::sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);\n                if(mag>total || (!changed && where==Py_None)){\n                    Own p(pos.attr(point));vec.read(p,location);have=changed=true;\n                    for(int j=0;j<3;++j)xyz[j]=location[j];\n                }\n                total+=mag;\n            }\n            if(row){\n                Own nd(normal.attr(point)),ds(sep.attr(point));double v[3];vec.read(nd,v);\n                const double axis=x[0]*v[0]+x[1]*v[1]+x[2]*v[2],d=std::abs(axis);\n                double t[3];for(int j=0;j<3;++j)t[j]=x[j]-axis*v[j];\n                double slide=std::sqrt(t[0]*t[0]+t[1]*t[1]+t[2]*t[2]);\n                double depth=std::max(0.,-num(ds));\n                Own dn(PyFloat_FromDouble(d)),dt(PyFloat_FromDouble(slide));\n                ok(!PyList_Append(PyList_GET_ITEM(row,0),dn));\n                ok(!PyList_Append(PyList_GET_ITEM(row,1),dt));\n                if(depth>penetration)penetration=depth;\n                if(d>best){\n                    if(!have){Own p(pos.attr(point));vec.read(p,location);}\n                    best=d;\n                    auto chosen=Py_BuildValue(\"(O(ddd)(ddd)ddd)\",body,location[0],location[1],location[2],-v[0],-v[1],-v[2],d,slide,depth);\n                    ok(chosen);ok(!PyList_SetItem(row,2,chosen));\n                }\n            }\n        }\n        if(row){\n            ok(!PyList_SetItem(row,3,PyFloat_FromDouble(best)));\n            ok(!PyList_SetItem(row,4,PyFloat_FromDouble(penetration)));\n        }\n        if(pair!=Py_None){\n            Own value(changed?Py_BuildValue(\"(d(ddd))\",total,xyz[0],xyz[1],xyz[2]):Py_BuildValue(\"(dO)\",total,where));\n            ok(!PyDict_SetItem(host,pair,value));\n        }\n    }\n    ok(!PyErr_Occurred());Py_RETURN_NONE;\n}catch(Error&){return nullptr;}catch(...){PyErr_SetString(PyExc_RuntimeError,\"01M contact reduction failed\");return nullptr;}\nPyMethodDef methods[]={{\"collect\",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};\nPyModuleDef m={PyModuleDef_HEAD_INIT,\"_water650\",nullptr,-1,methods};\n}\nPyMODINIT_FUNC PyInit__water650(){return PyModule_Create(&m);}\n"

def load_water650(d):
    import sysconfig,subprocess,tempfile
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        src=Path(tmp)/'water.cpp'
        src.write_text(_REPORT)
        lib=Path(tmp)/'_water650.so'
        inc=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
        subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                        '-fPIC','-shared',*['-I'+str(v)for v in inc],str(src),'-o',str(lib)],
                       check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
        spec=importlib.util.spec_from_file_location('_water650',lib)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

class Bridge:
    """PhysX is the sole stepper. LiveSink handles inertia, fluid and thermal terms."""
    def __init__(self,adapter):
        self.ad=adapter
        self.h=adapter.host
        self.lib=adapter.code
        self.t=0.
        self.ids={p:T.sdfPathToInt(p) for p in adapter.paths}
        self.samples={}
        self.routes={}
        self.reducer=load_water650(self.h.out)
        self.last_pose=None
        self.addresses=list(self.ids)
        self.latest={}
        h=self.h
        # Combine the two callback reductions, preserving their original order.
        self.combine=bool(getattr(h,"independent",False) and getattr(h,"food",None) is None
            and getattr(h,"microphone",None) is None and getattr(h,"subscription",None) is not None
            and all(hasattr(h,k) for k in ("hits","actor_paths","touch"))
            and any(cls.__name__=="ArmKitchen" and "_contacts" in cls.__dict__ for cls in type(h).__mro__))
        if self.combine:h.subscription=None
        from carb import Float3
        v=Float3(-1.,1.75,.0001)
        self.xyz=Float3.__getstate__ if hasattr(Float3,'__getstate__') and v.__getstate__()==(v.x,v.y,v.z) else lambda a:(a[0],a[1],a[2])
        self.fast=Float3 if self.xyz is Float3.__getstate__ else None
        self.subscription=self.h.sim.subscribe_contact_report_events(self.recv)
        if self.subscription is None:raise RuntimeError('contact telemetry unavailable')
        self.error=None
        self.read(None)
    def read(self,dt):
        from scipy.spatial.transform import Rotation
        px=self.h.eng.get_rigidbody_transformation
        mats=[px(path) for path in self.addresses]
        if not all(q['ret_val'] for q in mats):raise RuntimeError('missing live pose')
        x=np.array([q['position'][:] for q in mats])
        raw=np.array([q['rotation'][:] for q in mats])
        R=Rotation.from_quat(raw)
        q=raw[:,[3,0,1,2]].copy()
        if dt is None:v=w=np.zeros_like(x)
        else:
            ox,old=self.last_pose
            local=self.local
            w=(R*old.inv()).as_rotvec()/dt
            v=(x-ox+R.apply(local)-old.apply(local))/dt
        self.last_pose=(x,R)
        self.current=(x,q,w,v,R.as_matrix())
        self.samples=dict(zip(self.addresses,zip(x,q,w,v)))
    def update(self,s):
        d=s.d
        d.time,d.qpos[0],d.qvel[0],_=self.state()
        if not hasattr(self,'indices'):
            self.indices=np.array([s.bodies[n]for n in self.lib.DYNAMIC])
            self.local=s.m.body_ipos[self.indices]
        sel=self.indices
        x,q,w,v,rot=self.current
        d.xpos[sel]=x;d.xquat[sel]=q;d.xmat[sel]=rot.reshape(len(x),9)
        d.xipos[sel]=x+(rot@self.local[...,None])[...,0]
        d.cvel[sel,:3]=w;d.cvel[sel,3:]=v
    def state(self):
        _,q,w,_=self.samples['/World/Recovery/Tap']
        return self.t,2*math.atan2(q[1],q[0]),w[0],self.samples
    def route(self,ids):
        a,b,ca,cb=(str(T.intToSdfPath(k)) for k in ids)
        def short(p):return p.split('/')[3] if p.startswith('/World/Recovery/') else 'world'
        m,n=short(a),short(b)
        pair=tuple(sorted((a.rsplit('/',1)[-1],b.rsplit('/',1)[-1]))) if self.combine and a!=b else None
        touch=tuple(p.rsplit('/',1)[-1]for p in (a,b) if p.startswith('/World/robot_')) if self.combine and '/World/fridge' in (a,b) else ()
        contacts=None if m==n else (m,n,m+'_'+ca.rsplit('/',1)[-1],n+'_'+cb.rsplit('/',1)[-1])
        if self.combine:self.h.actor_paths.update({ids[0]:a,ids[1]:b})
        result=(pair,touch,contacts,'|'.join(sorted((m,n))) if contacts else None)
        self.routes[ids]=result
        return result
    def recv(self,headers,data):
        try:
            self.reducer.collect(headers,data,self.routes,self.route,self.h.hits,self.h.touch,self.fast,self.latest)
        except Exception as exc:self.error=exc
    def step(self,dt,wrenches,valve_torque_Nm):
        if valve_torque_Nm:raise ValueError('unexpected valve drive')
        s=self.ad.state
        h=self.h
        for path,w in wrenches.items():
            point=s.d.body(path.rsplit('/',1)[-1]).xipos
            if np.any(w[:3]):h.sim.apply_force_at_pos(h.sid,self.ids[path],tuple(w[:3]),tuple(point))
            if np.any(w[3:]):h.sim.apply_torque(h.sid,self.ids[path],tuple(w[3:]))
        self.latest={}
        h.sim.simulate(dt,h.t)
        h.sim.fetch_results()
        if self.error:raise self.error
        h.t+=dt
        self.t+=dt
        self.read(dt)
        self.ad.rows.append(dt)
        return self.latest

class Adapter(Base):
    steps_per_tick=20
    probe='/World/Recovery/M4'
    def install(self):
        self.code=self.native('isaac')
        self.paths=[self.code.BASE+n for n in self.code.DYNAMIC]
        self.dynamic(self.paths)
        self.mapping=self.code.validate(self.host.stage)
        for p in self.paths:
            prim=self.host.stage.GetPrimAtPath(p)
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            X.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        for p in self.host.stage.Traverse():
            if str(p.GetPath()).startswith(self.code.BASE) and p.HasAPI(P.CollisionAPI):
                a=X.PhysxCollisionAPI.Apply(p)
                a.CreateRestOffsetAttr(0.)
                a.CreateContactOffsetAttr(.00015)
        if not P.Joint.Get(self.host.stage,self.code.BASE+'Valve').GetJointEnabledAttr().Get():
            raise RuntimeError('valve disabled')
    def start(self):
        h=self.host
        self.meter=Bridge(self)
        DYNAMIC,BASE,Contact,names=self.code.DYNAMIC,self.code.BASE,self.code.Contact,self.code.names
        class BatchedPose(self.code.LiveSink):
            def advance(self):
                dt=self.m.opt.timestep
                wrenches={BASE+n:self.d.xfrc_applied[self.bodies[n]].copy() for n in DYNAMIC}
                previous=self.d.time
                hits=self.host.step(dt,wrenches,float(self.d.qfrc_applied[0]))
                self.refresh()
                assert abs(self.d.time-previous-dt)<1e-6
                for pair,(ns,ts,peak,best,deep) in hits.items():
                    body,*detail=peak
                    c=Contact(*body,*detail)
                    if c.body_a not in self.bodies or c.body_b not in self.bodies:raise RuntimeError('unmapped contact')
                    impulse=sum(ns)
                    self.max_pen=max(self.max_pen,deep)
                    rec=self.events.setdefault(pair,dict(normal_Ns=0.,sliding_Ns=0.,peak_N=0.,first=self.contact_step))
                    rec['last']=self.contact_step
                    rec['normal_Ns']+=impulse;rec['sliding_Ns']+=sum(ts)
                    for body,sign in ((c.body_a,-1),(c.body_b,1)):
                        if body not in names:continue
                        if 'Colander' in (c.body_a,c.body_b):self.support[names.index(body)]+=impulse
                        if impulse/dt>=rec['peak_N']:
                            b=self.d.body(body);R=b.xmat.reshape(3,3)
                            rec[body]=dict(local=(R.T@(c.xyz-b.xpos)).tolist(),inward=(R.T@(sign*np.array(c.normal))).tolist(),depth_m=c.penetration_m)
                    if impulse/dt>=rec['peak_N']:
                        rec.update(peak_N=impulse/dt,point=c.xyz,geoms=[c.collider_a,c.collider_b],normal=c.normal,peak_at=self.contact_step)
            def refresh(s):s.host.update(s)
        self.state=BatchedPose(self.meter)
        if self.state.dt!=.0025:raise RuntimeError('wrong solver step')
        self.camera=self.native('camera').Camera(h.out,h.stage)
        self.sound=self.native('sound').Acoustics(self.state)
        self.sound.pan=lambda p:.54/(.16+np.linalg.norm(self.ears()-p,axis=1))
        self.values()
    def durations(self):
        # The native 20-step loop controls refinement and calls the synchronous
        # Bridge.step method once per physical substep. Room must not step twice.
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected tick')
        self.pending=True
        self.state.step()
        self.pending=False
        return ()
    def values(self):
        s=self.state
        v=s.read()
        ids=v['colander_ids']
        def impulse(pair):return s.events.get(pair,{}).get('normal_Ns',0.)
        items={}
        for i,k in enumerate(self.code.names):
            f=min(impulse('Colander|'+k),s.support[i])*20
            p=s.d.xipos[s.bodies[k]]
            insink=abs(p[0]-.72)<.4105 and .0045<p[1]<.549 and p[2]<.91
            items[k]=dict(kind='button_mushroom',origin='sink',zone='colander' if k in ids else ('sink' if insink else 'other'),support_N=f)
        self.snapshot(v,items=items,assist_N=sum(self.loads().values()),
            support_N=20*min(impulse('Basin|Basket'),impulse('Cup|Plug')),
            valve_rad=s.d.qpos[0],temperatures_C=s.temps)
    def finish_tick(self):
        if (self.pending or self.host.tick!=self.tick+1 or self.state.tick!=self.host.tick
                or not math.isclose(sum(self.rows),.05)):raise RuntimeError('missing native substeps')
        self.tick=self.host.tick
        self.pcm=self.sound.block(self.state)
        self.values()
        self.rows.clear()
    def paint(self):
        params,config,jet,pose=self.camera.expose(self.state)
        meshes=self.camera.deformed(params,config,jet,pose)
        for idx,v in meshes.items():
            if self.camera.entries[idx][0]=='Water':v[:,2]+=config[7]-.032
        from pxr import Usd,UsdGeom,Vt,Sdf
        stage=self.host.stage
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            if not hasattr(self,'view650'):
                self.view650={}
                self.mem650={}
                for i in meshes:
                    path,_=self.mapping[str(i)]
                    node=UsdGeom.Mesh.Get(stage,path)
                    self.view650[i]=(node.CreatePointsAttr(),node.CreateNormalsAttr(),
                        node.GetPrim().CreateAttribute('recovery:temperatureC',Sdf.ValueTypeNames.Float))
                    if path.endswith(('/Return','/Spray')):node.MakeVisible()
            with Sdf.ChangeBlock():
                for i,v in meshes.items():
                    attrs=self.view650[i]
                    # Deform the full set before comparing with the last publication.
                    last=self.mem650.get(i)
                    use=last is None or not np.array_equal(last.view('u4'),v.view('u4'))
                    if use:
                        attrs[0].Set(Vt.Vec3fArray.FromNumpy(v[:,:3].copy()))
                        attrs[1].Set(Vt.Vec3fArray.FromNumpy(v[:,3:].copy()))
                        self.mem650[i]=v.copy()
                    attrs[2].Set(float(params[i,15]))
            if os.getenv('VALIDATE650')=='1':
                for i,v in meshes.items():
                    a,b,t=self.view650[i]
                    assert np.array_equal(a.Get(),v[:,:3]) and np.array_equal(b.Get(),v[:,3:])
                    assert np.float32(t.Get())==np.float32(params[i,15])
    def surface(self):
        self.ready()
        values=self.camera.temperatures(self.state)
        return {path:273.15+float(values[int(i)]) for i,(path,_) in self.mapping.items()}
