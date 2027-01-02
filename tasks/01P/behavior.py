"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,np.ndarray) and obj.dtype.kind in 'biuf':
        if obj.dtype.kind=='f' and not np.isfinite(obj).all():
            raise ValueError('nonfinite sensor value')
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

TASK='01P'
REVISION='slice107'
_REPORT_MODULE="// Only public CPython interfaces into the SDK vector objects.\n// Compiled with -ffp-contract=off -fno-fast-math -fno-builtin-pow.\n#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n#include <cmath>\n#include <algorithm>\n#include <exception>\nnamespace {\nstruct Error {};\nvoid ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,\"01P malformed contact\");throw Error{};}}\nstruct Own {\n    PyObject* v;\n    explicit Own(PyObject* p):v(p){ok(p!=nullptr);}\n    ~Own(){Py_DECREF(v);}\n    Own(const Own&)=delete;\n    operator PyObject*()const{return v;}\n};\nstruct Field {\n    Own key;\n    Field(const char* k):key(PyUnicode_FromString(k)){}\n    PyObject* attr(PyObject* o)const{return PyObject_GetAttr(o,key);}\n    long get(PyObject* o)const{Own a(attr(o));auto x=PyLong_AsLong(a);ok(!PyErr_Occurred());return x;}\n};\nPyObject* at(PyObject* t,int j){auto p=PyTuple_GetItem(t,j);ok(p!=nullptr);return p;}\ndouble num(PyObject* p){auto d=PyFloat_AsDouble(p);ok(!PyErr_Occurred());return d;}\nPyObject* lookup(PyObject* d,PyObject* k){auto p=PyDict_GetItemWithError(d,k);ok(!PyErr_Occurred());return p;}\nstruct Vec {\n    Field x{\"x\"},y{\"y\"},z{\"z\"},state{\"__getstate__\"};\n    PyObject* fast;\n    void read(PyObject* obj,double* r){\n        if(fast!=Py_None && Py_TYPE(obj)==(PyTypeObject*)fast){\n            Own tuple(PyObject_CallMethodNoArgs(obj,state.key));\n            for(int i=0;i<3;++i)r[i]=num(at(tuple,i));\n        }else{\n            Own a(x.attr(obj)),b(y.attr(obj)),c(z.attr(obj));r[0]=num(a);r[1]=num(b);r[2]=num(c);\n        }\n    }\n};\nPyObject* collect(PyObject*,PyObject* args)try{\n    PyObject *headers,*data,*cache,*resolve,*host,*touch,*vector;\n    if(!PyArg_ParseTuple(args,\"OOOOOOO\",&headers,&data,&cache,&resolve,&host,&touch,&vector))return nullptr;\n    Field size(\"num_contact_data\"),offset(\"contact_data_offset\"),a(\"actor0\"),b(\"actor1\"),imp(\"impulse\"),pos(\"position\"),norm(\"normal\");\n    Own it(PyObject_GetIter(headers)),points(PyObject_GetIter(data));\n    Vec vec;vec.fast=vector;\n    long count=PyObject_Length(data),cursor=0;\n    ok(count>=0);\n    while(auto next=PyIter_Next(it)){\n        Own hdr(next);\n        long n=size.get(hdr);if(!n)continue;\n        long start=offset.get(hdr);ok(n>0&&start>=0&&start<=count-n);\n        Own i(a.attr(hdr)),j(b.attr(hdr)),key(PyTuple_Pack(2,i.v,j.v));\n        auto desc=lookup(cache,key);\n        if(!desc){\n            Own x(PyObject_CallFunctionObjArgs(resolve,i.v,j.v,NULL));\n            desc=lookup(cache,key);ok(desc!=nullptr);\n        }\n        auto pair=at(desc,0),robot=at(desc,1);\n        if(robot!=Py_None)ok(PySet_Add(touch,robot)==0);\n        auto old=pair==Py_None?nullptr:lookup(host,pair);\n        auto where=old?at(old,1):Py_None;\n        double total=old?num(at(old,0)):0.,xyz[3]{};\n        bool changed=false;\n        for(long k=start;k<start+n;k++){\n            Own pt(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));\n            if(k==cursor)++cursor;\n            Own u(imp.attr(pt));\n            double v[3],p[3];vec.read(u,v);\n            const double mag=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);\n            const bool change=pair!=Py_None&&(mag>total||(!changed&&where==Py_None));\n            total+=mag;\n            if(change){\n                Own loc(pos.attr(pt));vec.read(loc,xyz);\n                changed=true;\n            }\n        }\n        if(pair!=Py_None){\n\n            Own loc(changed?Py_BuildValue(\"(ddd)\",xyz[0],xyz[1],xyz[2]):Py_NewRef(where));\n            Own value(Py_BuildValue(\"(dO)\",total,loc.v));ok(PyDict_SetItem(host,pair,value)==0);\n        }\n    }\n    ok(!PyErr_Occurred());Py_RETURN_NONE;\n}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}\nPyMethodDef methods[]={{\"collect\",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};\nPyModuleDef module={PyModuleDef_HEAD_INIT,\"_island650\",nullptr,-1,methods};\n}\nPyMODINIT_FUNC PyInit__island650(){return PyModule_Create(&module);}\n"

class Adapter(Base):
    def _setup_reports(self):
        import subprocess,sysconfig,tempfile
        h=self.host;k=self.state
        if not (h.independent and h.subscription is not None and
                h.food is None and h.microphone is None and
                any(v.__name__=='ArmKitchen' and '_contacts' in vars(v) for v in type(h).__mro__)):
            return
        try:
            with tempfile.TemporaryDirectory(dir=h.out) as tmp:
                src=Path(tmp)/'fold.cpp'
                src.write_text(_REPORT_MODULE)
                lib=Path(tmp)/'_island650.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fno-builtin-pow',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib)],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_island650',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('01P original arm callback',exc,flush=True)
            return
        self._v3=None
        try:
            from carb import Float3
            tests=[Float3(*x)for x in ((0.,0.,0.),(1e-10,-.05,.05))]
            if all(v.__getstate__()==(v.x,v.y,v.z)for v in tests):self._v3=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
        self._pairs={}
        self._report_error=None
        # Consume the same arm events and leave all other subscribers alone.
        combined=h.sim.subscribe_contact_report_events(self._on_contacts)
        h.subscription=None
        h.subscription=combined
        print('01P ordered contact readout',self._v3 is not None,flush=True)
    def _resolve(self,i,j):
        k=self.state;h=self.host
        paths=[]
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            path=h.actor_paths[a]
            paths.append(path)

        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in set(paths)))
        tag=next((p.split('/')[-1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        self._pairs[i,j]=(pair if len(pair)==2 else None,tag)
    def _on_contacts(self,headers,data):
        h=self.host
        try:self._reports.collect(headers,data,self._pairs,self._resolve,h.hits,h.touch,self._v3)
        except Exception as exc:self._report_error=exc

    probe='/Island/tub_a'
    steps_per_tick=25
    def install(self):
        from pxr import Usd,UsdGeom as G
        import inspect,textwrap
        h=self.host;s=h.stage
        self.dynamic(['/World/tap','/World/faucet'])
        for path in ('/World/tap','/World/faucet'):X.PhysxContactReportAPI.Apply(s.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        # The stock actuator in the task was servo-driven. Keep the physical
        # lever and its end stops. No automatic flow target.
        joint=s.GetPrimAtPath('/World/tap/joint')
        for key in ('damping','stiffness','maxForce'):
            joint.GetAttribute('drive:angular:physics:'+key).Set(0.)
        mod=self.native('native')
        src=inspect.getsource(mod.load)
        old="Path(__file__).resolve().parents[1]/('r107_'+key+'.so')"
        if src.count(old)!=1:raise RuntimeError('native output path changed')
        ns=dict(vars(mod),local=h.out)
        exec(src.replace(old,"local/('r107_'+key+'.so')"),ns)
        mod.load=ns['load']
        M=self.M=self.native('host')
        self.plumbing=self.native('plumbing')
        self.instrument=self.native('instruments')
        # Append non-integrated jaw colliders to each native cut topology.
        # The stock island USD is display-only. No second solver owns it.
        self.fingers=[]
        xml=''
        cache=G.BBoxCache(0,['guide','default','proxy','render'])
        for side in ('fl','fr'):
            for j in ('7','8'):
                key='robot_'+side+'_link'+j
                p=s.GetPrimAtPath('/World/'+key)
                boxes=[cache.ComputeRelativeBound(g,p).ComputeAlignedRange() for g in Usd.PrimRange(p,Usd.TraverseInstanceProxies()) if g.HasAPI(P.CollisionAPI)]
                if not boxes:raise RuntimeError('jaw geometry')
                self.fingers.append(key)
                xml+='<body mocap="true" name="'+key+'" pos="0 0 3">'
                for box in boxes:
                    a,b=np.array(box.GetMin()),np.array(box.GetMax())
                    xml+='<geom type="box" pos="'+M.fmt((a+b)*.5)+'" size="'+M.fmt((b-a)*.5)+'" contype="4" conaffinity="3"/>'
                xml+='</body>'
        src=inspect.getsource(M.compile_world)
        if src.count('{world}</worldbody>')!=1:raise RuntimeError('check island compiler')
        ns=dict(vars(M),jaws=xml)
        exec(src.replace('{world}</worldbody>','{world}{jaws}</worldbody>'),ns)
        M.compile_world=ns['compile_world']
        # The native demonstration supplies a seam hint and an independent
        # counterhold. Use observed knife geometry for seam choice and no
        # external counterhold. The intact stock must bear the physical load.
        src=textwrap.dedent(inspect.getsource(M.Host.edge))
        i=src.index('    # External counterhold');j=src.index('    for ix,sg',i)
        exec(src[:i]+src[j:],ns)
        self.edge=ns['edge']
        self.state=M.Host()
        # Cache identifiers only. Every mocap pose, applied load and position
        # is read again on each 2 ms coupled physics step.
        self._jaw_model=None
        self._paths=tuple('/World/'+name for name in self.fingers)
        self._p=np.empty((len(self.fingers),3))
        self._q=np.empty((len(self.fingers),4))
        self._matrix_known='assume_valid' in inspect.signature(M.Rotation.from_matrix).parameters
        self.list_seams=list(M.ordered())
        self.draw=self.native('kit').Mirror(s)
        self.touch={}
        self.samples=[]
        self.arm_loads=[]
        self.tare_history=[[],[]]
        self.mic=self.instrument.Microphones()
        self.mic.buffer=np.zeros((22000,2))
        self.mic.spatial=self.spatial
    def spatial(self,src,q,at):
        pos=q+self.M.SHIFT
        for j,ear in enumerate(self.ears()):
            r=max(.01,np.linalg.norm(pos-ear))
            start=at+int(48000*r/343.)
            self.mic.buffer[start:start+len(src),j]+=src*(.79/r)
    def loads(self):
        return {**super().loads(),**self.touch}
    def probe_pose(self):
        from scipy.spatial.transform import Rotation
        p,R=self.state.pose('tub_a')
        return np.r_[self.M.SHIFT+p*.001,Rotation.from_matrix(R).as_quat()].tolist()
    def start(self):
        h=self.host
        self._report_error=None
        self._setup_reports()
        self.tap=self.plumbing.Plumbing(h.stage,h.sid,h.sim,h.eng)
        self.zero_angle=self.plumbing.angle(self.plumbing.pose(h.eng,'/World/tap')[1])
        self.state.contacts={}
        self.state.forces={}
        self.observe()
    def _bind_jaws(self,s):
        indices=[s.m.body(k).id for k in self.fingers]
        self._mocap=s.m.body_mocapid[indices].copy()
        if np.any(self._mocap<0) or len(set(self._mocap))!=len(indices):
            raise ValueError('bad jaw mapping')
        self._jaw_geom=np.isin(s.m.geom_bodyid,indices)
        self._jaw_model=s.m
        self._check_jaws=self.steps_per_tick
        self._scalar=False

    def _jaw_poses(self,s):
        # Perform the same two SciPy conversions as Kitchen.read + M.quat
        # on a batch of four. The matrices here come from normalized
        # rotations, hence are already orthogonal. This preserves even
        # SciPy's quaternion sign choice for the native mocap solver.
        R=self.M.Rotation
        if not self._scalar:
            read=self.host.eng.get_rigidbody_transformation
            for i,path in enumerate(self._paths):
                v=read(path)
                if not v.get('ret_val'):raise RuntimeError('missing jaw '+path)
                p=v['position'];q=v['rotation']
                self._p[i]=p[0],p[1],p[2]
                self._q[i]=q[0],q[1],q[2],q[3]
            matrices=R.from_quat(self._q).as_matrix()
            values=R.from_matrix(matrices,assume_valid=True) if self._matrix_known else R.from_matrix(matrices)
            q=values.as_quat()[:,[3,0,1,2]]
            p=self._p-self.M.SHIFT
        if self._scalar or self._check_jaws:
            exact=[self.host.read(name) for name in self.fingers]
            ep=np.array([a-self.M.SHIFT for a,b in exact])
            eq=np.array([self.M.quat(b) for a,b in exact])
            if self._scalar or not (np.array_equal(p,ep) and np.array_equal(q,eq)):
                self._scalar=True
                p,q=ep,eq
            elif self._check_jaws:self._check_jaws-=1
        s.d.mocap_pos[self._mocap]=p
        s.d.mocap_quat[self._mocap]=q

    def pre_mj(self,s):
        M=self.M
        if self._jaw_model is not s.m:self._bind_jaws(s)
        self._jaw_poses(s)
        # Check all physically reachable seams for contact. No phase or time trigger.
        _,Q=s.pose('knife')
        if Q[2,2]>=.999:
            for seam in self.list_seams:
                if seam in s.broken:continue
                o,_,_=M.quadrature(seam)
                g=s.group(o)
                if len(g)<2 or (seam[2]!='x' and any('_q' not in k for k in g)):continue
                left,right=M.split(g,seam)
                if not left or not right:continue
                self.edge(s,seam)
                if s.cut:break
    def post_mj(self,s):
        M=self.M;h=self.host
        # Query the public structured contact list. Non-jaw contacts remain
        # in the solver and all native contact instruments. Keep encounter order.
        if self._jaw_model is not s.m:self._bind_jaws(s)
        contacts=s.d.contact
        if hasattr(contacts,'geom'):
            geoms=contacts.geom
            ordered=np.flatnonzero(self._jaw_geom[geoms[:,0]]|self._jaw_geom[geoms[:,1]])
        else:ordered=range(s.d.ncon)
        for j in ordered:
            j=int(j)
            c=s.d.contact[j]
            names=[s.names[s.m.geom_bodyid[id]] for id in c.geom]
            if not any(n in self.fingers for n in names) or c.efc_address<0:continue
            a=0 if names[0] in self.fingers else 1
            key=names[a];obj=s.gnames[c.geom[1-a]]
            wrench=np.zeros(6)
            M.mj.mj_contactForce(s.m,s.d,j,wrench)
            if wrench[0]<=0:continue
            R=c.frame.reshape(3,3).T*(1 if a else -1)
            force=R@wrench[:3];tau=R@wrench[3:]
            site=c.pos+M.SHIFT
            body=T.sdfPathToInt('/World/'+key)
            h.sim.apply_force_at_pos(h.sid,body,tuple(force),tuple(site))
            if np.any(tau):h.sim.apply_torque(h.sid,body,tuple(tau))
            self.touch[obj]=self.touch.get(obj,0.)+np.linalg.norm(force)*M.DT*20
            self.arm_loads.append(dict(sub=s.offset,finger=key,object=obj,site_m=site,force_on_arm_N=force,torque_Nm=tau))
        h.sim.simulate(M.DT,h.t);h.sim.fetch_results();h.t+=M.DT
        if self._report_error is not None:raise RuntimeError("arm contact error") from self._report_error
        p,q=self.plumbing.pose(h.eng,'/World/tap')
        angle=self.plumbing.angle(q)
        ml_s=148.*np.clip((angle-.02)*1.025,0.,.84)
        self.rows.append(dict(angle_rad=angle,rate_ml_s=ml_s))
    def outlet(self):
        p,q=self.plumbing.pose(self.host.eng,'/World/faucet')
        self.state.outlet=(p+self.M.Rotation.from_quat(q).apply(self.tap.local)-self.M.SHIFT)*1000
        return float(np.mean([r['rate_ml_s'] for r in self.rows]))
    def durations(self):
        self.touch.clear()
        self.arm_loads.clear()
        self.state.advance({},before=self.pre_mj,after=self.post_mj,wait_flow=self.outlet)
        if abs(self.state.d.time-self.host.t)>1e-6:raise RuntimeError('island time mismatch')
        return ()
    def commit(self):
        self.pcm=self.mic.sound(self.state)
        self.observe()
    def observe(self):
        s=self.state
        obs,zones,grams=self.instrument.read(s)
        def impulse(a,b):
            c=s.contacts.get('|'.join(sorted((a,b))))
            return 20*c[0] if c else 0.
        def support(name,tub):
            c=s.contacts.get('|'.join(sorted((name,tub))))
            if not c or c[5][2]<=.9:return 0.
            if name=='world':
                x,y,z=c[4]*1000
                if not ((abs(x)<=257.5 and abs(y)<=170 and abs(z-16)<=1) or (abs(x-385)<=122 and abs(y)<=215.5 and abs(z-20)<=1)):return 0.
            return 20*c[0]*c[5][2]
        loc={k:a for a,members in zones.items() for k in members}
        scale={}
        for i,tub in enumerate(('tub_a','tub_b')):
            parts={k:grams[k] for k in zones[tub]}
            forced=bool({tub,*parts}.intersection(self.touch))
            pad=support('pad'+str(i),tub)
            q=self.tare_history[i]
            if pad>0 and not parts and not forced and abs(s.loads[i]-s.pan_mass[i]*1000)<.3:
                q.append(s.loads[i]);del q[:-4]
                if len(q)==4 and np.ptp(q)<=.2 and s.tare[i] is None:s.tare[i]=s.loads[i]
            else:q.clear()
            scale[tub]=dict(gross_g=s.raw[i],pad_N=pad,base_N=support('world',tub),empty_g=s.m.body_mass[s.ids[tub]]*1000,
                            parts_g=parts,forced=forced)
        obs=self.instrument.read(s)[0]
        items={k:dict(kind='round' if '_r' in k else 'baton',origin='courgette'+k[1],zone=loc.get(k,'-'),
                      support_N=impulse(k,loc[k]) if k in loc else 0.) for k in grams if '_r' in k or '_q' in k}
        wash=[sum(v for k,v in s.wash.items() if k in grams and k[1]==i) for i in '12']
        ends={k for k in grams if k.endswith(('tip','stem'))}
        obs.update(min_wash_ml=min(wash),min_fracture_J=min((r[2] for r in s.broken.values()),default=0.) if len(s.broken)==22 else 0.,
                   knife_rinse_ml=s.wash.get('knife',0.),knife_block_N=impulse('block','knife'),
                   min_tub_reaction_N=min(x['pad_N'] for x in scale.values()),
                   waste_captured_pct=100*sum(grams[k] for k in ends if loc.get(k)=='bin' and impulse(k,'bin')>0)/sum(grams[k] for k in ends))
        self.snapshot(obs,items=items,scale_tracks=scale,assist_N=sum(self.loads().values()),support_N=obs['min_tub_reaction_N'],
                      jet_ml_s=getattr(s,'jet',None),flow=self.rows,contacts=s.contacts,jaw_contacts=self.arm_loads,
                      temperatures_C=s.temp,pose=s.state(),broken=s.broken,washed_ml=s.wash,components=s.groups,grams=grams)
    def paint(self):self.draw.publish(self.state)
    def surface(self):
        out={'/Island/'+k:273.15+v[0] for k,v in self.state.temp.items()}
        out.update({'/World/basin':273.15+self.state.temp['sink'][0],'/Island/water':286.65})
        for j,p in enumerate(self.draw.surface.patches):
            if p.owner in self.state.temp and p.seam:
                out['/Island/'+p.owner+'/surface'+str(j)]=273.15+self.state.temp[p.owner][1]
        return out
