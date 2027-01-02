"""03E squash104. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math, os, importlib.util
from pxr import PhysicsSchemaTools as T
import importlib
import sys
import shutil
from pathlib import Path
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, Usd, PhysicsSchemaTools as PS, Vt


class Touch:
    """Independent native contact channel. Neither task state nor force labels gate collection."""
    def __init__(self,sim):
        self.cache={}
        self.events=[]
        self.error=None
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('no PhysX contact stream')

    def path(self,key):
        if key not in self.cache:self.cache[key]=str(PS.intToSdfPath(key)) if key else ''
        return self.cache[key]

    def collect(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):continue
                u,v=self.path(h.collider0),self.path(h.collider1)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=points[i]
                    x=p.position
                    q=p.impulse
                    self.events.append((u,v,[x[0],x[1],x[2]],None,[q[0],q[1],q[2]],float(p.separation)))
        except Exception as e:self.error=e

    def take(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        return events

def interactions(rows,paths):
    # Preserve signed contact vectors for auditing. Count either collider
    # order once. Only contacts with the mobile robot contribute to assist_N.
    paths=tuple(paths)
    events=[]
    total=0.
    allowed={}
    for row in rows:
        for contact in row['contacts']:
            a,b,pos,normal,impulse,gap=contact[-6:]
            if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):
                continue
            task=b if a.startswith('/World/robot_') else a
            if task not in allowed:allowed[task]=any(task==p or task.startswith(p+'/') for p in paths)
            if not allowed[task]:
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    if type(data) in (int,bool,str) or data is None:return data
    if type(data) is float:
        if not math.isfinite(data):raise ValueError("nonfinite sensor reading")
        return data
    if isinstance(data,np.ndarray) and data.dtype.kind in "biuf":
        if data.dtype.kind=="f" and not np.isfinite(data).all():raise ValueError("nonfinite sensor reading")
        return data.tolist()
    # Freeze this observation before the native solver mutates its arrays.
    if isinstance(data,dict):
        return {str(k):snapshot(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [snapshot(v) for v in data]
    if isinstance(data,np.ndarray):return snapshot(data.tolist())
    if isinstance(data,np.generic):data=data.item()
    if isinstance(data,float) and not math.isfinite(data):raise ValueError('nonfinite sensor reading')
    return data

def native(host):
    payload=Path(host.payload)

    task=payload/'task'
    # Native accelerators write beside their source. Build only inside this trial.
    private=Path(host.root)/'solver'/'payload'/'task'
    private.mkdir(parents=True,exist_ok=False)
    for f in task.iterdir():
        if f.suffix in ('.py','.cpp','.json'):shutil.copyfile(f,private/f.name)
    task=private
    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_03E_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


_REPORT_MODULE = r'''
// Only public CPython interfaces into the SDK vector objects.
// Compiled with -ffp-contract=off -fno-fast-math.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <exception>
namespace {
struct Error {};
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"03E malformed contact");throw Error{};}}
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
// One complete SDK vector feeds the arm, signed instruments and native load channels.
// Traverse headers and points in native order, including repeated pairs.
PyObject* collect(PyObject*,PyObject* args)try{
    PyObject *headers,*data,*cache,*resolve,*host,*touch,*vector,*collider,*events;
    PyObject *pairs,*material,*contacts,*onset,*interval;
    double support;
    if(!PyArg_ParseTuple(args,"OOOOOOOOOOOOOOd",&headers,&data,&cache,&resolve,&host,&touch,
            &vector,&collider,&events,&pairs,&material,&contacts,&onset,&interval,&support))return nullptr;
    Field size("num_contact_data"),offset("contact_data_offset"),a("actor0"),b("actor1"),imp("impulse"),pos("position"),c0("collider0"),c1("collider1"),sep("separation");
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
        const bool instrument=at(desc,2)==Py_True;
        bool full=contacts!=Py_None;
        Own u0(instrument||full?c0.attr(hdr):Py_NewRef(Py_None));
        Own v0(instrument||full?c1.attr(hdr):Py_NewRef(Py_None));
        PyObject *item=nullptr;
        bool web=false;
        double food[6]{};
        if(full){
            Own both(PyTuple_Pack(4,i.v,j.v,u0.v,v0.v));
            auto key=lookup(pairs,both);
            if(!key){
                Own x(PyObject_CallFunctionObjArgs(material,i.v,j.v,u0.v,v0.v,NULL));
                key=lookup(pairs,both);ok(key!=nullptr);
            }
            item=at(key,0);web=at(key,1)==Py_True;
            auto prior=lookup(contacts,item);
            if(prior){
                ok(PyList_Check(prior)&&PyList_Size(prior)==6);
                for(int z=0;z<6;z++)food[z]=num(PyList_GetItem(prior,z));
            }
        }
        Own left(instrument?PyObject_CallOneArg(collider,u0.v):Py_NewRef(Py_None));
        Own right(instrument?PyObject_CallOneArg(collider,v0.v):Py_NewRef(Py_None));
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
            if(change||instrument||(full&&mag!=0.0)){
                Own loc(pos.attr(pt));vec.read(loc,p);
                if(change){std::copy_n(p,3,xyz);changed=true;}
            }
            double gap_m=0.;
            if(instrument||full){
                Own gap(sep.attr(pt));gap_m=num(gap);
            }
            if(full){
                food[2]=std::min(food[2],gap_m);
                if(mag!=0.0){
                    if(!lookup(onset,item))ok(PyDict_SetItem(onset,item,interval)==0);
                    if(web)support+=std::fabs(v[2]);
                    food[0]+=mag;food[1]+=std::fabs(v[2]);
                    food[3]+=mag*(p[0]+1.604);
                    food[4]+=mag*(p[1]-.280);
                    food[5]+=mag*(p[2]-.910);
                }
            }
            if(instrument){
                Own event(Py_BuildValue("(OO[ddd]O[ddd]d)",left.v,right.v,
                            p[0],p[1],p[2],Py_None,v[0],v[1],v[2],gap_m));
                ok(PyList_Append(events,event)==0);
            }
        }
        if(pair!=Py_None){
            Own loc(changed?Py_BuildValue("(ddd)",xyz[0],xyz[1],xyz[2]):Py_NewRef(where));
            Own value(Py_BuildValue("(dO)",total,loc.v));ok(PyDict_SetItem(host,pair,value)==0);
        }
        if(full){
            Own obs(Py_BuildValue("[dddddd]",food[0],food[1],food[2],food[3],food[4],food[5]));
            ok(PyDict_SetItem(contacts,item,obs)==0);
        }
    }
    ok(!PyErr_Occurred());return PyFloat_FromDouble(support);
}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}
// Read only the public contiguous NumPy buffers that the original sampler
// just fetched. Any atypical layout continues through that sampler unchanged.
struct Buffer {
    Py_buffer v{};
    Buffer(PyObject *obj) {ok(PyObject_GetBuffer(obj,&v,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS)==0);}
    ~Buffer(){if(v.obj)PyBuffer_Release(&v);}
    bool fp()const{return v.itemsize==4 && v.format && std::strcmp(v.format,"f")==0;}
    bool index()const{return v.itemsize==4 && v.format && (!std::strcmp(v.format,"i")||!std::strcmp(v.format,"I"));}
};
PyObject *net_mismatch(PyObject*,PyObject *args)try{
    PyObject *F,*N,*C,*S,*V;
    int width;
    if(!PyArg_ParseTuple(args,"OOOOOi",&F,&N,&C,&S,&V,&width))return nullptr;
    Buffer f(F),n(N),c(C),s(S),v(V);
    if(!(f.fp()&&n.fp()&&c.index()&&s.index()&&v.fp()&&width>0&&width<4096
         &&v.v.len==54*4 && c.v.len==18*width*4 && s.v.len==c.v.len && n.v.len==3*f.v.len))Py_RETURN_FALSE;
    auto force=(const float*)f.v.buf,normal=(const float*)n.v.buf,net=(const float*)v.v.buf;
    auto counts=(const uint32_t*)c.v.buf,first=(const uint32_t*)s.v.buf;
    const size_t cap=f.v.len/4;
    if(cap!=8192)Py_RETURN_FALSE;
    size_t total=0;
    bool mismatch=false;
    for(int i=0;i<18;i++){
        double xyz[3]{};
        for(int j=0;j<width;j++){
            const int k=i*width+j;
            const size_t start=first[k],count=counts[k];
            if(!count)continue;
            if(start>=cap||count>cap-start||(total+=count)>=cap)Py_RETURN_FALSE;
            for(size_t a=start;a<start+count;a++)for(int l=0;l<3;l++)
                xyz[l]+=double(normal[a*3+l])*double(force[a]);
        }
        for(int l=0;l<3;l++){
            const double val=net[i*3+l],ref=xyz[l];
            if(!std::isfinite(val)||!std::isfinite(ref))Py_RETURN_FALSE;
            // Wider than the original numpy.allclose acceptance band. Never
            // decide an accepted or borderline reading on this path.
            mismatch |= (std::fabs(val-ref)>2.e-8+2.e-5*std::fabs(ref)+1.e-14);
        }
    }
    return PyBool_FromLong(mismatch);
}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}
PyMethodDef methods[]={{"net_mismatch",net_mismatch,METH_VARARGS,nullptr},{"collect",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm03E648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm03E648(){return PyModule_Create(&module);}
'''

class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='03E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('engine')
        for p in host.stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                rb=P.RigidBodyAPI(p)
                if rb.GetKinematicEnabledAttr().Get() and rb.GetStartsAsleepAttr().Get():
                    rb.CreateStartsAsleepAttr(False)
        self.tick=self.n=0
        self.pending=False
        self.display=-1
        self.state=self.meter=self.touch=self.pcm=self.packet=None
        self.rows=[]
        self.hand=[]
        self.ears=[]

    def start(self):
        if self.state is not None:raise RuntimeError('repeated attach')
        self.touch=Touch(self.host.sim)
        self.attach()
        self._setup_reports()
        self.commit()

    def commit(self):
        self.contacts,self.assist=interactions(self.hand,self.paths)
        pkt=self.project()
        pkt.update(tick=self.tick,robot_contacts=self.contacts,assist_N=self.assist)
        if self.ears:pkt['ears_m']=self.ears
        self.packet=snapshot(pkt)

    def before(self,dt):
        if (self.host.tick!=self.tick or self.pending or self.state is None
                or len(self.rows)>=self.steps_per_tick or not math.isclose(dt,1/(20*self.steps_per_tick))):
            raise RuntimeError('bad control clock')
        self.pending=True
        self.passive(len(self.rows),dt)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.rows.append(self.observe(len(self.rows),dt))
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or self.n!=self.host.tick*self.steps_per_tick:
            raise RuntimeError('incomplete tick')
        self.tick=self.host.tick
        self.commit()
        pcm=self.listen()
        self.pcm=np.frombuffer(pcm,dtype='<i2').reshape(2400,2).copy()
        self.rows.clear()
        self.ears.clear()
        self.hand.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted sensor data')

    def measure(self):
        self.ready()
        return {'physical':self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.publish()
            self.display=self.tick

    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no complete audio interval')
        return self.pcm

    def close(self):
        if self.touch is not None:self.touch.sub=None
        if self.state is not None:self.release()
        self.touch=self.state=self.meter=None

    def install(self):
        self.code.prepare(self.host.stage)
        self.view=self.load('observe')
        self.clock=self.view.Meter(self.host.stage)
        self.sound=self.view.Stereo()

    def attach(self):
        h=self.host
        out=Path(h.root)/'solver'
        self.state=self.code.Engine(h.stage,h.eng,h.sim,h.sid,out)
        L=self.state
        L.hold.clear()
        L.active.clear()
        self.paths=list(L.paths.values())
        self.old=set()
        self.compressed=False

    def passive(self,i,dt):
        L=self.state
        if L.hold or L.active or L.ramp is not None:raise RuntimeError('unexpected clamp')
        if not i:
            L.clear()
            L.batch.begin(L)
            L.report_steps=0
        L.sub=i
        L.f.react(L)
        L.apply()
        L.support_impulse=0.

    def observe(self,i,dt):
        L=self.state
        self._direct=False
        L.observe_contacts()
        if self._batch and not self._direct:
            # A successful tensor sample still needs the complete arm channels.
            self._ordered(*L.sim.get_contact_report()[:2],material=False)
        L.t+=dt
        L.read()
        # Enable native shank / support observations from the measured
        # separation state. The controller's camera sequence is absent.
        L.focus='discard' if L.f.freed else 'scoop'
        L.f.post_web(L,L.support_impulse/dt)
        if i+1==self.steps_per_tick:
            L.batch.finish(L)
            if L.patches is not None:L.patches.flush(L.contacts,L.onset)
            L.tick+=1
            L.contacts={k:[f[0]*20,f[1]*20,f[2],np.array(f[3:])/f[0]] for k,f in L.contacts.items() if f[0]>1e-7}
            for k in sorted(set(L.contacts)-self.old):
                d=L.contacts[k]
                L.f.emit(L,k,d[3],d[0],min(.012,d[0]*.0017),740 if 'tray' in k else 510.,sub=L.onset[k])
            self.old=set(L.contacts)
            L.weigh()
            L.f.diffuse(L)

    def project(self):
        L=self.state
        v=L.f.record(L)
        valid=all(L.valid.values())
        errors=[abs(x) for x in v['scale_error_g'].values() if x is not None]
        if valid and len(errors)!=2:raise RuntimeError('unmeasured tray')
        v.update(scale_error_g=max(errors) if errors else None,net_a_g=L.net['a'],net_b_g=L.net['b'])
        items={}
        for name in self.code.NAMES:
            zones=['tray_'+side for side in 'ab' if name in v['trays'][side]['wedges']]
            if len(zones)>1:raise RuntimeError('duplicated wedge')
            zone=zones[0] if zones else '-'
            reaction=L.contacts.get(zone+'|'+name,[0.])[0]
            items[name]=dict(kind='wedge',origin='squash',zone=zone,support_N=reaction)
        support=min(L.contacts.get('scale_'+s+'|tray_'+s,[0.])[0] for s in 'ab')
        if L.samples or any(k.startswith('wedge') for k in L.loads):support=0.
        return dict(values=v,items=items,scale_ready=valid,support_N=support,scale_valid=L.valid,
                tare_g=L.tare,net_g=L.net,position_m=L.x,load_cells_g=L.cell,contacts=L.contacts)

    def publish(self):
        L=self.state
        if L.f.seat_force or self.compressed:self.view.botany.web_shape(L)
        self.compressed=L.f.seat_force>0.
        self.clock.refresh(L)

    def surface(self):
        self.ready()
        return {self.code.PATH+'/'+k+suffix:273.15+float(t[i])
                for k,t in self.state.f.T.items() for i,suffix in enumerate(('', '/left','/right','/cavity'))}

    def listen(self):
        self.sound.ears=np.asarray(self.ears[-1])-self.code.O
        return self.sound.step(self.state.sound)

    def release(self):self.state.close()

    def _setup_reports(self):
        import subprocess,sysconfig,tempfile
        h=self.host;self._batch=False
        # If the stock task uses event subscriptions instead of its validated
        # tensor path, keep all of those original subscriptions intact.
        if self.state.patches is None or self.state.report is not None:return
        if not (h.independent and h.subscription is not None and
                h.food is None and h.microphone is None and
                getattr(h._contacts, '__qualname__', '')=='ArmKitchen._contacts'):
            return
        try:
            with tempfile.TemporaryDirectory(dir=h.out) as tmp:
                src=Path(tmp)/'fold.cpp'
                src.write_text(_REPORT_MODULE)
                lib=Path(tmp)/'_arm03E648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm03E648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('03E original ordered reports',exc,flush=True)
            return
        self._v3=None
        try:
            from carb import Float3
            tests=[Float3(*x)for x in ((0.,0.,0.),(1e-10,-.05,.05))]
            if all(v.__getstate__()==(v.x,v.y,v.z)for v in tests):self._v3=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
        self._pairs={}
        # The native tensor sampler tests filtered impulses against the full net
        # load every substep. Its existing direct fallback receives the complete
        # report. Use the same ordered points for all three reductions in that
        # case. No report flags or solver, tensor, load or sensor settings change.
        patches=self.state.patches
        if patches is not None and getattr(patches,'lib',None) is None:
            raw=patches.view
            reports=self._reports
            class CheckedView:
                def __getattr__(self,name):return getattr(raw,name)
                def get_contact_data(self,*args,**kwargs):
                    self.buf=raw.get_contact_data(*args,**kwargs)
                    return self.buf
                def get_net_contact_forces(self,*args,**kwargs):
                    net=raw.get_net_contact_forces(*args,**kwargs)
                    f,_,n,_,c,s=self.buf
                    try:bad=reports.net_mismatch(f,n,c,s,net,patches.width)
                    except (BufferError,TypeError,ValueError):bad=False
                    if bad:
                        # Same native fallback in Engine.observe_contacts.
                        raise ValueError('Filtered impulses disagree with net PhysX load')
                    return net
            patches.view=CheckedView()
            print('03E native net precheck',flush=True)
        self._body_pairs={}
        self.state.callback=self._fallback
        h.subscription=None
        self.touch.sub=None
        self._batch=True
        print('03E ordered arm traversal',self._v3 is not None,flush=True)

    def _resolve(self,i,j):
        h=self.host
        paths=set()
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            paths.add(h.actor_paths[a])
        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in paths))
        tag=next((p.rsplit('/',1)[1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        self._pairs[i,j]=pair if len(pair)==2 else None,tag,any(self.touch.path(k).startswith("/World/robot_") for k in (i,j))

    def _material_pair(self,i,j,u,v):
        L=self.state
        a,b=L.label(i),L.label(j)
        if not a or a.startswith('/'):a=L.label(u)
        if not b or b.startswith('/'):b=L.label(v)
        key='|'.join(sorted((a,b)))
        self._body_pairs[i,j,u,v]=key,key=='seed_web|waste'

    def _fallback(self,headers,data):
        self._ordered(headers,data,material=True)
        self._direct=True

    def _ordered(self,headers,data,*,material):
        h=self.host;L=self.state
        support=self._reports.collect(headers,data,self._pairs,self._resolve,h.hits,h.touch,self._v3,
              self.touch.path,self.touch.events,self._body_pairs,self._material_pair,
              L.contacts if material else None,L.onset,L.sub,L.support_impulse)
        if material:L.support_impulse=support
