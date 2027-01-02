"""06C4 scallop107. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math,os,importlib.util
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

    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_06C4_644'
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
#include <algorithm>
#include <exception>
namespace {
struct Error {};
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"06C4 malformed contact");throw Error{};}}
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
PyMethodDef methods[]={{"collect",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm06C4651",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm06C4651(){return PyModule_Create(&module);}
'''


class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='06C4':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('physics')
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
        if self._report_error is not None:raise RuntimeError("contact read failed")from self._report_error
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        self.rows.append(self.observe(len(self.rows),dt))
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
        from types import SimpleNamespace
        from scipy.signal import lfilter
        import inspect,ast,textwrap
        c=self.code
        c.kernels.build(Path(self.host.root))
        self.base=self.load('scene').BODY
        self.names=c.NAMES+c.LEAVES+['plate']+c.TOOLS+c.CUPS
        self.paths=[self.base+'/'+n for n in self.names]+['/World/Jet1']
        s=self.host.stage
        st=UsdGeom.XformCache()
        prims={n:s.GetPrimAtPath(self.base+'/'+n) for n in self.names}
        m={n:float(P.MassAPI(p).GetMassAttr().Get()) for n,p in prims.items()}
        pos={n:np.asarray(st.GetLocalToWorldTransform(p).ExtractTranslation()) for n,p in prims.items()}
        if any(P.RigidBodyAPI(p).GetKinematicEnabledAttr().Get() for p in prims.values()):raise RuntimeError('static food')
        self.layout=SimpleNamespace(s=s,mass=m,initial=pos,home=pos)
        # Split the selected solver at its native feedback boundaries. The
        # kitchen is already attached. Remove the scripted instrument drives
        # and board finger, keeping tissue, blade, bath and coating reactions.
        ns=dict(vars(c))
        def part(name):
            return textwrap.dedent(inspect.getsource(getattr(c.Episode,name)))
        start=part('__init__')
        i=start.index('    # fetch_results')
        j=start.index('    self.sim=omni.')
        start=start[:i]+start[j:]
        start=start.replace('    self.sim.attach_stage(self.sid)','    if self.sid!=kitchen.sid:raise RuntimeError("stage changed")')
        sub=part('substep')
        i=sub.index('        # Support fingers')
        j=sub.index('        edge=self.pos[blade]',i)
        sub=sub[:i]+sub[j:]
        sub=sub.replace('    kernels.handles(self,H,frac,support)','    # Only actual robot contact moves tools.')
        seq=part('advance')
        i=seq.index('    if (self.stage.startswith')
        j=seq.index('    kernels.observe(self)',i)
        packed=seq[:i]+'    self.cover_before=prev,old_film\n\ndef complete(self):\n    prev,old_film=self.cover_before\n'+seq[j:]
        exec(compile(start+'\n'+sub+'\n'+packed,c.__file__,'exec'),ns)
        self.Episode=type('FreeEpisode',(c.Episode,),{method:ns[method] for method in ('__init__','substep','advance','complete')})
        src=Path(c.__file__).with_name('sensors.py')
        t=ast.parse(src.read_text())
        t.body=[n for n in t.body if isinstance(n,ast.ClassDef) and n.name=='Sound']
        ns['lfilter']=lfilter
        exec(compile(t,str(src),'exec'),ns)
        self.sound=ns['Sound']()
        self.raw=None
        self.unsliced=None

    def attach(self):
        self.layout.sid=self.host.sid
        e=self.state=self.Episode(self.layout)
        e.stage='robot'
        self.initial=e.observation()
        self.touch.take()
        self.host.hits.clear()
        self.grams=np.array(self.code.MASSES)
        self.raw=self.initial
        self.wet=np.zeros(12,bool)

    def passive(self,i,dt):
        e=self.state
        c=self.code
        if e.held or e.thermal_rate!=1:raise RuntimeError('fixture or clock override')
        if i==0:
            e.window=('cpu',e.tick+1,e.tick+1)
            e.advance()
            if e.step_count!=self.steps_per_tick:raise RuntimeError('native step clock')
        # The physical blade must be in the split plane. The original
        # shear law itself resolves overlap, speed, chord and break work.
        edge=e.where('blade')
        centres=e.pos[e.food[:12]].reshape(6,2,3).mean(axis=1)
        delta=abs(centres-edge)
        hit=np.flatnonzero((delta[:,0]<1.075*c.RADII+c.KNIFE_BACK)&(delta[:,1]<.006)&(delta[:,2]<.002))
        e.cut_id=int(hit[0]) if len(hit)==1 else None
        self.incised=e.cut.copy()

    def advance(self,dt):
        e=self.state
        i=len(self.rows)+1
        if not self.pending or not math.isclose(dt,self.code.H):raise RuntimeError('step mismatch')
        e.substep(dt,i/self.steps_per_tick,final=i==self.steps_per_tick)
        if self.unsliced is None and np.any(e.tissue.immersion>0):
            self.unsliced=int(np.sum(self.incised<1))
        if i==self.steps_per_tick:e.complete()

    def observe(self,i,dt):
        e=self.state
        if not math.isclose(e.time,self.n*dt,abs_tol=1.e-8):raise RuntimeError('substep gap')
        return dict(cuts=e.cut.copy(),immersion=e.tissue.immersion.copy(),power_W=e.power)

    def project(self):
        c=self.code
        e=self.state
        r=self.raw=e.observation()
        if r['tick']!=self.tick:raise RuntimeError('tick mismatch')
        names=c.NAMES+c.LEAVES
        edges={n:set() for n in names}
        # Contact witnesses are from the current PhysX patch, with load
        # integrated independently across the tick by the native kernel.
        for contact in r['contact_points']:
            a,b=contact['sensor'],contact['other']
            if a not in edges or b not in e.idx:continue
            if e.pos[e.idx[a],2]<=e.pos[e.idx[b],2]:continue
            if any(abs(f*n[2])>0 for f,n in zip(contact['force_N'],contact['normal'])):edges[a].add(b)
        root={'plate'}
        for _ in range(len(names)):
            root.update(a for a,t in edges.items() if t&root)
        nodes=root.intersection(c.LEAVES)
        for _ in c.NAMES:
            nodes.update(a for a in c.NAMES if edges[a]&nodes)
        served=nodes.intersection(c.NAMES)
        cuts={i for i,z in enumerate(r['cut']) if z>=1 and r['fracture_J'][i]>0}
        bad=sum(not i in cuts and bool(served.intersection(c.NAMES[2*i:2*i+2])) for i in range(6))
        dose=(('olive oil','tbsp',13.65),('vinegar','tbsp',15.075),('soy sauce','tbsp',17.4),
              ('wasabi','tsp',5.25),('salt','g',1.),('black pepper','g',1.))
        lots={name:dict(unit=unit,issued=start/factor,used=(start-left)/factor,remaining=left/factor)
              for (name,unit,factor),start,left in zip(dose,self.initial['cup_g'],r['cup_g'])}
        raw=sum(self.grams)
        used=sum(self.grams[j] for j in cuts)
        lots['scallop']=dict(unit='g',issued=raw,used=used,remaining=raw-used)
        share=len(nodes.intersection(c.LEAVES))/len(c.LEAVES)
        lots['baby leaves']=dict(unit='bag',issued=1.,used=share,remaining=1.-share)
        deposits=r['deposited_g']
        cold=np.array(r['peak_C'])[:,0]-np.array(r['tissue_C'])[:,0]
        immersion=np.array(r['immersion_s'])
        fk=e.idx['fork']
        supported=r['bite_pair_vertical_N'].get('fork',0.)
        lift=min(supported,max(0.,-e.contact_impulse[fk,2]/.05))
        if max(e.pos[e.food[:12],2])-r['plate_pose'][2]<=.05:lift=0.
        v=dict(blanched_scallops=np.sum(immersion.reshape(6,2).max(axis=1)>0),sliced_scallops=len(cuts),
               dressed_leaves_g=sum(sum(q) for n,q in deposits.items() if n in c.LEAVES),
               sliced_scallop_g=used,unsliced_at_immersion=6-len(cuts) if self.unsliced is None else self.unsliced,
               boiling_water_g=r['hot_g']*float(r['hot_C']>=99),min_immersion_s=immersion.min(),
               max_immersion_s=immersion.max(),cold_bath_cooling_K=min(cold) if min(r['quench_s'])>0 else 0.,
               drain_ml=r['drained_g'],dressing_mix_J=r['mixing_work_J'],
               scallop_on_leaves_g=sum(self.grams[j//2]*.5-r['exudate_g'][j] for j,n in enumerate(c.NAMES) if n in served),
               dressing_on_scallop_g=sum(sum(q) for n,q in deposits.items() if n in c.NAMES),
               slice_lift_N=lift,uncut_scallops_served=bad)
        if any(v.startswith('handle ') for v in r['loads']):raise RuntimeError('fixture active')
        plate=e.idx['plate']
        speeds=np.linalg.norm(e.vel[list(e.food)+[plate],:3],axis=1)
        return dict(values=v,lots=lots,served_ids=['plate'] if len(nodes)==36 else [],
                    min_support_N=min(np.min(e.last_support),e.contact_impulse[plate,2]/.05),
                    max_speed_m_s=max(speeds),native=r,contact_edges={n:sorted(z) for n,z in edges.items() if z})

    def surface(self):
        self.ready()
        c=self.code
        e=self.state
        T={self.base+'/'+n:273.15+float(t[0]) for n,t in zip(c.NAMES,e.tissue.T)}
        T[self.base+'/basket']=273.15+e.basket_temp
        T['/World/Casserole']=273.15+e.tissue.hot
        return T

    def publish(self):
        # Rigid-body transforms are published by the host, no fixture or
        # offline frame can author them. Wet-film and colour edits pending.
        pass

    def listen(self):return self.sound.block(self.state)
    def release(self):self.state.views.clear()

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
                lib=Path(tmp)/'_arm06C4651.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm06C4651',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('06C4 original ordered reports',exc,flush=True)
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
        self.touch.sub=None
        print('06C4 ordered arm traversal',self._v3 is not None,flush=True)

    def _resolve(self,i,j):
        h=self.host
        paths=set()
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            paths.add(h.actor_paths[a])
        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in paths))
        tag=next((p.rsplit('/',1)[1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        self._pairs[i,j]=pair if len(pair)==2 else None,tag,any(self.touch.path(k).startswith("/World/robot_") for k in (i,j))

    def _ordered(self,headers,data):
        h=self.host
        try:
            self._reports.collect(headers,data,self._pairs,self._resolve,h.hits,h.touch,self._v3,
                self.touch.path,self.touch.events,None,None,None,None,None,0.)
        except BaseException as exc:
            self._report_error=exc
            raise
