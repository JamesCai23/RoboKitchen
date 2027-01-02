"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if type(obj) is float:
        if not math.isfinite(obj):raise ValueError("nonfinite sensor value")
        return obj
    if type(obj) in (int,str,bool) or obj is None:return obj
    if type(obj) is np.ndarray and obj.ndim and obj.dtype.kind=='f' and obj.dtype.itemsize<=8:
        if not np.isfinite(obj).all():raise ValueError("nonfinite sensor value")
        return obj.tolist()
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

TASK='01C4'
REVISION='glaze158'
_REPORT_MODULE = r'''
// Only public CPython interfaces into the SDK vector objects.
// Compiled with -ffp-contract=off -fno-fast-math -fno-builtin-pow.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>
#include <exception>
namespace {
struct Error {};
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"01C4 malformed contact");throw Error{};}}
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
            Own tuple(PyObject_CallMethodNoArgs(obj,state.key.v));
            for(int i=0;i<3;++i)r[i]=num(at(tuple,i));
        }else{
            Own a(x.attr(obj)),b(y.attr(obj)),c(z.attr(obj));r[0]=num(a);r[1]=num(b);r[2]=num(c);
        }
    }
};
// One complete SDK vector feeds the robot and glaze contact reductions.
// Traverse headers and points in native order, including repeated pairs.
PyObject* collect(PyObject*,PyObject* args)try{
    PyObject *headers,*data,*cache,*resolve,*host,*touch,*full,*vector;
    double origin[3];
    if(!PyArg_ParseTuple(args,"OOOOOOOOddd",&headers,&data,&cache,&resolve,&host,&touch,&full,&vector,&origin[0],&origin[1],&origin[2]))return nullptr;
    Field size("num_contact_data"),offset("contact_data_offset"),a("actor0"),b("actor1"),imp("impulse"),pos("position"),sep("separation");
    Own it(PyObject_GetIter(headers)),points(PyObject_GetIter(data));
    Vec vec;vec.fast=vector;
    long count=PyObject_Length(data),cursor=0;
    ok(count>=0);
    double edge=0.;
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
        auto pair=at(desc,0),robot=at(desc,1),item=at(desc,2);
        bool blade=at(desc,3)==Py_True;
        if(robot!=Py_None)ok(PySet_Add(touch,robot)==0);
        auto old=pair==Py_None?nullptr:lookup(host,pair);
        auto where=old?at(old,1):Py_None;
        double total=old?num(at(old,0)):0.,xyz[3]{};
        double food[6]{};
        if(item!=Py_None){
            auto prior=lookup(full,item);
            if(prior){
                ok(PyList_Check(prior)&&PyList_Size(prior)==6);
                for(int l=0;l<6;l++)food[l]=num(PyList_GetItem(prior,l));
            }
        }
        bool changed=false;
        for(long k=start;k<start+n;k++){
            Own pt(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));
            if(k==cursor)++cursor;
            Own u(imp.attr(pt));double v[3],p[3];vec.read(u,v);
            const double mag=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
            const bool change=pair!=Py_None&&(mag>total||(!changed&&where==Py_None));
            total+=mag;
            const bool material=item!=Py_None && mag>=1e-9;
            if(!change && !material)continue;
            Own loc(pos.attr(pt));vec.read(loc,p);
            if(change){std::copy_n(p,3,xyz);changed=true;}
            if(!material)continue;
            if(blade)edge+=std::fabs(v[2]);
            food[0]+=mag;
            food[5]+=std::fabs(v[2]);
            for(int j=0;j<3;++j)food[1+j]+=mag*(p[j]-origin[j]);
            Own gap(sep.attr(pt));food[4]=std::min(food[4],num(gap));
        }
        if(pair!=Py_None){
            Own loc(changed?Py_BuildValue("(ddd)",xyz[0],xyz[1],xyz[2]):Py_NewRef(where));
            Own value(Py_BuildValue("(dO)",total,loc.v));ok(PyDict_SetItem(host,pair,value)==0);
        }
        if(item!=Py_None){
            Own v(Py_BuildValue("[dddddd]",food[0],food[1],food[2],food[3],food[4],food[5]));
            ok(PyDict_SetItem(full,item,v)==0);
        }
    }
    ok(!PyErr_Occurred());return PyFloat_FromDouble(edge);
}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}
PyMethodDef methods[]={{"collect",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_glaze648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__glaze648(){return PyModule_Create(&module);}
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
            deg=math.degrees(Rotation.from_matrix(self.zero[k].T@R).as_rotvec()[axis])
            if not math.isfinite(deg):raise ValueError('angle')
            self.deg[k]=float(np.clip(deg,0.,hi))
        return self.deg
    def opening(self,k,deadband=.5,full=None):
        span=self.items[k][1] if full is None else full
        return float(np.clip((self.deg[k]-deadband)/(span-deadband),0.,1.))

class Adapter(Base):
    steps_per_tick=16
    probe='/Glaze/peeler'
    def install(self):
        import shutil,textwrap
        h=self.host;src=self.source/'task'
        self.m=m=self.native('drive');scene=self.native('scene')
        # Build the native 158 initial ledger privately. No body is loaded from the temporary stage.
        shutil.copy2(src/'names.json',h.out/'names.json')
        scene.WORK=m.WORK=h.out
        scene.generate()
        paths=['/Glaze/'+k for k in json.loads((h.out/'bodies.json').read_text())]
        for path in paths:P.RigidBodyAPI(h.stage.GetPrimAtPath(path)).CreateKinematicEnabledAttr(False)
        self.dynamic(paths)
        body=(src/'drive.py').read_text()
        code=body[body.index('    for p in stage.GetPrimAtPath(\'/Glaze\')'):body.index('    for i,(loc,dest)')]
        exec(textwrap.dedent(code),dict(vars(m),stage=h.stage))
        init=body[body.index('        self.meta=json.loads'):body.index('        self.pairs=None')]
        ns=dict(vars(m))
        exec('def init(self,stage,eng,sim,sid):\n'+init,ns);self.init=ns['init']
        solve=body[body.index('    def solve('):body.index('            if self.camera.expose(self):')]
        solve=solve.replace('            self.camera.begin(self)','').replace('            self.camera.start_pose(self)','')
        # The selected driver integrates all 16 substeps internally. Keep
        # the host's normal three timing columns meaningful for this path.
        def timing(line,insert):
            nonlocal solve
            if solve.count(line)!=1:raise RuntimeError('unexpected 158 solve layout')
            solve=solve.replace(line,insert)
        timing('            self.native_ns=0','            self.native_ns=0; self.times650=[0,0,0]; self.report_ns650=0')
        timing('                self.h.decant(self,self.dt)','                start650=time.monotonic_ns();self.h.decant(self,self.dt)')
        timing('                before=time.monotonic_ns()','                before=time.monotonic_ns();self.times650[0]+=before-start650')
        timing('                self.native_ns+=time.monotonic_ns()-before',
               '                stop650=time.monotonic_ns();self.native_ns+=stop650-before;self.times650[1]+=stop650-before')
        timing('                    self.on_contact(*self.sim.get_contact_report()[:2])',
               '                    self.on_contact(*self.sim.get_contact_report()[:2]);self.report_ns650+=time.monotonic_ns()-stop650')
        timing('                self.read()','                self.read();self.times650[2]+=time.monotonic_ns()-stop650')
        exec(textwrap.dedent(solve+'            self.weigh()\n'),ns);self.solve=ns['solve']
        src=(src/'sensor.py').read_text()
        exec(src[src.index('class RaySound:'):src.index('        return audio')]+ '        return audio\n',ns)
        self.sound=ns['RaySound']();self.vapor=self.open=0.;self.peels={}
        visible=self.native('visible')
        visible.surface.WORK=self.source/'task'
        visible.surface.init(h.out)
        visible.ThreadPoolExecutor=_Inline
        self.geometry652=visible.Geometry(h.stage)
        p=h.stage.GetPrimAtPath('/World/range')
        self.stove652={key:float(p.GetAttribute('thermal:'+key).Get()) for key in
                        ('fullScaleDegrees','ignitionDegrees','maxPowerW','transfer')}
        # As in the kitchen-01 01C3 station, disconnect the target-position
        # actuator. Keep angular damping and both revolute stops.
        joint=h.stage.GetPrimAtPath('/World/dial_1/joint')
        P.DriveAPI.Get(joint,'angular').CreateStiffnessAttr(0.)
        self.dial652=_Dial(self,['dial_1'])
    def start(self):
        self.dial652.reset()
        h=self.host;m=self.m
        w=self.state=m.Host.__new__(m.Host)
        self.init(w,h.stage,h.eng,h.sim,h.sid)
        w.out=h.out;w.pairs=None;w.focus='interactive'
        self._setup_reports()
        w.track.clear()
        w.regulate=lambda:None
        self.initial=w.h.record()
        self.thickness=1000*np.mean(np.diff([w.x[k][0] for k in m.FOODS]))
        self.observe()
    def durations(self):
        w=self.state
        if w.track or w.rate!=1:raise RuntimeError('actuated drive')
        self.dial652.read()
        st=self.stove652
        d=self.dial652.deg['dial_1']
        knob=d/st['fullScaleDegrees'] if d>=st['ignitionDegrees'] else 0.
        w.h.gas=st['maxPowerW']*st['transfer']*knob
        before=w.h.record()
        self.solve(w)
        self.times650=w.times650
        if w.tick in (16,64,128):
            print('01C4 cycle ns [decant to apply, simulate/fetch, after], contact part of after',w.tick,w.times650,w.report_ns650,flush=True)
        self.host.t=w.time
        self.rows.extend(range(self.steps_per_tick))
        inc=w.h.vapour*1000-before['evaporation_g']
        if before['liquid_C']>=100:self.vapor+=inc
        if not w.h.lid and w.h.gas>0:self.open+=inc
        return ()
    def commit(self):
        ears=self.ears()
        self.sound.listener=ears.mean(0)-self.m.O
        self.sound.ears=ears.mean(0)-ears
        self.pcm=self.sound.block(self.state.h.audio)
        self.observe()
    def observe(self):
        w=self.state;h=w.h;m=self.m
        r=h.record();tray=h.tray(w);on=set(tray['supported'])
        layers=np.sum(r['coating_g'],axis=1)
        collected=0.
        for i,(peel,work) in enumerate(zip(r['peeled'],r['peel_J'])):
            if peel<.999 or work<=0:continue
            a,pt=self.peels.setdefault(i,(w.tick,w.x['peeler'].copy()))
            x,y,z=pt;length=np.pi*(m.R[i]+m.R[i+1]);d=2*(.0105+.003*np.sin(3*i))+.0049
            if abs(x)+d+.29*length<=.287 and abs(y)+d+.35*length<=.18 and z-4.905*((w.tick-a)/20)**2<=.019:
                collected+=1000*w.meta[m.FOODS[i]]['mass']-r['edible_g'][i]
        complete=bool(min(r['cut'])>=1 and min(r['fracture_J'])>0)
        herb=int('herb_sprig' in on)
        lifted=w.x['round00'][2]>.070 and 'round00' not in on
        lift=sum(r['tracks'].get('round00',{}).get('axial_N',[])) if lifted else 0.
        on_food=np.array([n in on for n in m.FOODS])
        vals=dict(peeled_rounds=np.sum(np.array(r['peeled'])>=.999),glazed_rounds=np.sum(layers>0),
            round_thickness_mm=self.thickness if complete else 0.,removed_rim_g=r['peel_kg']*1000,collected_peel_g=collected,
            broken_cores=np.sum(np.array(r['integrity'])<.5),boil_vapour_g=self.vapor,covered_simmer_s=r['covered_hot_s'],
            uncovered_evaporation_g=self.open,stir_work_J=r['drag_J'],lift_N=lift,
            glazed_carrot_g=np.array(r['edible_g'])[on_food&(layers>0)].sum(),min_glaze_g=min(layers),garnish_g=tray['herb_g'],
            garnish_sprigs=herb,unglazed_served_rounds=np.sum(on_food&(layers<=0)))
        def lot(q,u,used):return dict(unit=u,issued=q,used=used,remaining=q-used)
        carrot=sum(w.meta[n]['mass']*1000 for n in m.FOODS)
        lots={'carrot':lot(carrot,'g',carrot*complete),'herb sprig':lot(int(w.meta['herb_sprig']['mass']>0),'sprig',herb)}
        for i,(k,u,g) in enumerate([('water','ml',1),('sugar','tbsp',12),('salt','pinch',.35),('consomme','tsp',3.2)]):
            q=self.initial['shot_g'][i]
            lots[k]=lot(q/g,u,(q-r['shot_g'][i])/g)
        food=set(m.FOODS+['herb_sprig','plate'])
        support=[v[0] for pair,v in w.contact_summary.items() if set(pair.split('|'))<=food]
        provided=[tray['counter_N'],*support]
        self.snapshot(vals,lots=lots,served_ids=['plate'] if on_food.all() and herb else [],
            assist_N=sum(self.loads().values()),min_support_N=max(0.,min(provided)) if on_food.all() and herb else 0.,
            max_speed_m_s=max(np.linalg.norm(w.v[n]) for n in food),stock_g=r['shot_g'],heat_s=r['heat_s'],
            body_order=list(w.paths),poses=w.raw,plate=tray,food_C=r['C'],work_J=r['fracture_J'])
    def controls652(self):
        h=self.state.h
        return dict(degrees=self.dial652.deg,request_W=h.gas,plate_C=h.liquid_C,input_J=h.heater_J)
    def paint(self):
        self.geometry652.publish(self.state)
    def surface(self):
        h=self.state.h
        fields={self.state.paths[n]:273.15+np.mean(h.cells[i]) for i,n in enumerate(self.m.FOODS)}
        fields.update({'/Glaze/lid':273.15+h.lid_C,'/Glaze/fork':273.15+h.fork_C})
        fields.update({'/Glaze/pan':273.15+h.liquid_C,
                       '/Glaze/pan/solution':273.15+h.liquid_C})
        return fields

    def _setup_reports(self):
        import subprocess,sysconfig,tempfile
        h=self.host;w=self.state
        if not (h.independent and h.subscription is not None and w.pairs is None and
                h.food is None and h.microphone is None and
                any(v.__name__=='ArmKitchen' and '_contacts' in vars(v) for v in type(h).__mro__)):
            return
        try:
            with tempfile.TemporaryDirectory(dir=h.out) as tmp:
                src=Path(tmp)/'fold.cpp'
                src.write_text(_REPORT_MODULE)
                lib=Path(tmp)/'_glaze648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_glaze648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('01C4 original ordered reports',exc,flush=True)
            return
        self._v3=None
        try:
            from carb import Float3
            tests=[Float3(*x)for x in ((0.,0.,0.),(1e-10,-.05,.05))]
            if all(v.__getstate__()==(v.x,v.y,v.z)for v in tests):self._v3=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
        self._pairs={}
        self._origin=tuple(float(v) for v in self.m.O)
        # The original Host.solve already pulls get_contact_report() immediately
        # after EVERY fetch. Use this same report for both independent consumers.
        # No actor, geometry, threshold or contact reporting flags are altered.
        w.on_contact=self._ordered
        h.subscription=None
        print('01C4 ordered single traversal',self._v3 is not None,flush=True)

    def _resolve(self,i,j):
        w=self.state;h=self.host
        paths=set()
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            paths.add(h.actor_paths[a])
        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in paths))
        tag=next((p.rsplit('/',1)[1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        a,b=w.actor(i),w.actor(j)
        item='|'.join(sorted((a,b))) if a in w.paths or b in w.paths else None
        self._pairs[i,j]=pair if len(pair)==2 else None,tag,item,item=='board|knife'

    def _ordered(self,headers,data):
        h=self.host;w=self.state
        w.edge_impulse+=self._reports.collect(headers,data,self._pairs,self._resolve,
                                           h.hits,h.touch,w.contacts,self._v3,*self._origin)
