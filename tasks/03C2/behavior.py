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

TASK='03C2'
REVISION='toast154'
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
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"03C2 malformed contact");throw Error{};}}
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
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm03C2648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm03C2648(){return PyModule_Create(&module);}
'''

class Adapter(Base):
    """03C2 live tensor inputs, displacement, friction, cutting, heating and native ingredient ledger."""
    steps_per_tick=12
    probe='/World/ToastTask/Bodies/crust_0'
    def install(self):
        from pxr import Usd,UsdGeom as G
        import types,inspect,textwrap
        from scipy.signal import lfilter
        h=self.host
        for name in ('spec','heat','bath','material','trim','scene','crumb','placement','native'):
            mod=self.native(name)
            if sys.modules.setdefault(name,mod) is not mod:raise RuntimeError('module collision '+name)
        self.m=self.native('spec')
        self.root_path=self.native('scene').ROOT
        self.paths={k:self.root_path+'/Bodies/'+k for k in self.m.NAMES}
        dial=h.stage.GetPrimAtPath('/World/Dial4')
        P.RigidBodyAPI(dial).CreateKinematicEnabledAttr(False)
        P.Joint.Get(h.stage,'/World/Dial4/joint').CreateJointEnabledAttr(True)
        self.dynamic([*self.paths.values(),'/World/Dial4'])
        for key,path in self.paths.items():
            prim=h.stage.GetPrimAtPath(path)
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            b=X.PhysxRigidBodyAPI.Apply(prim)
            b.CreateAngularDampingAttr(.1);b.CreateLinearDampingAttr(.03)
            b.CreateSolverPositionIterationCountAttr(12)
            for g in Usd.PrimRange(prim):
                if g.HasAPI(P.CollisionAPI):
                    c=X.PhysxCollisionAPI.Apply(g);c.CreateRestOffsetAttr(0.);c.CreateContactOffsetAttr(.00022)
            if key in ('spreader','serrated','fork','nozzle'):
                # Authored handles carry real grip and resting collisions. Edges remain in the material law.
                grip=h.stage.GetPrimAtPath(path+('/bottle' if key=='nozzle' else '/grip'))
                if not grip.IsA(G.Mesh):raise RuntimeError('missing grip '+key)
                P.CollisionAPI.Apply(grip);P.MeshCollisionAPI.Apply(grip).CreateApproximationAttr('convexHull')
                X.PhysxCollisionAPI.Apply(grip).CreateContactOffsetAttr(.00022)
        # Chamber outlets come from measured vertices in the selected stage.
        self.meter_points={}
        for k in [*self.m.BATH_LOTS[1:],'vegetable_oil']:
            prim=h.stage.GetPrimAtPath(self.root_path+'/Measure_'+k)
            pts=np.asarray(G.Mesh(prim).GetPointsAttr().Get())
            bounds=G.BBoxCache(0,['default','render']).ComputeWorldBound(prim).ComputeAlignedRange()
            a,b=np.array(bounds.GetMin()),np.array(bounds.GetMax())
            self.meter_points[k]=np.r_[((a+b)/2)[:2],a[2]]
            if not len(pts) or abs(b[2]-a[2]-.058)>.001:raise RuntimeError('unknown chamber '+k)
        native=self.native('native')
        self.state=t=native.Task.__new__(native.Task)
        # The demonstration servo computes targets and then multiplies all
        # six actuator channels by the disabled hold mask. Specialize only
        # this algebraic identity. Never disable a live load, bond or contact.
        # Valid only for this selected interactive mode and no turner clamp.
        source=textwrap.dedent(inspect.getsource(native.Task.step))
        start=source.index('        err=(targetrot*inverse).as_rotvec()')
        end=source.index('        self.force=f.copy();self.torque=torque.copy()',start)
        block=source[start:end]
        if block.count('f=cap(f,18.)*self.hold[:,None];torque=cap(torque,.18)*self.hold[:,None]')!=1:
            raise RuntimeError('changed fixture mask')
        replacement="""        if self.phase!='interactive' or self.turner_load or self.hold.any():
            raise RuntimeError('external actuator is active')
        if not np.isfinite(self.vel).all():raise FloatingPointError('nonfinite velocity')
        f=np.zeros_like(self.p)
        torque=np.zeros_like(self.p)
"""
        local={}
        exec(compile(source[:start]+replacement+source[end:],str(self.source/'task/native.py'),'exec'),vars(native),local)
        t.step=types.MethodType(local['step'],t)
        t.art=types.SimpleNamespace(feedpos=self.meter_points,roots=self.paths)
        t.sim=h.sim;t.sid=h.sid;t.stage=h.stage
        t.mat=native.Material();t.trim=native.Trim()
        self._bind_crumb(t)
        # Localize just the PCM code; no file writer or controller is initialized.
        raw=(self.source/'task/evidence.py').read_text()
        i=raw.index('    def sound(self):');j=raw.index('        if self.name:self.audio',i)
        ns=dict(vars(self.m),lfilter=lfilter)
        exec(textwrap.dedent(raw[i:j]+'        return pcm\n'),ns)
        self.sound=ns['sound']
        self.ears_context=types.SimpleNamespace(task=t,recipe=types.SimpleNamespace(),last_audio={},rng=np.random.default_rng(322))
    def start(self):
        self._setup_reports()
        import omni.physics.tensors as tensors
        t=self.state;m=self.m
        t.sv=tensors.create_simulation_view('numpy',stage_id=t.sid)
        t.bodies=t.sv.create_rigid_body_view(self.root_path+'/Bodies/*')
        t.tensor_step=None;t.n_tensor=t.n_scene=0
        ids={str(p).rsplit('/',1)[1]:i for i,p in enumerate(t.bodies.prim_paths)}
        t.order=np.array([ids[k] for k in m.NAMES]);t.unorder=np.argsort(t.order)
        t.indices=np.arange(len(t.order),dtype=np.int32)
        t.read()
        if not np.allclose(t.p,m.START,rtol=0,atol=2e-6):raise ValueError('unexpected start')
        # No actor drives are enabled. All external effort comes from the real robot.
        t.target=t.p.copy();t.angles=t.rotation.as_euler('xyz')
        t.hold=np.zeros(len(t.order),bool)
        t.tick=0;t.t=t.work=0.;t.phase='interactive';t.turner_load=False
        t.support=np.zeros(8);t.mass_last=None;t.normal=t.side=t.last_roll=0.;t.last_turn=t.p[m.TURN].copy()
        t.links=[(2*i,2*i+1,m.START[2*i+1]-m.START[2*i],'halves',i) for i in range(4)]
        for i in range(3):
            for j in range(2):
                a=2*i+j;t.links.append((a,a+2,m.START[a+2]-m.START[a],'layer',i))
        for j in range(4):
            a=int(j==1);t.links.append((a,8+j,m.START[8+j]-m.START[a],'trim',j))
        t.contact_view=t.sv.create_rigid_contact_view([self.paths[k] for k in m.FOOD],max_contact_data_count=128)
        t.tool_sensor=t.sv.create_rigid_contact_view([self.paths['turner']],max_contact_data_count=64)
        if t.contact_view.sensor_count!=8:raise RuntimeError('missing slice load cells')
        self.dial=self.host.read('Dial4')[1]
        self.observe()
    def durations(self):
        t=self.state
        if t.hold.any():raise RuntimeError('unexpected fixture load')
        R=self.host.read('Dial4')[1]@self.dial.T
        t.mat.stove=math.atan2(R[2,1],R[1,1])>.02
        # Manual inlet operation by geometric contact with a surveyed rim.
        jaws={k:self.host.read(k)[0] for k in ('robot_fl_link7','robot_fl_link8','robot_fr_link7','robot_fr_link8')}
        t.mat.valves={key for key,x in self.meter_points.items() if any(np.linalg.norm(p-x-[0,0,.057])<.015 for p in jaws.values())}
        t.mat.opened={'drizzle'} if 'nozzle' in getattr(self,'last_touch',{}) else set()
        before=t.n_scene
        t.step()
        if t.n_scene-before!=12 or np.any(t.force) or np.any(t.torque):raise RuntimeError('unexpected controller load or clock')
        self.rows.extend(range(before,t.n_scene))
        self.host.t=t.t
        return ()
    def commit(self):
        self.last_touch=self.loads()
        t=self.state
        pulse=sum(self.last_touch.values())
        if pulse:t.mat.emit('steel_board',pulse*.05)
        self.ears_context.recipe.listener=self.ears().mean(0)
        self.pcm=self.sound(self.ears_context)
        self.observe()
    def observe(self):
        t=self.state;m=t.mat;u=self.m
        ledger=m.ledger();b=m.phase_bath.observe()
        ext=([0,2,4,6],[1,3,5,7],range(8),range(8),(0,1),(6,7))
        wet=[sum(m.absorbed[j,i]+m.wet[j,i] for j in indexes)for i,indexes in enumerate(ext)]
        cut=int(np.count_nonzero(m.cut[:3].mean(1)>=.90))
        held=(m.adhesion>.70)&(np.asarray(ledger['seam_g'])[:3]>0)
        filled=bool(held.all())
        stack=np.linalg.norm(t.p[:6]-t.p[2:8],axis=1).max()<.02
        empty=(m.egg_work>0)&(m.egg<1e-6)
        released=[bool(t.trim.freed(i)) for i in range(4)]
        v=dict(uncracked_eggs=np.count_nonzero((m.egg_work==0)&(m.egg>0)),bread_slices_cut=cut+int(cut==3),
            filled_sandwiches=int(filled),cut_slices=cut+int(cut==3),jam_seams=int(held[0])+int(held[2]),
            nut_seams=int(held[1]),press_N=m.pressure*u.W*u.L,
            trimmed_crust_g=sum(x for x,y in zip(ledger['crust_offcuts_g'],released) if y),
            whisked_eggs=sum(int(x>0 and y<=1e-6 and b['work_J']>0) for x,y in zip(b['dispersed_yolk_g'],b['yolk_dome_g'])),
            wet_faces=sum(int(x>0) for x in wet),bath_retained_g=sum(m.soaked.values()),bath_left_g=sum(m.bath.values()),
            drip_g=sum(m.drips.values()),face_a_s=min(m.pan_time[:2,4]),face_b_s=min(m.pan_time[6:8,5]),
            min_face_brown_fraction=min(m.brown[j,i] for i,ids in enumerate(ext) for j in ids),
            paper_oil_g=m.paper_oil,drizzle_g=ledger['drizzle_food_g'],cut_layers=np.count_nonzero(m.kerf.all((1,2))&m.final.all(1)),
            blade_work_J=m.final_work.sum(),bread_layers=int(cut==3 and filled and stack)*len(u.FOOD)//2,eggs_used=empty.sum())
        lots={}
        scales={'whole_milk':('ml',1.03),'peanut_butter':('tbsp',16.2),'sugar':('tbsp',3.75*.84/.25),
                'vanilla_extract':('tsp',1.25*.95/.25),'vegetable_oil':('tbsp',15*.92),'condensed_milk':('tbsp',18.75*1.30/1.25)}
        for k,q in ledger['input_g'].items():
            unit,scale=scales.get(k,('g',1.))
            if k=='egg':unit,q,remaining='count',len(m.egg),len(m.egg)-v['eggs_used']
            elif k=='white_loaf':remaining=q-sum(ledger['crumb_start_g']) if cut==3 and all(released) else q
            else:remaining=ledger['reservoir_g'][k]
            if not -1e-6<=remaining<=q+1e-6:raise ValueError('lot '+k)
            remaining=max(0,min(q,remaining))
            lots[k.replace('_',' ')]=dict(unit=unit,issued=q/scale,used=(q-remaining)/scale,remaining=remaining/scale)
        on_plate=all(np.linalg.norm(p[:2]-u.PLATE[:2])+math.hypot(u.W/4,u.L/2)<.161 and abs(p[2]-(u.PLATE[2]+(3.5-j//2)*u.H))<.002 for j,p in enumerate(t.p[:8]))
        served=on_plate and v['cut_layers']==4 and v['bread_layers']==4
        self.snapshot(v,lots=lots,served_ids=['+'.join(u.FOOD)] if served else [],
            assist_N=sum(self.loads().values())+np.linalg.norm(t.trim.fixt),
            min_support_N=max(0.,min(t.support[::2].sum(),t.support[1::2].sum())),
            max_speed_m_s=np.linalg.norm(t.vel[:8,:3],axis=1).max(),bread_reaction_N=t.support,
            net_pose=t.pose,material_C=m.temps,pan_C=m.pan,stove=m.stove,
            inlets=sorted(m.valves),egg_work_J=m.egg_work,wet_g=wet,body_order=u.NAMES)
    def _bind_crumb(self,t):
        from pxr import Usd,UsdGeom as G
        import textwrap, tempfile
        scene=self.native('scene')
        stage=self.host.stage
        a=scene.Kitchen.__new__(scene.Kitchen)
        a.s=Usd.Stage.CreateInMemory()
        a.faces={};a.raw_surface={};a.fill={};a.roughness={};a.paths={}
        a.stock={};a.paste_mesh={};a.roots=self.paths
        # Derive the loaf's shared pore field, film grids and reservoir bases
        # from the selected geometry. No extra live bodies, lights or drives.
        src=(self.source/'task'/'scene.py').read_text()
        env=dict(vars(scene),self=a,stage=a.s,s=a.s)
        def part(left,right):
            start=src.index('        '+left)
            exec(textwrap.dedent(src[start:src.index('        '+right,start)]),env)
        part("colors={'grain'",'self.make_stations()')
        part('rng=np.random.default_rng(322)','for i in range(8,12): self.crust(i)')
        env['m']=a.m
        exec(textwrap.dedent(src[src.index('        a,d=np.meshgrid(np.linspace(0.,2*pi,181)'):src.index('    def vessel(')]),env)
        for j,k in enumerate(('jam','nut')):a.reservoir(k,scene.POTS[j],scene.WELL,a.m[k])
        a.tool('spreader')
        def mesh(g):
            live=G.Mesh.Get(stage,g.GetPath())
            if not live:raise RuntimeError('missing surface '+str(g.GetPath()))
            return live
        if len(a.faces)!=48:raise RuntimeError('missing crumb region')
        for k,(g,c,grain,w) in a.faces.items():
            live=mesh(g)
            if len(live.GetPointsAttr().Get())!=len(c):raise RuntimeError(('wrong toast topology',k))
            a.faces[k]=(live,c,grain,w)
            a.roughness[k]=G.PrimvarsAPI(live.GetPrim()).GetPrimvar('crumbRoughness')
            if not a.roughness[k]:raise RuntimeError(('missing crumb roughness',k))
        for collection in (a.fill,a.paste_mesh):
            for k,(g,*args) in collection.items():collection[k]=(mesh(g),*args)
        a.bath=mesh(a.bath)
        a.feedpos=self.meter_points
        a.jets={k:G.BasisCurves.Get(stage,g.GetPath()) for k,g in a.jets.items()}
        for k,(g,tr,scale,base,radius) in a.stock.items():
            live=mesh(g)
            a.stock[k]=(live,G.XformOp(live.GetPrim().GetAttribute(tr.GetOpName())),
                        G.XformOp(live.GetPrim().GetAttribute(scale.GetOpName())),base,radius)
        a.s=stage
        t.art=a;t._stock={};t.grid=scene.grid_faces(31,31);t.film_grid={}
        t.surfaces=_Inline()
        previous=os.environ.get('EN26_TRIAL_ROOT')
        try:
            with tempfile.TemporaryDirectory(dir=self.host.out) as d:
                os.environ['EN26_TRIAL_ROOT']=d
                t.bread=self.native('crumb').Bread(a,t.surfaces)
        finally:
            if previous is None:os.environ.pop('EN26_TRIAL_ROOT',None)
            else:os.environ['EN26_TRIAL_ROOT']=previous
    def paint(self):
        from pxr import Sdf
        t=self.state
        t.bread.prepare(t.tick,t.mat)
        with Sdf.ChangeBlock():t.sync_surfaces()

    def surface(self):
        t=self.state
        fields={self.root_path:294.15,'/World/FryPan':273.15+t.mat.pan}
        for i,k in enumerate(self.m.FOOD):
            p=self.paths[k];fields[p]=273.15+t.mat.temps[i,6]
            for j in range(6):fields[p+'/f'+str(j//2)+('p' if j%2 else 'n')]=273.15+t.mat.temps[i,j]
        return fields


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
                lib=Path(tmp)/'_arm03C2648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm03C2648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('03C2 original ordered reports',exc,flush=True)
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
        print('03C2 ordered arm traversal',self._v3 is not None,flush=True)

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
# Candidate 656. Change only actuation and publication, never a scored field.
class _Inline:
    """Run mesh work on the physics thread, bounded by the same exposure."""
    def __init__(self,*a,**kw):pass
    def submit(self,fn,*a,**kw):
        from concurrent.futures import Future
        future=Future()
        future.set_result(fn(*a,**kw))
        return future
    def shutdown(self,*a,**kw):pass
