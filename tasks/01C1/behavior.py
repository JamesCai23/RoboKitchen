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

TASK='01C1'
REVISION='eggs105'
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
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"01C1 malformed contact");throw Error{};}}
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
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm01C1651",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm01C1651(){return PyModule_Create(&module);}
'''


class Adapter(Base):
    steps_per_tick=12
    probe='/World/Scramble/whisk'
    def install(self):
        import types,subprocess,ctypes as C
        from pxr import Usd,UsdGeom as G
        self.M=m=self.native('drive')
        self.callback=C.CFUNCTYPE(None,C.c_int,C.c_void_p)
        # Bind one measured wrench per native 1/240 s substep. Never enter the target controller.
        raw=(m.D/'flow.cpp').read_text()
        def once(src,old,new):
            if src.count(old)!=1:raise RuntimeError('native source drift')
            return src.replace(old,new)
        raw=once(raw,'struct Body{','''static void (*sense)(int, double*) = nullptr;
static double external_load[13][4];
extern "C" void bind_robot(void (*fn)(int,double*)){sense=fn;}
struct Body{''')
        raw=once(raw,'   rigid(c,(k+1.)/12.);','   sense(k,&external_load[0][0]); rigid(c,(k+1.)/12.);')
        raw=once(raw,'   o.v+=f*(dt/m)','''   auto* jv=external_load[j];
   f={jv[0],jv[1],jv[2]};tau=jv[3];
   o.v+=f*(dt/m)''')
        path=self.host.out/'live_flow.cpp'
        path.write_text(raw)
        lib=path.with_suffix('.so')
        subprocess.run(['g++','-O3','-pthread','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(path),'-o',str(lib)],check=True)
        self.lib=C.CDLL(str(lib))
        m.compile_native=lambda:self.lib
        class Interactive(m.Run):
            def program(self):
                self.gas={0:0.}
        self.state=state=Interactive('interactive')
        self.cb=self.callback(self.couple)
        self.lib.bind_robot(self.cb)
        path=m.D/'register.py'
        mod=types.ModuleType(self.module+'.register');mod.__file__=str(path)
        mod.out=self.host.out
        src=once(path.read_text(),"folder.parents[1]/'register.so'","out/'register.so'")
        exec(compile(src,str(path),'exec'),vars(mod))
        sys.modules[mod.__name__]=mod
        shape=self.native('shape')
        self.draw=draw=shape.Scene.__new__(shape.Scene)
        draw.stage=self.host.stage;draw.r=state;draw.data={};draw.mats={};draw.rng=np.random.default_rng(205)
        draw.builder=shape.SurfaceBuilder()
        draw.roots=[]
        self.cloud=[];self.paths=[]
        stage=self.host.stage
        root=stage.GetPrimAtPath(shape.ROOT)
        if not np.allclose(root.GetAttribute('xformOp:translate').Get(),m.cart,atol=1e-6):raise ValueError('incorrect station origin')
        for i,name in enumerate(m.names):
            path=shape.ROOT+'/'+name
            p=stage.GetPrimAtPath(path)
            self.paths.append(path)
            draw.roots.append(G.Xformable(p).GetOrderedXformOps()[0])
            points=np.concatenate([np.array(G.Mesh(g).GetPointsAttr().Get()) for g in p.GetChildren() if g.IsA(G.Mesh)])
            self.cloud.append(points[np.unique(np.round(points*700),axis=0,return_index=True)[1]])
        self.radii=np.array([np.linalg.norm(c,axis=1).max() for c in self.cloud])
        self.fingers={}
        cache=G.BBoxCache(0,['guide','default','proxy','render'])
        for side in ('fl','fr'):
            for j in ('7','8'):
                key='robot_'+side+'_link'+j
                p=stage.GetPrimAtPath('/World/'+key)
                boxes=[cache.ComputeRelativeBound(g,p).ComputeAlignedRange() for g in Usd.PrimRange(p,Usd.TraverseInstanceProxies()) if g.HasAPI(P.CollisionAPI)]
                if not boxes:raise RuntimeError(key)
                self.fingers[key]=(np.array([a.GetMin() for a in boxes]),np.array([a.GetMax() for a in boxes]))
        dial=stage.GetPrimAtPath('/World/dial_2')
        P.RigidBodyAPI(dial).CreateKinematicEnabledAttr(False)
        P.Joint.Get(stage,'/World/dial_2/joint').CreateJointEnabledAttr(True)
        self.dynamic(['/World/dial_2'])
        self.mic=self.native('audio').Ear()
        self.samples=[]
        self.previous={}
        self.touch={}
        self.whisk=self.stir=self.relaxed=0.
        self.heat=self.first=self.second=self.folds=0
        self.opened=np.zeros(2,bool)
        self.previous_fold=False
        self.ready_set=False
        self.first_done=self.second_done=False
        self.held=0
    def _jaw_poses(self):
        # Still sample all four rigid bodies at every substep. Only the
        # quaternion conversion is batched. Check against the host at reset.
        from scipy.spatial.transform import Rotation
        if not self._scalar:
            read=self.host.eng.get_rigidbody_transformation
            for j,path in enumerate(self._jaw_paths):
                record=read(path)
                if not record.get("ret_val"):raise RuntimeError("missing jaw "+path)
                p=record['position'];q=record['rotation']
                self._xyz[j]=p[0],p[1],p[2]
                self._quat[j]=q[0],q[1],q[2],q[3]
            R=Rotation.from_quat(self._quat).as_matrix()
        if self._scalar or self._check_pose:
            original=[self.host.read(k) for k in self.fingers]
            if self._scalar or any(not np.array_equal(p,self._xyz[j]) or not np.array_equal(A,R[j])
                                   for j,(p,A) in enumerate(original)):
                self._scalar=True
                return original
            self._check_pose-=1
        return zip(self._xyz,R)

    def start(self):
        self._setup_reports()
        self._jaw_paths=tuple('/World/'+key for key in self.fingers)
        self._xyz=np.empty((len(self.fingers),3))
        self._quat=np.empty((len(self.fingers),4))
        self._check_pose=self.steps_per_tick
        self._scalar=False
        self._bounds={k:(lo.min(0),hi.max(0))for k,(lo,hi)in self.fingers.items()}
        self._reach=self.radii+.08
        self.dial=self.host.read('dial_2')[1]
        self.observe()
    def probe_pose(self):
        b=self.state.b[10]
        return np.r_[self.M.cart+b[:3],0.,math.sin(b[6]/2),0.,math.cos(b[6]/2)].tolist()
    def loads(self):return {**super().loads(),**self.touch}
    def couple(self,sub,pointer):
        import ctypes as C
        out=np.ctypeslib.as_array(C.cast(pointer,C.POINTER(C.c_double)),(52,)).reshape(13,4)
        out.fill(0)
        if self.fail is not None:return
        try:
            if sub!=len(self.rows):raise RuntimeError('substep clock')
            self.contact(out,sub)
            self.host.sim.simulate(1/240,self.host.t);self.host.sim.fetch_results()
            self.host.t+=1/240
            self.rows.append(np.linalg.norm(out[:,:3],axis=1).sum())
        except BaseException as e:self.fail=e
    def contact(self,out,sub):
        from scipy.spatial.transform import Rotation
        m=self.M;s=self.state
        rotations={}
        for (key,(lo,hi)),(p,A) in zip(self.fingers.items(),self._jaw_poses()):
            p=p-m.cart
            lower,upper=self._bounds[key]
            old,B=self.previous.get(key,(p,A));self.previous[key]=(p,A)
            for i in np.flatnonzero(np.linalg.norm(s.b[:,:3]-p,axis=1)<self._reach):
                b=s.b[i]
                if i not in rotations:rotations[i]=Rotation.from_euler('y',b[6]).as_matrix()
                mat=rotations[i]
                cloud=(self.cloud[i]@mat.T+b[:3]-p)@A
                x=cloud[np.all((cloud>=lower)&(cloud<=upper),axis=1)]
                if not len(x):continue
                depth=np.minimum(x[:,None,:]-lo,hi-x[:,None,:]).min(2)
                a,d=np.unravel_index(np.argmax(depth),depth.shape)
                pen=depth[a,d]
                if pen<=0:continue
                site=x[a];face=np.r_[site-lo[d],hi[d]-site].argmin()
                n=A[:,face%3]*(1 if face>=3 else -1);point=p+A@site
                r=point-b[:3]
                rel=b[3:6]+np.cross([0.,b[7],0.],r)-(point-old-B@site)*240
                vn=rel@n
                load=np.clip(min(1600.,.45*b[8]*240**2)*pen-.43*b[8]*vn*240,0.,s.cmd[0,i,5])
                if not load:continue
                slide=rel-vn*n
                force=n*load-slide*min(.42*b[8]*240,.6*load/max(1e-12,np.linalg.norm(slide)))
                out[i,:3]+=force;out[i,3]+=np.cross(r,force)[1]
                self.host.sim.apply_force_at_pos(self.host.sid,T.sdfPathToInt('/World/'+key),tuple(-force),tuple(m.cart+point))
                obj=m.names[i]
                self.touch[obj]=self.touch.get(obj,0.)+np.linalg.norm(force)/12
                self.samples.append(dict(sub=sub,finger=key,actor=obj,force_N=force,site_m=m.cart+point))
    def durations(self):
        import ctypes as C
        s=self.state;m=self.M
        s.tick+=1
        R=self.host.read('dial_2')[1]@self.dial.T
        s.gas={s.tick:max(0.,min(1.,math.atan2(R[0,2],R[0,0])/math.radians(145.)))}
        self.touch.clear();self.samples.clear();self.fail=None
        if s.cmd[:,:,4].any():raise RuntimeError('scripted drive enabled')
        ptr=lambda x:C.c_void_p(x.ctypes.data)
        s.lib.advance(ptr(s.b),ptr(s.p),ptr(s.s),len(s.p),ptr(s.cmd),C.c_double(s.gas[s.tick]),ptr(s.links),ptr(s.gel),ptr(m.crust),len(m.crust),ptr(s.contact))
        if self.fail is not None:raise self.fail
        if self._report_error is not None:raise RuntimeError("contact report") from self._report_error
        if abs(s.s[0]-self.host.t)>1e-5:raise RuntimeError('particle time drift')
        return ()
    def commit(self):
        s=self.state
        self.pcm=self.mic.packet(s)
        self.observe()
    def observe(self):
        state=self.state;p,g,b,s=state.p,state.gel,state.b,state.s
        mass=lambda mask:1000*p[mask,7].sum()
        raw=p[:,9]<2;mix=p[:,9]<3
        pan=p[:,10]==0
        egg_in_shell=[bool(np.any((p[:,9]==j)&(p[:,10]==6+j))) for j in (0,1)]
        self.opened|=(s[8:10]>.0032)&(b[8:10,0]-b[6:8,0]>=.034)
        active=s[4]>0
        touch=s[51]>0
        amount=float(1000*(p[mix,7]*p[mix,11]).sum())
        if active and not np.any(pan):self.heat+=1
        if s[42]>0:self.whisk+=max(0.,b[10,19])
        if touch and not self.previous_fold:self.folds+=1
        self.previous_fold=touch
        if not active and (mix&pan).any():
            self.relaxed+=max(0.,amount-getattr(self,'prior_curd',amount))
            if touch and self.relaxed>0:self.stir+=max(0.,b[11,19])
        self.prior_curd=amount
        if active and (mix&pan).any() and abs(b[0,6])<=.01 and not touch:
            self.held+=1
            if self.folds==0:self.first=max(self.first,self.held)
            elif self.first>=400:self.second=max(self.second,self.held)
        else:self.held=0
        toast=b[12]
        plated=bool(toast[2]==.009 and np.linalg.norm(toast[:2]-[.425,-.155])<.05 and toast[20]>0)
        dish=(np.hypot(p[:,0]-.425,p[:,1]+.155)<.127)&(p[:,10]<0)
        over=self.M.over_slice(p,toast)&(p[:,9]<4)
        v=dict(intact_eggs=sum(egg_in_shell),egg_set_g=float(1000*(p[raw,7]*p[raw,11]).sum()),
            eggs_in_pan=len(set(p[raw&pan,9])),opened_eggs=self.opened.sum(),whisk_work_J=self.whisk,
            preheat_s=self.heat/20,melted_butter_g=s[28]*1000,browned_butter_g=mass((p[:,9]==3)&(p[:,17]>0)),
            undisturbed_first_s=self.first/20,undisturbed_second_s=self.second/20,fold_contacts=self.folds,
            off_heat_set_g=self.relaxed,last_stir_J=self.stir,soft_curd_g=1000*np.sum(p[mix,7]*g[mix,0]*(1.-g[mix,1])),
            scorched_g=mass(p[:,17]>0),plated_toast_g=toast[8]*1000 if plated else 0.,
            toast_servings=int(plated and mass(over)>0),eggs_used=sum(bool(np.any(dish&(p[:,9]==j))) for j in (0,1)))
        initial=state.initial
        lots={}
        def lot(k,q,u,left):
            if abs(q-left)<1e-8:left=q
            if not 0<=left<=q:raise ValueError('imbalance: '+k)
            lots[k]=dict(unit=u,issued=q,remaining=left,used=q-left)
        lot('egg',len(set(initial[initial[:,9]<2,9])),'count',sum(egg_in_shell))
        lot('toast',int(toast[8]>0),'slice',int(not plated))
        for j,k,u,factor in ((2,'single cream','tbsp',15.15),(3,'butter','g',1),(4,'salt','g',1),(5,'black pepper','g',1)):
            lot(k,1000*initial[initial[:,9]==j,7].sum()/factor,u,mass((p[:,9]==j)&(p[:,10]==j))/factor)
        self.snapshot(v,lots=lots,served_ids=['toast-body-12'] if plated else [],
            assist_N=sum(super().loads().values())+max(self.rows,default=0.),
            min_support_N=max(0.,min(s[6],toast[20])*20) if plated else 0.,
            max_speed_m_s=max(np.linalg.norm(p[p[:,9]<4,3:6],axis=1).max(),np.linalg.norm(toast[3:6])),
            bodies=b,thermal_C=s[1:4],contact_samples=self.samples,pan_W=s[4],shell_Ns=s[8:10],
            ingredients_g=[mass(p[:,9]==j) for j in range(6)])
    def paint(self):
        self.draw.update(self.state,self.draw.prepare(self.state))
    def surface(self):
        s=self.state
        out={self.paths[0]:s.s[2]+273.15,self.paths[12]:s.s[3]+273.15}
        for i,path in enumerate(self.paths):
            group=s.p[s.p[:,10]==i]
            if len(group) and i not in (0,12):out[path]=273.15+np.average(group[:,6],weights=group[:,7])
        for mesh,j,_,t in self.draw.data.values():
            if len(t):out[str(mesh.GetPath())]=float(np.mean(t))+273.15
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
                lib=Path(tmp)/'_arm01C1651.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm01C1651',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('01C1 original ordered reports',exc,flush=True)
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
        print('01C1 ordered arm traversal',self._v3 is not None,flush=True)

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
