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

TASK='05P'
REVISION='fruit110'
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
void ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,"05P malformed contact");throw Error{};}}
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
PyModuleDef module={PyModuleDef_HEAD_INIT,"_arm05P648",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__arm05P648(){return PyModule_Create(&module);}
'''

class Adapter(Base):
    probe='/World/Pome_corer0'
    steps_per_tick=12
    def install(self):
        import ast,textwrap
        from scipy.signal import lfilter
        from pxr import Usd,UsdGeom as U,Vt
        import inspect
        h=self.host
        M=self.M=self.native('model')
        class Interactive(M.Task):
            def plan(self):pass
            def probe(self,name,t):
                old=self.indent.copy()
                self.indent+=M.DT*(self.press-M.PROBE_K*self.indent)/96.
                self.compression=M.PROBE_K*self.indent
                self.sound('press',0.,float(np.maximum(0,(self.indent-old)*self.press).sum()))
            def contacts(self,name,F):
                F+=self.arm
                self.external=self.arm.copy()
                return super().contacts(name,F)
        self.state=t=Interactive('robot')
        self.paths=['/World/Pome_'+key for key in t.ids]
        self.spatial_paths=self.paths
        self.dynamic(self.paths)
        for path in self.paths:
            rb=X.PhysxRigidBodyAPI.Apply(h.stage.GetPrimAtPath(path))
            rb.CreateSleepThresholdAttr(0.);rb.CreateAngularDampingAttr(0.);rb.CreateLinearDampingAttr(0.)
        # Load native PCM and view functions without importing cameras or trajectory runners.
        self.ns=ns=dict(vars(M),U=U,Vt=Vt,lfilter=lfilter,sleeve=self.native('channel').sleeve)
        for file,name in [('record','Stereo'),('runtime','Native')]:
            path=self.source/('task/'+file+'.py')
            node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name==name)
            if name=='Native':node.body=[n for n in node.body if getattr(n,'name',None) in ('geometry','read','write_points')]
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        self.sound=ns['Stereo']()
        self.mesh=ns['Native']()
        self.mesh.skins=[]
        for i in range(22):
            for j,(key,g,*_) in enumerate(M.inventory()[i][1]):
                if key!='cuticle':continue
                mesh=U.Mesh.Get(h.stage,self.paths[i]+'/'+key+'_'+str(j))
                self.mesh.skins.append((i,mesh,g.reshape(-1,3)-t.C[i]))
        ns.update(self=self.mesh,t=t,st=h.stage,paths=self.paths,root=h.out,Surface=self.native('deform').Surface,build=self.native('deform').build)
        (h.out/'kit_runtime').mkdir()
        raw=(self.source/'task/runtime.py').read_text()
        a=raw.index('        kernel=build(');b=raw.index('        for path in paths:',a)
        c=raw.index('        cuticles={');d=raw.index('        # All physics schemas',c)
        exec(textwrap.dedent(raw[a:b]+raw[c:d]),ns)
        cache=U.BBoxCache(0,['guide','default','proxy','render'])
        self.fingers={}
        for side in ('fl','fr'):
            for j in ('7','8'):
                key='robot_'+side+'_link'+j
                p=h.stage.GetPrimAtPath('/World/'+key)
                boxes=[cache.ComputeRelativeBound(g,p).ComputeAlignedRange() for g in Usd.PrimRange(p,Usd.TraverseInstanceProxies()) if g.HasAPI(P.CollisionAPI)]
                if not boxes:raise RuntimeError('jaw geometry')
                self.fingers[key]=(np.array([a.GetMin() for a in boxes]),np.array([a.GetMax() for a in boxes]))
        self.radii=np.array([np.linalg.norm(c,axis=1).max() for c in t.cloud])
        self.samples=[]
        for c in t.cloud:
            # At most one sample per 1 mm material voxel.
            self.samples.append(c[np.unique(np.rint(c*1000),axis=0,return_index=True)[1]])
        self.radius=np.array([np.linalg.norm((c+t.C[i])[:,:2],axis=1).max() for i,c in enumerate(t.cloud)])
        self.touch={}
        self.selected=set()
        self.previous={}
        self.compared=np.zeros(4)
        self.intervals=[]
        self.peak=np.zeros(2)
        self.pad_history=np.zeros(4)
        self.spare_gap=np.ones(2)*np.inf
    def start(self):
        self._setup_reports()
        import omni.physics.tensors as tensors
        self.tensor=tensors.create_simulation_view('numpy',stage_id=self.host.sid)
        body=self.mesh.body=self.tensor.create_rigid_body_view('/World/Pome_*')
        self.order=np.array([self.paths.index(p) for p in body.prim_paths])
        self.mesh.unsort=np.argsort(self.order)
        t=self.state
        self._jaw_paths=tuple('/World/'+key for key in self.fingers)
        self._xyz=np.empty((len(self.fingers),3))
        self._quat=np.empty((len(self.fingers),4))
        self._scalar=False
        self._check_pose=self.steps_per_tick
        self._bounds={k:(lo.min(0),hi.max(0)) for k,(lo,hi) in self.fingers.items()}
        self._reach=self.radii+.08
        self.mesh.read(t)
        if not np.allclose(t.reset,t.p,atol=.0001) or not np.allclose(t.mass,body.get_masses().reshape(-1)[self.mesh.unsort],atol=1e-5):raise ValueError('changed fruit reset')
        self.idx=np.arange(len(self.paths),dtype=np.uint32)
        self.frac=t.damage.copy()
        self.work=t.energy.copy()
        self.clearance()
        self.observe()
    def clearance(self):
        m=self.M;t=self.state
        r=m.origins(t,slice(None))
        b=r[20:22,None,:2]-r[None,22:26,:2]
        a=getattr(self,'prior',b);self.prior=b
        d=b-a
        u=np.clip(-np.sum(a*d,axis=2)/np.maximum(1.e-25,(d*d).sum(2)),0.,1.)
        gap=np.linalg.norm(a+d*u[:,:,None],axis=2)-self.radius[20:22,None]-self.radius[None,22:26]
        self.spare_gap=np.minimum(self.spare_gap,gap.min(1))
        if np.min(self.spare_gap)<=0:raise RuntimeError('unresolved spare strike: spare mesh lacks fracture lattice')
    def loads(self):
        return self.touch.copy()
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

    def traction(self):
        # Same signed point contact formulation as the station's measured board support.
        # Use the surface vertex cloud and each actual finger collision box, in metres.
        m=self.M;t=self.state
        force=t.arm=np.zeros_like(t.p)
        self.torque=np.zeros_like(t.p)
        loads=np.zeros((4,2))
        for (key,(lo,hi)),(xyz,R) in zip(self.fingers.items(),self._jaw_poses()):
            lower,upper=self._bounds[key]
            p=(xyz-m.ORIGIN)@m.B
            A=m.B.T@R
            last,L=self.previous.get(key,(p,A))
            self.previous[key]=(p,A)
            for i in np.flatnonzero(np.linalg.norm(t.p-p,axis=1)<self._reach):
                cloud=self.samples[i]
                local=(cloud@t.rot[i].T+t.p[i]-p)@A
                # Narrow phase uses the closest face of each convex finger segment.
                mask=np.all((local>=lower)&(local<=upper),axis=1)
                if not mask.any():continue
                x=local[mask]
                depth=np.minimum(x[:,None,:]-lo,hi-x[:,None,:]).min(2)
                a,b=np.unravel_index(np.argmax(depth),depth.shape)
                pen=depth[a,b]
                if pen<=0:continue
                site=x[a]
                sign=np.r_[site-lo[b],hi[b]-site].argmin()
                n=A[:,sign%3]*(1 if sign>=3 else -1)
                point=p+A@site
                r=point-t.p[i]
                rel=t.v[i]+np.cross(t.om[i],r)-(point-last-L@site)/m.DT
                vn=rel@n
                load=np.clip(min(1000.,.51*t.mass[i]/m.DT**2)*pen-.49*t.mass[i]*vn/m.DT,0.,t.cap[i])
                if not load:continue
                slide=rel-vn*n
                F=n*load-slide*min(.46*t.mass[i]/m.DT,load*.58/max(1e-12,np.linalg.norm(slide)))
                force[i]+=F
                self.torque[i]+=np.cross(r,F)
                self.host.sim.apply_force_at_pos(self.host.sid,T.sdfPathToInt('/World/'+key),tuple(-m.B@F),tuple(m.ORIGIN+m.B@point))
                if i<22:loads[i//10 if i<20 else i-18,int(key.endswith('8'))]+=load
                obj='Pome_'+t.ids[i]
                ns=np.linalg.norm(F)*m.DT
                self.touch[obj]=self.touch.get(obj,0.)+20*ns
                self.intervals.append(dict(finger=key,actor=obj,sub=t.sub,impulse_Ns=F*m.DT,site=point))
                t.sound('impact',t.p[i,0],max(0.,-F@rel*m.DT))
        t.press=loads.min(1)
        self.pad_history=np.maximum(self.pad_history,t.press)
    def board(self,*unused):return False
    def integrate(self,t,F,tau):
        tau+=self.torque
        a=np.ascontiguousarray(F[self.order]@self.M.B.T,dtype='f')
        b=np.ascontiguousarray(tau[self.order]@self.M.B.T,dtype='f')
        if self.mesh.body.apply_forces_and_torques_at_position(a,b,None,self.idx,True) is False:raise RuntimeError('failed native load')
    def pre(self,dt):
        m=self.M;t=self.state
        t.sub=len(self.rows)
        if not t.sub:
            self.touch.clear();self.intervals.clear()
            self.peak[:]=0;t.taps=[]
            t.temp[:22,0]+=.00006*t.compression.repeat([10,10,1,1])*(28-t.temp[:22,0])
        self.traction()
        # No commanded actor, pose target or press. 'bore' only enables live sleeve contact.
        t.substep('bore',np.array([],dtype=int),t.p,t.rot,self)
        engaged=(t.energy>self.work)&(t.damage>self.frac)
        self.work=t.energy.copy();self.frac=t.damage.copy()
        for j,col in enumerate((engaged[:,0],engaged[:,1:].any(1))):
            self.peak[j]=max(self.peak[j],t.cut_load[2*j:2*j+2][col].sum())
        if not t.damage.any():
            use=t.press>0
            self.compared[use]=np.maximum(self.compared[use],t.indent[use]/t.press[use])
        center=m.origins(t,slice(None))
        for j in (0,1):
            if self.compared[j]>self.compared[j+2]>0 and (np.linalg.norm(center[22+j,:2]-center[10*j,:2])<.00065 or engaged[j,0]):
                self.selected.add(j)
    def post(self,dt):
        t=self.state
        self.mesh.read(t)
        self.clearance()
        return float(np.linalg.norm(t.arm,axis=1).sum())
    def commit(self):
        t=self.state;t.tick+=1;t.thermal()
        self.pcm=self.sound.audio(t.taps)
        self.observe()
    def observe(self):
        t=self.state;m=self.M
        v=t.measure()['values']
        radial=t.severed[:,1:]
        cut=radial&np.roll(radial,-1,axis=1)&t.severed[:,:1]
        roots=m.origins(t,slice(None))
        items={};halves={}
        for i in range(22):
            j=i//10 if i<20 else i-20
            fruit=('apple','pear')[j]
            origin='ripe_'+fruit
            key=t.ids[i]
            obs=dict(mass_g=1000*(t.mass[i]-t.evap[i]),support_N=t.support[i],center_m=t.p[i])
            if i>=20:
                dx,dy=np.abs(t.p[i,:2]-t.p[28,:2])
                zone='drawer' if dx<.089 and dy<.049 and t.p[i,2]<.06 else '-'
                items[key]=dict(obs,kind=fruit+'_unripe',origin=key,zone=zone)
            elif i%10>=8:
                zone=origin if not t.extracted[j] else 'board' if t.support[i]>0 and abs(roots[i,2])<.0001 else '-'
                for x,k in zip(m.BX,'ab'):
                    if abs(t.p[i,0]-x)<.137 and abs(t.p[i,1]-m.BY)<.107 and roots[i,2]<.030:zone='box_'+k
                halves[key]=dict(obs,origin=origin,zone=zone,root_m=roots[i])
            else:
                zone=origin if not cut[j,i%10] else '-'
                if zone=='-' and t.extracted[j]:
                    cloud=t.cloud[i]@t.rot[i].T+t.p[i]
                    lo,hi=cloud.min(0),cloud.max(0)
                    for x,k in zip(m.BX,'ab'):
                        for dx,slot in ((-.0645,'apple'),(.0645,'pear')):
                            if lo[2]>=-.0112 and hi[2]<.030 and lo[1]>m.BY-.1007 and hi[1]<m.BY+.1007 and lo[0]>x+dx-.061 and hi[0]<x+dx+.061:
                                zone='box_'+k+'_'+slot
                items[key]=dict(obs,kind=fruit+'_wedge',origin=origin,zone=zone)
        v.update(selected_ripe_count=len(self.selected),whole_count=4-t.severed.any(1).sum(),
                 corer_work_peak_N=self.peak[0],knife_work_peak_N=self.peak[1],
                 core_on_food_g=sum(x['mass_g'] for x in halves.values() if x['zone'].startswith('box_')))
        for x,k in zip(m.BX,'ab'):
            delta=roots[26:28]-[x,m.BY,.030]
            aligned=np.linalg.norm(delta[:,:2],axis=1)<.002
            v['lid_'+k+'_gap_mm']=np.where(aligned,np.abs(delta[:,2]),np.linalg.norm(delta,axis=1)).min()*1000
        self.snapshot(v,items=items,core_halves=halves,assist_N=max([sum(self.touch.values()),*self.rows]),
            support_N=t.support.min(),max_speed_m_s=np.linalg.norm(t.v,axis=1).max(),probe_contacts=self.intervals,
            temperature_C=t.temp,tool_N=t.cut_load,indent_m=t.indent,compression_N=t.compression,
            depth_m=t.damage,fracture_J=t.energy,spare_clearance_m=self.spare_gap)
    def paint(self):self.mesh.geometry(self.state)
    def surface(self):
        return {path:self.state.temp[i,0]+273.15 for i,path in enumerate(self.paths)}
    def surface_many(self,segments,xyz):
        # Keep each native instance's matrix products at their original
        # shape. Group only the elementwise radial and diffusion terms.
        m=self.M;t=self.state
        index={p:i for i,p in enumerate(self.paths)}
        ids=np.empty(len(xyz),dtype=np.intp)
        q=np.empty((len(xyz),3),dtype=np.float64)
        for path,sl in segments:
            i=index[path];ids[sl]=i
            q[sl]=((xyz[sl]-m.ORIGIN)@m.B-t.p[i])@t.rot[i]+t.C[i]
        T=t.temp[ids]
        temp=T[:,0].copy()
        fruit=ids<22
        f_id=np.where(ids<20,ids//10,ids-18)
        for f in range(4):
            use=fruit&(f_id==f)
            if not use.any():continue
            v=q[use];u=T[use]
            r=np.linalg.norm(v[:,:2],axis=1)
            surface=m.radial(f,np.arctan2(v[:,1],v[:,0]),np.clip(v[:,2]/m.H[f],0,1))
            rind=np.clip((r-surface+.0035)/.0035,0,1)
            core=np.clip((.013-r)/.009,0,1)
            temp[use]=u[:,2]*core+(1-core)*(u[:,0]*rind+u[:,1]*(1-rind))
        b=np.exp(-np.maximum(0,q[:,2])/np.where(fruit,.007,.018))
        val=temp*(1-b)+T[:,3]*b+273.15
        # Different vector lengths can select different libm implementations.
        # Re-evaluate ambiguous centikelvin ties at the source instance size.
        ties=np.flatnonzero(np.abs(np.remainder(val*100.,1.)-.5)<1.e-7)
        if len(ties):
            n=0
            for path,sl in segments:
                if ties[n]<sl.stop:
                    val[sl]=self.surface_at(path,xyz[sl])
                    n=np.searchsorted(ties,sl.stop)
                    if n==len(ties):break
        return val

    def surface_at(self,path,xyz):
        m=self.M;t=self.state;i=self.paths.index(path)
        q=((xyz-m.ORIGIN)@m.B-t.p[i])@t.rot[i]+t.C[i]
        T=t.temp[i]
        if i<22:
            f=i//10 if i<20 else i-18
            r=np.linalg.norm(q[:,:2],axis=1)
            surface=m.radial(f,np.arctan2(q[:,1],q[:,0]),np.clip(q[:,2]/m.H[f],0,1))
            rind=np.clip((r-surface+.0035)/.0035,0,1);core=np.clip((.013-r)/.009,0,1)
            temp=T[2]*core+(1-core)*(T[0]*rind+T[1]*(1-rind))
        else:temp=T[0]
        b=np.exp(-np.maximum(0,q[:,2])/(.007 if i<22 else .018))
        return temp*(1-b)+T[3]*b+273.15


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
                lib=Path(tmp)/'_arm05P648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                links=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib),*links],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_arm05P648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('05P original ordered reports',exc,flush=True)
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
        print('05P ordered arm traversal',self._v3 is not None,flush=True)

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
