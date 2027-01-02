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

TASK='02C4'
REVISION='pasta168'
_REPORT_MODULE = "// Only public CPython interfaces into the SDK vector objects.\n// Compiled with -ffp-contract=off -fno-fast-math -fno-builtin-pow.\n#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n#include <cmath>\n#include <cstdint>\n#include <cstring>\n#include <algorithm>\n#include <exception>\nnamespace {\nstruct Error {};\nvoid ok(bool value){if(!value){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,\"02C4 malformed contact\");throw Error{};}}\nstruct Own {\n    PyObject* v;\n    explicit Own(PyObject* p):v(p){ok(p!=nullptr);}\n    ~Own(){Py_DECREF(v);}\n    Own(const Own&)=delete;\n    operator PyObject*()const{return v;}\n};\nstruct Field {\n    Own key;\n    Field(const char* k):key(PyUnicode_FromString(k)){}\n    PyObject* attr(PyObject* o)const{return PyObject_GetAttr(o,key);}\n    long get(PyObject* o)const{Own a(attr(o));auto x=PyLong_AsLong(a);ok(!PyErr_Occurred());return x;}\n};\nPyObject* at(PyObject* t,int j){auto p=PyTuple_GetItem(t,j);ok(p!=nullptr);return p;}\ndouble num(PyObject* p){auto d=PyFloat_AsDouble(p);ok(!PyErr_Occurred());return d;}\nPyObject* lookup(PyObject* d,PyObject* k){auto p=PyDict_GetItemWithError(d,k);ok(!PyErr_Occurred());return p;}\nstruct View {\n    Py_buffer v{};\n    explicit View(PyObject*x,bool skip){\n        if(!skip)ok(PyObject_GetBuffer(x,&v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)==0);\n    }\n    ~View(){if(v.obj)PyBuffer_Release(&v);}\n};\nstruct Vec {\n    Field x{\"x\"},y{\"y\"},z{\"z\"},state{\"__getstate__\"};\n    PyObject* fast;\n    void read(PyObject* obj,double* r){\n        if(fast!=Py_None && Py_TYPE(obj)==(PyTypeObject*)fast){\n            Own tuple(PyObject_CallMethodNoArgs(obj,state.key));\n            for(int i=0;i<3;++i)r[i]=num(at(tuple,i));\n        }else{\n            Own a(x.attr(obj)),b(y.attr(obj)),c(z.attr(obj));r[0]=num(a);r[1]=num(b);r[2]=num(c);\n        }\n    }\n};\n// Builtin sum over three squared FP64 impulse components, in original order.\ndouble kitchen(double *v){\n    double s=0,lo=0;\n    for(int i=0;i<3;++i){\n        double a=std::pow(v[i],2.);\n#if PY_VERSION_HEX >= 0x030c0000\n        double t=s+a;\n        lo+=std::fabs(s)>=std::fabs(a)?((s-t)+a):((a-t)+s);\n        s=t;\n#else\n        s+=a;\n#endif\n    }\n    return std::pow(s+lo,.5);\n}\nPyObject* collect(PyObject*,PyObject* args)try{\n    PyObject *headers,*data,*cache,*resolve,*host,*touch,*full,*sub,*impact,*vector;\n    int rim;\n    PyObject *plan=Py_None;\n    if(!PyArg_ParseTuple(args,\"OOOOOOOOOOp|O\",&headers,&data,&cache,&resolve,&host,&touch,&full,&sub,&impact,&vector,&rim,&plan))return nullptr;\n    bool direct=plan==Py_None;\n    PyObject *mapping=direct?Py_None:at(plan,0);\n    View mask(direct?Py_None:at(plan,1),direct),counts(direct?Py_None:at(plan,2),direct),starts(direct?Py_None:at(plan,3),direct),position(direct?Py_None:at(plan,4),direct);\n    if(!direct)ok(mask.v.itemsize==1 && counts.v.itemsize==4 && starts.v.itemsize==4 &&\n      counts.v.len==starts.v.len && PyDict_Check(mapping) && position.v.itemsize==4 &&\n      !std::strcmp(position.v.format,\"f\") && position.v.len>=mask.v.len*12);\n    const auto *nz=static_cast<const unsigned char*>(mask.v.buf);\n    const auto *numc=static_cast<const int32_t*>(counts.v.buf);\n    const auto *begin=static_cast<const int32_t*>(starts.v.buf);\n    const auto *xyzbuf=static_cast<const float*>(position.v.buf);\n    const bool check=!direct && at(plan,5)==Py_True;\n    long covered=0,positive=0,mask_error=0,pos_error=0;\n    Field size(\"num_contact_data\"),offset(\"contact_data_offset\"),a(\"actor0\"),b(\"actor1\"),imp(\"impulse\"),pos(\"position\"),norm(\"normal\");\n    Own it(PyObject_GetIter(headers)),points(PyObject_GetIter(data));\n    Vec vec;vec.fast=vector;\n    long count=PyObject_Length(data),cursor=0;\n    ok(count>=0);\n    while(auto next=PyIter_Next(it)){\n        Own hdr(next);\n        long n=size.get(hdr);if(!n)continue;\n        long start=offset.get(hdr);ok(n>0&&start>=0&&start<=count-n);\n        Own i(a.attr(hdr)),j(b.attr(hdr)),key(PyTuple_Pack(2,i.v,j.v));\n        auto desc=lookup(cache,key);\n        if(!desc){\n            Own x(PyObject_CallFunctionObjArgs(resolve,i.v,j.v,NULL));\n            desc=lookup(cache,key);ok(desc!=nullptr);\n        }\n        long base=-1;\n        if(!direct){\n            auto slot=lookup(mapping,key);\n            if(slot){\n                const long ij=PyLong_AsLong(slot);ok(ij>=0 && ij<counts.v.len/4);\n                if(numc[ij]==n && begin[ij]>=0 && begin[ij]<=mask.v.len-n)base=begin[ij];\n            }\n        }\n        auto pair=at(desc,0),robot=at(desc,1),item=at(desc,2);\n        bool ring=rim&&at(desc,3)==Py_True;\n        if(robot!=Py_None)ok(PySet_Add(touch,robot)==0);\n        auto old=pair==Py_None?nullptr:lookup(host,pair);\n        auto where=old?at(old,1):Py_None;\n        double total=old?num(at(old,0)):0.,xyz[3]{};\n        bool changed=false;\n        double sums[2]{},last[3]{};\n        PyObject* tables[2]={full,sub};\n        bool dirty=false;\n        for(long k=start;k<start+n;k++){\n            const auto idx=base<0?-1:(base+k-start);\n            if(idx>=0){\n                covered++;\n                if(!check && !nz[idx]){\n                    if(pair!=Py_None && where==Py_None && !changed) {\n                        std::copy_n(xyzbuf+3*idx,3,xyz);changed=true;\n                    }\n                    continue;\n                }\n            }\n            Own pt(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));\n            if(k==cursor)++cursor;\n            Own u(imp.attr(pt));\n            double v[3],p[3];vec.read(u,v);\n            const double mag=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);\n            if(idx>=0){\n                positive+=mag>0;\n                if(bool(nz[idx])!=(mag>0))mask_error++;\n            }\n            const bool change=pair!=Py_None&&(mag>total||(!changed&&where==Py_None));\n            total+=mag;\n            const double f=mag>0?kitchen(v):0.;\n            if(!change && f<=1e-6)continue;\n            if(idx>=0 && !check)std::copy_n(xyzbuf+3*idx,3,p);\n            else{\n                Own loc(pos.attr(pt));vec.read(loc,p);\n                if(idx>=0)for(int q=0;q<3;q++)pos_error+=xyzbuf[3*idx+q]!=p[q];\n            }\n            if(change){std::copy_n(p,3,xyz);changed=true;}\n            if(f<=1e-6)continue;\n            if(ring){\n                Own normal(norm.attr(pt));double m[3];vec.read(normal,m);\n                Own v0(Py_BuildValue(\"(ddd)\",p[0],p[1],p[2])),v1(Py_BuildValue(\"(ddd)\",m[0],m[1],m[2])),v2(Py_BuildValue(\"(ddd)\",v[0],v[1],v[2]));\n                Own result(PyObject_CallFunctionObjArgs(impact,v0.v,v1.v,v2.v,NULL));\n            }\n            for(int l=0;l<2;l++){\n                if(!dirty){\n                    auto prev=lookup(tables[l],item);\n                    sums[l]=prev?num(at(prev,0)):0.;\n                }\n                sums[l]+=f;\n            }\n            std::copy_n(p,3,last);dirty=true;\n        }\n        if(pair!=Py_None){\n            Own loc(changed?Py_BuildValue(\"(ddd)\",xyz[0],xyz[1],xyz[2]):Py_NewRef(where));\n            Own value(Py_BuildValue(\"(dO)\",total,loc.v));ok(PyDict_SetItem(host,pair,value)==0);\n        }\n        if(dirty){\n            for(int l=0;l<2;l++){\n                Own value(Py_BuildValue(\"(d[ddd])\",sums[l],last[0],last[1],last[2]));\n                ok(PyDict_SetItem(tables[l],item,value)==0);\n            }\n        }\n    }\n    ok(!PyErr_Occurred());return Py_BuildValue(\"(llll)\",covered,positive,mask_error,pos_error);\n}catch(const Error&){return nullptr;}catch(...){return PyErr_NoMemory();}\nPyMethodDef methods[]={{\"collect\",collect,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};\nPyModuleDef module={PyModuleDef_HEAD_INIT,\"_pasta648\",nullptr,-1,methods};\n}\nPyMODINIT_FUNC PyInit__pasta648(){return PyModule_Create(&module);}\n"

class Adapter(Base):
    """Native 168 cup/solid/thermal coupling. Dual-grip pickup with measured opposing wrist rotation."""
    steps_per_tick=4
    probe='/World/Tools/Cup_olive_oil'
    def _hand656(self,side):
        names=['robot_'+side+'_link'+j for j in ('7','8')]
        (u,R),(v,S)=[self.host.read(n) for n in names]
        a=u+.000985*R[:,1]
        b=v-.000985*S[:,1]
        return names,np.array([a,b]),R,float((b-a)@R[:,2])

    def _acquire656(self,arms):
        r=self.state.rods
        if not r.in_cradle:return False
        # Check the opposed pads against actual dry rod axes, not a trigger
        # box. Sample the middle of each outer grip at its measured x.
        for side,(_,pts,R,gap) in zip((-1.,1.),arms):
            axial=side*(pts[:,0]-self.rec.PASTA[0])
            if min(axial)<.067 or max(axial)>.125 or gap<.009 or gap>.030:return False
            delta=pts[:,None,1:]-r.x[None,:,0,0,1:]
            dist=np.linalg.norm(delta,axis=2).min(1)
            if max(dist)>.0019:return False
            center=r.x[:,0,0,:].mean(0)
            if (pts[0,1:]-center[1:])@(pts[1,1:]-center[1:])>=0.:return False
        return True

    def _tool656(self):
        k=self.state
        arms=[self._hand656(side) for side in ('fl','fr')]
        mids=np.array([pts.mean(0) for _,pts,*_ in arms])
        gaps=np.array([t[3] for t in arms])
        self._pads=arms
        self._tilts=None
        if self._start is None:
            if not self._acquire656(arms):return
            self._start=mids.copy(),[row[2].copy() for row in arms]
        initial,Rs=self._start
        delta=mids-initial
        if max(gaps)>.029 or min(gaps)<=0 or np.linalg.norm((delta[1]-delta[0])[1:])>.0286 or max(abs(mids[:,0]-(self.rec.PASTA[0]+delta.mean(0)[0])))>.125:
            self._start=None
            k.transport=None
            k.bend=0.
            return
        # The original two grips and central fulcrum. Project opposing
        # rotations onto the transversal plane. Common pitch cannot fold.
        angles=[]
        for (_,_,R,_),rest,sign in zip(arms,Rs,(-1.,1.)):
            tangent=(R@rest.T)[:,0]
            angles.append(math.asin(float(np.clip(-sign*tangent[2],-1,1))))
        self._tilts=angles
        k.transport=delta.mean(0)
        k.bend=.5*.125*math.sin(max(0.,min(angles)))

    def _loads656(self):
        k=self.state;r=k.rods
        if self._start is not None:
            # Reaction of each actual distributed grip. The solver stores
            # spring energy and load but drops its vector after the solve.
            import carb
            force=-.25*self._tool_force
            m=.0625*float(r.bending_N.sum())
            for (names,pts,R,g),sign in zip(self._pads,(-1.,1.)):
                for name,pos in zip(names,pts):
                    actor=T.sdfPathToInt('/World/'+name)
                    # Opposed force couple carries twist, no net impulse.
                    for direction in (-1.,1.):
                        at=pos+[direction*.03125,0.,0.]
                        f=.5*(force+[0.,0.,direction*sign*m/.0625])
                        h=self.host
                        h.sim.apply_force_at_pos(h.sid,actor,carb.Float3(*map(float,f)),carb.Float3(*map(float,at)),'Force')
        self._rodrows.append(dict(gaps_m=[v[3] for v in self._pads],tilts=self._tilts,
                 pads_m=[v[1] for v in self._pads],transport=k.transport,stroke=k.bend,applied_N=self._tool_force,
                 peak_rod_N=float(r.bending_N.max()),load_N=r.gripN,joined=int(r.link.sum()),
                 mean_m=r.x.mean((0,1,2)),lower_m=r.x[...,2].min(),in_cradle=r.in_cradle))


    def _fixtures687(self,k,h,stage):
        from pxr import UsdGeom as G, Gf
        s=h.stage
        # Room freezes non-robot joints before install. Restore only the
        # native right burner below the selected pan. No valve target drive.
        valve=s.GetPrimAtPath('/World/valve1')
        P.RigidBodyAPI(valve).CreateKinematicEnabledAttr(False)
        P.Joint.Get(s,'/World/valve1/pivot').CreateJointEnabledAttr(True)
        X.PhysxContactReportAPI.Apply(valve).CreateThresholdAttr(1.e-6)
        def block(path,center,half,colour):
            prim=stage.proxy(s,'/World/'+path,half,center)
            prim.GetVisibilityAttr().Set('inherited')
            prim.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
        # Low shelf clips to the front edge under the previously unsupported fork.
        block('ForkRest',[-.37,-.576,.953],[.022,.087,.006],[.22,.14,.08])
        block('ForkFoot',[-.37,-.603,.922],[.022,.012,.025],[.29,.17,.08])
        block('ForkLedge',[-.37,-.601,.896],[.022,.023,.003],[.29,.17,.08])
        for side,sign in enumerate((-1,1)):
            block('ForkGuide%d'%side,[-.37+sign*.021,-.576,.965],[.002,.087,.007],[.22,.14,.08])
        # Grip collision on the existing lid handle and jug ear.
        handle='/World/Tools/Cover/Skin/Asset/collider_proxies_clean_v001'
        for p in s.GetPrimAtPath(handle).GetChildren():
            if p.GetName().startswith('handle_'): P.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(False)
        for j,x in enumerate((-.022,.022)):
            stage.proxy(s,'/World/Tools/Cover/Cheek%d'%j,[.013,.019,.017],[x,0,.054])
        stage.proxy(s,'/World/Tools/Cover/Stem',[.009,.006,.012],[0,0,.032])
        stage.proxy(s,'/World/Tools/Cup_water/Ear',[.005,.005,.017],[-.078,0,.0435])
        # Nested disabled rigid root in the reference owns all imported fork
        # shapes. Their attachment must belong to the moving tool.
        for p in list(s.GetPrimAtPath('/World/Tools/Fork/Skin/Asset').GetChildren()):
            if p.GetName()=='CollisionProxies':
                for mesh in p.GetChildren():
                    P.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(False)
        for j,x in enumerate((-.00755,-.00253,.00253,.00755)):
            stage.proxy(s,'/World/Tools/Fork/Tine%d'%j,[.0012,.016,.0016],[x,.011,-.004])
        stage.proxy(s,'/World/Tools/Fork/Neck',[.008,.009,.003],[0,.034,-.003])
        stage.proxy(s,'/World/Tools/Fork/Grip',[.005,.043,.003],[0,.086,-.003])
        self.sections=sys.modules['sections']
        import prep
        native_cohesion=getattr(prep,'native_cohesion',prep.cohesion)
        prep.native_cohesion=native_cohesion
        def physical_loads(k,dt):
            native_cohesion(k,dt)
            self._pinch687(k,dt)
        prep.cohesion=physical_loads
    def _board687(self,k):
        # Original geared cradle holds the uncut halves. Drive a split pair
        # only by pushing opposite cheeks with the *measured* twisting knife.
        # No edge contact, no transmitted work and no fixture displacement.
        i=k.ti['Blade']
        p=k.tools.xyz[i].astype(float)
        R=k.tools.rot[i].as_matrix()
        z=p[2]-self.rec.BOARD[2]
        if abs(R[2,0])>.045 or R[2,2]<.98 or z<-.001 or 'Blade' not in [g[0] for g in self._grips.values()]:return
        for kind,free,ids,radius,travel,clearance,height in (
                ('courgette',k.board_grip and k.median.all() and k.turn<1.,k.zz,.038,.022,.0016,.011),
                ('garlic',k.clove_grip and k.split and k.half_open<.004,k.gg,.008,.0032,.00092,.006)):
            if not free or z>height:continue
            ref=self.rec.STOCK[kind]
            y=R[1,0];speed=k.tools.spin[i,2]
            if abs(y)<.06 or abs(y)>.84 or speed*y*R[0,0]<=0:continue
            # Confirm penetration of the actual two current tissue envelopes.
            probes=p+np.array([1.,-1.])[:,None]*np.sign(y)*radius*R[:,0]
            if np.max(np.abs(probes[:,0]-ref[0]))>radius*1.3:continue
            sign=np.array([1.,-1.])
            aperture=float(np.min((probes[:,1]-ref[1])*sign))
            current=k.turn if kind=='courgette' else (k.half_open-.00092)/travel
            excess=aperture-clearance-max(0.,current)*travel
            if excess<=0:continue
            for side,point in enumerate(probes):
                anchor=ids[np.abs(k.food.xyz[ids[:,side],0]-point[0]).argmin(),side]
                local=k.food.rot[anchor].inv().apply(point-k.food.xyz[anchor])
                verts=k.parts[anchor]['vertices']
                if (abs(local[0])>.009 or local[2]>verts[:,2].max()+.0007 or
                    local[1]<verts[:,1].min()-.002 or local[1]>verts[:,1].max()+.002):break
            else:
                # Resistive clutch: the original board clamp integrates loads
                # at both banks. Angle is limited by actual edge displacement.
                step=min(.021,.0125*float(abs(speed*R[0,0]))*radius/travel,excess/travel)
                pressure=min(.60,excess*260.)
                for side,point in enumerate(probes):
                    force=np.array([0.,-pressure*sign[side],0.])
                    k.tools.torque[i]+=np.cross(point-p,force)
                if kind=='courgette':k.turn=min(1.,k.turn+step)
                else:k.half_open=min(.004,max(k.half_open,.00092)+step*travel)
    def _service687(self,k):
        # The reference plate solver accepts a set of beam node loads.
        # Only segments squeezed between both real jaw faces may be carried.
        r=k.rods
        if r.in_cradle or self._start is not None or r.link.any():return
        x=r.x.reshape(-1,3)
        for slot,hand in enumerate(self._pads):
            names,pads,R,gap=hand
            if slot in self._grips:continue
            center=pads.mean(0)
            if self._bundle is None:
                if not .001<gap<.046 or gap>=self._lastgap[slot]-.00005:continue
                loc=(x-center)@R
                within=(np.abs(loc[:,0])<.013)&(loc[:,1]>-.025)&(loc[:,1]<.002)
                thickness=.001+.00038*r.u.ravel()
                pressed=within&(np.abs(np.abs(loc[:,2])-gap*.5)<thickness)
                if not (np.any(pressed&(loc[:,2]>0)) and np.any(pressed&(loc[:,2]<0))):continue
                ids=np.flatnonzero(within&(np.abs(loc[:,2])<gap*.5+thickness))
                self._bundle=slot,ids,loc[ids],gap
            held,ids,offset,d=self._bundle
            if held!=slot:continue
            if gap>d+.0016:
                self._bundle=None
                continue
            local=offset.copy()
            local[:,2]*=min(1.,gap/d)
            targets=center+local@R.T
            keep=np.linalg.norm(targets-x[ids],axis=1)<.013
            if not keep.any():
                self._bundle=None
                continue
            ids,targets=ids[keep],targets[keep]
            self._bundle=slot,ids,offset[keep],d
            k.service=(ids,np.ascontiguousarray(targets,float))
            break
    def _control687(self,k):
        _,R=self.host.read('valve1')
        self.angle=math.degrees(math.atan2(R[1,0],R[0,0]))
        # Four settings on the 0..100 degree valve. Power is net to pan,
        # below the kitchen's 3600 W nominal full gas input.
        k.power=0. if self.angle<5 else 710. if self.angle<36 else 1510. if self.angle<68 else 2350.
        # Track the board stroke only when the edge passes the actual seam.
        # All contact, swept travel, work and separation stay in sections.py.
        sec=self.sections
        b=k.ti['Blade']
        p=k.tools.xyz[b]
        rot=k.tools.rot[b].as_matrix()
        if k.stroke is not None:
            if p[2]>float(k.stroke_top.max())+.005:k.stroke=None
        if k.stroke is None and p[2]<.957 and p[2]>.898 and rot[2,2]>.997 and .408<p[0]<.699:
            for plane,broken in enumerate((k.median,k.cross,k.gmedian,k.gcross)):
                if abs(rot[plane%2,0])<.998 or broken.all():continue
                if plane==1 and not k.median.all() or plane==3 and not k.split:continue
                pts,top=sec.sites(k,plane)
                delta=pts-p
                lateral=np.abs(delta@rot[:,1])
                mask=(lateral<(.0011 if plane>=2 else .0018))&(np.abs(delta@rot[:,0])<.0595)&~broken
                if mask.any():
                    j=int(np.unravel_index(np.argmin(np.where(mask,lateral,np.inf)),mask.shape)[0]) if plane%2 else 0
                    sec.start(k,plane,j)
                    break
        if k.root_fixed and k.root_cut and not k.bond[k.fungus].any():k.root_fixed=False
        if k.board_grip and k.median.all() and k.cross.all():k.board_grip=False
        if k.clove_grip and k.gmedian.all() and k.gcross.all():k.clove_grip=False
        # Physical tine contact and loaded slip live in pickup.py.
        idx=k.ti['Fork']
        k.forking=bool(not k.rods.in_cradle and (k.rods.hold is not None or
            np.any(np.linalg.norm(k.rods.x.reshape(-1,3)-k.tools.xyz[idx],axis=1)<.025)))
        k.winding=bool(k.forking and np.linalg.norm(k.tools.spin[idx])>.08)
    def _recoil687(self,hand,point,force,torque):
        import carb
        names,pads,R,gap=hand
        sim=self.host.sim
        for name in names:
            actor=T.sdfPathToInt('/World/'+name)
            def push(pos,f):
                sim.apply_force_at_pos(self.host.sid,actor,carb.Float3(*map(float,f)),carb.Float3(*map(float,pos)),'Force')
            push(point,-force*.5)
            if np.linalg.norm(torque)>1e-7:
                u=R[:,np.argmin(np.abs(torque@R))]
                arm=.024*u
                couple=np.cross(arm,torque)/(.024**2*4)
                push(point+arm,couple)
                push(point-arm,-couple)
    def _forces687(self,k):
        """Finite-load stick/slip for contacts with both finger pads.
        Attachment coordinates come from the measured pair of rigid poses.
        """
        a=k.tools
        dt=.0125
        names=k.toolname
        self._food_hits={}
        for slot,hand in enumerate(self._pads):
            links,pads,R,gap=hand
            center=pads.mean(0)
            if gap<.0005:continue
            hits={}
            for pair,(imp,point) in k.subhits.items():
                for j,n in enumerate(links):
                    if n not in pair or imp<=1.e-6:continue
                    obj=pair[1-pair.index(n)]
                    if obj in k.part_index:
                        i=k.part_index[obj]
                        self._food_hits.setdefault(slot,[set(),set()])[j].add(i)
                        continue
                    if obj not in names:continue
                    xyz=np.asarray(point)
                    if np.linalg.norm(xyz-pads[j])<.043:
                        hits.setdefault(obj,{})[j]=(imp,xyz)
            if slot not in self._grips:
                for obj,h in hits.items():
                    if len(h)!=2 or gap>.0799:continue
                    delta=h[1][1]-h[0][1]
                    if delta@R[:,2]<gap*.45:continue
                    i=k.ti[obj]
                    self._grips[slot]=[obj,gap,R.T@(a.xyz[i]-center),R.T@a.rot[i].as_matrix(),center.copy(),R.copy(),0]
                    break
            if slot not in self._grips:continue
            obj,opening,arm,Q,prev,U,idle=self._grips[slot]
            i=k.ti[obj]
            idle=0 if len(hits.get(obj,{}))==2 else idle+1
            err=center+R@arm-a.xyz[i]
            angle=self.K.Rotation.from_matrix(R@Q@a.rot[i].as_matrix().T).as_rotvec()
            if gap>opening+.0022 or idle>6 or np.linalg.norm(err)>.018 or np.linalg.norm(angle)>.32:
                del self._grips[slot]
                continue
            self._grips[slot][4:]=[center.copy(),R.copy(),idle]
            mass=a.mass[i]
            velocity=(center-prev+(R-U)@arm)/dt
            spin=self.K.Rotation.from_matrix(R@U.T).as_rotvec()/dt
            f=self.K.bounded(mass*(4300*err+88*(velocity-a.vel[i])),min(10.,mass*110.))
            t=self.K.bounded(mass*.002*(2400*angle+66*(spin-a.spin[i])),min(.21,mass*.7))
            a.force[i]+=f
            a.torque[i]+=t
            self._press=max(self._press,float(np.linalg.norm(f)))
            self._recoil687(hand,a.xyz[i],f,t)
    def _pinch687(self,k,dt):
        # Only parcels between two loaded pad faces are eligible.
        a=k.food
        for slot,hand in enumerate(self._pads):
            names,pads,R,gap=hand
            ctr=pads.mean(0)
            if slot not in self._meat:
                if slot in self._grips or slot not in self._food_hits:continue
                left,right=self._food_hits[slot]
                if not left or not right or gap>.078:continue
                touched=np.array(sorted(left|right),int)
                kinds=set(k.kind[list(left)])&set(k.kind[list(right)])
                for kind in sorted(kinds):
                    local=(a.xyz-ctr)@R
                    inside=(np.abs(local[:,2])<gap*.5+.004)&(np.abs(local[:,0])<.018)&(local[:,1]>-.028)&(local[:,1]<.004)
                    mask=inside&(k.kind==kind)
                    if kind in ('garlic','courgette'):mask&=~k.bond
                    if kind=='shimeji':
                        if not k.root_cut:continue
                        mask&=k.fungus
                    ids=np.flatnonzero(mask)
                    if not len(ids) or not mask[touched].any():continue
                    self._meat[slot]=(ids,local[ids],gap,ctr.copy(),R.copy(),0)
                    break
            if slot not in self._meat:continue
            ids,arm,opening,prev,U,idle=self._meat[slot]
            touch=self._food_hits.get(slot,[set(),set()])
            idle=0 if all(touch) else idle+1
            err=ctr+arm@R.T-a.xyz[ids]
            good=np.linalg.norm(err,axis=1)<.012
            if idle>5 or gap>opening+.0018 or not good.any():
                del self._meat[slot]
                continue
            ids=ids[good];arm=arm[good]
            self._meat[slot]=ids,arm,opening,ctr.copy(),R.copy(),idle
            mass=a.mass[ids,None]
            v=(ctr-prev+arm@(R-U).T)/dt
            force=self.K.bounded(mass*(2100*err[good]+68*(v-a.vel[ids])),mass*65.)
            a.force[ids]+=force
            self._press=max(self._press,float(np.linalg.norm(force,axis=1).sum()))
            self._recoil687(hand,ctr,force.sum(0),np.cross(a.xyz[ids]-ctr,force).sum(0))
        k.pluck=any(k.fungus[q[0]].any() for q in self._meat.values())

    def install(self):
        import subprocess,types,textwrap
        from pxr import Usd,UsdGeom as G
        h=self.host
        src=self.source/'task'
        os.environ['PASTA_BUILD']=str(h.out)
        cmd=['c++','-std=c++17','-O3','-DNDEBUG','-march=native','-fopenmp','-fno-math-errno','-ffp-contract=off',
            '-shared','-fPIC',*[str(src/f) for f in ('contacts.cpp','host.cpp','surface.cpp','batch.cpp','heat.cpp')],'-o',str(h.out/'cpu118.so')]
        subprocess.run(cmd,cwd=h.out,check=True)
        sys.path.insert(0,str(src))
        import recipe,flow,sections,stage,rim_sound
        self.rec=recipe;self.flow=flow;self.rim=rim_sound
        for mod in (recipe,flow,sections,stage,rim_sound):
            if Path(mod.__file__).parent!=src:raise RuntimeError('foreign module '+mod.__name__)
        # Exclude all drives from the interactive tools. Recoil and material loads remain enabled.
        def free(k):
            k.tools.force.fill(0);k.tools.torque.fill(0)
            self._forces687(k)
            self._board687(k)
            k.drive_N=k.tools.force[k.cup_ids].copy()
        flow.drives=free;sections.blade_drive=lambda _:None
        self.K=K=types.ModuleType(self.module+'.kitchen')
        p=src/'kitchen.py';K.__file__=str(p)
        raw=p.read_text().replace('from robokitchen.backends.isaacsim.physics import Solver','')
        exec(compile(raw,str(p),'exec'),vars(K))
        k=self.state=K.Kitchen.__new__(K.Kitchen)
        # Use install() only to recover the deterministic metadata. The actual stage is the selected one.
        spec=Usd.Stage.CreateInMemory()
        for nm in ('Steamer1','Lid1','Steamer0','Lid0'):spec.DefinePrim('/World/'+nm,'Xform')
        refs=self.root/'references'
        k.parts,k.tooldata=stage.install(spec,refs)
        names=[a['path'] for a in [*k.parts,*k.tooldata.values()]]
        for path in names:
            prim=h.stage.GetPrimAtPath(path)
            P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(.000001)
        for name,d in k.tooldata.items():
            if not name.startswith('Cup_'):continue
            cup=h.stage.GetPrimAtPath(d['path']+('/Glass' if name=='Cup_water' else '/Ceramic'))
            if not cup.IsA(G.Mesh):raise RuntimeError(name)
            P.CollisionAPI.Apply(cup)
            P.MeshCollisionAPI.Apply(cup).CreateApproximationAttr('convexHull')
            X.PhysxCollisionAPI.Apply(cup).CreateContactOffsetAttr(.0002)
        self._fixtures687(k,h,stage)
        self.dynamic(names+['/World/valve1'])
        self.tables=json.loads((self.source/'amounts.json').read_text())['lots']
        init=raw[raw.index('        self.stage=stage;'):raw.index('        self.parts,self.tooldata=install')]
        init+=raw[raw.index('        self.labels='):raw.index('        for a in self.tooldata.values():')]
        exec(textwrap.dedent(init),vars(K),dict(self=k,stage=h.stage))
        # Install the live solver's rendering layers omitted from the frozen stage.
        layer=raw[raw.index('        self.surface={}'):raw.index('        self.engine=omni.physx')]
        env=dict(vars(K),self=k,stage=h.stage)
        exec(textwrap.dedent(layer),env)
        for part in k.parts:
            # The composed station owns every rest pose. The construction mesh
            # supplies tissue topology and mass only.
            body = h.stage.GetPrimAtPath(part['path'])
            part['pos'] = np.asarray(body.GetAttribute('xformOp:translate').Get(), dtype=float)
            part['mesh']=G.Mesh.Get(h.stage,part['path']+'/Tissue')
        for tool in k.tooldata.values():
            body = h.stage.GetPrimAtPath(tool['path'])
            tool['home'] = np.asarray(body.GetAttribute('xformOp:translate').Get(), dtype=float)
        self._skin=env
        self._surface_init=textwrap.dedent(raw[raw.index('        self.tissue=Tissue('):raw.index('        self.scene_id=PhysicsSchemaTools.')])
        self._surface_workers=textwrap.dedent(raw[raw.index('        from concurrent.futures import ThreadPoolExecutor'):raw.index('    def contacts(')])
        init=raw[raw.index('        self.food=Actors('):raw.index('        self.tissue=Tissue(')]
        self.init=textwrap.dedent(init)
        raw=(src/'capture.py').read_text()
        code=raw[raw.index('    def audio('):raw.index('        if self.wav:self.wav.writeframesraw')]
        # Preserve amplitude multiplication and accumulation order. The
        # nominal envelope and three pitches are identical at every tick.
        _t=np.arange(2400)/48000
        table={p:np.sin(2*np.pi*p*_t)+.32*np.sin(2*np.pi*p*2.61*_t) for p in (440,710,1870)}
        ns=dict(vars(recipe),_tones=table,_env=np.exp(-_t*115))
        term='add(amp*np.exp(-t*115)*(np.sin(2*np.pi*pitch*t)+.32*np.sin(2*np.pi*pitch*2.61*t)),p)'
        if code.count(term)!=1:raise RuntimeError('changed contact audio source')
        code=code.replace(term,'if amp!=0.:add(amp*_env*_tones[pitch],p)')
        exec(textwrap.dedent(code+'        return np.int16(np.clip(out,-.98,.98)*32767)\n'),ns)
        self.audio_fn=ns['audio'];self.mic=types.SimpleNamespace(rng=np.random.default_rng(268))
        self.covered=self.open_stir=self.boil=self.reduced=self.contacts=self.drain=0.
        self.stir=False
    def start(self):
        import types,omni.physics.tensors as ts
        from pxr import UsdPhysics as P
        k=self.state;h=self.host
        self.view=ts.create_simulation_view('numpy',stage_id=h.sid)
        k.solver=types.SimpleNamespace(sim=h.sim,sid=h.sid,view=self.view)
        k.scene_id=T.sdfPathToInt(str(next(p.GetPath() for p in h.stage.Traverse() if p.IsA(P.Scene))))
        exec(self.init,vars(self.K),dict(self=k))
        if sys.modules['linecontact'].backend_name()!='cpu':raise RuntimeError('CPU required')
        if np.max(np.abs(k.tools.xyz-k.home))>1e-5 or np.max(np.abs(k.food.xyz-k.rest))>1e-5:raise RuntimeError('start mismatch')
        import threading
        k.table.readback_done=threading.Event()
        k.table.readback_done.set() # no camera transfer pending in the CPU process
        exec(self._surface_init,self._skin)
        exec(self._surface_workers,self._skin)
        # Room owns Fabric. Never publish rigid poses or attach a second writer.
        k.output=types.SimpleNamespace(publish=lambda k: None)
        self._rodrows=[]
        self._start=None
        self.angle=0.; self.burn_J=0.
        self._grips={}
        self._meat={}
        self._bundle=None
        self._lastgap=[0.,0.]
        import batch
        orig=getattr(batch,'original_pull',batch.pull)
        batch.original_pull=orig
        def transfer(r,ids,target,dt):
            if self._bundle is None:raise RuntimeError('unbound pasta load')
            prior=r.v.reshape(-1,3)[ids].copy()
            orig(r,ids,target,dt)
            mass=r.mass*(1+r.u.ravel()[ids])+sum(f.ravel()[ids] for f in r.film.values())*.001
            forces=mass[:,None]*(r.v.reshape(-1,3)[ids]-prior)/dt
            arm=self._pads[self._bundle[0]]
            centre=arm[1].mean(0)
            moment=np.cross(r.x.reshape(-1,3)[ids]-centre,forces).sum(0)
            self._recoil687(arm,centre,forces.sum(0),moment)
        batch.pull=transfer
        self._pads=[]
        self._max_load=0.
        self._last_flame=None
        self._tree=None
        self._press=0.
        self._panside=0.
        self._frames687=0
        pull=k.rods._pull
        def measured(select,target,dt,flat=False):
            r=k.rods
            before=r.v[select].copy()
            pull(select,target,dt,flat)
            self._tool_force=r.mass*(r.v[select]-before).sum(0)/dt
        k.rods._pull=measured
        self.link_count=k.rods.link.sum()
        k.part_index={p['path'].rsplit('/',1)[1]:i for i,p in enumerate(k.parts)}
        self._setup_reports()
        self.max_inpan={}
        self.observe()
    def _setup_reports(self):
        import subprocess,sysconfig,tempfile
        h=self.host;k=self.state
        if not (h.independent and h.subscription is not None and
                h.food is None and h.microphone is None and k.subscription is not None and
                any(v.__name__=='ArmKitchen' and '_contacts' in vars(v) for v in type(h).__mro__)):
            return
        try:
            with tempfile.TemporaryDirectory(dir=h.out) as tmp:
                src=Path(tmp)/'fold.cpp'
                src.write_text(_REPORT_MODULE)
                lib=Path(tmp)/'_pasta648.so'
                hdr=[Path(sysconfig.get_path('include')),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
                subprocess.run(['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fno-builtin-pow',
                                '-fPIC','-shared',*['-I'+str(v) for v in hdr],str(src),'-o',str(lib)],
                               check=True,timeout=35,env=dict(os.environ,TMPDIR=tmp))
                spec=importlib.util.spec_from_file_location('_pasta648',lib)
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self._reports=module
        except (ImportError,OSError,subprocess.SubprocessError) as exc:
            print('02C4 two original subscriptions',exc,flush=True)
            return
        self._v3=None
        try:
            from carb import Float3
            tests=[Float3(*x)for x in ((0.,0.,0.),(1e-10,-.05,.05))]
            if all(v.__getstate__()==(v.x,v.y,v.z)for v in tests):self._v3=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
        self._pairs={}
        self._report_error=None
        # Only the two callbacks owned by the independent kitchen are
        # combined. No filter, shape, solver or contact threshold changes.
        self._tv=None
        if self._tensor_setup():
            h.subscription=None
            k.subscription=None
            print('02C4 active tensor mask',len(self._indices),flush=True)
            return
        self._tv=None
        combined=h.sim.subscribe_contact_report_events(self._on_contacts)
        h.subscription=None
        k.subscription=combined
        print('02C4 ordered contact readout',self._v3 is not None,flush=True)
    def _tensor_setup(self):
        # Current PhysX, never a reconstructed impulse. Restrict to the food
        # bodies with one shape per actor. Unmapped tools always use the SDK.
        k=self.state
        facade=k.solver.sim
        if not callable(getattr(facade,'get_contact_report',None)):return False
        names=[a['path'] for a in k.parts]
        names=[p for p in names if p.startswith('/World/Foods/')]
        if not names:return False
        try:
            tv=self.view.create_rigid_contact_view(names,[names]*len(names),16384)
            if tv.sensor_count!=len(names) or tv.filter_count!=len(names) or set(tv.sensor_paths)!=set(names):
                return False
            indexes={T.sdfPathToInt(name):i for i,name in enumerate(names)}
            self._indices={(T.sdfPathToInt(p),q):i*len(names)+j for i,p in enumerate(tv.sensor_paths) for q,j in indexes.items()}
            self._tv=tv
        except (RuntimeError,TypeError,ValueError,AttributeError):return False
        adapter=self
        class Fetch:
            def __getattr__(self,name):return getattr(facade,name)
            def fetch_results_scene(self,*args):
                out=facade.fetch_results_scene(*args)
                headers,data=facade.get_contact_report()[:2]
                adapter._on_contacts(headers,data)
                return out
        self._frames=0
        self._verify=os.getenv('VERIFY650')=='1'
        self._stats=[0,0,0,0]
        k.solver.sim=Fetch()
        return True
    def _resolve(self,i,j):
        k=self.state;h=self.host
        paths=[]
        for a in (i,j):
            if a not in h.actor_paths:h.actor_paths[a]=str(T.intToSdfPath(a))
            path=h.actor_paths[a]
            paths.append(path)
            k.labels.setdefault(a,path.split('/')[-1])
        pair=tuple(sorted(p.rsplit('/',1)[-1] for p in set(paths)))
        tag=next((p.split('/')[-1] for p in paths if p.startswith('/World/robot_')),None) if '/World/fridge' in paths else None
        item=tuple(sorted((k.labels[i],k.labels[j])))
        rim=item==('Asset','Cover') and set(paths)=={'/World/Tools/Cover','/World/CookingPan/Asset'}
        self._pairs[i,j]=pair if len(pair)==2 else None,tag,item,rim
    def _on_contacts(self,headers,data):
        h=self.host;k=self.state
        rim=[]
        def impact(p,n,v):rim.append((p,n,v))
        plan=None
        if self._tv is not None and self.view.is_valid:
            try:
                f,p,_,_,c,z=self._tv.get_contact_data(dt=1.)
                if c.sum()<len(f):
                    plan=(self._indices,f!=0.,c,z,p,self._verify or self._frames<24)
            except RuntimeError:self._tv=None
            self._frames+=1
        try:
            # A structural discrepancy bypasses masking in the native loop.
            # On an observed value discrepancy restore the complete current
            # callback and consume its original SDK vectors in the same order.
            tables=(h.hits,h.touch,k.hits,k.subhits)
            backup=[v.copy() for v in tables] if plan and not plan[-1] else None
            args=(headers,data,self._pairs,self._resolve,*tables,impact,self._v3,getattr(k,'rim_tracking',False))
            counts=self._reports.collect(*args,plan)
            if plan is not None:
                for ix,q in enumerate(counts):self._stats[ix]+=q
                if counts[2] or counts[3]:
                    self._tv=None
                    if backup is not None:
                        for out,initial in zip(tables,backup):out.clear();out.update(initial)
                        rim.clear()
                        self._reports.collect(*args,None)
            for args in rim:self.rim.impact(k,*args)
        except Exception as exc:self._report_error=exc
    def durations(self):
        k=self.state
        if k.solids is not None or k.service is not None or k.rate!=1:
            raise RuntimeError('external drive or altered material rate')
        self._rodrows=[]
        self._press=0.
        k.substeps_ns=[];k.hits={};k.snap_count=0;k.vapor=0.;k.cut_accum=0.
        self.rim.begin(k,True)
        self.flow.begin(k)
        k.slip_J=np.zeros(len(self.rec.PLATES))
        for j in range(4):
            prev=k.pan.evaporated
            self._tool656()
            self._control687(k)
            self._service687(k)
            self._lastgap=[hand[-1] for hand in self._pads]
            self._tool_force=np.zeros(3)
            k.substep(.0125,more=j<3)
            k.service=None
            self._loads656()
            self.burn_J+=.0125*k.power
            if not k.rods.in_cradle and j==3:
                x=k.rods.x.reshape(-1,3)-self.rec.PAN
                self._panside=1000*k.rods.mass*int(((np.linalg.norm(x[:,:2],axis=1)<.139)&(x[:,2]>=0)&(x[:,2]<.066)).sum())
            if getattr(self,'_report_error',None) is not None:raise RuntimeError('invalid contact report') from self._report_error
            if not k.lid:self.reduced+=k.pan.evaporated-prev
            hot=k.pan.bath>=99 and k.pan.boiling>0
            if hot:self.boil=max(self.boil,k.pan.water)
            if k.power==710 and k.pan.bath>94 and k.rods.wet.mean()>.99:
                if k.lid:self.covered+=.0125
            active=bool(not k.lid and k.rods.contact>0 and
                        np.linalg.norm(k.tools.vel[k.ti['Sticks'],:2])>.01)
            if active and k.power==710 and k.pan.bath>94 and k.rods.wet.mean()>.99:
                self.open_stir+=.0125
                self.contacts+=int(not self.stir)
            self.stir=active
            self.rows.append(k.process)
        self.host.t=k.t
        if abs(k.process-k.t)>1e-6 or k.rods.concurrent.pan_job is not None:raise RuntimeError('material time drift')
        return ()
    def commit(self):
        k=self.state
        pos=self.ears()
        self.mic.eye=pos.mean(0);self.mic.right=(pos[1]-pos[0])/np.linalg.norm(pos[1]-pos[0])
        self.pcm=self.audio_fn(self.mic,k.hits,k.snap_count,k.vapor,k.sizzle,k.rods.contact,k)
        self.observe()
    def observe(self):
        k=self.state;r=k.rods;f=k.food
        if not hasattr(r,'ceramic_N'):
            # Native ceramic reaction is allocated only when a beam leaves its support.
            z=r.x.reshape(-1,3)
            gap=np.linalg.norm(z[:,None,:2]-self.rec.PLATES[:,:2],axis=2).min(0)-.103
            if min(gap)<=0:raise ValueError('unobserved contact')
            dishes=[dict(path='/World/Dish'+str(i),beam_clearance_m=g,dry_pasta_g=1000*r.mass*np.count_nonzero(np.linalg.norm(z[:,:2]-self.rec.PLATES[i,:2],axis=1)<.103)) for i,g in enumerate(gap)]
        else:dishes=self.K.support.scales(k)
        served=[d['path'] for d in dishes if d['dry_pasta_g']>0 and d['solid_g']>0 and d['film_g']>0]
        mass=lambda mask:float(f.mass[mask].sum()*1000)
        stock={}
        garn={}
        for key,v in self.tables.items():
            amount=float(v['issued']);total=self.rec.MASS[key]
            if key in k.stock:left=k.stock[key]
            elif key=='dry_spaghetti':left=total-sum(x['dry_pasta_g'] for x in dishes)
            elif key in ('parsley','grated_cheese'):
                attached=[i for i in k.garnish_links if k.kind[i]==key]
                garn[key]=mass(np.asarray(attached,int))
                left=total-garn[key]
            else:
                now=mass((k.kind==key)&k.inpan)
                self.max_inpan[key]=max(now,self.max_inpan.get(key,now))
                left=total-self.max_inpan[key]
            if abs(left)<1e-7:left=0.
            q=amount*left/total
            stock[key.replace('_',' ')]=dict(issued=amount,unit=v['unit'],remaining=q,used=amount-q)
        split=int(k.median.all() and k.cross.all())
        width=float(np.median(np.linalg.norm(np.diff(k.rest[k.zz[:,0]],axis=0),axis=1))*1000) if split else 0.
        vals=dict(softened_pasta_g=r.mass*1000*r.u.sum(),browned_mince_g=(k.brown*f.mass).sum()*1000,
            detached_stems=int(k.root_cut),half_round_mm=width,trimmed_stem_g=f.mass[k.root]*1000*k.root_cut,
            minced_garlic_g=mass(k.clove&~k.bond) if k.gmedian.all() and k.gcross.all() else 0.,
            soft_mushroom_g=mass(k.fungus&(k.soft>0)),coated_courgette_g=mass(k.veg&(k.glaze>0)),
            snapped_pasta_g=self.rec.MASS['dry_spaghetti']*(1.-r.link.sum()/self.link_count),
            boiling_liquid_g=self.boil,covered_pasta_s=self.covered,open_stir_pasta_s=self.open_stir,stir_contacts=self.contacts,
            uncovered_reduction_g=self.reduced,pasta_drained_g=abs(self.rec.MASS['dry_spaghetti']-1000*r.mass*r.u.size),
            cheese_on_pasta_g=garn['grated_cheese'],parsley_on_pasta_g=garn['parsley'],
            fork_load_N=np.linalg.norm(r.fork_force),absorbed_liquid_g=k.pan.absorbed,servings=len(served))
        self.snapshot(vals,lots=stock,served_ids=served,assist_N=sum(self.loads().values())+r.gripN+self._press,
            min_support_N=min(np.linalg.norm(d['rod_contact_N']) if 'rod_contact_N' in d else 0. if d['beam_clearance_m']>0 else float('nan') for d in dishes),
            max_speed_m_s=max(np.linalg.norm(f.vel,axis=1).max(),np.linalg.norm(r.v,axis=-1).max()),
            dishes=dishes,process_s=k.process,liquid_C=k.pan.bath,pan_C=k.pan.metal,food_grams=k.food.mass.sum()*1000,
            rigid_steps=sum(o['physx_steps'] for o in getattr(k,'substeps_ns',[])),
            cup_g=k.stock,core_C=[k.core.min(),k.core.max()],dry_links=r.link.sum(),node_count=r.u.size,
            rodrows=self._rodrows,valve_deg=self.angle,applied_W=k.power,burner_work_J=self.burn_J,
            lid_seated=k.lid,tip_m=k.tools.xyz[k.ti['Sticks']],stir_nodes=r.contact,grasp_N=self._press,
            rod_in_pan_g=self._panside,cup_loss_g=k.loss,arrived_g=k.pan.lots,
            held_tools=list(self._grips),held_food=len(self._meat),in_pan_g={name:mass((k.kind==name)&k.inpan) for name in ('beef_pork_mince','courgette','garlic','shimeji')},
            cut_work_J=k.cut_work,published_meshes=self._frames687,
            held_beam_nodes=0 if self._bundle is None else len(self._bundle[1]),
            board_turn=k.turn,clove_opening=k.half_open,fractures=[int(a.sum()) for a in (k.median,k.cross,k.gmedian,k.gcross)])
    spatial_paths=('/World/Spaghetti',)
    def paint(self):
        from pxr import UsdGeom as G
        k=self.state
        if self._last_flame!=k.power:
            flame=G.Xform.Get(self.host.stage,'/World/flame1')
            flame.GetVisibilityAttr().Set('inherited' if k.power else 'invisible')
            self._last_flame=k.power
        k.sync()
        self._frames687+=1
        self._tree=None
    def surface(self):
        d={p:v+273.15 for p,v in self.state.temperatures().items()}
        d['/World/Spaghetti']=float(np.mean(self.state.rods.skin))+273.15
        d['/World/valve1']=294.15
        return d
    def surface_at(self,path,xyz):
        if path!='/World/Spaghetti':raise KeyError(path)
        from scipy.spatial import cKDTree
        r=self.state.rods
        if self._tree is None:
            # 6 material halves per 3 original rods, one surface temperature
            # per material node. XYZ comes from the same exposure depth.
            self._tree=cKDTree(r.x.reshape(-1,3))
        _,idx=self._tree.query(xyz)
        return r.skin.reshape(-1)[idx]+273.15
    def close(self):
        if hasattr(self,"_stats"):print("tensor counts",self._stats,flush=True)
        self._tv=None
        k=self.state
        for pool in ('surface_worker','aux_worker'):
            if hasattr(k,pool):getattr(k,pool).shutdown(wait=True)
        if hasattr(k,'subscription'):k.subscription=None
        if hasattr(k.rods,'concurrent'):k.rods.concurrent.close()
        super().close()
