"""Robot-only 05C4. The host owns the robot, actuation, simulator and camera."""
from __future__ import annotations
import ast
import builtins
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
import ctypes as ct
import json, math, shutil, subprocess, sys, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade, Vt

ST="/World/Station"
NATIVE=ST+"/Rigid"
ORIGIN=np.array([-.422,-1.853,.91])
U=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
GAS="/World/gas0"
ASSETS=("filaments.npz","surface.npz","perimeter.npz")

# 646. The continuous reader starts from normalized-quaternion matrices.
# Their products are already proper rotations. Legacy scipy retains its
# full validation path, including for malformed or nonfinite input.
from inspect import signature as _signature
_fast_rot = "assume_valid" in _signature(Rotation.from_matrix).parameters
def _joint_vectors(R):
    if _fast_rot and np.isfinite(R).all():
        return Rotation.from_matrix(R, assume_valid=True).as_rotvec()
    return Rotation.from_matrix(R).as_rotvec()

# Same 64-bit ordered dot products and sign conventions as the NumPy
# reader. Do not contract multiply/add or change reduction order.
_K646 = r"""
#include <cmath>
#include <cstddef>
static inline double dot(const double *a,const double *b) {
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
}
static inline void speed(const double *entry, int index,
                         const double *pose,const double *vel,const double *omega,
                         double *out) {
    if(index < 0) {out[0]=out[1]=out[2]=0.;return;}
    const double *p=pose+index*3, *v=vel+index*3, *w=omega+index*3;
    const double dx=entry[0]-p[0],dy=entry[1]-p[1],dz=entry[2]-p[2];
    out[0]=v[0]+(w[1]*dz-w[2]*dy);
    out[1]=v[1]+(w[2]*dx-w[0]*dz);
    out[2]=v[2]+(w[0]*dy-w[1]*dx);
}
extern "C" int reduce646(int size,int count,const double *pose,
                         const double *vel,const double *omega,
                         const double *rows,double *out) {
    for(int i=0;i<size;++i,rows+=12,out+=4){
        const int a=static_cast<int>(rows[10]), b=static_cast<int>(rows[11]);
        if(a>=count || b>=count || a < -1 || b < -1)return -1;
        const double *normal=rows+3, *impulse=rows+6;
        double u[3],v[3],delta[3],lat[3];
        out[0]=std::abs(dot(normal,impulse));
        speed(rows,a,pose,vel,omega,u);
        speed(rows,b,pose,vel,omega,v);
        for(int k=0;k<3;++k)delta[k]=u[k]-v[k];
        out[1]=dot(normal,delta);
        for(int k=0;k<3;++k)lat[k]=delta[k]-normal[k]*out[1];
        out[2]=-dot(lat,impulse);
        out[3]=std::sqrt(dot(lat,lat));
    }
    return 0;
}
"""

_FOLD650=r'''
// Ordered material reductions using the existing projection values, preserving
// contact-point order, insertion order, normal signs and threshold comparisons.
void add650(PyObject* d,PyObject* key,double delta) {
    PyObject* v=PyDict_GetItemWithError(d,key);
    ensure(!PyErr_Occurred());
    Obj sum(PyFloat_FromDouble(v ? number(v)+delta : 0.+delta));
    ensure(PyDict_SetItem(d,key,sum)==0);
}
PyObject* row650(PyObject* d,PyObject* key, PyObject* counter) {
    PyObject* v=PyDict_GetItemWithError(d,key);
    if(!v){
        ensure(!PyErr_Occurred());
        Obj child(PyObject_CallNoArgs(counter));
        ensure(PyDict_SetItem(d,key,child)==0);
        v=PyDict_GetItemWithError(d,key);ensure(v);
    }
    return v;
}
void emit650(PyObject* events,long idx,const char* type,double energy){
    Obj event(Py_BuildValue("(lsd)",idx,type,energy));
    ensure(PyList_Append(events,event)==0);
}
PyObject *reduce650(PyObject*,PyObject* args) try{
    PyObject *data,*values,*keys,*pairs,*hands,*extra,*here,*counter;
    int steak;
    double slipWork;
    if(!PyArg_ParseTuple(args,"OOOOOOOOpd",&data,&values,&keys,&pairs,&hands,&extra,&here,&counter,&steak,&slipWork))return nullptr;
    ensure(PyList_Check(keys));
    long n=PyList_Size(keys);
    Array rows(data,true), projected(values,true);
    auto* x=rows.get<double>(true,n*12);
    auto* q=projected.get<double>(true,n*4);
    ensure(rows.p.len==n*12*8 && projected.p.len==n*4*8);
    Array support(extra,!steak);
    double *tensor=nullptr;
    if(!steak){
        ensure(!support.p.readonly && support.p.len==18*8);
        tensor=const_cast<double*>(support.get<double>(true,18));
    }
    // For a tool/mushroom pair use the reference branch so NumPy's tangent
    // dot products and live stirring updates retain their exact semantics.
    if(steak)for(long i=0;i<n;++i) {
        auto* actors=item(PyList_GetItem(keys,i),4);
        ensure(PyTuple_Check(actors));
        for(long j=0;j<PyTuple_Size(actors);++j)
            if(item(item(actors,j),4)!=Py_None) Py_RETURN_NONE;
    }
    Obj events(PyList_New(0));
    for(long i=0;i<n;++i,x+=12,q+=4) {
        const double load=q[0],closing=q[1],work=q[2],slip=q[3];
        if(load<=1.e-11)continue;
        auto* rt=PyList_GetItem(keys,i);
        if(steak){
            add650(pairs,item(rt,2),load/.05);
            if(item(rt,3)!=Py_None)add650(hands,item(rt,3),load/.05);
            const bool vertical=std::abs(x[5])>.38&&x[9]<.0012;
            auto* actors=item(rt,4);
            for(long j=0;j<PyTuple_Size(actors);++j){
                auto* actor=item(actors,j);
                const double normal=number(item(actor,2))*x[8];
                if(vertical&&normal>0.)add650(row650(here,item(actor,0),counter),item(actor,1),normal);
                if(item(actor,3)!=Py_None)add650(extra,item(actor,3),normal/.05);
            }
            if(-closing>.018&&load>.00001)emit650(events,i,"impact",.5*load*(-closing));
            if(slip>.014&&std::abs(work)>1.e-7)emit650(events,i,"rub",std::abs(work));
        }else{
            auto *role=item(rt,7);
            add650(pairs,item(role,0),load/.05);
            if(item(role,1)!=Py_None)add650(hands,item(role,1),load/.05);
            auto* target=item(role,2);
            if(target!=Py_None){
                long k=integer(item(target,0)),b=integer(item(target,1));
                ensure(k>=0&&k<2&&b>=0&&b<3);
                double sign=number(item(target,2));
                for(int j=0;j<3;++j)tensor[k*9+b*3+j]+=sign*x[6+j]/.05;
            }
            double jz=x[8];
            if(std::abs(x[5])>.38&&((item(role,3)==Py_True&&jz>0)||(item(role,4)==Py_True&&jz<0))){
                add650(row650(here,item(rt,jz>0?0:1),counter),item(rt,jz>0?1:0),std::abs(jz));
            }
            if(closing<-.018){
                double e=.5*load*(-closing);if(e>2.e-7)emit650(events,i,"impact",e);
            }
            if(work>1.e-7&&slip>.015){emit650(events,i,"rub",work);slipWork+=work;}
        }
    }
    return Py_BuildValue("(Od)",events.p,slipWork);
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}
'''

def _bind646(t):
    import os,sys,sysconfig,importlib.util
    t.reports=None
    t.fast_vector=None
    t._entries646={}
    src=Path(__file__).with_name('station.cpp')
    if not src.exists():return
    try:
        include=[Path(sysconfig.get_path("include")),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
        root=Path(t.host.root)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            # Compile a private translation unit extending the stock reader.
            raw=src.read_text()
            anchor="PyMethodDef methods[]={"
            if raw.count(anchor)!=1:raise ImportError('unknown station reader')
            src=Path(tmp)/'station650.cpp'
            src.write_text(raw.replace(anchor,_FOLD650+"\n"+anchor+'{"reduce650",reduce650,METH_VARARGS,nullptr},'))
            lib=Path(tmp)/'_station646.so'
            link=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-fno-fast-math',
                '-ffp-contract=off','-fno-builtin-pow',*['-I'+str(v) for v in include],str(src),
                '-o',str(lib),*link],env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp),check=True,timeout=35)
            spec=importlib.util.spec_from_file_location('_station646',lib)
            ext=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
        try:
            from carb import Float3
            # The only specialization is the SDK's public tuple conversion.
            # Compare representative nonzero and zero components beforehand.
            check=[Float3(*x) for x in ((0.,0.,0.),(-.01,1.,1.e-14),(10.,-.3,-7.))]
            if all(v.__getstate__()==(v.x,v.y,v.z) for v in check):
                t.fast_vector=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
    except (OSError,subprocess.SubprocessError,ImportError) as error:
        print('646 ordered Python contact path',error,flush=True)
        return
    t.reports=ext
    print('646 native fold via public SDK tuple API',t.fast_vector is not None,flush=True)

def _build646(root):
    import ctypes as ct
    path=Path(tempfile.mkdtemp(prefix='contact_',dir=root))
    source=path/'velocity.cpp'
    source.write_text(_K646)
    lib=path/'velocity.so'
    subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                    '-fPIC','-shared',str(source),'-o',str(lib)],check=True)
    f=ct.CDLL(str(lib)).reduce646
    array=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    f.argtypes=[ct.c_int,ct.c_int]+[array]*5
    f.restype=ct.c_int
    def project(data,centres,velocities,omegas):
        poses=[np.ascontiguousarray(r,dtype=np.float64) for r in (centres,velocities,omegas)]
        n=len(poses[0])
        if data.shape!=(len(data),12) or any(a.shape!=(n,3) for a in poses):
            raise ValueError('Invalid native contact dimensions')
        result=np.empty((len(data),4))
        if f(len(data),n,*poses,data,result):raise ValueError('Invalid contact actor')
        return result
    return project

def _modules(host):
    """Private imports. No process-global bare module names or demo callbacks."""
    src=Path(host.payload).resolve()/"task"
    parent=Path(tempfile.mkdtemp(prefix="steak_",dir=host.root))
    root=parent/"task"
    root.mkdir()
    files=("shapes lens filaments scoop support loading wetting dynamics bonds stem_modes "
           "grips dressing perimeter tissue chuck mist finish mount").split()
    for name in [*(f+".py" for f in files),"sensor.cpp","register.cpp","support.cpp","model.json","kitchen.usdc",
                 "ServingJus.mdl","LiquidFilm.mdl","FungusSurface.mdl","ChuckSurface.mdl","SkilletMist.mdl"]:
        shutil.copyfile(src/name,root/name)
    shutil.copyfile(src.parent/"amounts.json",parent/"amounts.json")
    loaded={}
    def private(name,globals=None,locals=None,fromlist=(),level=0):
        if not level and name in files:return load(name)
        return builtins.__import__(name,globals,locals,fromlist,level)
    def load(name):
        if name in loaded:return loaded[name]
        m=loaded[name]=ModuleType("chuck596."+name)
        f=root/(name+".py")
        m.__file__=str(f)
        m.__dict__["__builtins__"]=dict(vars(builtins),__import__=private)
        code=f.read_text()
        if name=="mount":
            # Use the same physical board texture assets without changing cwd.
            ref=Path(host.payload).resolve().parents[2]/"references/runtime/materials/kitchen_01/texture"
            code=code.replace("Path('references/runtime/materials/kitchen_01/texture').resolve()",f"Path({str(ref)!r})")
        if name in ("support","lens") and sys.platform=="darwin":
            code=code.replace("'-fopenmp',","").replace("'-march=native',","")
        if name=="scoop":
            # Exclude the example spoon motion, keeping its hydraulic transfer.
            tree=ast.parse(code)
            tree.body=[n for n in tree.body if getattr(n,"name","")!="collect"]
            code=tree
        exec(compile(code,str(f),"exec"),vars(m))
        return m
    if sys.platform=="darwin":
        f=root/"sensor.cpp"
        f.write_text(f.read_text().replace("#include <omp.h>","static int omp_get_thread_num(){return 0;}\nstatic int omp_get_num_threads(){return 1;}"))
    # Run the selected geometric generators in their selected order. Preserve
    # the signed-off amount ledger, proximal web topology and authored USD.
    # The stand-alone build() would instead replace all three.
    shape=load("shapes")
    for name in ("workstation","cuts","fungi","garnish","tools","streams","surface_fluid","consolidate"):
        getattr(shape,name)()
    arrays={}
    model=json.loads((root/"model.json").read_text())
    if [[n,k,g] for n,k,v,f,g,c in shape.meshes]!=model["info"]:
        raise ValueError("Material draw order differs from the selected model")
    for i,(n,k,v,f,g,c)in enumerate(shape.meshes):
        if k=="chuck":arrays["depth"+str(i)]=shape.layer[i]
        arrays[str(i)]=np.hstack([v,c]).astype("f")
        arrays["f"+str(i)]=f
    # The published model has refined knife faces and enoki webs after
    # shapes.build. Read only their immutable rest vertices and topology.
    anatomy=Usd.Stage.Open(str(Path(__file__).with_name("fungi.usdc")))
    for i,(n,k,g)in enumerate(model["info"]):
        if k not in ("pin","oyster"):continue
        mesh=G.Mesh.Get(anatomy,f"/Rest/{n}/{k}_{i}")
        points=np.asarray(mesh.GetPointsAttr().Get())
        colors=np.asarray(mesh.GetDisplayColorPrimvar().Get())
        if points.shape!=colors.shape:raise ValueError("Fungus color map "+n)
        faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype="i").reshape(-1,3)
        if np.any(np.asarray(mesh.GetFaceVertexCountsAttr().Get())!=3):raise ValueError("Fungus contact topology")
        initial_count=len(arrays[str(i)])
        arrays[str(i)]=np.ascontiguousarray(np.column_stack((points,colors**(1./2.2))),"f")
        arrays["f"+str(i)]=np.ascontiguousarray(faces)
        if k=="pin" and not g:
            stretch=np.zeros(len(points),"f")
            if n.startswith("E0"):
                # Every web terminates in a six-vertex ring at the measured
                # paired seam. The middle ring has 46 percent of the motion.
                for edge in model["proximal"]:
                    if n not in (edge["left"],edge["right"]):continue
                    sign=1 if edge["left"]==n else -1
                    for anchor in edge["anchors_m"]:
                        j=np.arange(initial_count+12,len(points)-5,18)
                        centers=points[j[:,None]+np.arange(6)].mean(axis=1)
                        distances=np.linalg.norm(centers-anchor,axis=1)
                        if distances.min()>2.e-6:raise ValueError("Web alignment "+n)
                        end=j[distances.argmin()]
                        stretch[end-6:end]=.46*sign
                        stretch[end:end+6]=sign
            arrays["stretch"+str(i)]=stretch
    np.savez(root/"surface.npz",**arrays)
    load("perimeter").bake()
    load("filaments").bake()
    shape.meshes.clear()
    shape.layer.clear()
    for n in files:load(n)
    env=vars(loaded["dynamics"]).copy()
    env.update(ST=ST,Gf=Gf,Usd=Usd,UsdGeom=G,UsdPhysics=P,UsdShade=UsdShade,Sdf=Sdf,Vt=Vt)
    # Selected Display alone. The host's camera and action source stay independent.
    display,=(n for n in ast.parse((src/"bridge.py").read_text()).body if isinstance(n,ast.ClassDef) and n.name=="Display")
    exec(compile(ast.Module(body=[display],type_ignores=[]),str(src/"bridge.py"),"exec"),env)
    # The host uses the payload's MDL ray volume, without an external Flow process.
    loaded["mist"].SkilletVolume=lambda s,p,d:loaded["mist"].Mist(s,p)
    return SimpleNamespace(**loaded,Display=env["Display"],out=parent,root=root)

def _path(n):
    return ST+"/knife" if n=="knife" else NATIVE+"/"+n

def _v(a):
    return np.array([a.x,a.y,a.z]) if hasattr(a,"x") else np.asarray(list(a)[:3],float)

@lru_cache(maxsize=4096)
def _decode(token):
    from pxr import PhysicsSchemaTools
    return str(PhysicsSchemaTools.intToSdfPath(token)) if token else ""

def _robot(p):
    return p.startswith("/World/robot_")

def _bar(stage,path,pos,size,heading=0.):
    box=G.Cube.Define(stage,path)
    box.CreateSizeAttr(1.)
    box.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    if heading:box.AddRotateZOp().Set(math.degrees(heading))
    box.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
    P.CollisionAPI.Apply(box.GetPrim())
    return box.GetPrim()

def _hull_samples(v):
    # Convex proxy in the same local frame. Extreme samples bound the authored shape.
    v=np.asarray(v,float)
    if len(v)>100:
        t=np.arange(96)
        z=1.-(t+.5)/48.
        r=np.sqrt(1.-z*z)
        directions=np.vstack((np.eye(3),-np.eye(3),np.c_[r*np.cos(t*2.4),r*np.sin(t*2.4),z]))
        v=v[np.unique(np.argmax(directions@v.T,axis=1))]
    return v

def _turner_crossbar(v):
    # Both ends of the thin crossbar must support load independently.
    # Clip the existing hull on x=0, sharing one cut face on the same body.
    v=_hull_samples(v)
    tri=ConvexHull(v).simplices
    a,b=v[tri.ravel()],v[np.roll(tri,-1,axis=1).ravel()]
    mask=a[:,0]*b[:,0]<0
    a,b=a[mask],b[mask]
    seam=a+(b-a)*(a[:,0]/(a[:,0]-b[:,0]))[:,None]
    seam[:,0]=0.
    return [np.unique(np.vstack((v[side],seam)),axis=0) for side in (v[:,0]<=0,v[:,0]>=0)]

def _hull(stage,path,v):
    v=_hull_samples(v)
    mesh=ConvexHull(v)
    q=mesh.simplices.copy()
    a,b,c=v[q].transpose(1,0,2)
    flip=np.einsum("ij,ij->i",np.cross(b-a,c-a),mesh.equations[:,:3])<0
    q[flip]=q[flip,::-1]
    p=G.Mesh.Define(stage,path)
    p.CreateSubdivisionSchemeAttr("none")
    p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,"f")))
    p.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(q),3,"i")))
    p.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(q.ravel(),"i")))
    P.CollisionAPI.Apply(p.GetPrim())
    P.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr("convexHull")
    return p.GetPrim()

def _surface_contact(stage,p,material,native):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose="physics")
    if native:
        from pxr import PhysxSchema as X
        col=X.PhysxCollisionAPI.Apply(p)
        col.CreateContactOffsetAttr(.00045)
        col.CreateRestOffsetAttr(0.)

def _movable(stage,name,x,kg,native,attitude=(0.,0.,0.)):
    p=G.Xform.Define(stage,_path(name))
    p.AddTranslateOp().Set(Gf.Vec3d(*map(float,x)))
    p.AddRotateXYZOp().Set(Gf.Vec3f(*map(float,np.degrees(attitude))))
    body=p.GetPrim()
    P.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(False)
    P.MassAPI.Apply(body).CreateMassAttr(float(kg))
    if native:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        api=X.PhysxRigidBodyAPI.Apply(body)
        api.CreateSolverPositionIterationCountAttr(20)
        api.CreateSolverVelocityIterationCountAttr(5)
        api.CreateSleepThresholdAttr(0.)
        api.CreateAngularDampingAttr(.25)
        api.CreateMaxDepenetrationVelocityAttr(.35)
        api.CreateEnableCCDAttr(True)
    return body

class Adapter:
    substeps=3
    def __init__(self,host):
        self.host=host
        self.stage=host.stage
        self.c=_modules(host)
        self.d=d=self.c.dynamics
        self.w=w=d.World()
        self.names=d.names
        self.idx={n:i for i,n in enumerate(d.names)}
        self.mobile=list(map(int,d.mobile))
        self.live={self.names[i]:_path(self.names[i])for i in self.mobile}
        self.live.update(wingL=_path("wingL"),wingR=_path("wingR"),gas0=GAS)
        self.joints=defaultdict(list)
        self.actor_mass={}
        self.live_index={n:i for i,n in enumerate(self.live)}
        self.gone_butter=False
        self._view=self._batch=None
        self._combined=False
        self._paths={}
        self._actors={}
        self._routes={}
        self._mobile_set=set(self.mobile)
        self._food_set=set(d.food)
        self._fungus_set=set(d.fungi)
        self.dt=.05/(3*self.substeps)
        self.subscription=None
        self.tick=0
        self.pending=False
        self.parts=0
        self.closed_start=None
        self.rise=0.
        self.core_interval=0
        self.wings=np.zeros(2)
        self.dial_deg=0.
        self.pan_wet=0.
        self.pcm=None
        self.start_pose=None
        self.mixer=Audio()
        self.w.J=np.zeros_like(w.q)
        self.w.label="robot"
        self.pending_cut=None
        w.inertia_mass=self.c.loading.effective(w,d.mass,d.food,d.beef)
        self.last_mass=w.inertia_mass.copy()
        w.host_knife=True
        self.hand=Counter()
        self.loads={}
        self.trace=[]
        self._reset_interval()

    def install(self):
        self._build(True)

    def _build(self,native):
        s=self.stage
        if G.GetStageMetersPerUnit(s)!=1 or G.GetStageUpAxis(s)!="Z":raise RuntimeError("Expected Z-up metres")
        with Usd.EditContext(s,s.GetSessionLayer()):
            for n in ["prepBoard","chefKnife","turner","frypan"]:
                other=s.GetPrimAtPath("/World/"+n)
                if other:other.SetActive(False)
            station=G.Xform.Define(s,ST)
            station.GetPrim().GetReferences().AddReference(str(self.c.root/"kitchen.usdc"))
            station.AddTranslateOp().Set(Gf.Vec3d(*ORIGIN))
            station.AddRotateZOp().Set(90.)
            self.c.mount.configure(s)
            if native:self.c.mount.prepare(s)
            self.w.surfaces=self.c.support.Support(self.c.out)
            self.display=self.c.Display(s,False,self.c.out)
            self.display.lens=self.c.lens.Lens(self.c.out)
            self._rigids(native)
            # Optical-only paper prints on the moving vessel Xforms. The
            # original hulls, liquid drawables and sensors retain ownership.
            marks=str(Path(__file__).with_name("contents.usdc"))
            for vessel in ("oil","sake","soy_sauce","mill"):
                label=G.Xform.Define(s,ST+"/"+vessel+"/Contents")
                label.GetPrim().GetReferences().AddReference(marks,Sdf.Path("/Labels/"+vessel))
            self._thermometry()
            self._memoize_unwilted()
            self._wing_ports=[]
            for m,points,_,_ in self.display.attrs[self.idx["foil"]]:
                if self.d.MODEL["info"][m][2] not in ("wing1","wing2"):continue
                start,end=self.display.lens.args[0][m,:2]
                side=int(self.display.lens.args[1][start:end,0].mean()>0)
                self._wing_ports.append((m,points,side))
            self.sync_display()

    def _rigids(self,native):
        s,d,w=self.stage,self.d,self.w
        rb=P.RigidBodyAPI.Get(s,GAS)
        if not rb or rb.GetKinematicEnabledAttr().Get() or not P.Joint.Get(s,GAS+"/joint").GetJointEnabledAttr().Get():
            raise RuntimeError("FREE must include gas0")
        if native:
            from pxr import PhysxSchema as X
            X.PhysxContactReportAPI.Apply(rb.GetPrim()).CreateThresholdAttr(0.)
            scene,=(p for p in s.Traverse() if p.IsA(P.Scene))
            X.PhysxSceneAPI.Apply(scene).CreateEnableCCDAttr(True)
        G.Xform.Define(s,NATIVE).MakeInvisible()
        material=UsdShade.Material.Define(s,NATIVE+"/Contact")
        pm=P.MaterialAPI.Apply(material.GetPrim())
        pm.CreateStaticFrictionAttr(.78)
        pm.CreateDynamicFrictionAttr(.49)
        pm.CreateRestitutionAttr(.01)
        shapes=defaultdict(list)
        with np.load(self.c.root/"surface.npz")as src:
            for m,(n,kind,g)in enumerate(d.MODEL["info"]):
                if n not in self.live or n in ("knife","gas0") or g in ("pool","liquid","flame","parcel"):continue
                xy,_=d.geometry(src,m)
                shapes[n].append(xy[:,:3])
        for i in self.mobile:
            n=d.names[i]
            if n=="knife":continue
            q=w.q[i]
            # Use the published station poses for both the surface and its rigid body.
            rest = self.host.station.get("rest_poses", {}).get(ST + "/" + n)
            if rest is not None:
                q[:3] = rest["translation_m"]
                q[[3,5,4]] = np.radians(rest["rotate_xyz_deg"])
            body=_movable(s,n,q[:3],w.inertia_mass[i],native,q[[3,5,4]])
            self.actor_mass[i]=P.MassAPI(body).GetMassAttr()
            p=_path(n)+"/c"
            hulls=[]
            if n=="bowl":
                # Open container floor and segmented wall leave the interior free.
                floor=G.Cylinder.Define(s,p)
                floor.CreateRadiusAttr(.093)
                floor.CreateHeightAttr(.005)
                floor.AddTranslateOp().Set((0.,0.,.0025))
                P.CollisionAPI.Apply(floor.GetPrim())
                hulls.append(floor.GetPrim())
                for j,a in enumerate(np.arange(20)*math.pi/10):
                    hulls.append(_bar(s,p+str(j),(.106*math.cos(a),.106*math.sin(a),.047),(.005,.034,.088),a))
            elif n in ("spoon","fork","spatula","turner","tongs"):
                for j,v in enumerate(shapes[n]):
                    if n=="turner" and j==1:
                        left,right=_turner_crossbar(v)
                        hulls.extend((_hull(s,p+"1",left),_hull(s,p+"1_right",right)))
                    elif len(v)>3 and np.linalg.matrix_rank(v-v[0])==3:
                        hulls.append(_hull(s,p+str(j),v))
            else:
                points=np.vstack(shapes[n])
                if n.startswith(("K","E")):
                    points=points.mean(0)+(points-points.mean(0))*.987
                hulls.append(_hull(s,p,points))
            if not hulls:raise RuntimeError("Missing contact hull "+n)
            for child in hulls:_surface_contact(s,child,material,native)
        # The station has a fixed pan on its commissioned grate and a folding
        # foil sheet. Two independent edges can be pushed or lifted by fingers.
        base=_bar(s,NATIVE+"/foil",(*d.foil,.0005),(.198,.207,.001))
        _surface_contact(s,base,material,native)
        self.wing_joints=[]
        for n,sign in (("wingL",-1.),("wingR",1.)):
            pos=(* (d.foil+[sign*.112,0.]),.0142+sign*.00055)
            _movable(s,n,pos,.002,native)
            _surface_contact(s,_bar(s,_path(n)+"/edge",(sign*.0515,0.,.0012-pos[2]),(.129,.206,.0014)),material,native)
            hinge=P.RevoluteJoint.Define(s,NATIVE+"/joint_"+n)
            hinge.CreateBody1Rel().SetTargets([_path(n)])
            hinge.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ORIGIN+U@pos)))
            hinge.CreateLocalRot0Attr(Gf.Quatf(.70710678,Gf.Vec3f(0.,0.,.70710678)))
            hinge.CreateAxisAttr("Y")
            hinge.CreateLowerLimitAttr(-180. if sign>0 else 0.)
            hinge.CreateUpperLimitAttr(0. if sign>0 else 180.)
            if native:X.PhysxJointAPI.Apply(hinge.GetPrim()).CreateJointFrictionAttr(.35)
            self.wing_joints.append(hinge)
        # The steel edge meets cuttable cells through the selected dissipative
        # blade law. Solid collisions remain enabled with board, hand and tools.
        cutting=[_path(d.names[i])for i in d.beef+d.fungi+[d.index("root")]]
        for child in s.GetPrimAtPath(ST+"/knife").GetChildren():
            if child.HasAPI(P.CollisionAPI) and child.GetName().startswith("steel_"):
                P.FilteredPairsAPI.Apply(child).CreateFilteredPairsRel().SetTargets(cutting)
        for h,offsets in (("A",[-53,-31,-11,10,31,52]),("B",[-54,-29,-10,13,30,53])):
            for i,x in enumerate(offsets,1):self._link(h+str(i),h+str(i-1),h+str(i),(x*.001,0.,0.))
        for i,j,e in w.tissue.couples:self._link(e["key"],d.names[i],d.names[j],e["anchor_m"])
        for e in w.tissue.links:
            self._link(e["key"],*e["pair"],e["anchor_m"],web=e)
        if native:
            # Fixed supports report via the dynamic contact partner.
            for n in ("pan","board","plate0","plate1","raw","rail","salad"):
                for p in Usd.PrimRange(s.GetPrimAtPath(ST+"/"+n)):
                    if p.HasAPI(P.CollisionAPI):
                        c=X.PhysxCollisionAPI.Apply(p)
                        c.CreateContactOffsetAttr(.00045)
                        c.CreateRestOffsetAttr(0.)

    def _link(self,key,n,m,at,web=None):
        path=NATIVE+"/bond_"+key+"_"+str(len(self.joints[key]))
        j=(P.Joint if web else P.FixedJoint).Define(self.stage,path)
        j.CreateBody0Rel().SetTargets([_path(n)])
        j.CreateBody1Rel().SetTargets([_path(m)])
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,at)))
        j.CreateLocalPos1Attr(Gf.Vec3f(*map(float,at)))
        j.CreateJointEnabledAttr(True)
        if web:
            for axis in ("rotX","rotY","rotZ","transX","transZ"):
                limit=P.LimitAPI.Apply(j.GetPrim(),axis)
                limit.CreateLowAttr(1.)
                limit.CreateHighAttr(-1.)
            drive=P.DriveAPI.Apply(j.GetPrim(),"transY")
            drive.CreateStiffnessAttr(float(web["k_N_m"]))
            drive.CreateDampingAttr(.04)
            drive.CreateTargetPositionAttr(0.)
        self.joints[key].append(j)

    def _reset_interval(self):
        self.offsets=[]
        self.w.sounds=[]
        self.w.events=[]
        self.subloads=Counter()
        self.reactions=Counter()
        self.pairs=Counter()
        self.hand=Counter()
        self.ears=[]
        self.trace=[]
        self.sources=[]
        self.turn=0.
        self.work=0.
        self.w.bevel=None


    def _single(self):
        p=[]
        for name,path in self.live.items():
            if name=="butter" and self.gone_butter:
                p.append(self.last_butter_pose)
                continue
            a=self.host.eng.get_rigidbody_transformation(path)
            if not a or not a.get("ret_val"):raise RuntimeError("Unavailable native actor "+path)
            r=a["rotation"]
            p.append([*_v(a["position"]),*_v(r),float(r.w if hasattr(r,"w")else r[3])])
        self.last_butter_pose=p[self.live_index["butter"]]
        a=np.asarray(p,dtype=float)
        if not np.isfinite(a).all():raise RuntimeError("Nonfinite actor transform")
        return a

    def _raw(self):
        # Tensor poses are copies in exactly the original body order.
        # Butter removal invalidates the topology. The scalar route then
        # uses the original last pose only for that melted body.
        a=None
        if self._batch is not None and not self.gone_butter:
            try:
                if not self._view.is_valid:raise RuntimeError("topology changed")
                raw=np.asarray(self._batch.get_transforms()[self._order],float)
                if not np.isfinite(raw).all():raise RuntimeError("bad bulk pose")
                if self._check:
                    a=self._single()
                    if not np.array_equal(a,raw):raise RuntimeError("pose disagreement")
                    self._check-=1
                    if not self._check:print("05C4 validated",len(raw),"rigids",flush=True)
                a=raw
            except Exception as exc:
                self._view=self._batch=None
                print("05C4 reverting to single reads",exc,flush=True)
        if a is None:a=self._single()
        self.last_butter_pose=a[self.live_index["butter"]].copy()
        return (a[:,:3]-ORIGIN)@U,U.T@Rotation.from_quat(a[:,3:]).as_matrix()

    def _observe(self,raw,initial=False):
        w=self.w
        ids=self.mobile
        t,R=raw
        self.rot=R
        k=len(ids)
        self.old=w.q.copy()
        w.q[ids,:3]=t[:k]
        # Work in station coordinates, local roll, yaw, tilt.
        sy=np.hypot(R[:k,0,0],R[:k,1,0])
        yaw=np.arctan2(R[:k,1,0],R[:k,0,0])
        pitch=np.arctan2(-R[:k,2,0],sy)
        roll=np.arctan2(R[:k,2,1],R[:k,2,2])
        flat=sy<1.e-6
        roll[flat]=0.
        yaw[flat]=np.arctan2(-R[:k,0,1],R[:k,1,1])[flat]
        w.q[ids,3:]=np.column_stack((roll,yaw,pitch))
        self.wings=np.clip(np.asarray([1.,-1.])*np.arctan2(R[k:k+2,0,2],R[k:k+2,0,0]),0.,math.pi)
        w.fold=float(self.wings.min())
        if initial:
            self.zero_dial=R[-1]
            self.previous=raw
            self.start_pose=w.q.copy()
        rotations=np.empty((len(R)+1,3,3))
        rotations[0]=U@R[-1]@self.zero_dial.T@U.T
        rotations[1:]=R@self.previous[1].transpose(0,2,1)
        angles=_joint_vectors(rotations)
        self.dial_deg=float(np.clip(math.degrees(angles[0,0]),0.,108.))
        self.velocity=(t-self.previous[0])/self.dt
        self.omega=angles[1:]/self.dt
        self.previous=raw
        w.v[ids,:3]=self.velocity[:k]
        w.v[ids,3:]=self.omega[:k,[0,2,1]]

    def start(self):
        if self.subscription is not None:raise RuntimeError("Duplicate subscription")
        h=self.host
        try:
            import omni.physics.tensors as api
            v=api.create_simulation_view("numpy",stage_id=h.sid)
            b=v.create_rigid_body_view(list(self.live.values()))
            found=b.prim_paths
            indices={path:j for j,path in enumerate(found)}
            if len(indices)!=len(found):raise RuntimeError("duplicate actor path")
            self._order=np.asarray([indices[p] for p in self.live.values()],dtype=np.intp)
            self._view,self._batch=v,b
            self._check=1+3*self.substeps
        except Exception as exc:print("05C4 single reads",exc,flush=True)
        self._observe(self._raw(),True)
        self._project646=_build646(self.host.root)
        _bind646(self)
        self._force646=None
        self._checks646=0
        self._fallback646=0
        self._reads646=0
        if self.reports and self._view is not None:
            from pxr import PhysicsSchemaTools as TT
            import os
            sites=list(self.live.values())
            fixtures=["/World/Station/rail/walnut_173","/World/Station/raw/ceramic_29","/World/Station/salad/ceramic_34",
                 "/World/cabinetry/p376","/World/range/p1393"]
            try:
                tv=self._view.create_rigid_contact_view(sites,[fixtures]*len(sites),8192)
                if (set(tv.sensor_paths)==set(sites) and tv.sensor_count==len(sites)
                        and tv.filter_count==len(fixtures) and all(list(x)==fixtures for x in tv.filter_paths)):
                    self._map646={(TT.sdfPathToInt(s),TT.sdfPathToInt(p)):i*len(fixtures)+j
                                  for i,s in enumerate(tv.sensor_paths) for j,p in enumerate(fixtures)}
                    self._force646=tv
                    self._checks646=3*self.substeps
                    self._verify646=os.getenv("VERIFY646")=="1"
                    print("646 exact contact views",tv.sensor_count,tv.filter_count,flush=True)
                else: print("646 direct SDK: shape membership",flush=True)
            except Exception as exc:
                print("646 direct SDK:",exc,flush=True)
        self._poll646=getattr(self.host.sim,'get_contact_report',None) if self.reports else None
        self.subscription=True if self._poll646 else self.host.sim.subscribe_contact_report_events(self._receive)
        if self.subscription is None:raise RuntimeError("Missing PhysX contact stream")
        self._combined=bool(getattr(h,"independent",False) and getattr(h,"food",None) is None
            and getattr(h,"microphone",None) is None and getattr(h,"subscription",None) is not None
            and all(hasattr(h,k) for k in ("hits","actor_paths","touch"))
            and any(cls.__name__=="ArmKitchen" and "_contacts" in cls.__dict__ for cls in type(h).__mro__))
        if self._combined:h.subscription=None

    def _disable(self,key):
        for j in self.joints[key]:
            if j.GetJointEnabledAttr().Get():j.GetJointEnabledAttr().Set(False)

    def _body(self,p):
        if p==GAS or p.startswith(GAS+"/"):return "gas0"
        if p.startswith(NATIVE+"/"):return p[len(NATIVE)+1:].split("/",1)[0]
        if p.startswith(ST+"/"):return p[len(ST)+1:].split("/",1)[0]
        if _robot(p):return "hand"
        if p.startswith("/World/range/"):return "range"
        return "room"

    def _route(self,a,b):
        # These labels are bound to fixed actors. No support, separation,
        # force, velocity or deformation is reused between reports.
        key=a,b
        route=self._routes.get(key)
        if route is not None:return route
        pair="/".join(sorted(key))
        hand=b if a=="hand" else a if b=="hand" else None
        mobile=[]
        for name,other,sign in ((a,b,1.),(b,a,-1.)):
            i=self.idx.get(name)
            if i not in self._mobile_set:continue
            plate=other if other in ("plate0","plate1") and i in self._food_set else None
            link=self.idx.get(other)
            stir=name in ("knife","fork","spatula","spoon","turner","tongs") and link in self._fungus_set
            mobile.append((i,"foil" if other in ("wingL","wingR") else other,sign,plate,link if stir else None))
        route=(self.live_index.get(a,-1),self.live_index.get(b,-1),pair,hand,tuple(mobile))
        self._routes[key]=route
        return route

    def _paths_for(self,i,j,u,v):
        left,right=_decode(i),_decode(j)
        # A complete non-room actor path never consults its collider in
        # this mapping. Room/static actors still route by both collider IDs.
        resolved=left and right and self._body(left)!="room" and self._body(right)!="room"
        a=self._body(left or _decode(u))
        b=self._body(right or _decode(v))
        if a=="room":a=self._body(_decode(u))
        if b=="room":b=self._body(_decode(v))
        route=self._route(a,b) if a in self.live or b in self.live else None
        host_pair=touch=None
        if self._combined:
            self.host.actor_paths[i]=left
            self.host.actor_paths[j]=right
            if left!=right:host_pair=tuple(sorted((left.rsplit("/",1)[-1],right.rsplit("/",1)[-1])))
            if left=="/World/fridge" and _robot(right):touch=right.rsplit("/",1)[-1]
            if right=="/World/fridge" and _robot(left):touch=left.rsplit("/",1)[-1]
        entry=host_pair,touch,route
        if resolved:self._actors[i,j]=entry
        else:self._paths[i,j,u,v]=entry
        return entry

    def _bindpair646(self,i,j,u,v):
        pair,touch,route=self._paths_for(i,j,u,v)
        ia,ib=route[:2] if route else (-1,-1)
        self._entries646[i,j,u,v]=(pair,touch,route,ia,ib)

    def _receive(self,headers,data):
        if not self.pending and not self._combined:return
        try:
            if self._combined:hits=self.host.hits
            if self.pending:
                points=self._points.append
                routes=self._point_routes.append
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                actors=h.actor0,h.actor1
                entry=self._actors.get(actors)
                if entry is None:
                    key=(*actors,h.collider0,h.collider1)
                    entry=self._paths.get(key)
                    if entry is None:entry=self._paths_for(*key)
                host_pair,touch,route=entry
                if not self.pending:route=None
                if touch:self.host.touch.add(touch)
                if host_pair:total,pos=hits.get(host_pair,(0.,None))
                elif route is None:continue
                off=h.contact_data_offset
                for index in range(off,off+count):
                    c=data[index]
                    J=c.impulse
                    x,y,z=J.x,J.y,J.z
                    positive=route is not None and (x or y or z)
                    change=False
                    if host_pair:
                        magnitude=math.sqrt(x*x+y*y+z*z)
                        change=magnitude>total or pos is None
                        total+=magnitude
                    if positive or change:
                        p=c.position
                        px,py,pz=p.x,p.y,p.z
                        if change:pos=(px,py,pz)
                        if positive:
                            n=c.normal
                            points((px,py,pz,n.x,n.y,n.z,x,y,z,c.separation,route[0],route[1]))
                            routes(route)
                if host_pair:hits[host_pair]=total,pos
        except Exception as exc:self.error=exc

    def _force_pair(self,i,force,point):
        # Passive material reaction only, with equal and opposite force at the
        # same physical point. Never actuate a robot link or inject a target.
        from pxr import PhysicsSchemaTools as T
        import carb
        p=carb.Float3(*(ORIGIN+U@point).tolist())
        for n,sign in ((self.names[i],-1.),("knife",1.)):
            f=carb.Float3(*(sign*(U@force)).tolist())
            self.host.sim.apply_force_at_pos(self.host.sid,T.sdfPathToInt(self.live[n]),f,p,"Force")

    def before(self,dt):
        if self.pending or self.parts>=self.substeps*3 or not math.isclose(dt,self.dt) or self.subscription is None:
            raise RuntimeError("Bad control subdivision")
        if not self.parts:
            self._reset_interval()
            self.before_velocity=self.w.v.copy()
        self.patches=[]
        self._points=[]
        self._point_routes=[]
        self.error=None
        self.pending=True
        if self.pending_cut:
            key,i,local,force,point=self.pending_cut
            self._force_pair(i,force,point)

    def _cutting(self):
        d,w=self.d,self.w
        knife=d.index("knife")
        p=w.q[knife]
        if self.pending_cut:
            key,i,local,force,point=self.pending_cut
            carried=w.q[i,:3]+d.rotation(*w.q[i,3:])@local
            paid=max(0.,-float((p[:3]-carried)@force))
            self.pending_cut=None
            if key in w.tissue.cuts:
                w.tissue.pay(w,-paid)
                for slot,(_,_,_,edge)in enumerate(w.tissue.cuts[key]):
                    if edge["failed"]:self.joints[key][slot].GetJointEnabledAttr().Set(False)
            else:
                w.damage[key]+=paid
                w.sound("cut",p[0],paid)
                if w.damage[key]>.052 and p[2]<.0295:
                    w.broken.add(key)
                    w.sound("tap",p[0],.3*w.damage[key])
            if key in w.broken:self._disable(key)
            self.trace.append([self.parts,key,paid,force.tolist()])
        if p[2]>.105:return
        # Same 0.80 +/- 0.16 rad oblique interfaces and seam locations.
        # Evaluate blade travel in the moving material frame, including yaw.
        knife_R=d.rotation(*p[3:])
        for key,i,off,axis,slope in d.interfaces:
            if key in w.broken or w.bed.get(i)!="board":continue
            if i not in self._rot646:self._rot646[i]=d.rotation(*w.q[i,3:])
            R=self._rot646[i]
            rel=R.T@knife_R
            tilt=math.atan2(-rel[2,0],math.hypot(rel[0,0],rel[1,0]))
            if abs(rel[axis,0])<.94*math.cos(tilt) or abs(tilt-slope)>.16:continue
            local=R.T@(p[:3]-w.q[i,:3])
            depth=d.box[i,1,2]-local[2]
            if depth<=0 or abs(local[1-axis])>.091:continue
            shrink=1-.05*min(1.,w.brown[d.beef.index(i)].mean())if slope else 1.
            err=local[axis]-off*shrink-local[2]*math.tan(slope)
            if abs(err)>(.004 if key.startswith("k")else .006):continue
            if key.startswith("k") and local[1]*(1 if key[1]=="1"else -1)<.003:continue
            old=d.rotation(*self.old[i,3:]).T@(self.old[knife,:3]-self.old[i,:3])
            dx=local-old
            draw=abs(dx[1-axis])
            fall=max(0.,-dx[2])
            if draw+fall<=1.e-6:continue
            def resist(key,ref,axis,force,draw,fall):
                f=np.array([0.,0.,.32*force if fall else 0.])
                f[1-axis]=-force*math.tanh(dx[1-axis]/self.dt/.03)
                self.pending_cut=(key,i,local,R@f,p[:3].copy())
                w.bevel=(key,i)
            if key in w.tissue.cuts:w.tissue.contact(w,key,axis,resist,draw,fall,depth,err)
            else:resist(key,i,axis,1.9,draw,fall)
            if self.pending_cut:break

    def _web(self):
        w=self.w
        rotations=self._rot646
        for j,e in enumerate(w.tissue.links):
            if e["failed"]:continue
            i,k=[self.idx[n] for n in e["pair"]]
            for n in (i,k):
                if n not in rotations:rotations[n]=self.d.rotation(*w.q[n,3:])
            Ra,Rb=rotations[i],rotations[k]
            a=np.asarray(e["anchor_m"])
            gap=Ra.T@(w.q[k,:3]+Rb@a-w.q[i,:3])-a
            opening=max(0.,float(gap[1]))
            energy=.5*e["k_N_m"]*opening**2
            e["tensile_J"]=energy
            e["opening_m"]=opening
            w.tissue.impulse[j]=Ra[:,1]*e["k_N_m"]*opening*self.dt
            if energy>=e["critical_J"]:
                e["failed"]=True
                self._disable(e["key"])
                w.tissue.active[j]=False
                w.tissue.total+=energy
                w.sound("tear",w.q[i,0],energy)
        if not w.tissue.active.any():w.broken.add("tear")
        w.tissue.done="tear" in w.broken and all(e["failed"]for _,_,e in w.tissue.couples)

    def _reduce(self,data,routes,here):
        # Batch only independent point math. The 1x3 @ 3x1 products
        # preserve float64 dot rounding. Loads, stir work and sound events
        # still accumulate in the PhysX header and point order.
        if data.shape[1]==10:
            data=np.column_stack((data,[r[:2]for r in routes]))
        values=self._project646(data,self.previous_p,self.previous_v,self.previous_w)
        if self.reports is not None and type(routes) is list and data.flags.c_contiguous:
            output=self.reports.reduce650(data,values,routes,self.pairs,self.hand,self.reactions,here,Counter,True,0.)
            if output is not None:
                for z,mode,energy in output[0]:self.sources.append((mode,data[z,:3],energy,self.parts))
                return
        normal_z=data[:,8].tolist()
        standing=((np.abs(data[:,5])>.38)&(data[:,9]<.0012)).tolist()
        x,n,impulse=data[:,:3],data[:,3:6],data[:,6:9]
        w=self.w
        for z,(j,vn,work,slip) in enumerate(values.tolist()):
            if j<=1.e-11:continue
            _,_,pair,hand,mobile=routes[z]
            self.pairs[pair]+=j/.05
            if hand:self.hand[hand]+=j/.05
            vertical=standing[z]
            for i,other,sign,plate,link in mobile:
                normal=sign*normal_z[z]
                if vertical and normal>0.:here[i][other]+=normal
                if plate:self.reactions[plate]+=normal/.05
                if link is not None:
                    dv=w.v[i,:3]-w.v[link,:3]
                    tangent=dv-n[z]*(dv@n[z])
                    lost=max(0.,-sign*float(impulse[z]@tangent))
                    w.stir+=lost
                    if lost>1.e-7:self.sources.append(("rub",x[z],lost,self.parts))
            if (-vn)>.018 and j>.00001:
                self.sources.append(("impact",x[z],.5*j*float((-vn)),self.parts))
            if slip>.014 and abs(work)>1.e-7:
                self.sources.append(("rub",x[z],abs(work),self.parts))

    def _measure_contacts(self):
        w,d=self.w,self.d
        dt=self.dt
        here=defaultdict(Counter)
        if len(self._points):
            data=np.asarray(self._points,dtype=float)
            data[:,:3]=(data[:,:3]-ORIGIN)@U
            data[:,3:6]=data[:,3:6]@U
            data[:,6:9]=data[:,6:9]@U
            self._reduce(data,self._point_routes,here)
        # Retain the station-coordinate reader for direct arithmetic checks.
        if self.patches:
            raw=np.asarray([(*x,*n,*imp,sep)for a,b,x,n,imp,sep in self.patches])
            self._reduce(raw,[self._route(r[0],r[1])for r in self.patches],here)
        # Connectivity depends exclusively on these discrete failures.
        # No force, mass, support path or pose is memoized.
        key=(w.tissue.done,w.tissue.active.tobytes(),frozenset(w.broken),
             tuple(edge['failed'] for _,_,edge in w.tissue.couples))
        if getattr(self,'_topology646',None)!=key:
            self._bonds646=tuple(tuple(g) for g in w.linked() if len(g)>1)
            self._topology646=key
        w.bonded=[list(g) for g in self._bonds646]
        # Resolve supported chains using only impulse-bearing links, not XY
        # overlap. Intact cuts share a contact reaction proportional to mass.
        contacts={}
        stack={}
        for i,impulses in here.items():
            other=max(impulses,key=impulses.get)
            if other in ("pan","bowl","board","foil","raw","salad","plate0","plate1","rail","room","range"):
                contacts[i]=other
        for group in w.bonded:
            all_support=Counter()
            for i in group:
                for owner,j in here[i].items():
                    if owner in ("pan","board","foil","raw","bowl","plate0","plate1"):
                        all_support[owner]+=j
            if len(all_support)!=1:continue
            owner,total=next(iter(all_support.items()))
            effective=w.inertia_mass[group]
            total_mass=effective.sum()
            for i,kg in zip(group,effective):
                contacts[i]=owner
                here[i][owner]=total*kg/total_mass
        for _ in range(len(here)) if len(contacts)<len(here) else ():
            added=False
            for i,impulses in here.items():
                if i in contacts:continue
                for other,j in impulses.most_common():
                    b=self.idx.get(other)
                    if b in contacts and b in self._food_set and i!=b:
                        contacts[i]=contacts[b]
                        stack[i]=b
                        added=True
                        break
            if not added:break
        for i,owner in contacts.items():
            p=self.names[stack[i]] if i in stack else owner
            self.subloads[i,owner]+=here[i][p]
        self.latest=contacts
        self.latest_stack=stack
        w.bed=contacts.copy()
        w.contacts=contacts.copy()
        w.stack=stack
        if "mill" in self.hand:
            i=self.live_index["mill"]
            spin=abs(float(self.omega[i]@self.rot[i,:,2]))
            if spin>.025:self.turn+=spin*dt

    def after(self,dt):
        if not self.pending or not math.isclose(dt,self.dt):raise RuntimeError("Unexpected fetch")
        if self._poll646:
            headers,data=self._poll646()[:2]
            view=None
            if self._force646 is not None and self._view is not None and self._view.is_valid and not self.gone_butter:
                try:
                    buffers=self._force646.get_contact_data(dt=1.)
                    if buffers[4].sum()<len(buffers[0]):
                        view=(self._map646,*buffers)
                        self._reads646+=1
                except (RuntimeError,ValueError):
                    self._force646=None
            inputs=(headers,data,self._entries646,self._bindpair646,
                    self.host.hits if self._combined else None,self.host.touch if self._combined else None,
                    self.fast_vector,self._point_routes,self.pending,True)
            saved=self.host.hits.copy() if view is not None and self._combined else None
            try:
                block=self.reports.collect(*inputs,view,view is not None and (self._checks646>0 or self._verify646))
                if self._checks646:self._checks646-=1
            except ArithmeticError:
                if saved is not None:
                    self.host.hits.clear()
                    self.host.hits.update(saved)
                self._point_routes.clear()
                self._fallback646+=1
                block=self.reports.collect(*inputs,None,False)
            if block:self._points=np.frombuffer(block,np.float64).reshape(-1,12)
        self.pending=False
        if self.error:raise self.error
        w=self.w
        self.previous_p=self.previous[0]
        self.previous_v,self.previous_w=self.velocity,self.omega
        old_angles=self.wings
        self._observe(self._raw())
        self._measure_contacts()
        self._rot646={}
        self._cutting()
        self._web()
        delta=np.abs(old_angles-self.wings)
        if delta.max()>.0004:w.sound("foil",self.d.foil[0],float(delta.sum()))
        self.offsets.extend([self.parts]*(len(w.sounds)-len(self.offsets)))
        p,B=self.host.base_pose()
        m=p+B@np.asarray([.160,-.042,1.640])
        self.ears.append([m+.085*B[:,1],m-.085*B[:,1]])
        self.parts+=1

    def _material(self):
        d,w=self.d,self.w
        w.t+=1
        w.load.fill(0.)
        w.J.fill(0.)
        w.contacts=self.latest.copy()
        w.stack=self.latest_stack.copy()
        w.bed=w.contacts.copy()
        for i,owner in w.contacts.items():
            w.load[i]=self.subloads[i,owner]/.05
            w.J[i,2]=w.load[i]*.05
        w.inertia_mass=self.c.loading.effective(w,d.mass,d.food,d.beef)
        w.scales=self.c.loading.plates(w,d.food,.05)
        w.turn=self.turn
        w.tong=1.
        w.stems.advance(w,self.before_velocity,.05)
        # Dial 0..108 deg. The first 4 deg have no flow. Keep the selected
        # 1240 W cap and finite-capacity regulator. No timed changes of heat.
        w.power=21.+min(1.,(self.dial_deg-4.)/104.)*216. if self.dial_deg>4. else 0.
        native_v=w.v.copy()
        w.dosing()
        w.old_spoon=w.pos("spoon").copy()
        w.v[:]=native_v
        closure=w.closure
        w.heat()
        if w.closure!=closure:
            core=w.T[:,10].reshape(2,7).mean(axis=1)
            if self.closed_start is None:self.closed_start=core.copy()
            self.rise=float(min(core-self.closed_start))
            self.core_interval+=1
        # Keep the native mass current as liquid, fat and steam are exchanged.
        actual=self.c.loading.effective(w,d.mass,d.food,d.beef)
        for i,attr in self.actor_mass.items():
            if abs(actual[i]-self.last_mass[i])>1.e-7:
                attr.Set(float(max(1.e-7,actual[i])))
                self.last_mass[i]=actual[i]
                if self.names[i]=="butter" and actual[i]<=1.e-7:
                    P.CollisionAPI.Get(self.stage,_path("butter")+"/c").GetCollisionEnabledAttr().Set(False)
                    P.RigidBodyAPI.Get(self.stage,_path("butter")).GetRigidBodyEnabledAttr().Set(False)
                    self.gone_butter=True
        w.inertia_mass=actual
        self.loads={n:float(self.reactions[n]+w.scales[n]["pool_N"]+w.scales[n]["impact_Ns"]/.05)
                    for n in ("plate0","plate1")}
        if max(abs(x)for x in w.balance().values())>1.e-4:raise RuntimeError("Mass conservation failed")

    def finish_tick(self):
        if self.pending or self.parts!=3*self.substeps:raise RuntimeError("Incomplete control row")
        self._material()
        w,d=self.w,self.d
        self.offsets.extend([self.parts-1]*(len(w.sounds)-len(self.offsets)))
        for (kind,x,energy),at in zip(w.sounds,self.offsets):
            if kind=="foil":loc=w.pos("foil")[:3]
            elif kind in ("cut","tap"):loc=w.pos("knife")[:3]
            elif kind=="mill":loc=w.pos("mill")[:3]
            elif kind=="tear":loc=w.pos("E00")[:3]
            elif kind=="pour" and abs(x-d.pan[0])>.15:loc=w.pos("spoon")[:3]
            else:loc=w.pos("pan")[:3]
            self.sources.append((kind,np.array([x,*loc[1:]]),energy,at))
        if w.watts>0:self.sources.append(("gas",w.pos("pan")[:3],w.watts*.05,self.parts-1))
        self._source650(self.mixer,self.sources)
        self.tick=w.t
        self.parts=0

    def _source650(self,mixer,events):
        if getattr(self,'_pending650',None) is not None:raise RuntimeError('unfinished PCM')
        if not getattr(self.host,'_queue650',False):
            self.pcm=mixer.tick(events,np.asarray(self.ears))
            return
        ears=np.array(self.ears,copy=True)
        ears.flags.writeable=False
        frozen=[]
        for kind,point,energy,part in events:
            xyz=np.array(point,copy=True)
            xyz.flags.writeable=False
            frozen.append((kind,xyz,energy,part))
        # The mixer owns a private RNG and delay line, distinct from motor
        # synthesis. One existing worker runs motor then source, in order.
        self.pcm=None
        self._pending650=self.host._audio_pool.submit(mixer.tick,tuple(frozen),ears)

    def audio(self):
        if getattr(self,'_pending650',None) is not None:
            try:self.pcm=self._pending650.result()
            finally:self._pending650=None
        if self.pcm is None or self.pending or self.parts:raise RuntimeError("Missing simulated PCM")
        return self.pcm

    def close(self):
        print("646 contact checks",self._reads646,self._fallback646,flush=True)
        self._force646=None
        self._batch=self._view=None
        self.subscription=None
        _decode.cache_clear()

    def _thermometry(self):
        self.meat_paths={f"{ST}/{name}/{kind}_{m}":m for m,(name,kind,g) in enumerate(self.d.MODEL["info"])if kind=="chuck"}
        self.spatial_fields=frozenset(self.meat_paths)
        self.ambient={str(p.GetPath()):294.15 for p in self.stage.GetPrimAtPath("/World").GetChildren()
                      if not _robot(str(p.GetPath())) and str(p.GetPath())!=ST}
        # Project actual metric hit coordinates, independent of host intrinsics.
        # Reuse the selected closest-triangle and two-region thermal functions.
        cpp=self.c.root/"firsthit.cpp"
        cpp.write_text(_RAY_CPP)
        so=self.c.out/"firsthit.so"
        cmd=["g++","-O3","-std=c++17","-shared","-fPIC",str(cpp),"-o",str(so)]
        if sys.platform!="darwin":cmd.insert(1,"-fopenmp")
        subprocess.run(cmd,check=True)
        shared=ct.CDLL(str(so))
        self._raw_pin=shared.raw_pin
        self._raw_pin.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        self._raw_pin.restype=None
        self.project=shared.observe
        self.mixer.prepare(shared.mix_channel,shared.mix_fma)
        self.project.restype=None
        self.project.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]

    def _pin_kernel(self,lens,pins):
        # Zero strain alone does not imply a static pin: preserve all
        # 14 bending modes and every living membrane attachment. Check the
        # selected library's two multiply-add orders with private inputs.
        arguments=lens.args[0].ctypes.data,lens.args[1].ctypes.data
        def evaluate(mode,m,rows):
            start,stop=lens.args[0][m,:2]
            p=np.empty((int(stop-start),3),dtype=np.float32)
            self._raw_pin(mode,*arguments,rows.ctypes.data,m,p.ctypes.data)
            return p
        modes={0,1,2,3}
        rng=np.random.default_rng(625)
        ids=np.unique(list(pins.values()))
        samples=self.c.lens.reset()
        samples[ids,77:80]=self.d.box_middle[ids]
        for _ in range(3):
            samples[ids,20:54]=rng.normal(0.,.001,(len(ids),34))
            for m in pins:
                reference=lens.surface(m,samples,False)[0]
                for mode in tuple(modes):
                    if not np.array_equal(reference,evaluate(mode,m,samples)):modes.remove(mode)
                if not modes:
                    print("05C4 selected pin evaluator",flush=True)
                    return None
        mode=min(modes)
        print("05C4 zero-strain pin arithmetic",mode,flush=True)
        return lambda m,rows:evaluate(mode,m,rows)

    def _memoize_unwilted(self):
        # The selected pin deformation depends on gravity direction only
        # through the wilt multiplier. Before wilting, key explicitly on all
        # local shape inputs, including strain, rod modes, webs and bevel.
        # The parent pose still moves independently every exposure.
        lens=self.display.lens
        compute=lens.surface
        pins={m:i for m,(_,_,_,_,i,k,_) in enumerate(lens.args[0])if k==5}
        wings={m:i for m,(_,_,_,_,i,k,g) in enumerate(lens.args[0])if k==7 and g}
        raw_pin=self._pin_kernel(lens,pins)
        previous={}
        def geometry(i,state,with_colour=True):
            if not with_colour and i in wings:
                # Local foil: actual angle and the entire bevel state are
                # the only inputs in selected deform<false> for gated k=7.
                row=state[wings[i]]
                sig=(row[13].tobytes(),row[64:77].tobytes())
                pair=previous.get(i)
                if pair is None or pair[0]!=sig:previous[i]=sig,compute(i,state,False)[0]
                return previous[i][1],None
            j=pins.get(i)
            if j is None or with_colour or state[j,15]!=0.:
                return compute(i,state,with_colour)
            sig=state[j,15:80].tobytes()
            pair=previous.get(i)
            if pair is None or pair[0]!=sig:
                if raw_pin is None or state[j,64]!=0.:p,_=compute(i,state,False)
                else:p=raw_pin(i,state)
                previous[i]=sig,p
            return previous[i][1],None
        lens.surface=geometry

    def sync_display(self):
        self.field=self.w.visual()
        self.display.sync(self.w,self.field)
        # A single scalar is sufficient for closure. Render each wing at its
        # own measured angle while they are being manipulated independently.
        j=self.idx["foil"]
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            for m,points,side in self._wing_ports:
                self.field[j,13]=self.wings[side]
                p,_=self.display.lens.surface(m,self.field,False)
                # Display may just have written the common angle. Compare
                # against the actually authored value, not an old wing pose.
                if not np.array_equal(np.asarray(points.Get()),p):
                    points.Set(Vt.Vec3fArray.FromNumpy(p))
            self.field[j,13]=self.w.fold

    def surface(self):
        fields=self.ambient.copy()
        for i,n in enumerate(self.names):
            fields[ST+"/"+n]=273.15+float(self.field[i,12])
        for key in self.spatial_fields:
            fields[key]=fields[key.rsplit("/",1)[0]]
        fields[ST+"/spoon/CarriedFilm"]=273.15+float(self.w.spoon_C)
        for j,n in enumerate(("plate0","plate1")):
            fields[ST+"/"+n+"/Runoff"]=273.15+float(self.w.dressing.pool_C[j])
        return fields

    def surface_at(self,path,world_xyz):
        m=self.meat_paths[path]
        lens=self.display.lens
        i=lens.args[0][m,4]
        state=self.field
        coords=(np.asarray(world_xyz,float)-ORIGIN)@U
        xyz=np.ascontiguousarray((coords-state[i,:3])@state[i,3:12].reshape(3,3),float)
        out=np.empty((len(xyz),2),float)
        self.project(*(a.ctypes.data for a in [*lens.args[:3],state]),int(m),len(xyz),xyz.ctypes.data,out.ctypes.data)
        if not np.isfinite(out).all():raise ValueError("Invalid first-hit registration "+path)
        return out[:,0]

    def _ledger(self):
        d,w=self.d,self.w
        plates=("plate0","plate1")
        used=lambda i:w.contacts.get(i) in plates
        whole=sum(all(used(i)for i in d.groups[h]) for h in "AB")
        lots={"chuck steak":dict(unit="count",issued=2.,used=whole,remaining=2-whole)}
        for name in ("king_oyster","enoki","salted_butter","lettuce","tomato"):
            ids=[i for i in d.food if d.B[d.names[i]]["lot"]==name]
            issued=sum(float(d.mass[i])*1000 for i in ids)
            if name=="salted_butter":
                qty=issued-float(w.raw[d.index("butter")])
            else:
                qty=sum(float(d.mass[i])*1000 for i in ids if used(i)or (d.names[i]=="root" and "trim" in w.broken))
            lots[name.replace("_"," ")]=dict(unit="g",issued=issued,used=qty,remaining=issued-qty)
        for n,scale in (("oil",13.8),("sake",14.79),("soy_sauce",17.55),("salt",1.),("black_pepper",1.)):
            issue=w.issued[n]/scale
            left=w.stock[n]/scale
            lots[n.replace("_"," ")]=dict(unit="g" if scale==1. else "tbsp",issued=issue,used=issue-left,remaining=left)
        return lots

    def measure(self):
        if self.pending or self.parts:raise RuntimeError("Incomplete physical tick")
        w,d=self.w,self.d
        plates=("plate0","plate1")
        groups=(d.groups["A"],d.groups["B"])
        parts=[1+sum(d.names[i]in w.broken for i in g[1:])for g in groups]
        served=[]
        filled=0
        for p in plates:
            owners=[j for j,g in enumerate(groups) if all(w.contacts.get(i)==p for i in g)]
            if len(owners)==1:
                filled+=1
                if parts[owners[0]]==7:served.append("AB"[owners[0]])
        cut_work=sum(float(w.damage[k]) for k in w.broken if k[0]in "AB")
        face=w.hot.reshape(2,7,2)
        core=w.T[:,10].reshape(2,7).mean(axis=1)
        area=d.mass[d.beef,None]*1.e6/(1040*21*w.dz)
        browned=((w.brown>0)*area).reshape(2,7,2).sum(axis=1)
        oyster=all(k in w.broken for k in w.tissue.cuts if k[0]in "ck")
        separated={"trim","half","tear"}<=w.broken
        val=dict(raw_steaks=int(np.sum((core<40)&(face.max(axis=(1,2))==0))),
                 seared_steaks=int((face.max(axis=(1,2))>0).sum()),
                 sliced_steaks=parts.count(7),steak_a_slices=parts[0],steak_b_slices=parts[1],
                 sliced_king_oyster_g=float(sum(1000*d.mass[i]for i in d.fungi if d.names[i][0]=="K" and oyster)),
                 removed_enoki_roots_g=float(d.mass[self.idx["root"]]*1000 if "trim" in w.broken else 0.),
                 separated_enoki_g=float(sum(1000*d.mass[i]for i in d.fungi if d.names[i][0]=="E" and separated)),
                 seasoned_faces=int((w.season.reshape(2,7,2).sum(axis=1)>0).sum()),
                 min_sear_face_s=float(w.hot.min()),max_sear_face_s=float(w.hot.max()),
                 min_browned_area_mm2=float(browned.min()),turned_steaks=int((face.min(axis=(1,2))>0).sum()),
                 min_foil_rest_s=w.closure/20.,min_core_rise_K_after_heat_off=self.rise,
                 plates_with_one_steak=filled,oblique_cut_J=cut_work,
                 pan_residue_in_sauce_g=float(sum(a["chuck_steak"]for a in w.film)),
                 min_mushroom_sauce_g=float(min(a["king_oyster"]+a["enoki"]for a in w.film)),
                 plated_salad_g=float(sum(w.raw[self.idx[n]]for n in ("L0","L1","T0","T1") if w.contacts.get(self.idx[n])in plates)))
        active=[i for i in self.mobile if not (self.gone_butter and i==self.idx["butter"])]
        return dict(physical=dict(tick=self.tick,values=val,lots=self._ledger(),served_ids=served,
                min_support_N=min(self.loads.get(p,0.) for p in plates),
                assist_N=float(sum(self.hand.values())),max_speed_m_s=float(np.linalg.norm(w.v[active,:3],axis=1).max()),
                station_pose_m_rad=w.q[self.mobile].tolist(),body_ids=[self.names[i]for i in self.mobile],
                pan_C=float(w.pt),heat_W=float(w.watts),valve_deg=self.dial_deg,
                foil_angles_rad=self.wings.tolist(),closed_ticks=w.closure,core_C=core.tolist(),
                browning=w.brown.tolist(),hot_s=w.hot.tolist(),season_g=w.season.tolist(),
                support={d.names[i]:p for i,p in w.contacts.items()},direct_plate_N=self.loads.copy(),
                contact_N=dict(self.pairs),robot_N=dict(self.hand),cut_work=self.trace.copy(),
                cut_J=dict(w.damage),broken=sorted(w.broken),sauce_g=[dict(q)for q in w.film],
                skillet_g=dict(w.pool),pan_residue_g=dict(w.fond),knife_edge_m=w.pos("knife")[:3].tolist(),
                spoon_g=dict(w.spoon),spoon_C=float(w.spoon_C),balance_g=w.balance()))

_RAY_CPP=r"""
#include "register.cpp"
#include <unordered_map>
namespace {
// Partition face indices once, then refit all spatial bounds whenever a
// contraction or elastic bevel changes the actual tissue coordinates.
struct Region {
 double xl,yl,zl,xh,yh,zh;
 bool excludes(const double* x,double b)const {
  return x[0]<xl-b||x[0]>xh+b||x[1]<yl-b||x[1]>yh+b||x[2]<zl-b||x[2]>zh+b;
 }
 double distance2(const double* x)const {
  double dx=max(max(xl-x[0],x[0]-xh),0.);
  double dy=max(max(yl-x[1],x[1]-yh),0.);
  double dz=max(max(zl-x[2],x[2]-zh),0.);
  return dx*dx+dy*dy+dz*dz;
 }
 void include(const Region& o) {
  xl=min(xl,o.xl);yl=min(yl,o.yl);zl=min(zl,o.zl);
  xh=max(xh,o.xh);yh=max(yh,o.yh);zh=max(zh,o.zh);
 }
};
struct CurrentMesh {
 // Selected chuck deformation uses shrinkage and the complete elastic
 // bevel field only. Coordinates, radiance and temperatures are never cached
 // across changing deformation. Every world hit goes through query().
 const Src* source=nullptr;
 float shrink=0.f,bevel[13]{};
 bool reusable(Mesh a,const Src* src,const int* f,const float* s)const {
  return a.k==2&&source==src&&face==f&&a.first==first&&a.last-a.first==int(vertices.size())
    &&a.begin==start&&a.end==stop&&!memcmp(&shrink,s+15,sizeof(float))
    &&!memcmp(bevel,s+64,sizeof(bevel));
 }
 vector<V> vertices;
 vector<Region> tree,boxes;
 vector<int> order;
 const int* face=nullptr;
 int first=0,start=0,stop=0;
 MetricPoint point(int i)const {
  const auto& p=vertices[i-first];
  return {p.x,p.y,p.z};
 }
 const Region& bounds(int j)const{return boxes[j-start];}
 Region make_bounds(int j)const {
  auto p=point(face[j*3]), q=point(face[j*3+1]), r=point(face[j*3+2]);
  return {min({p.x,q.x,r.x}),min({p.y,q.y,r.y}),min({p.z,q.z,r.z}),
          max({p.x,q.x,r.x}),max({p.y,q.y,r.y}),max({p.z,q.z,r.z})};
 }
 static constexpr int leaf=8;
 void build(int node,int l,int r,bool init) {
  if(r-l<=leaf){
   tree[node]=bounds(order[l]);
   for(int j=l+1;j<r;++j)tree[node].include(bounds(order[j]));
   return;
  }
  const int mid=(l+r)/2;
  if(init){
   Region total=bounds(order[l]);
   for(int k=l+1;k<r;++k)total.include(bounds(order[k]));
   const double widths[]={total.xh-total.xl,total.yh-total.yl,total.zh-total.zl};
   int axis=max_element(widths,widths+3)-widths;
   auto coordinate=[&](int i){
    const V& p=vertices[face[i]-first];
    return axis==0?p.x:(axis==1?p.y:p.z);
   };
   auto center=[&](int j){return coordinate(j*3)+coordinate(j*3+1)+coordinate(j*3+2);};
   nth_element(order.begin()+l,order.begin()+mid,order.begin()+r,
               [&](int i,int j){return center(i)<center(j);});
  }
  build(2*node,l,mid,init);
  build(2*node+1,mid,r,init);
  tree[node]=tree[2*node];
  tree[node].include(tree[2*node+1]);
 }
 void update(Mesh a, const int* f, vector<V>& now){
  const bool init=face!=f||a.first!=first||start!=a.begin||stop!=a.end;
  if(!init&&vertices.size()==now.size()&&!memcmp(vertices.data(),now.data(),now.size()*sizeof(V)))return;
  first=a.first;start=a.begin;stop=a.end;face=f;
  vertices.swap(now);
  if(init){
   order.resize(stop-start);
   for(int i=0;i<stop-start;++i)order[i]=start+i;
   tree.resize(4*((stop-start+leaf-1)/leaf));
  }
  boxes.resize(stop-start);
  for(int i=start;i<stop;++i)boxes[i-start]=make_bounds(i);
  build(1,0,stop-start,init);
 }
 struct Candidate {int j;double b,c,err;};
 // The 10 nm guard increases broad-phase work only. All final acceptance
 // comparisons remain the selected closest_on_face tests in original order.
 void visit(int node,int l,int r,const double* x,double& guard,vector<Candidate>& near)const {
  if(tree[node].distance2(x)>guard*guard)return;
  if(r-l>leaf){
   int mid=(l+r)/2;
   int left=2*node,right=left+1;
   if(tree[left].distance2(x)<=tree[right].distance2(x)){
    visit(left,l,mid,x,guard,near);
    visit(right,mid,r,x,guard,near);
   }else{
    visit(right,mid,r,x,guard,near);
    visit(left,l,mid,x,guard,near);
   }
   return;
  }
  for(int k=l;k<r;++k){
   int j=order[k];
   if(bounds(j).excludes(x,guard))continue;
   int i0=face[j*3],i1=face[j*3+1],i2=face[j*3+2];
   auto p=point(i0),u=point(i1)-p,v=point(i2)-p;
   auto bb=u.dot(u),bc=u.dot(v),cc=v.dot(v),det=bb*cc-bc*bc;
   if(det<1.e-28)continue;
   double b,c;
   double err=closest_on_face(u,v,MetricPoint{x[0],x[1],x[2]}-p,bb,bc,cc,det,b,c);
   if(err>guard*guard)continue;
   double d=sqrt(err);
   if(d+2.e-8<guard)near.clear();
   guard=min(guard,d+1.e-8);
   near.push_back({j,b,c,err});
  }
 }
 void query(Src* src,float* s,const double* x,double* result,vector<Candidate>& near)const {
  near.clear();double guard=1.e20;
  visit(1,0,stop-start,x,guard,near);
  sort(near.begin(),near.end(),[](Candidate a,Candidate b){return a.j<b.j;});
  for(auto item:near){
   int j=item.j;
   double b=item.b,c=item.c,bound=result[1];
   if(bounds(j).excludes(x,bound)||item.err>bound*bound)continue;
   int i0=face[j*3],i1=face[j*3+1],i2=face[j*3+2];
   float layer=20*sat(src[i0].layer*(1-b-c)+src[i1].layer*b+src[i2].layer*c);
   float rim=sat(src[i0].rim*(1-b-c)+src[i1].rim*b+src[i2].rim*c);
   result[0]=273.15+tissue(s,layer,rim,20,80);
   result[1]=sqrt(item.err);
  }
 }
};
}
extern "C" void observe(Mesh* meshes,Src* src,int* f,float* state,int m,int n,double* hits,double* out) {
 auto a=meshes[m];
 float* s=state+122*a.id;
 static thread_local unordered_map<int,CurrentMesh> map;
 auto& geometry=map[m];
 if(a.end>a.begin&&!geometry.reusable(a,src,f,s)){
  vector<V> now(a.last-a.first);
  sample_points(meshes,src,state,m,now.data());
  geometry.update(a,f,now);
  geometry.source=src;geometry.shrink=s[15];
  memcpy(geometry.bevel,s+64,sizeof(geometry.bevel));
 }
 vector<CurrentMesh::Candidate> near;
 for(int k=0;k<n;++k){
  out[2*k]=NAN;out[2*k+1]=1.e20;
  if(a.end>a.begin)geometry.query(src,s,hits+3*k,out+2*k,near);
 }
}

// Specialization of sensor.cpp deform<false> for k=5, s[15]=s[64]=0.
// The strain terms (gravity sag, twist and wilt) vanish exactly. Retain
// pivot subtractions and additions even when mathematically redundant.
template<bool fused> static inline float weighted(float a,float b,float c){
 if constexpr(fused)return fmaf(a,b,c);
 volatile float prod=a*b;
 return prod+c;
}
template<bool web,bool rod>
static void pin_fields(Mesh a,const Src* src,float* s,V* out){
 for(int i=a.first;i<a.last;++i) {
  const Src &b=src[i];
  V p=b.v;
  if(b.layer!=0.f){
   float t=fabsf(b.layer);int j=b.layer>0?20:23;
   p.x=weighted<web>(s[j],t,p.x);
   p.y=weighted<web>(s[j+1],t,p.y);
   p.z=weighted<web>(s[j+2],t,p.z);
  }
  bool lower=s[77]<0;
  float span=p.x-(lower?-.054f:0.f);
  float xi=sat((span-(lower?.009f:0.f))/(lower?.045f:.086f));
  float mode=.5f*xi*xi*(3.f-xi);
  int k=26+2*int(b.rim);
  p.x=(p.x-s[77])+s[77];
  p.y=weighted<rod>(mode,s[k],s[78]+(p.y-s[78]));
  p.z=weighted<rod>(mode,s[k+1],s[79]+(p.z-s[79]));
  *out++=p;
 }
}
extern "C" void raw_pin(int mode,Mesh* meshes,Src* src,float* state,int m,V* p){
 Mesh a=meshes[m];float* s=state+122*a.id;
 switch(mode){
  case 0:pin_fields<false,false>(a,src,s,p);break;
  case 1:pin_fields<true,false>(a,src,s,p);break;
  case 2:pin_fields<false,true>(a,src,s,p);break;
  default:pin_fields<true,true>(a,src,s,p);
 }
}

// Two monotonic interpolations, with the same source-point motion,
// attenuation and sample placement as the NumPy reference. Keep each multiply
// separate from accumulation even with a compiler that defaults to FMA.
template<bool Fused> static inline double interp(double x,double xi,double xj,double yi,double yj) {
 if(x==xi)return yi;
 if(x==xj)return yj;
 if constexpr (Fused)return fma((yj-yi)/(xj-xi),x-xi,yi);
 volatile double d=((yj-yi)/(xj-xi))*(x-xi);
 return yi+d;
}
template<bool Fused> static int delay_line(double* out,const double* pulse,double amp,
                           int start,const double* knots,const double* radii,int n) {
 double receive[2400],volume[2400];
 int p=0;
 for(int i=0;i<2400;++i) {
  double t=i+start;
  while(p+1<n&&knots[p+1]<=t)++p;
  double r=p+1<n?interp<Fused>(t,knots[p],knots[p+1],radii[p*2],radii[2*p+2]):radii[p*2];
  if(!(r>=0.&&r<=12.))return 0;
  volatile double delay=r*(48000./343.);
  volatile double r2=r*r;
  receive[i]=t+delay;volume[i]=(amp*pulse[i])/sqrt(.16+r2);
  if(i>0&&!(receive[i]>receive[i-1]))return 0;
 }
 if(receive[0]<0.||receive[2399]>=7199.)return 0;
 p=0;
 for(int j=int(ceil(receive[0]));j<=int(receive[2399]);++j){
  while(p<2398 &&receive[p+1]<=j)++p;
  out[2*j]+=interp<Fused>(j,receive[p],receive[p+1],volume[p],volume[p+1]);
 }
 return 1;
}
extern "C" int mix_channel(double* q,const double* p,double a,int t,const double* k,const double* r,int n){
 return delay_line<false>(q,p,a,t,k,r,n);
}
extern "C" int mix_fma(double* q,const double* p,double a,int t,const double* k,const double* r,int n){
 return delay_line<true>(q,p,a,t,k,r,n);
}
"""

class Audio:
    # 05C4 material modes. Excitations carry measured energy, lost mass,
    # transferred mass or hinge travel. Gas is proportional to burner power.
    modes=dict(mill=(1740,3600,16),steam=(4800,13500,3),impact=(690,7000,81),
               foil=(6200,4400,54),tap=(2100,3100,95),foam=(3200,3500,27),
               cut=(970,5800,35),tear=(1350,14400,150),pour=(710,1900,24),
               rub=(640,3300,70),gas=(185,58,4))
    def __init__(self):
        self.rng=np.random.default_rng(504)
        self.tail=np.zeros((7200,2))
        self.samples=np.arange(2400.)
        self.t=self.samples/48000.
        self.envelopes={decay:np.exp(-self.t*decay)for _,_,decay in self.modes.values()}
        self.last=None
        self.kernel=None

    def prepare(self,*choices):
        for step in choices:
            if self._same_audio(step):
                self.kernel=step
                print("05C4 audio interpolation",step.__name__,flush=True)
                return
        print("05C4 using NumPy audio delay interpolation",flush=True)
    def _same_audio(self,step):
        step.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
        step.restype=ct.c_int
        # Compare the unquantized impulse history as well as PCM on this ABI.
        # Private RNGs here never consume samples from the episode generator.
        a=Audio();b=Audio();b.kernel=step
        rng=np.random.default_rng(625)
        for repeat in range(4):
            ears=np.cumsum(rng.normal(size=(9,2,3))*.003,axis=0)+[0.,-1.,1.6]
            events=[(kind,rng.uniform(-.5,.5,3),.0004+j*.00002,(j+repeat)%9)
                    for j,kind in enumerate(self.modes)]
            if not np.array_equal(a.tick(events,ears),b.tick(events,ears)) or not np.array_equal(a.tail,b.tail):
                return False
        return True

    def tick(self,events,ears):
        if ears.ndim!=3 or ears.shape[1:]!=(2,3):raise RuntimeError("Missing ear path")
        if self.last is None:self.last=ears[0]
        path=np.concatenate(([self.last],ears))
        self.last=ears[-1].copy()
        buckets={}
        for k,x,e,part in events:
            if e<=1.e-10:continue
            t=0 if k in ("steam","foam","gas")else int(round(2400*part/len(ears)))
            ident=(k,t,*np.floor(np.asarray(x)*10).astype(int))
            if ident not in buckets:buckets[ident]=[0.,np.zeros(3)]
            buckets[ident][0]+=e
            buckets[ident][1]+=e*np.asarray(x)
        knots=np.linspace(0.,2400.,len(path))
        offsets={}
        for (k,start,*_), (E,total) in buckets.items():
            point=ORIGIN+U@(total/E)
            hz,gain,decay=self.modes[k]
            t=self.t
            noise=self.rng.standard_normal(len(t))
            amp=gain*math.sqrt(min(E,62. if k=="gas"else 1.6))/32767.
            if k in ("impact","tap"):
                hz*=1+.08*math.tanh(8*E)
                pulse=(np.sin(t*hz*2*np.pi)+.48*np.sin(t*hz*np.pi*3.31)+.2*noise)*self.envelopes[decay]
            elif k in ("gas","steam","foam"):
                pulse=.56*np.diff(noise,prepend=noise[0])+.25*noise
                if k=="gas":pulse=np.convolve(noise,np.ones(9)/9,mode="same")
            else:
                pulse=np.diff(noise,prepend=noise[0])*.56*self.envelopes[decay]
                if k in ("cut","mill","pour"):pulse+=.18*np.sin(t*hz*2*np.pi)*self.envelopes[decay]
            radii=np.linalg.norm(path-point,axis=2)
            if start not in offsets:offsets[start]=start+self.samples
            times=offsets[start]
            for ch in (0,1):
                if (self.kernel is not None and pulse.dtype==np.float64 and radii.dtype==np.float64 and
                   pulse.flags.c_contiguous and radii.flags.c_contiguous and
                   self.kernel(self.tail.ctypes.data+ch*8,pulse.ctypes.data,amp,start,
                               knots.ctypes.data,radii.ctypes.data+ch*8,len(knots))):
                    continue
                radius=np.interp(times,knots,radii[:,ch])
                if radius.max()>12:raise RuntimeError("Outside the kitchen audio delay line")
                receive=times+radius*(48000./343.)
                i0=int(receive[0])
                i1=int(receive[-1])+2
                self.tail[i0:i1,ch]+=np.interp(np.arange(i0,i1),receive,amp*pulse/np.sqrt(.16+radius**2),left=0.,right=0.)
        result=np.rint(np.tanh(self.tail[:2400])*32767).astype("<i2")
        self.tail[:-2400]=self.tail[2400:]
        self.tail[-2400:]=0.
        return result
