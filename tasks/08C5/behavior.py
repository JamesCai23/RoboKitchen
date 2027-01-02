"""08C5 robot workcell. Native rigid actors, selected thigh and pan models."""
from __future__ import annotations
import builtins
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
import numpy as np
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf
from scipy.spatial.transform import Rotation

DIAL="/World/RightGas"
FOOD=("Left","Right")
PLATE="/World/YellowPlate"
BOARD="/World/BreadBoard"
HOB="/World/Saute"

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

def _draw_cups(p,rots,fill,carriers,rho):
    # Only the cup display is batched. The unchanged Fill.draw still owns
    # visibility, the meniscus, dry-cell burial and the final USD point data.
    jobs=[]
    for key,g in p.k.stock_geometry.items():
        rot=rots[carriers[key]]
        vol=(p.source[key]+p.cup[key])/rho[key]
        signature=None if vol<1e-10 else (rot[2].tobytes(),vol)
        if fill.drawn.get(g,False)!=signature:
            jobs.append((g,rot,vol,signature))
    live=[(r[2],v) for _,r,v,key in jobs if key is not None]
    if len(live)<2:
        for g,rot,vol,_ in jobs:fill.draw(g,rot,vol)
        return
    # Same 17 bisections in float64, summing the same contiguous quadrature
    # row for each cup. Preserve the single-cup matvec and last-level cache.
    z0=np.stack([fill.xy@n[:2] for n,_ in live])
    nz=np.array([max(.075,n[2]) for n,_ in live])[:,None]
    vol=np.array([v for _,v in live])
    lo=(z0+fill.bot*nz).min(axis=1)
    hi=z0.max(axis=1)+fill.zmax*nz[:,0]
    ceiling=fill.zmax-fill.bot
    scratch=np.empty_like(z0)
    for _ in range(17):
        mid=.5*(hi+lo)
        np.subtract(mid[:,None],z0,out=scratch)
        scratch/=nz
        scratch-=fill.bot
        np.clip(scratch,0,ceiling,out=scratch)
        scratch*=fill.area
        high=scratch.sum(axis=1)>vol
        hi,lo=np.where(high,mid,hi),np.where(high,lo,mid)
    levels=iter(hi)
    for g,rot,volume,key in jobs:
        if key is not None:fill.last_level=(key,next(levels))
        fill.draw(g,rot,volume)

def _compile(host,native):
    src=Path(host.payload).resolve()
    out=Path(tempfile.mkdtemp(prefix="chicken_",dir=host.root))
    lib=out/"columns.so"
    subprocess.run(["g++","-O3","-std=c++17","-fno-fast-math","-ffp-contract=off","-shared","-fPIC",
                    str(src/"project.cpp"),"-o",str(lib)],check=True)
    files="stations thermal tissue vessel blot finish pool_surface geometry project sauce pod kitchen blade pan".split()
    loaded={}
    def private(name,globals=None,locals=None,fromlist=(),level=0):
        if not level and name in files:return load(name)
        return builtins.__import__(name,globals,locals,fromlist,level)
    def load(name):
        if name in loaded:return loaded[name]
        m=loaded[name]=ModuleType("thigh596."+name)
        f=src/"task"/(name+".py")
        m.__file__=str(f)
        m.__dict__["__builtins__"]=dict(vars(builtins),__import__=private)
        code=f.read_text().replace("os.environ['CHART_LIB']",repr(str(lib)))
        if name=="kitchen":
            # Use only the scene already attached by the host.
            code=code[:code.index("        scene=P.Scene.Define")]+code[code.index("    def add("):]
            # Same two steel leaves and pads, on opposite sides of a real
            # unmotorised pivot. Divide the original 90 g between them.
            code=code.replace("self.jaws=[]","self.jaws=[];moving=self.add('TongLeaf',home,.045,self.inertia['Tongs']*.5);self.mass['Tongs']=.045;fixed=path")
            code=code.replace("leaf=tube(stage,path+'/Leaf'","path=moving if s<0 else fixed;leaf=tube(stage,path+'/Leaf'")
            if not native:
                code=code.replace("UsdLux,PhysxSchema","UsdLux")
                code=code.replace("if child.HasAPI(P.CollisionAPI):PhysxSchema.PhysxCollisionAPI.Apply(child).CreateRestOffsetAttr(0.)","pass")
        if name=="geometry" and not native:
            code="\n".join(line for line in code.splitlines() if not any(x in line for x in
                ("from pxr import PhysxSchema", "a=X.Physx","a.CreateContactOffsetAttr")))
        if name=="blade":
            code=code[:code.index("    def goal(")]+code[code.index("    def apply("):]
            # Score and seam contact are simultaneous physical tests. A score
            # probe is eligible only away from the central halving seam.
            code=code.replace("if m.op=='score':","if load>0 and not m.fractured:")
            code=code.replace("np.minimum(.6*depth,.008)","np.where(abs(t.xy[:,:,0]+t.side*CENTER)>.009,np.minimum(.6*depth,.008),0.)")
            code=code.replace("if m.op=='halve' and not m.fractured:","if not m.fractured:")
            code=code.replace("if m.op=='halve':self.work+=work","self.last_work=work")
            code=code.replace("if m.op!='halve' or m.fractured:return","if m.fractured:return")
            code=code.replace("m.seam=np.maximum(m.seam,damage*contact)","if np.any(contact):self.work+=work\n        m.seam=np.maximum(m.seam,damage*contact)")
            code=code.replace("axis/=np.linalg.norm(axis)","axis/=max(1.e-10,np.linalg.norm(axis))")
            # The exact depth kernel is zero whenever the enclosing sphere
            # cannot intersect its 5.4 mm blade strip. The low-vertex board
            # reaction and the seam sampling remain active in every case.
            i=code.index("            xyz=local@")
            j=code.index("            if load>0",i)
            test="""            if abs(float((m.pos[n][:2]-o[:2])@lateral))>self.extents646[idx]+.005400001:
                depth=self.depth
                depth.fill(0.)
                load=0.
            else:
"""
            code=code[:i]+test+"".join("    "+ln for ln in code[i:j].splitlines(keepends=True))+code[j:]
        if name=="sauce":
            # Count only positive sensible heat actually received by parsley
            # parcels via the selected tracer exchange law (3400 J/kg/K).
            code=code.replace("self.heat_J=0.", "self.heat_J=0.;self.parsley_J=0.")
            code=code.replace("heat+=mass*(3960", "if key=='parsley':self.parsley_J+=mass*3400.*max(0.,a[4]-T)\n                heat+=mass*(3960")
        if name=="pan":
            m._draw_cups=_draw_cups
            code=code.replace("for key,g in self.k.stock_geometry.items():\n            DOSE_CUP.draw(g,rots[CARRIERS[key]],(self.source[key]+self.cup[key])/RHO[key])",
                              "_draw_cups(self,rots,DOSE_CUP,CARRIERS,RHO)")
            code=code.replace("self.flowrate+=m/dt","self.source_audio.append(('pour',origin,m,0));self.flowrate+=m/dt")
            code=code.replace("self.impact+=m*np.linalg.norm(v)","self.source_audio.append(('impact',p.copy(),.5*m*float(v@v),0));self.impact+=m*np.linalg.norm(v)")
            # All sources are available concurrently, including the scoop.
            code=code.replace("if self.flow and self.flow[0]!='sauce':self.discharge(*self.flow,dt,pos,rots,vel)",
                "for key,tool in self.outlets:self.discharge(key,tool,dt,pos,rots,vel)")
            code=code.replace("if op=='wipe':","if np.linalg.norm(pos['Paper']-panpos)<.21:")
        if (name=="blade" and "m.op" in code) or (name=="pan" and "self.flow and self.flow[0]" in code):
            raise RuntimeError("Selected source incompatible with unphased contacts "+name)
        exec(compile(code,str(f),"exec"),vars(m))
        return m
    for k in files:load(k)
    return SimpleNamespace(**loaded)

def _actor(n):
    return {"Saute":HOB,"RightGas":DIAL}.get(n,"/World/T_"+n)

@lru_cache(maxsize=4096)
def _decode(x):
    from pxr import PhysicsSchemaTools
    return str(PhysicsSchemaTools.intToSdfPath(x)) if x else ""

def _shape(s,path,c,half,material,native):
    g=G.Cube.Define(s,path)
    g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float,c)))
    g.AddScaleOp().Set(Gf.Vec3f(*map(float,np.asarray(half)*2.)))
    g.MakeInvisible()
    P.CollisionAPI.Apply(g.GetPrim())
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material,materialPurpose="physics")
    if native:
        from pxr import PhysxSchema as X
        api=X.PhysxCollisionAPI.Apply(g.GetPrim())
        api.CreateContactOffsetAttr(.00055)
        api.CreateRestOffsetAttr(0.)
    return g

# One opaque matte print per original cup. The band uses only existing
# outward shell faces and is stationary in the cup's material coordinates.
_CONTENTS=(("salt","SALT"),("pepper","PEPPER"),("flour","FLOUR"),
           ("oil","OIL"),("butter","BUTTER"),("lemon","LEMON"),("parsley","PARSLEY"))

# Each central tick is an index on the original 96-facet lathe at reset.
# These indices stay fixed to the carrier even as the robot or camera moves.
_SECTOR=dict(salt=82,pepper=81,flour=80,oil=80,butter=79,lemon=78,parsley=77)

def _print_cups(stage,code):
    from pxr import Sdf,Vt
    mat=code.geometry.material(stage,"PantryPaper",(.92,.87,.74),.76)
    base=str(mat.GetPath())
    st=S.Shader.Define(stage,base+"/UV")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname",Sdf.ValueTypeNames.String).Set("st")
    st.CreateOutput("result",Sdf.ValueTypeNames.Float2)
    ink=S.Shader.Define(stage,base+"/Print")
    ink.CreateIdAttr("UsdUVTexture")
    # The baked 8-cell atlas is the original high-resolution print. No
    # runtime font substitution or per-step file creation.
    atlas=Path(__file__).resolve().with_name("ingredients.png")
    if not atlas.is_file():raise FileNotFoundError(atlas)
    ink.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(atlas)))
    ink.CreateInput("wrapS",Sdf.ValueTypeNames.Token).Set("clamp")
    ink.CreateInput("wrapT",Sdf.ValueTypeNames.Token).Set("clamp")
    ink.CreateOutput("rgb",Sdf.ValueTypeNames.Float3)
    ink.CreateInput("sourceColorSpace",Sdf.ValueTypeNames.Token).Set("sRGB")
    ink.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),"result")
    S.Shader.Get(stage,base+"/Surface").GetInput("diffuseColor").ConnectToSource(ink.ConnectableAPI(),"rgb")
    # vessel.make_bowl joins 23 rings to the reversed outer wall. Its last
    # three outer intervals at the rim cover z=1.4..25.5 mm. Higher st.s
    # follows increasing azimuth and st.t increases up the actual wall.
    n,m=code.vessel.CUP.shape[:2]
    if (n,m)!=(23,96):raise ValueError("Unexpected stock cup profile")
    # Spread the letters slightly toward the ends to compensate for
    # curvature, without changing any vertex or the opening of a vessel.
    offset=np.arange(-15,16)
    angle=offset*(2*np.pi/m)
    width=.5+.5*(.2*offset/15.+.8*np.sin(angle)/np.sin(angle[-1]))
    if set(_SECTOR)!=set(code.stations.CARRIERS):raise ValueError("Stock names changed")
    for i,(key,_) in enumerate(_CONTENTS):
        name=code.stations.CARRIERS[key]
        mesh=G.Mesh.Get(stage,_actor(name)+"/Vessel")
        api=S.MaterialBindingAPI.Apply(mesh.GetPrim())
        if api.GetMaterialBindSubsets():raise ValueError("Unexpected preprinted vessel")
        pts=np.asarray(mesh.GetPointsAttr().Get(),float).reshape(2*n,m,3)
        uv=np.zeros((2*n,m,2),np.float32)
        z=pts[n:n+4,0,2]
        cols=(_SECTOR[key]+offset)%m
        indices=(np.arange(n,n+3)[:,None]*m+cols[:-1]).ravel()
        uv[n:n+4,cols,0]=(i+width)/8
        uv[n:n+4,cols,1]=((z-z[-1])/(z[0]-z[-1]))[:,None]
        pv=G.PrimvarsAPI(mesh).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1,2)))
        band=api.CreateMaterialBindSubset("PrintedPaper",indices.tolist(),G.Tokens.face)
        S.MaterialBindingAPI.Apply(band.GetPrim()).Bind(mat)


class Adapter:
    substeps=4

    def __init__(self,host):
        self.host=host
        self.stage=host.stage
        self.dt=.05/(3*self.substeps)
        self.tick=0
        self.total=0
        self.parts=0
        self.subscription=None
        self._merged=False
        self._headers={}
        self.batch=self.view=None
        self.pending=False
        self.changes=False
        self.pcm=None
        self.half_seam=None
        self.fractured=False
        self.tool_load=self.contact_work=self.t=0.
        self.seam=np.zeros(23)
        self.piercings=[]
        self.retracted=True
        self.last_tip_z=None
        self.last_clear=None
        self.first=[None,None]
        self.turned=[False,False]
        self.dial=0.
        self.audio_bank=Sound()
        self._reset()

    def install(self):
        self._build(True)

    def _build(self,native):
        s=self.stage
        if G.GetStageMetersPerUnit(s)!=1 or G.GetStageUpAxis(s)!="Z":raise RuntimeError("Required Z-up metre room")
        self.c=c=_compile(self.host,native)
        self.refs=Path(self.host.payload).resolve().parents[2]/"references"
        with Usd.EditContext(s,s.GetSessionLayer()):
            self.k=k=c.kitchen.Kitchen(s,self.refs)
            self.process=c.pan.PanProcess(k)
            self.names=[*k.home,"RightGas"]
            self._paths=tuple(map(_actor,self.names))
            self.ix={n:i for i,n in enumerate(self.names)}
            self.sides=frozenset(k.bean_names+k.tomato_names)
            self.mass=k.mass.copy()
            self.blade=c.blade.Blade(k)
            self.blade.extents646=[float(np.linalg.norm(a.reshape(-1,3),axis=1).max())
                                  for a,_ in self.blade.raw]
            self._objects(native)
            _print_cups(s,c)
            self._fields()
        self.pos={n:v.copy()for n,v in k.home.items()}
        self.R={n:np.eye(3)for n in k.home}
        self.vel={n:np.zeros(6)for n in k.home}
        self.sync_display()

    def _objects(self,native):
        s,k=self.stage,self.k
        material=S.Material.Define(s,"/World/GripRubber")
        pm=P.MaterialAPI.Apply(material.GetPrim())
        pm.CreateStaticFrictionAttr(.84)
        pm.CreateDynamicFrictionAttr(.56)
        pm.CreateRestitutionAttr(.01)
        for n in self.names:
            prim=s.GetPrimAtPath(_actor(n))
            body=P.RigidBodyAPI(prim)
            if not body or body.GetKinematicEnabledAttr().Get() or not body.GetRigidBodyEnabledAttr().Get():
                raise RuntimeError("Frozen or missing body "+n)
            if native:
                from pxr import PhysxSchema as X
                X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                api=X.PhysxRigidBodyAPI.Apply(prim)
                api.CreateSleepThresholdAttr(0.)
                api.CreateSolverPositionIterationCountAttr(20)
                api.CreateSolverVelocityIterationCountAttr(6)
                api.CreateMaxDepenetrationVelocityAttr(.25)
            if n in k.home:
                # Retain the given masses and collision envelopes of all food.
                P.MassAPI.Apply(prim).CreateMassAttr(float(k.mass[n]))
        joint=P.RevoluteJoint.Get(s,DIAL+"/actuator")
        if not joint or not joint.GetJointEnabledAttr().Get() or joint.GetAxisAttr().Get()!="Y":
            raise RuntimeError("RightGas must be free")
        # One intact raw thigh. Release only after both measured bevel coverage
        # and irreversible contact work meet the selected material thresholds.
        j=P.FixedJoint.Define(s,"/World/IntactThigh")
        j.CreateBody0Rel().SetTargets([_actor("Left")])
        j.CreateBody1Rel().SetTargets([_actor("Right")])
        j.CreateLocalPos0Attr((self.c.tissue.CENTER,0.,0.))
        j.CreateLocalPos1Attr((-self.c.tissue.CENTER,0.,0.))
        self.half_seam=j.CreateJointEnabledAttr(True)
        # Real hand pickup needs contactable handles and independent supports.
        # The sharpened edges/tines have the selected compliant tissue laws.
        def box(n,part,c,h):
            return _shape(s,_actor(n)+"/"+part,c,h,material,native)
        box("Knife","Grip",[0,-.151,.038],[.009,.047,.011])
        box("Fork","Grip",[0,.068,.048],[.005,.039,.005])
        box("Tongs","Grip",[0,.025,.128],[.007,.011,.006])
        box("Spoon","Grip",[0,.132,.112],[.006,.041,.007])
        box("Spoon","Sole",[0.,0.,.002],[.023,.025,.0017])
        box("Paper","Backing",[0,0,.006],[.020,.016,.004])
        for sign,n in ((-1.,"TongLeaf"),(1.,"Tongs")):
            box(n,"PadCollider",[0,sign*.060,.004],[.010,.004,.007])
            for j,(z,y) in enumerate(((.020,.061),(.045,.063),(.066,.059),(.086,.052))):
                box(n,"LeafContact"+str(j),[0.,sign*y,z],[.005,.005,.012])
            m=P.MassAPI(s.GetPrimAtPath(_actor(n)))
            m.CreateCenterOfMassAttr((0.,sign*.045,.059))
            m.CreateDiagonalInertiaAttr((.000107,.000082,.000041))
        pivot=P.RevoluteJoint.Define(s,"/World/TongPivot")
        pivot.CreateBody0Rel().SetTargets([_actor("Tongs")])
        pivot.CreateBody1Rel().SetTargets([_actor("TongLeaf")])
        pivot.CreateLocalPos0Attr((0.,.025,.131))
        pivot.CreateLocalPos1Attr((0.,.025,.131))
        pivot.CreateAxisAttr("X")
        pivot.CreateLowerLimitAttr(-8.)
        pivot.CreateUpperLimitAttr(39.)
        pivot.CreateCollisionEnabledAttr(False)
        self.pivot=pivot
        for n,part in (("TongLeaf","Leaf0"),("TongLeaf","Pad0"),("Tongs","Leaf1"),("Tongs","Pad1")):
            if not s.GetPrimAtPath(_actor(n)+"/"+part):
                raise RuntimeError("Missing tong geometry "+part)
        rail=s.GetPrimAtPath("/World/StockRail")
        P.CollisionAPI.Apply(rail)
        for key,n in self.c.stations.CARRIERS.items():
            z=G.Cylinder.Define(s,_actor(n)+"/ChargeHull")
            z.CreateRadiusAttr(.022)
            z.CreateHeightAttr(.023)
            z.AddTranslateOp().Set((0.,0.,.011))
            z.MakeInvisible()
            P.CollisionAPI.Apply(z.GetPrim())
            S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(material,materialPurpose="physics")
        # An unactuated parking shelf takes the weight previously carried by
        # the scripted holders. The stock and tools remain free to leave it.
        g=self.c.geometry.box(s,"/World/UtensilBed",self.c.stations.PREP+[-.10,.215,.106],
                             [.271,.091,.005],k.m["rack"])
        self.c.geometry.collider(g)
        # Replace the intersecting narrow cradle with the broad, released bed.
        P.CollisionAPI(s.GetPrimAtPath("/World/UtensilRail")).CreateCollisionEnabledAttr(False)
        s.GetPrimAtPath("/World/UtensilRail").SetActive(False)
        for sign in (-1,1):
            foot=self.c.geometry.box(s,"/World/RestLeg"+str(int(sign>0)),self.c.stations.PREP+[-.10+sign*.25,.228,.044],
                         [.008,.057,.057],k.m["rack"])
            self.c.geometry.collider(foot)
        for n in ("Knife","Fork"):
            # The rest can strike a table or the pan. Its interaction with the
            # two tissue actors is already resolved by the compliant edge/tips.
            rest=box(n,"Rest",[0.,0.,.003],[.003,.022,.003])
            P.FilteredPairsAPI.Apply(rest.GetPrim()).CreateFilteredPairsRel().SetTargets(
                [_actor(key)+"/contact_envelope" for key in FOOD])
        self.masses={n:P.MassAPI(s.GetPrimAtPath(_actor(n))).GetMassAttr() for n in k.home}
        self.inertias={n:P.MassAPI(s.GetPrimAtPath(_actor(n))).GetDiagonalInertiaAttr() for n in k.home}

    def _reset(self):
        self.support=np.zeros((2,3,3))
        self.side_N=Counter()
        self.side_chains=Counter()
        self.hands=Counter()
        self.pairs=Counter()
        self.ears=[]
        self.sound_sources=[]
        self.slip_work=0.
        self.blade_work=0.
        self.tool_reaction=0.
        self.fork_cap=0.

    def _connect_view(self):
        # A read-only view of this host's attached stage, in task order.
        # Validate the reset and every fetch in the first control interval.
        try:
            import omni.physics.tensors as api
            view=api.create_simulation_view("numpy",stage_id=self.host.sid)
            batch=view.create_rigid_body_view(list(self._paths))
            found=batch.prim_paths
            lookup={path:i for i,path in enumerate(found)}
            if len(found)!=len(lookup) or len(found)!=len(self._paths):
                raise ValueError("rigid membership")
            self._order=np.asarray([lookup[p] for p in self._paths],np.intp)
            self._checks=1+3*self.substeps
            self.batch,self.view=batch,view
        except Exception as exc:
            print("08C5 direct pose API",str(exc),flush=True)

    def _direct(self):
        # All 31 native actors are read on every substep, in install order.
        read=self.host.eng.get_rigidbody_transformation
        readings=[]
        for path in self._paths:
            a=read(path)
            if not a or not a.get("ret_val"):raise ValueError("Missing transform "+path)
            p,q=a["position"],a["rotation"]
            readings.append((p[0],p[1],p[2],q[0],q[1],q[2],q[3]))
        x=np.asarray(readings,float)
        if not np.isfinite(x).all():raise ValueError("Invalid native read")
        return x

    def _raw(self):
        x=None
        if self.batch is not None:
            try:
                if not self.view.is_valid:raise RuntimeError("invalid rigid view")
                # Advanced indexing copies before the next fetch overwrites the buffer.
                x=np.asarray(self.batch.get_transforms()[self._order],float)
                if x.shape!=(len(self._paths),7) or not np.isfinite(x).all():
                    raise ValueError("invalid rigid readback")
                if self._checks:
                    if not np.array_equal(x,self._direct()):raise RuntimeError("pose crosscheck failed")
                    self._checks-=1
                    if not self._checks:print("08C5 validated rigid view",len(x),flush=True)
            except Exception as exc:
                print("08C5 direct pose fallback",str(exc),flush=True)
                self.batch=self.view=x=None
        if x is None:x=self._direct()
        return x[:,:3],Rotation.from_quat(x[:,3:]).as_matrix()

    def _observe(self,x,initial=False):
        p,R=x
        if initial:self.previous=x
        v=(p-self.previous[0])/self.dt
        # Convert the relative body rotations and the absolute dial rotation
        # together. Retain SciPy's rotvec convention.
        batch=np.empty((len(R)+1,3,3))
        batch[:-1]=R@self.previous[1].transpose(0,2,1)
        batch[-1]=R[self.ix["RightGas"]]
        vectors=_joint_vectors(batch)
        omega=vectors[:-1]/self.dt
        self.previous=x
        self.pos=dict(zip(self.names,p))
        self.R=dict(zip(self.names,R))
        self._centres=np.empty((len(p)+1,3))
        self._centres[:-1]=p
        self._centres[-1]=0.
        self._speeds=np.empty((len(v)+1,6))
        self._speeds[:-1,:3]=v
        self._speeds[:-1,3:]=omega
        self._speeds[-1]=0.
        self.vel=dict(zip(self.names,self._speeds[:-1]))
        self.dial=math.degrees(vectors[-1,1])

    def start(self):
        if self.subscription is not None:raise RuntimeError("Duplicate subscription")
        if hasattr(self.host,"sid"):self._connect_view()
        self._observe(self._raw(),True)
        self._project646=_build646(self.host.root)
        _bind646(self)
        self._force646=None
        self._checks646=0
        self._fallback646=0
        self._reads646=0
        if self.reports and self.view is not None:
            from pxr import PhysicsSchemaTools as TT
            import os
            sites=list(self._paths)
            fixtures=["/World/Fitted/Proxy_020","/World/Fitted/Proxy_029","/World/BreadBoard",
                 "/World/StockRail","/World/UtensilBed"]+["/World/Cooker/Proxy_"+str(i) for i in range(117,132,2)]
            try:
                tv=self.view.create_rigid_contact_view(sites,[fixtures]*len(sites),8192)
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
        if self.subscription is None:raise RuntimeError("Missing PhysX contacts")
        # ArmKitchen has an identical second walk of all contact reports.
        # Fold it into ours only for the independent arm when the host has
        # no separate food or sound processing. Otherwise keep both.
        arm=getattr(type(self.host),"_contacts",None)
        if (getattr(arm,"__qualname__","")=="ArmKitchen._contacts"
                and self.host.independent and self.host.food is None
                and self.host.microphone is None and self.host.subscription is not None):
            self._merged=True
            self.host.subscription=None

        # These seven quantities are already present in their own physical
        # vessels. The original rest-height and attitude test must pass.
        for key in self.c.stations.CARRIERS:self.process.load(key,self)

    def _key(self,p):
        if p.startswith("/World/robot_"):return "robot"
        if p.startswith("/World/T_"):return p[9:].split("/")[0]
        if p.startswith("/World/"):return p[7:].split("/")[0]
        return "static"

    def _labels(self,key):
        # Only path labels are constant. The offsets, every point, normals
        # and impulses are read again on every fetch.
        a,b=(self._key(_decode(actor) or _decode(collider))
             for actor,collider in ((key[0],key[2]),(key[1],key[3])))
        if a=="static" or a=="":a=self._key(_decode(key[2]))
        if b=="static" or b=="":b=self._key(_decode(key[3]))
        select=a in self.ix or b in self.ix
        pair=None
        touch=()
        if self._merged:
            paths=self.host.actor_paths
            for handle in key[:2]:
                if handle not in paths:
                    from pxr import PhysicsSchemaTools
                    paths[handle]=str(PhysicsSchemaTools.intToSdfPath(handle))
            x,y=paths[key[0]],paths[key[1]]
            if x!=y:pair=tuple(sorted((x.rpartition("/")[2],y.rpartition("/")[2])))
            if "/World/fridge" in (x,y):
                touch=tuple(p.rpartition("/")[2] for p in (x,y) if p.startswith("/World/robot_"))
        self._headers[key]=labels=(a,b,select,pair,touch,self.ix.get(a,-1),self.ix.get(b,-1),self._roles(a,b))
        return labels

    def _bindpair646(self,i,j,u,v):
        key=i,j,u,v
        labels=self._labels(key)
        a,b,select,pair,touch,ia,ib,_=labels
        self._entries646[key]=(pair,touch[0] if touch else None,labels if select else None,ia,ib)

    def _receive(self,headers,data):
        if not (self.pending or self._merged):return
        try:
            if self._merged:hits=self.host.hits
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                key=h.actor0,h.actor1,h.collider0,h.collider1
                labels=self._headers.get(key)
                if labels is None:labels=self._labels(key)
                a,b,select,pair,touch,ia,ib,_=labels
                if touch:self.host.touch.update(touch)
                selected=select and self.pending
                if pair is None and not selected:continue
                if pair is not None:old,pos=hits.get(pair,(0.,None))
                first=h.contact_data_offset
                for i in range(first,first+count):
                    q=data[i]
                    j=q.impulse
                    x,y,z=j.x,j.y,j.z
                    if pair is not None:
                        impulse=math.sqrt(x*x+y*y+z*z)
                        replace=impulse>old or pos is None
                        old+=impulse
                    # An exactly zero vector cannot pass the projected-pulse
                    # threshold. Retain even zero-impulse hits for the arm.
                    live=selected and (x or y or z)
                    if live or (pair is not None and replace):
                        p=q.position
                        p0,p1,p2=p.x,p.y,p.z
                        if pair is not None and replace:pos=(p0,p1,p2)
                    if live:
                        n=q.normal
                        self._live646.append((p0,p1,p2,n.x,n.y,n.z,x,y,z,0.,ia,ib))
                        self._roles646.append(labels)
                if pair is not None:hits[pair]=(old,pos)
        except Exception as e:
            self.error=e

    @lru_cache(maxsize=4096)
    def _roles(self,a,b):
        pair="/".join(sorted((a,b)))
        hand=a if b=="robot" else b if a=="robot" else None
        support=None
        beds=("BreadBoard","Saute","YellowPlate")
        for target,other,sign in ((a,b,1.),(b,a,-1.)):
            if target in FOOD and other in beds:
                support=(FOOD.index(target),beds.index(other),sign)
        return pair,hand,support,a in self.sides,b in self.sides

    def _contacts(self,observed=False):
        if not observed:
            return self._fixture_contacts()
        if not len(self._live646):return
        data=np.asarray(self._live646,dtype=np.float64)
        kin=self._project646(data,self._centres[:-1],self._speeds[:-1,:3],self._speeds[:-1,3:])
        links={}
        if self.reports is not None and data.flags.c_contiguous:
            events,self.slip_work=self.reports.reduce650(data,kin,self._roles646,self.pairs,self.hands,self.support,links,Counter,False,self.slip_work)
            for z,mode,energy in events:self.sound_sources.append((mode,data[z,:3],energy,self.parts))
        else:
            x,j=data[:,:3],data[:,6:9]
            vertical=data[:,8].tolist()
            z_normal=data[:,5].tolist()
            for i,(load,closing,work,slip) in enumerate(kin.tolist()):
                if load<=1.e-11:continue
                a,b,_,_,_,_,_,role=self._roles646[i]
                pair,hand,support,side_a,side_b=role
                self.pairs[pair]+=load/.05
                if hand is not None:self.hands[hand]+=load/.05
                if support is not None:
                    target,bed,sign=support
                    self.support[target,bed]+=sign*j[i]/.05
                jz=vertical[i]
                if abs(z_normal[i])>.38 and ((side_a and jz>0) or (side_b and jz<0)):
                    target,other=(a,b) if jz>0 else (b,a)
                    if target not in links:links[target]=Counter()
                    links[target][other]+=abs(jz)
                if closing<-.018:
                    e=.5*load*(-closing)
                    if e>2.e-7:self.sound_sources.append(("impact",x[i],e,self.parts))
                if work>1.e-7 and slip>.015:
                    self.sound_sources.append(("rub",x[i],work,self.parts))
                    self.slip_work+=work
        for item,link in links.items():
            chain=[item]
            norm=sum(link.values())
            while chain[-1] in links:
                contacts=links[chain[-1]]
                parent,impulse=contacts.most_common(1)[0]
                if parent in chain or impulse<sum(contacts.values())*.5:break
                norm=min(norm,impulse)
                chain.append(parent)
            if chain[-1]=="YellowPlate":
                self.side_N[item]+=norm/.05
                self.side_chains["/".join(chain)]+=norm/.05

    def _fixture_contacts(self,observed=False):
        if not self.patches:return
        # Use the very same before-fetch motion as the original transducer.
        # The last row represents zero velocity outside the task actors.
        left,right,pos,nor,impulse=zip(*self.patches)
        x,n,j=np.asarray(pos,float),np.asarray(nor,float),np.asarray(impulse,float)
        def dot(u,v):
            return (u[:,None,:]@v[:,:,None])[:,0,0]
        pulse=np.abs(dot(n,j))
        live=np.flatnonzero(pulse>1.e-11)
        if not len(live):return
        if observed:
            centres,speeds=self._centres,self._speeds
        else: # Offline contact fixtures may set arbitrary poses and speeds.
            centres=np.zeros((len(self.names)+1,3))
            speeds=np.zeros((len(self.names)+1,6))
            centres[:-1]=[self.pos[k] for k in self.names]
            speeds[:-1]=[self.vel[k] for k in self.names]
        def velocity(labels):
            idx=[self.ix.get(k,-1) for k in labels]
            v=speeds[idx]
            dx,dy,dz=(x-centres[idx]).T
            u,w,t=v[:,3:].T
            return v[:,:3]+np.column_stack((w*dz-t*dy,t*dx-u*dz,u*dy-w*dx))
        dv=velocity(left)-velocity(right)
        vn=dot(n,dv)
        vt=dv-n*vn[:,None]
        drag=-dot(vt,j)
        # Do not reorder repeated contacts. This preserves both ordered force
        # addition and the first-support tie break in each upward pod chain.
        links={}
        roles=self._roles
        loads=pulse.tolist()
        vertical=j[:,2].tolist()
        z_normal=n[:,2].tolist()
        closing=vn.tolist()
        work=drag.tolist()
        for i in live.tolist():
            a,b=left[i],right[i]
            pair,hand,support,side_a,side_b=roles(a,b)
            load=loads[i]
            self.pairs[pair]+=load/.05
            if hand is not None:self.hands[hand]+=load/.05
            if support is not None:
                target,bed,sign=support
                self.support[target,bed]+=sign*j[i]/.05
            jz=vertical[i]
            if abs(z_normal[i])>.38 and ((side_a and jz>0) or (side_b and jz<0)):
                target,other=(a,b) if jz>0 else (b,a)
                if target not in links:links[target]=Counter()
                links[target][other]+=abs(jz)
            if closing[i]<-.018:
                e=.5*load*(-closing[i])
                if e>2.e-7:self.sound_sources.append(("impact",x[i],e,self.parts))
            if work[i]>1.e-7 and np.linalg.norm(vt[i])>.015:
                self.sound_sources.append(("rub",x[i],work[i],self.parts))
                self.slip_work+=work[i]
        for item,link in links.items():
            chain=[item]
            norm=sum(link.values())
            while chain[-1] in links:
                contacts=links[chain[-1]]
                parent,impulse=contacts.most_common(1)[0]
                if parent in chain or impulse<sum(contacts.values())*.5:break
                norm=min(norm,impulse)
                chain.append(parent)
            if chain[-1]=="YellowPlate":
                self.side_N[item]+=norm/.05
                self.side_chains["/".join(chain)]+=norm/.05

    def _fork(self,F):
        # Only the four physical tine tips are eligible. A new entry must
        # follow a withdrawal above the former contact height by > 10 mm.
        axis=self.R["Fork"]
        tips=self.pos["Fork"]+np.outer(np.arange(4)*.004-.006,axis[:,0])
        tip=float(tips[:,2].min())
        if self.last_tip_z is None:self.last_tip_z=tip
        best=0.
        for n,t in zip(FOOD,self.k.tissues):
            if self.R[n][2,2]>-.5 or np.linalg.norm(self.pos[n]-self.pos["Fork"])>.17:continue
            local=(tips-self.pos[n])@self.R[n]
            i,j=self.c.tissue.cell_index(local[:,0]/t.width,local[:,1]/t.length,t.side)
            valid=(np.linalg.norm(t.plan[i,j]-local[:,:2],axis=1)<.011)&(local[:,2]<t.flesh[i,j]+.005)
            depth=np.where(valid,np.clip(local[:,2]-(t.skin[i,j]-t.sag[i,j]),0.,.025),0.)
            if depth.max()<.0001:continue
            load=min(2.8,float(105*depth.max()))
            np.maximum.at(t.puncture,(i,j),np.minimum(.23*depth,.004))
            # Passive pull-out drag in muscle. The selected retention limit
            # is depth and set-fraction dependent, with no virtual lifting.
            enclosed=np.where((depth<t.depth[i,j])&(np.linalg.norm(t.plan[i,j]-local[:,:2],axis=1)<.009),depth,0.)
            cap=min(6.,float(enclosed@(51.+33.*t.set_fraction[i,j])))
            self.fork_cap=max(self.fork_cap,cap)
            rel=self.vel["Fork"][:3]-self.vel[n][:3]
            axis_out=-self.R[n][:,2]
            pull=max(0.,float(rel@axis_out))
            if pull>0:
                resistance=cap*np.tanh(32.*pull)
                load=load*(1.-np.tanh(32.*pull))-resistance
            f=axis_out*load
            F[self.ix["Fork"]]+=f
            F[self.ix[n]]-=f
            best=max(best,abs(load))
        if not best and (self.last_clear is None or tip>self.last_clear[2]):
            self.last_clear=(self.tick+1,self.parts,tip)
        if (best>.05 and self.retracted and tip<self.last_tip_z and self.last_clear is not None
                and self.last_clear[2]-tip>.01):
            self.piercings.append((self.tick+1,self.parts,tip,best,self.last_clear))
            self.last_clear=None
            self.retracted=False
        if not best and self.piercings and tip>self.piercings[-1][2]+.01:self.retracted=True
        self.last_tip_z=tip
        return best

    def _internal(self):
        F=np.zeros((len(self.names),3))
        self.tool_load=0.
        before=self.contact_work
        if np.linalg.norm(self.pos["Knife"]-self.c.stations.PREP)<.42:
            # Actual selected blade, contact-depth kernel and 23-point cut
            # chart. No hold at home, drive or recipe-dependent timing.
            self.blade.apply(self,F,self.dt)
            if self.fractured and self.half_seam.Get():
                self.half_seam.Set(False)
                self.changes=True
                for t in self.k.tissues:t.separated=True
        self.blade_work+=self.contact_work-before
        if self.contact_work-before>1.e-9:
            self.sound_sources.append(("cut",self.pos["Knife"],self.contact_work-before,self.parts))
        self.tool_reaction=max(self.tool_reaction,self.tool_load)
        fork=self._fork(F)
        if fork:
            v=abs(self.vel["Fork"][2])
            if v>.006:self.sound_sources.append(("rub",self.pos["Fork"],v*fork*self.dt,self.parts))
        if np.linalg.norm(self.pos["Paper"]-self.pos["Saute"])<.19:
            f=self.c.blot.traction(self.pos,self.R,self.vel)
            F[self.ix["Paper"]]+=f
            F[self.ix["Saute"]]-=f
        for n,f in self.process.reaction.items():
            if n in self.ix:F[self.ix[n]]+=f
        return F

    def _forces(self,F):
        if not np.any(F):return
        from pxr import PhysicsSchemaTools as T
        import carb
        for i in np.flatnonzero(np.linalg.norm(F,axis=1)>1.e-10):
            n=self.names[i]
            if n=="RightGas":raise ValueError("No active heat drive")
            self.host.sim.apply_force_at_pos(self.host.sid,T.sdfPathToInt(_actor(n)),
                carb.Float3(*map(float,F[i])),carb.Float3(*map(float,self.pos[n])),"Force")

    def before(self,dt):
        if self.pending or self.subscription is None or not math.isclose(dt,self.dt) or self.parts>=3*self.substeps:
            raise RuntimeError("Bad PhysX interval")
        if not self.parts:self._reset()
        self.pending=True
        self.patches=[]
        self._live646=[]
        self._roles646=[]
        self.error=None
        forces=self._internal()
        if self.changes:
            self.host.sim.flush_changes()
            self.changes=False
        self._forces(forces)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,self.dt):raise RuntimeError("Invalid fetch")
        if self._poll646:
            headers,data=self._poll646()[:2]
            view=None
            if self._force646 is not None and self.view is not None and self.view.is_valid:
                try:
                    buffers=self._force646.get_contact_data(dt=1.)
                    if buffers[4].sum()<len(buffers[0]):
                        view=(self._map646,*buffers)
                        self._reads646+=1
                except (RuntimeError,ValueError):
                    self._force646=None
            inputs=(headers,data,self._entries646,self._bindpair646,
                    self.host.hits if self._merged else None,self.host.touch if self._merged else None,
                    self.fast_vector,self._roles646,self.pending,False)
            saved=self.host.hits.copy() if view is not None and self._merged else None
            try:
                block=self.reports.collect(*inputs,view,view is not None and (self._checks646>0 or self._verify646))
                if self._checks646:self._checks646-=1
            except ArithmeticError:
                if saved is not None:
                    self.host.hits.clear()
                    self.host.hits.update(saved)
                self._roles646.clear()
                self._fallback646+=1
                block=self.reports.collect(*inputs,None,False)
            if block:self._live646=np.frombuffer(block,np.float64).reshape(-1,12)
        self.pending=False
        if self.error:raise self.error
        self._contacts(observed=True)
        self._observe(self._raw())
        p,R=self.host.base_pose()
        c=p+R@np.array([.16,-.042,1.64])
        self.ears.append([c+.085*R[:,1],c-.085*R[:,1]])
        self.parts+=1
        self.total+=1
        self.t=self.total*self.dt

    def _weigh(self):
        k,p=self.k,self.process
        target={n:self.c.stations.TARE[n]+p.source[key]+p.cup[key]for key,n in self.c.stations.CARRIERS.items()}
        target.update(Spoon=k.mass["Spoon"]+sum(p.ladle.values()),Paper=k.mass["Paper"]+p.paperload,
                      Saute=k.mass["Saute"]+sum(p.pan.values()))
        for n,t in zip(FOOD,k.tissues):
            target[n]=t.mass.sum()-t.vapour-t.rendered-t.drip+sum(x.sum()for x in t.coat.values())
        for n,x in target.items():
            if abs(self.mass[n]-x)>1.e-7:
                if x<=0:raise ValueError("Nonpositive actor mass "+n)
                self.masses[n].Set(float(x))
                self.inertias[n].Set(Gf.Vec3f(*map(float,k.inertia[n]*(x/k.mass[n]))))
                self.changes=True
                self.mass[n]=float(x)

    def _matter(self):
        p=self.process
        valve=np.clip((self.dial-4.)/136.,0.,1.)
        p.heat=float(valve>0)
        p.setpoint=21.+216.*valve
        p.outlets=[]
        for key,n in self.c.stations.CARRIERS.items():
            if p.cup[key]<=0:continue
            if n=="Sieve":
                if self.pos[n][2]-self.k.home[n][2]<.024 or not self.hands[n]:continue
                if np.linalg.norm(self.vel[n][:3])<.012 and np.linalg.norm(self.vel[n][3:])<.07:continue
            elif self.R[n][2,2]>.999:continue
            p.outlets.append((key,n))
        p.source_audio=self.sound_sources
        p.step(.05,self.pos,self.R,self.vel,None,self.support)
        if not math.isclose(p.clock,(self.tick+1)*.05,abs_tol=1.e-7)or p.scale!=1.:
            raise RuntimeError("Material clock mismatch")
        for i,(n,t)in enumerate(zip(FOOD,self.k.tissues)):
            normal=float(self.R[n][:,2]@self.R["Saute"][:,2])
            skin=float((t.contact*t.surface_area).sum())
            muscle=float((t.turn_contact*t.surface_area).sum())
            if float(self.support[i,1]@self.R["Saute"][:,2])>.05 and t.load>.05:
                if normal>.65 and skin>0 and self.first[i] is None:self.first[i]="skin"
                if normal<-.65 and muscle>0:
                    if self.first[i] is None:self.first[i]="muscle"
                    elif self.first[i]=="skin":self.turned[i]=True
        self._weigh()

    def finish_tick(self):
        if self.pending or self.parts!=3*self.substeps:raise RuntimeError("Cannot finish incomplete tick")
        self._matter()
        p=self.process
        for kind,name,e in (("gas","Saute",p.power*.05),("steam","Saute",p.evap_rate*1.e3*.05),
                ("rub","Paper",p.absorb_rate*.05),
                ("rub","Spoon",p.pool.wet.get("drag_N",0.)*p.pool.wet.get("speed_m_s",0.)*.05)):
            if e>1.e-10:self.sound_sources.append((kind,self.pos[name],float(e),0))
        self._source650(self.audio_bank,self.sound_sources)
        self.tick+=1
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
        if self.pending or self.parts or self.pcm is None:raise RuntimeError("Incomplete PCM")
        return self.pcm

    def close(self):
        print("646 contact checks",self._reads646,self._fallback646,flush=True)
        self._force646=None
        self.batch=self.view=None
        self.subscription=None
        self._headers.clear()
        self._roles.cache_clear()
        _decode.cache_clear()

    def sync_display(self):
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            for half in self.k.half:half.update()
            self.process.draw(self.pos,self.R)

    def _fields(self):
        self.ambient={str(p.GetPath()):294.15 for p in self.stage.GetPrimAtPath("/World").GetChildren()
                      if not p.GetName().startswith("robot_") and p.GetName()!="Burn1"}
        self.by_path={_actor(n)+"/"+part:(i,n,part)for i,n in enumerate(FOOD)for part in ("skin","muscle","section")}
        self.spatial_fields=frozenset([*self.by_path,_actor("Paper")+"/Fold",PLATE+"/Glaze"])

    def surface(self):
        p=self.process
        values=self.ambient.copy()
        for ref,(i,n,part)in self.by_path.items():
            t=self.k.tissues[i]
            values[ref]=273.15+float(t.T[:,:,{"skin":0,"muscle":4,"section":2}[part]].mean())
        values[HOB]=273.15+float(p.T)
        values[HOB+"/SauceFilm"]=273.15+float(p.butterT if p.pan["butter"]>0 else p.T)
        values[HOB+"/Film"]=values[HOB+"/SauceFilm"]
        values[HOB+"/ButterSolid"]=273.15+float(p.butterT)
        values[_actor("Dose_butter")+"/Lot"]=278.15
        values[_actor("Paper")+"/Fold"]=273.15+float(p.sheet.T.mean())
        values[PLATE+"/Glaze"]=273.15+float(p.glaze.T.mean())
        values[_actor("Spoon")+"/Contents"]=273.15+float(p.ladleT)
        for n in ("sauce","spoonHerb","foam","butter","mince","acid"):
            t=p.ladleT if n in ("sauce","spoonHerb")else 5. if n=="butter"else p.butterT
            values["/World/Drops_"+n]=273.15+float(t)
        return values

    def surface_at(self,path,world_xyz):
        xyz=np.asarray(world_xyz,float).reshape(-1,3)
        p=self.process
        if path==PLATE+"/Glaze":
            i,j=np.clip(np.rint((xyz[:,:2]-self.c.stations.PLATE[:2])/p.glaze.dx).astype(int)+70,0,140).T
            return 273.15+p.glaze.T[i,j]
        if path==_actor("Paper")+"/Fold":
            from scipy.spatial import cKDTree
            local=(xyz-self.pos["Paper"])@self.R["Paper"]
            return 273.15+p.sheet.T[cKDTree(p.sheet.points).query(local)[1]]
        idx,n,part=self.by_path[path]
        t=self.k.tissues[idx]
        x,y,z=((xyz-self.pos[n])@self.R[n]).T
        return 273.15+t.surface(x,y,part,z)

    def _lots(self):
        p,k=self.process,self.k
        def item(unit,issued,used):
            return dict(unit=unit,issued=issued,used=float(used),remaining=float(issued-used))
        lots={}
        for key,name,unit,amount in [
            ("salt","salt","tsp",.5),("pepper","pepper","g",.3),("oil","olive oil","tsp",1.),
            ("butter","salted butter","g",30.),("lemon","lemon juice","tbsp",1.),
            ("parsley","parsley","tbsp",2.),("flour","cake flour","g",10.)]:
            stock=p.source[key]+p.cup[key]
            used=amount*float(np.clip(1.-stock/self.c.stations.DOSE[key],0.,1.))
            lots[name]=item(unit,amount,used)
        beans=sum(k.mass[n]*1000 for n in k.bean_names if self.side_N[n]>0)
        tomatoes=sum(self.side_N[n]>0 for n in k.tomato_names)
        lots["green beans"]=item("g",60.,beans)
        lots["small tomato"]=item("count",4,tomatoes)
        lots["skin on thigh"]=item("g",350.,175.*sum(self.support[:,2,2]>.02))
        return lots

    def measure(self):
        if self.pending or self.parts:raise RuntimeError("Incomplete 08C5 control row")
        p,k=self.process,self.k
        food=k.tissues
        cooked=[bool(t.T[:,:,2].min()>=74. and np.min(t.peak[:,:,1:4])>=74.)for t in food]
        raw=sum(float(t.mass[t.peak[:,:,2]<74.].sum())*1000 for t in food)
        browned=[float((t.brown*t.area).sum()/t.area.sum())for t in food]
        on=self.support[:,2,2]
        served=[n for i,n in enumerate(FOOD)if self.fractured and on[i]>.02]
        got=lambda names:float(sum(k.mass[n]*1000 for n in names if self.side_N[n]>0))
        v=dict(skin_on_raw_thighs=int(not self.fractured and not any(cooked)),
               cooked_pieces=sum(cooked) if self.fractured else 0,
               cooked_skin_on_pieces=sum(b and x>0 for b,x in zip(cooked,browned)) if self.fractured else 0,
               score_depth_mm=1000*float(max(t.damage.max()for t in food)),
               halves=2 if self.fractured else 1,piercings=len(self.piercings),
               min_flour_g=1000*float(min(t.coat["flour"].sum()for t in food)),
               skin_first_contacts=self.first.count("skin"),turned_halves=sum(self.turned),
               min_skin_brown_fraction=min(browned),raw_centre_g=raw,
               paper_oil_g=float(1000*(p.paper["oil"]+p.paper["rendered"])),
               butter_brown_fraction=float(p.brown),parsley_heat_J=float(p.pool.parsley_J),
               lemon_sauce_on_meat_g=float(sum(part["lemon"]for part in p.sauce_on)*1000),
               beans_on_plate_g=got(k.bean_names),tomatoes_on_plate_g=got(k.tomato_names))
        return dict(physical=dict(tick=self.tick,values=v,lots=self._lots(),served_ids=served,
                min_support_N=float(min(on)),assist_N=float(sum(self.hands.values())),
                max_speed_m_s=float(max(np.linalg.norm(v[:3])for v in self.vel.values())),
                material_s=p.clock,pan_C=p.T,gas_deg=self.dial,power_W=p.power,
                first_loaded_face=self.first.copy(),pierce_entries=self.piercings.copy(),
                tine_retention_cap_N=float(self.fork_cap),
                tong_angle_deg=float(np.rad2deg(Rotation.from_matrix(
                    self.R["Tongs"].T@self.R["TongLeaf"]).as_rotvec()[0])),
                seam=self.seam.tolist(),cut_J=float(self.blade.work),tool_load_N=float(self.tool_reaction),
                temperatures_C=[dict(core=float(t.T[:,:,2].min()),skin=float(t.T[:,:,0].max()),
                                     deep_peak_min=float(t.peak[:,:,1:4].min()))for t in food],
                plate_N=on.tolist(),food_support_N=self.support.tolist(),sides_N=dict(self.side_N),
                side_paths_N=dict(self.side_chains),robot_N=dict(self.hands),contacts_N=dict(self.pairs),
                vessel_kg=p.cup.copy(),waste_kg=p.waste.copy(),residue_kg=p.residue.copy(),
                masses_kg=self.mass.copy(),
                poses_m={n:x.tolist()for n,x in self.pos.items()},
                rotations={n:m.tolist()for n,m in self.R.items()},
                velocities={n:x.tolist()for n,x in self.vel.items()},pan_kg=p.pan.copy(),
                paper_kg=p.paper.copy(),per_portion_kg=[q.copy()for q in p.sauce_on],
                spoon_kg=p.ladle.copy(),butter_C=p.butterT,lemon_steam_kg=p.lemon_steam,
                airborne_kg=float(sum(a[1]for a in p.air)),balance_without_air_kg=p.balance()))

class Sound:
    # Excitations carry measured work, vaporization or mass transfer.
    modes=dict(steam=(4800,13500,3),impact=(690,7000,81),
               cut=(970,5800,35),pour=(710,1900,24),
               rub=(640,3300,70),gas=(185,58,4))
    def __init__(self):
        self.rng=np.random.default_rng(504)
        self.tail=np.zeros((7200,2))
        self.t=np.arange(2400)/48000.
        self.last=None

    def tick(self,events,ears):
        if ears.ndim!=3 or ears.shape[1:]!=(2,3):raise RuntimeError("Missing ear path")
        if self.last is None:self.last=ears[0]
        path=np.concatenate(([self.last],ears))
        self.last=ears[-1].copy()
        buckets={}
        for k,x,e,part in events:
            if e<=1.e-10:continue
            t=0 if k in ("steam","gas")else int(round(2400*part/len(ears)))
            ident=(k,t,*np.floor(np.asarray(x)*10).astype(int))
            if ident not in buckets:buckets[ident]=[0.,np.zeros(3)]
            buckets[ident][0]+=e
            buckets[ident][1]+=e*np.asarray(x)
        for (k,start,*_), (E,total) in buckets.items():
            point=total/E
            hz,gain,decay=self.modes[k]
            t=self.t
            noise=self.rng.standard_normal(len(t))
            amp=gain*math.sqrt(min(E,62. if k=="gas"else 1.6))/32767.
            if k in ("impact",):
                hz*=1+.08*math.tanh(8*E)
                pulse=(np.sin(t*hz*2*np.pi)+.48*np.sin(t*hz*np.pi*3.31)+.2*noise)*np.exp(-t*decay)
            elif k in ("gas","steam"):
                pulse=.56*np.diff(noise,prepend=noise[0])+.25*noise
                if k=="gas":pulse=np.convolve(noise,np.ones(9)/9,mode="same")
            else:
                pulse=np.diff(noise,prepend=noise[0])*.56*np.exp(-t*decay)
                if k in ("cut","pour"):pulse+=.18*np.sin(t*hz*2*np.pi)*np.exp(-t*decay)
            radii=np.linalg.norm(path-point,axis=2)
            samples=np.arange(2400.)
            knots=np.linspace(0.,2400.,len(path))
            for ch in (0,1):
                radius=np.interp(start+samples,knots,radii[:,ch])
                if radius.max()>12:raise RuntimeError("Outside the kitchen audio delay line")
                receive=start+samples+radius*(48000./343.)
                i0=int(receive[0])
                i1=int(receive[-1])+2
                self.tail[i0:i1,ch]+=np.interp(np.arange(i0,i1),receive,amp*pulse/np.sqrt(.16+radius**2),left=0.,right=0.)
        result=np.rint(np.tanh(self.tail[:2400])*32767).astype("<i2")
        self.tail[:-2400]=self.tail[2400:]
        self.tail[-2400:]=0.
        return result
