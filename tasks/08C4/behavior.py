"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='08C4'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}
from math import isclose
from pxr import Gf,UsdGeom,UsdPhysics,PhysxSchema,Vt
import shutil,subprocess,json
def projector(meta,nodes):
    kind=nodes[:,8].astype(int)
    labels=tuple(f'{i}.{int(row[9])}' for i,row in enumerate(nodes))
    last=fractures=breakup=paste=last_paste=0.
    issued={}
    keys=('pork_mince','egg_noodles','stir_fry_vegetables','noodle_water','sauce_water',
          'sesame_oil','ginger','garlic_clove','soy_sauce','cornflour','sweet_chilli_sauce')
    for t in range(10**10):
        r,u=yield
        if (r['tick']!=t or abs(r['err'])>.001 or abs(r['coat_err'])>1e-6 or
             (meta['clock']==1 and abs(r['time']-t/20)>1e-6)):
            raise ValueError('invalid tick or mass closure')
        lots={}
        for k,x in zip(keys,r['remaining'],strict=True):
            cal=meta['calibration'][k]
            if not t and abs(cal['total_g']-x)>1e-6:raise ValueError('unmatched source '+k)
            if x< -1e-7 or x>cal['total_g']+1e-7:raise ValueError('unbalanced lot '+k)
            if not t: # retain the exact solver mass as denominator
                issued[k]=x
            amount=cal['issued']
            rem=amount*min(1.,max(0.,x/issued[k]))
            lots[k.replace('_',' ')]=dict(issued=amount,remaining=rem,used=amount-rem,unit=cal['unit'])
        m=dict(zip(meta['metrics'],r['metrics'],strict=True))
        aux=r['aux'];b=r['bowl']
        if m['fractures']>fractures:
            breakup+=aux[0]-last
        last=aux[0];fractures=m['fractures']
        # Only solution formed in the initial starch and soy mixture.
        if b[8]>last_paste and 10<b[2]<22 and b[1]>3 and b[3]+b[4]==0:
            paste=max(paste,b[1]+b[2])
        last_paste=b[8]
        ids=[]
        support=r['scale']
        if r['served']:
            n=len(u)
            a=np.column_stack([u[:,0],2*(u[:,1]>=r["plate_xyz"][0])+(u[:,2]>=r["plate_xyz"][1]),u[:,11:13]])
            ix=a[:,0].astype(int)
            if (len(ix)!=n or np.any(np.diff(ix)<=0) or ix[0]<0 or ix[-1]>=len(nodes)
                or a[:,2].sum()!=r['supported'] or not isclose(float(a[:,3].sum())*20,r['direct'],abs_tol=1e-7)):
                raise ValueError('dish node registration')
            if n:
                xy=u[:,1:3]-r['plate_xyz'][:2]
                if not np.array_equal(a[:,1],2*(xy[:,0]>=0)+(xy[:,1]>=0)) or not np.array_equal(ix,u[:,0]):
                    raise ValueError('dish membership mismatch')
                if not (np.linalg.norm(u[:,4:7],axis=1).max()<=r['fastest']+1e-9
                    and isclose(float(u[kind[ix]==1,10].sum()),r['plate_sauce'],abs_tol=1e-7)):
                    raise ValueError('dish motion or sauce mismatch')
            # Physical support includes the load path via bonded neighbours.
            # Never infer no movement from the bulk reaction.
            if r['supported']==len(nodes) and not r['grip']:
                for j in range(4):
                    mask=a[:,1]==j
                    part=ix[mask]
                    k=kind[part]
                    if (k==0).any() and (k==1).any() and ((k>=2)&(k<=6)).any():
                        ids.append(str(j)+':'+','.join(labels[i] for i in part))
                        support=min(support,float(a[mask,3].sum())*20)
        v=dict(mixed_sauce_ml=(b[1]*1.8+b[2]/1.16+b[3]/1.20+b[4])*b[7],
            cooked_noodles_g=r['cooked'],soy_paste_g=paste,sauce_mix_J=m['shear'],mince_breakup_J=breakup,
            mince_fry_s=aux[4],browned_pork_g=r['brown'],soak_s=m['soak'],vegetable_fry_s=aux[5],
            noodle_drain_ml=aux[3],toss_work_J=aux[1],sauce_on_noodles_g=r['plate_sauce'],
            served_pork_g=r['plate_pork'],servings=len(ids))
        yield dict(tick=t,lots=lots,values=v,served_ids=ids,assist_N=r['assist'],
                   min_support_N=support,max_speed_m_s=r['fastest'],source=f'native:{t+1}')

def sample(self):
  n,b=self.n,self.b
  kind=n[:,8].astype(int)
  o=n[:,10].astype(int)
  pork=kind==0;egg=kind==1;veg=(kind>=2)&(kind<=6)
  trace=np.empty(len(n));z=np.empty(9)
  self.lib.probe_values(ptr(z),ptr(trace))
  on=o==D
  mass=n[:,7]+n[:,13]-n[:,14]
  rem=[n[pork&(o==M),7].sum(),n[egg&(o==B),7].sum(),n[veg&(o==V),7].sum(),
       b[K,12],b[H,16],b[O,17],n[(kind==7)&(o==A),7].sum(),n[(kind==8)&(o==A),7].sum(),
       b[Y,14]+b[R,14],b[U,13],b[C,15]]
  d=self.flow()
  err=(mass+n[:,17]+n[:,18]).sum()+b[:,12:18].sum()+d[:,16].sum()+self.film[6:].sum()+self.m[0]-self.total
  total=trace.sum()-self.film[1:5].sum()
  assert abs(err)<1.e-3 and abs(total)<1e-6 and np.isfinite(trace).all()
  velocity=np.linalg.norm(n[:,3:6],axis=1)
  # Keep all 3111 observed physical identities in their original row order.
  a=dict(tick=self.tick,time=self.recipe,remaining=rem,err=err,coat_err=total,
   aux=z,metrics=self.m,bowl=b[S,12:21],pan=b[P,12],basket=b[B,12],wok=b[W,12:21],
   cooked=mass[egg&(n[:,16]>.5)].sum(),brown=mass[pork&(n[:,15]>.1)].sum(),
   brown_range=[n[pork,15].min(),n[pork,15].max()],sauce=trace[egg].sum(),coat=n[egg,18].sum(),
   plate_pork=mass[pork&on].sum(),plate_sauce=trace[egg&on].sum(),
   served=int(on.sum()),supported=int(self.supported.sum()),scale=b[D,22],
   assist=max(z[2],np.linalg.norm(b[D,24:27])),fastest=max(velocity.max(),np.linalg.norm(b[D,3:6])),
   direct=self.contacts[:,1].sum()/.05,grip=b[D,28])
  ids=np.where(on)[0]
  a['plate_xyz']=b[D,:3]
  return plain(a),np.column_stack([ids,n[ids,:6],mass[ids],n[ids,17:19],trace[ids],self.supported[ids],self.contacts[ids,1]])

class Inline:
 def __init__(self,*a,**kw):pass
 def submit(self,f,*a,**kw):
  v=f(*a,**kw)
  return types.SimpleNamespace(result=lambda:v)
 def shutdown(self,*a,**kw):pass

class MeshWriter:
    """Update only changed attributes. Display topology is owned by this station."""
    def __init__(self,station):
        self.a=station
        self.prev={}

    def publish(self,name,p,c,f,T):
        prev=self.prev.get(name)
        if prev is not None and all(x is y for x,y in zip(prev[:4],(p,c,f,T))):
            return prev[4]
        a=self.a
        node=a.meshes.get(name)
        if node is None:
            a.meshes[name]=node=UsdGeom.Mesh.Define(a.host.stage,'/World/Recipe/'+name)
            node.CreateSubdivisionSchemeAttr('none')
            node.CreateDoubleSidedAttr(True)
        if prev is None:
            node.MakeVisible()
        # The arrays are immutable products of finish(), never solver views.
        # Compare the exact buffers encoded in the stage, including signed zeros.
        def publish_array(x,last,dtype,create,get,vt,tri=False):
            if x is last:return
            y=np.ascontiguousarray(x,dtype=dtype)
            if last is not None:
                old=np.ascontiguousarray(last,dtype=dtype)
                if old.shape==y.shape and np.array_equal(old.view('u4'),y.view('u4')):
                    return
            if tri:
                if last is None or len(last)!=len(x):
                    node.CreateFaceVertexCountsAttr(Vt.IntArray(len(x),3))
                y=y.ravel()
            attr=create() if last is None else get()
            attr.Set(vt.FromNumpy(y))
        p0,c0,f0=prev[:3] if prev else (None,None,None)
        publish_array(f,f0,'i',node.CreateFaceVertexIndicesAttr,node.GetFaceVertexIndicesAttr,Vt.IntArray,True)
        publish_array(p,p0,'f',node.CreatePointsAttr,node.GetPointsAttr,Vt.Vec3fArray)
        publish_array(c,c0,'f',lambda:node.CreateDisplayColorPrimvar('vertex'),node.GetDisplayColorPrimvar,Vt.Vec3fArray)
        temp=273.15+float(np.mean(T)) if len(p) else None
        self.prev[name]=p,c,f,T,temp
        return temp

    def remove(self,names):
        for name in self.prev.keys()-names:
            self.a.meshes[name].MakeInvisible()
            del self.prev[name]

def pork_display(folder):
    """Build only the display kernel, independently of the native solve.

    The robotic camera never authors a normals primvar. Its normals come
    from the stage's exact triangle winding and points on both paths.
    """
    import ctypes as ct
    geom=(folder/'cook.cpp').read_text().split('struct Drop {',1)[0]
    optics=(folder/'skin.cpp').read_text().split('extern "C" void pork_skin',1)[0]
    assert 'struct Node {' in geom and 'struct MeatPattern' in optics
    src=folder/'presentation.cpp'
    out=folder/'presentation.so'
    src.write_text(geom+'\n'+optics+r"""
static_assert(sizeof(Node)==25*8 && sizeof(Vessel)==33*8 && sizeof(MeatPattern)==8*8);
extern "C" void xyz(Node *base,Vessel *pot,int count,int *ix,MeatPattern *grid,
                    V *__restrict__ shape,F3 *__restrict__ pos,float *__restrict__ temp){
 for(int i=0;i<count;i++){
   Node &a=base[ix[i]];
   if(grid){
     double dry=sat(3.5*a.loss/a.m0);
     for(int j=i*120;j<(i+1)*120;j++){
       auto &q=grid[j];
       shape[j]=(q.raw+q.delta*dry)*a.r;
     }
   }
   int o=a.owner;
   bool confined=(o==PORK||o==WOK||o==DISH);
   for(int j=i*120;j<(i+1)*120;j++){
     V p=shape[j]+a.p;
     if(confined){
       Vessel &b=pot[o];V x=b.local(p);
       x.z=max(x.z,b.floor(min(b.R,sqrt(x.x*x.x+x.y*x.y)))+.00005);p=b.world(x);
     }
     pos[j]=asF(p);temp[j]=a.surf;
   }
 }
}
""")
    subprocess.run(['c++','-std=c++17','-O3','-march=native','-ffp-contract=off',
        '-fno-math-errno','-fPIC','-shared',str(src),'-o',str(out)],
        env=dict(os.environ,TMPDIR=str(folder)),check=True,timeout=60)
    op=ct.CDLL(str(out)).xyz
    op.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
    op.restype=None
    return op

def live_surface(module,k,move):
    class LiveSurface(module.Surface):
        """The noodle mesh is built from draped filament paths, not node xyz."""
        filament=None
        mince=None
        shape=None
        def moving_mince(self,k,name,part,faces,pattern,fn):
            ids=pattern[0]
            state=k.n[self.indices[name]]
            if name in self.last and np.array_equal(state[:,self.optical],self.fixed[name]):
                return super().tissue(k,name,part,faces,pattern,fn)
            # Pigment is determined by dry mass, brown, set, oil and coat.
            # Any change uses the full original pigment kernel again.
            color_key=state[:,[7,15,16,17,18]].tobytes()
            if self.mince is None or color_key!=self.mince[0]:
                pair=super().tissue(k,name,part,faces,pattern,fn)
                self.mince=color_key,pair[0][2]
                return pair
            # Local position depends on loss/mass and radius. Projection into
            # the current vessel always uses the current owner and its pose.
            shape_key=state[:,[7,14,24]].tobytes()
            if self.shape is None:self.offset=np.empty((len(part),3),'d')
            grid=None if self.shape==shape_key else ptr(pattern[1])
            self.shape=shape_key
            v=np.empty((len(part),3),'f')
            t=np.empty(len(part),'f')
            move(ptr(k.n),ptr(k.b),len(ids),ptr(ids),grid,ptr(self.offset),ptr(v),ptr(t))
            return (name,v,self.mince[1],t,part,faces),None

        def tissue(self,k,name,part,faces,pattern,fn):
            if name=='mince' and k.static&(1<<M):
                return self.moving_mince(k,name,part,faces,pattern,fn)
            if name!='noodle':
                return super().tissue(k,name,part,faces,pattern,fn)
            held=bool(k.static&(1<<B)) and k.m[10]==0
            if not held or (name in self.last and np.array_equal(
                    k.n[self.indices[name]][:,self.optical],self.fixed[name])):
                # Respect the native cache hit. Its saved mesh is the initial
                # held state and need not be the most recent return value.
                return super().tissue(k,name,part,faces,pattern,fn)
            # egg_skin reads the path, authored table, and each parent's
            # mass, water, oil, coat and temperature. The latter is sampled
            # from the solver, including during dry mechanical settling.
            f=k.strands.p
            recipe=k.n[:,[7,13,17,18]]
            if self.filament is not None:
                old,chem,parents,rendered=self.filament
                if (np.array_equal(old.view('u8'),f.view('u8')) and
                    np.array_equal(chem.view('u8'),recipe.view('u8'))):
                    mesh,norm=rendered
                    temp=k.n[parents,11].astype('f')
                    return (name,mesh[1],mesh[2],temp,part,faces),norm
            pair=super().tissue(k,name,part,faces,pattern,fn)
            self.filament=f.copy(),recipe.copy(),part-1000,pair
            return pair
    return LiveSurface(k)

class HeatKey:
    """Visible, fixed pressure key. Only a finger's face-normal impulse can toggle it."""
    def __init__(self,host,name,centre,axis):
        from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X, Gf, PhysicsSchemaTools as S
        self.h=host;self.name=name;self.axis=axis
        self.active=False;self.latched=False;self.free=0;self.presses=0;self.peak=0.
        self.centre=np.array(centre,dtype=float)
        path='/World/'+name
        self.key=S.sdfPathToInt(path)
        self.fingers={S.sdfPathToInt('/World/robot_'+s+'_link'+n) for s in ('fl','fr') for n in ('7','8')}
        p=G.Xform.Define(host.stage,path)
        p.AddTranslateOp().Set(Gf.Vec3d(*map(float,centre)))
        rigid=P.RigidBodyAPI.Apply(p.GetPrim());rigid.CreateKinematicEnabledAttr(True)
        X.PhysxContactReportAPI.Apply(p.GetPrim()).CreateThresholdAttr(0.)
        def shape(label,r,h,x,col):
            a=G.Cylinder.Define(host.stage,path+'/'+label)
            a.CreateRadiusAttr(r);a.CreateHeightAttr(h)
            a.CreateAxisAttr('XY'[axis])
            offset=[0.,0.,0.];offset[axis]=x
            a.AddTranslateOp().Set(Gf.Vec3d(*offset))
            a.CreateDisplayColorAttr([col])
            return a
        shape('Bezel',.024,.009,.007,(.085,.082,.082))
        cap=shape('Key',.019,.008,0.,(.04,.13,.17))
        P.CollisionAPI.Apply(cap.GetPrim())
        X.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(.0005)
        self.light=cap.GetDisplayColorAttr()
        icon=G.BasisCurves.Define(host.stage,path+'/Power')
        angles=np.linspace(.23*math.pi,1.77*math.pi,32)
        points=[(.011*math.sin(t),.011*math.cos(t))for t in angles]+[(0.,.002),(0.,.013)]
        icon.CreatePointsAttr([(-.005,x,y) if not axis else (x,-.005,y)for x,y in points])
        icon.CreateTypeAttr('linear');icon.CreateCurveVertexCountsAttr([32,2])
        icon.CreateWidthsAttr([.002]);icon.SetWidthsInterpolation('constant')
        icon.CreateDisplayColorAttr([(.89,.92,.9)])
        self.shown=False
    def publish(self):
        if self.shown!=self.active:
            self.light.Set([(.96,.19,.02) if self.active else (.04,.13,.17)])
            self.shown=self.active
    def sense(self):
        h=self.h
        impulse=0.
        if any(self.name in pair for pair in h.hits):
            headers,data=h.sim.get_contact_report()[:2]
            for r in headers:
                if not ((r.actor0==self.key and r.actor1 in self.fingers) or
                        (r.actor1==self.key and r.actor0 in self.fingers)):continue
                for j in range(r.contact_data_offset,r.contact_data_offset+r.num_contact_data):
                    pt=data[j]
                    if pt.position[self.axis] <= self.centre[self.axis]-.001 and abs(pt.normal[self.axis])>.65:
                        impulse+=abs(float(pt.impulse[self.axis]))
        self.peak=max(self.peak,impulse)
        if impulse>=.0003:
            if not self.latched:
                self.active=not self.active
                self.presses+=1
            self.free=0;self.latched=True
        elif impulse>0:self.free=0
        else:
            self.free+=1
            if self.free>=12:self.latched=False

class Adapter(Station):
 steps_per_tick=12
 def install(self):
  h=self.host
  s=h.stage

  tmp=Path(h.root)/'native'
  shutil.copytree(self.folder,tmp/'task',ignore=shutil.ignore_patterns('*.so','__pycache__'))
  (tmp/'readout.hpp').write_text("// Passive accounting for sauce ingredients. Carry the same fraction of\n// the donor coating in both contact paths. No flux enters the solver.\nstatic double sauceTracer[4096],probe[9];\ninline void observe_transfer(Node &a,Node &b,double flow){\n if(flow==0)return;\n double x=flow>0 ? flow*sauceTracer[&a-n]/a.coat : flow*sauceTracer[&b-n]/b.coat;\n sauceTracer[&a-n]-=x;\n sauceTracer[&b-n]+=x;\n}\nextern \"C\" void probe_values(double *out,double *trace){\n copy(probe,probe+9,out);\n copy(sauceTracer,sauceTracer+N,trace);\n}\n")
  for name,old,new in [["contacts.hpp","       double transfer=.025*(a.surf-b.surf)*min(weight[ia],weight[ib]);\n       a.surf-=transfer/weight[ia];b.surf+=transfer/weight[ib];\n       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;\n       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);a.coat-=flow;b.coat+=flow;\n     }\n   }\n }","       double transfer=.025*(a.surf-b.surf)*min(weight[ia],weight[ib]);\n       a.surf-=transfer/weight[ia];b.surf+=transfer/weight[ib];\n       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;\n       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);observe_transfer(a,b,flow);a.coat-=flow;b.coat+=flow;\n     }\n   }\n }"],["cook.cpp","Vessel *v;Node *n;Metrics *m;Goal *go;int N;\nvector<Link> links;vector<Drop> drops;\nV prevp[4096]; double weight[4104],supported[4096],temps[4096],film[NL],lost[NL],panHeat=22,waterHeat=22;\nint cells[4096];\nstatic bool paddedValid=false;\n// Event energy or transferred momentum and first spatial moment along the counter.","Vessel *v;Node *n;Metrics *m;Goal *go;int N;\nvector<Link> links;vector<Drop> drops;\nV prevp[4096]; double weight[4104],supported[4096],temps[4096],film[NL],lost[NL],panHeat=22,waterHeat=22;\n#include \"../readout.hpp\"\nint cells[4096];\nstatic bool paddedValid=false;\n// Event energy or transferred momentum and first spatial moment along the counter."],["cook.cpp","bool plateSupport[4096];\nextern \"C\" void create(Vessel* bowls,Node* nodes,Metrics* stats,int count,int trial){\n // Reset contacts at the start of each independent trial, including an empty serving dish.\n fill(plateSupport,plateSupport+4096,false);\n paddedValid=false;v=bowls;n=nodes;m=stats;N=count;mode=trial;links.clear();drops.clear();panHeat=waterHeat=22;\n fill(film,film+NL,0);fill(lost,lost+NL,0);fill(asleep,asleep+NV,false);","bool plateSupport[4096];\nextern \"C\" void create(Vessel* bowls,Node* nodes,Metrics* stats,int count,int trial){\n // Reset contacts at the start of each independent trial, including an empty serving dish.\n fill(sauceTracer,sauceTracer+4096,0.);fill(probe,probe+9,0.);\n fill(plateSupport,plateSupport+4096,false);\n paddedValid=false;v=bowls;n=nodes;m=stats;N=count;mode=trial;links.clear();drops.clear();panHeat=waterHeat=22;\n fill(film,film+NL,0);fill(lost,lost+NL,0);fill(asleep,asleep+NV,false);"],["cook.cpp"," V slip=(a.p-prevp[i])-b.vel*h;slip=slip-norm*slip.dot(norm);\n dp=dp-slip.limit(.64*pen);a.p=a.p+dp;\n V f=dp*(weight[i]/(h*h));a.press+=f.norm();\n toolReaction=toolReaction-f;m->scrape+=abs(f.dot(slip));m->hit+=f.norm()*h;\n if(a.type==EGG && b.vel.z>.025 && dp.z>0 && b.pos.z<1.122){a.lift+=dp.z;m->toss+=weight[i]*dp.z;m->high=max(m->high,a.p.z-v[WOK].pos.z);}\n}"," V slip=(a.p-prevp[i])-b.vel*h;slip=slip-norm*slip.dot(norm);\n dp=dp-slip.limit(.64*pen);a.p=a.p+dp;\n V f=dp*(weight[i]/(h*h));a.press+=f.norm();\n if(a.owner==WOK && a.type==MEAT)probe[0]+=max(0.,f.dot(b.vel)*h);\n if(a.owner==WOK && a.type==EGG && b.vel.z>0 && dp.z>0)probe[1]+=f.z*b.vel.z*h;\n if(a.owner==DISH)probe[2]=max(probe[2],f.norm());\n toolReaction=toolReaction-f;m->scrape+=abs(f.dot(slip));m->hit+=f.norm()*h;\n if(a.type==EGG && b.vel.z>.025 && dp.z>0 && b.pos.z<1.122){a.lift+=dp.z;m->toss+=weight[i]*dp.z;m->high=max(m->high,a.p.z-v[WOK].pos.z);}\n}"],["cook.cpp","     V target={q[0],q[1],q[2]};\n     V drive=((target-a.p)*1950.-a.v*67.+V{0.,0.,g}).limit(54.);\n     V force=drive*(q[3]*weight[i]);\n     q[4]=max(q[4],force.norm());q[6]+=force.norm()*h;\n     a.v=a.v+force*(h/weight[i]);q[5]+=force.dot(a.v)*h;\n   }\n   a.v.z-=g*h;","     V target={q[0],q[1],q[2]};\n     V drive=((target-a.p)*1950.-a.v*67.+V{0.,0.,g}).limit(54.);\n     V force=drive*(q[3]*weight[i]);\n     probe[2]=max(probe[2],force.norm());q[4]=max(q[4],force.norm());q[6]+=force.norm()*h;\n     a.v=a.v+force*(h/weight[i]);q[5]+=force.dot(a.v)*h;\n   }\n   a.v.z-=g*h;"],["cook.cpp","       double transfer=.025*(a.surf-b.surf)*min(weight[t.a],weight[t.b]);\n       a.surf-=transfer/weight[t.a];b.surf+=transfer/weight[t.b];\n       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;\n       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);a.coat-=flow;b.coat+=flow;\n     }\n   }\n   for(int k=0;k<na;k++){","       double transfer=.025*(a.surf-b.surf)*min(weight[t.a],weight[t.b]);\n       a.surf-=transfer/weight[t.a];b.surf+=transfer/weight[t.b];\n       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;\n       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);observe_transfer(a,b,flow);a.coat-=flow;b.coat+=flow;\n     }\n   }\n   for(int k=0;k<na;k++){"],["cook.cpp","   if(dest<0 && d.p.z>.915)continue;\n   if(dest>=0){\n     if(dest==BASKET && mode!=1)dest=PAN;\n     Vessel &b=v[dest];double now=b.fill();\n     if(dest!=WOK)b.T+=(d.temp-b.T)*d.mass/(d.mass+now);\n     if(dest==WOK){","   if(dest<0 && d.p.z>.915)continue;\n   if(dest>=0){\n     if(dest==BASKET && mode!=1)dest=PAN;\n     if(dest==PAN && d.from==BASKET)probe[3]+=d.f[BOIL];\n     Vessel &b=v[dest];double now=b.fill();\n     if(dest!=WOK)b.T+=(d.temp-b.T)*d.mass/(d.mass+now);\n     if(dest==WOK){"],["cook.cpp"," double ck=(4.18*k.fill()+160);\n m->boilJ+=Qk*dt;k.T+=(Qk-1.6*(k.T-22))*dt/ck;\n if(k.T>100){double vap=min(k.fluid[0],(k.T-100)*ck/2256);k.fluid[0]-=vap;m->steamK+=vap;m->steam+=vap;k.T=100;}\n double bath=p.fluid[0],cb=4.18*bath+45,qb=-.9*(p.T-22);\n if(v[BASKET].load>0 && bath>25 && v[BASKET].pos.z-v[PAN].pos.z<.05){m->soak+=dt;m->immersion+=max(0.,p.T-55)*dt;}\n if(w.load>20)m->hot+=dt;"," double ck=(4.18*k.fill()+160);\n m->boilJ+=Qk*dt;k.T+=(Qk-1.6*(k.T-22))*dt/ck;\n if(k.T>100){double vap=min(k.fluid[0],(k.T-100)*ck/2256);k.fluid[0]-=vap;m->steamK+=vap;m->steam+=vap;k.T=100;}\n bool meat=false,aroma=false,veg=false,noodle=false;\n for(int i=0;i<N;i++)if(n[i].owner==WOK){\n   meat|=n[i].type==MEAT;aroma|=n[i].type>=GINGER;\n   veg|=n[i].type>=PEA && n[i].type<=PEPPER;noodle|=n[i].type==EGG;\n }\n if(heat>0 && w.T>100){\n   if(meat && !aroma && !veg)probe[4]+=dt;\n   if(veg && !noodle)probe[5]+=dt;\n }\n if(heat>0 && meat && !aroma && !veg)probe[6]+=dt;\n if(heat>0 && veg && !noodle)probe[7]+=dt;\n if(heat>0 && veg)probe[8]+=dt;\n double bath=p.fluid[0],cb=4.18*bath+45,qb=-.9*(p.T-22);\n if(v[BASKET].load>0 && bath>25 && v[BASKET].pos.z-v[PAN].pos.z<.05){m->soak+=dt;m->immersion+=max(0.,p.T-55)*dt;}\n if(w.load>20)m->hot+=dt;"],["cook.cpp","       if(avail>1e-5){\n         double take=min(avail,max(0.,.23*mass-a.coat)*dt*mix*m->gel*1.8*(.18+.82*ratio));\n         a.coat+=take;\n         for(int q=0;q<FAT;q++){double part=w.fluid[q]*take/avail;w.fluid[q]-=part;film[q]+=part;}\n         avail-=take;\n       }\n     }","       if(avail>1e-5){\n         double take=min(avail,max(0.,.23*mass-a.coat)*dt*mix*m->gel*1.8*(.18+.82*ratio));\n         a.coat+=take;\n         for(int q=0;q<FAT;q++){double part=w.fluid[q]*take/avail;w.fluid[q]-=part;film[q]+=part;if(q!=BOIL)sauceTracer[i]+=part;}\n         avail-=take;\n       }\n     }"],["cook.cpp"," for(int i=0;i<N;i++)if(n[i].owner>=0 && (n[i].owner!=DISH||plateSupport[i]))v[int(n[i].owner)].load+=n[i].mass();\n if(v[BASKET].pos.z<=v[PAN].pos.z+.0081)v[PAN].load+=v[BASKET].tare*1000+v[BASKET].load+v[BASKET].fill();\n}\nextern \"C\" void step(Goal *targets,double *bases,double power,double kettle,int times,int init,int freeze){\n go=targets;fill(audio,audio+12,0.);m->impact=m->scrape=m->sizzle=m->pour=m->tipforce=0;\n for(int i=0;i<N;i++){\n   double total=dish::log[i].total;\n   dish::log[i]={0,0,0,0,0,0,total};"," for(int i=0;i<N;i++)if(n[i].owner>=0 && (n[i].owner!=DISH||plateSupport[i]))v[int(n[i].owner)].load+=n[i].mass();\n if(v[BASKET].pos.z<=v[PAN].pos.z+.0081)v[PAN].load+=v[BASKET].tare*1000+v[BASKET].load+v[BASKET].fill();\n}\nextern \"C\" void step(Goal *targets,double *bases,double power,double kettle,int times,int init,int freeze){\n probe[2]=0;go=targets;fill(audio,audio+12,0.);m->impact=m->scrape=m->sizzle=m->pour=m->tipforce=0;\n for(int i=0;i<N;i++){\n   double total=dish::log[i].total;\n   dish::log[i]={0,0,0,0,0,0,total};"]]:
   file=tmp/'task'/name
   content=file.read_text()
   if content.count(old)!=1:raise RuntimeError('obsolete probe '+name)
   file.write_text(content.replace(old,new))
  sys.path.insert(0,str(tmp/'task'))
  import model,fast
  fast.ThreadPoolExecutor=Inline
  model.ROOT=self.refs.parent/'work'
  for key in ['W','D','P','M','B','V','K','H','O','A','Y','R','U','C','S','ptr']:globals()[key]=getattr(model,key)
  self.k=k=model.Kitchen('good',1)
  self.paint=live_surface(fast,k,pork_display(tmp/'task'))
  self.publish=MeshWriter(self)
  self.sound=self.subset('sensor',{'Ear'},vars(model)).Ear()
  self.proj=projector(dict(metrics=model.mf,clock=1,calibration=json.loads((self.folder.parent/'amounts.json').read_text())['lots']),k.n.copy())
  removed=['Braiser','Saute','MilkPan','Cornsilk','Carafe','Oil','OliveTurner']
  for name in removed:
   prim=s.GetPrimAtPath('/World/'+name)
   if prim:prim.SetActive(False)
  scene=UsdPhysics.Scene.Define(s,'/World/physics');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
  ps=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim());ps.CreateEnableGPUDynamicsAttr(False);ps.CreateBroadphaseTypeAttr('MBP');ps.CreateSolverTypeAttr('TGS')
  self.cells=['/World/ScaleWok','/World/ScaleDish','/World/ScalePan']
  self.home=np.array([.941,.898,.941])
  # Guided load transducers inside the worktop / hob. A spring and damper
  # integrate applied food and vessel reactions, with independent PhysX inertia.
  for i,p in enumerate(self.cells):
   obj=UsdGeom.Xform.Define(s,p);obj.AddTranslateOp().Set(Gf.Vec3d([-.235,-.770,.235][i],[.179,.197,.179][i],float(self.home[i])))
   prim=obj.GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim);ma=UsdPhysics.MassAPI.Apply(prim);ma.CreateMassAttr(2.)
   ma.CreateDiagonalInertiaAttr(Gf.Vec3f(.01));ma.CreateCenterOfMassAttr(Gf.Vec3f(0));ma.CreatePrincipalAxesAttr(Gf.Quatf(1))
   rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim);rb.CreateSleepThresholdAttr(0.)

  self.key=HeatKey(h,"KettlePower",(.565,-.031,.841),1)
  self.boiler=0.
  self.sim=h.sim
  self.meshes={}
  self.sync_display()
 def start(self):
  import omni.physics.tensors as tensors
  self.pt=0.
  self.view=tensors.create_simulation_view('numpy',self.host.sid)
  self.every=self.view.create_rigid_body_view('/World/*')
  poses=self.every.get_transforms().copy();speeds=self.every.get_velocities().copy()
  paths=list(self.every.prim_paths)
  self.indices=np.asarray([paths.index(p) for p in self.cells],dtype=np.int32)
  self.force=np.zeros((len(paths),3),'f');self.torque=np.zeros_like(self.force)
  self.z=poses[self.indices,2]-self.home
  self.valve()
  self.snapshot()
 def valve(self):
  from scipy.spatial.transform import Rotation
  joint=UsdPhysics.RevoluteJoint.Get(self.host.stage,'/World/LeftGas/actuator')
  axis='XYZ'.index(str(joint.GetAxisAttr().Get()))
  self.angle=math.degrees(Rotation.from_matrix(self.host.read('LeftGas')[1]).as_rotvec()[axis])
  self.gas=1450.*min(1.,self.angle/95.) if self.angle>.001 else 0.
 def advance(self):
  k=self.k
  rows=self.indices;h=1/240;loads=k.b[[W,D,P],22]
  for _ in range(12):
   pos=self.every.get_transforms().copy();vel=self.every.get_velocities()
   self.z=pos[rows,2]-self.home;self.reaction=-31000*self.z-398*vel[rows,2]
   self.force[rows,2]=np.clip(19.62+self.reaction-loads,-110,110)
   self.every.apply_forces_and_torques_at_position(self.force,self.torque,np.ascontiguousarray(pos[:,:3]),rows,True)
   self.sim.simulate(h,self.pt);self.sim.fetch_results();self.pt+=h
   self.key.sense()
  if not np.isfinite(self.z).all() or abs(self.z).max()>.012:raise RuntimeError(('transducer excursion',self.z))

  self.valve()
  if k.go[:,4].any() or k.b[:,28].any():raise ValueError('unexpected fixture')
  self.boiler=2550. if self.key.active else 0.
  k.step(self.gas,self.boiler,1,False,0)
  self.pcm=self.sound.pcm(k)
 def finish_tick(self):
  self.tick=self.host.tick
  assert self.tick==self.k.tick
  self.snapshot()
 def snapshot(self):
  next(self.proj)
  out=self.proj.send(sample(self.k))
  out.update(boiler_W=self.boiler,kettle_C=self.k.b[K,18],boil_J=self.k.m[3],key_edges=self.key.presses,key_impulse_Ns=self.key.peak)
  out.update(contacts=self.contacts(),angle_deg=self.angle,power_W=self.gas,pan_C=self.k.b[W,18],scale_m=self.z)
  out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
  self.packet=plain(out)
 def target_pose(self):return self.host.read('LeftGas')[0]
 def sync_display(self):
  self.key.publish()
  if self.tick==self.display:return
  groups,_=self.paint.make(self.k)
  self.publish.remove({x[0] for x in groups})
  self.temperatures={'/World':295.15}
  for name,p,c,T,ids,f in groups:
   temp=self.publish.publish(name,p,c,f,T)
   if temp is not None:self.temperatures['/World/Recipe/'+name]=temp
  self.display=self.tick
 def surface(self):return self.temperatures
 def close(self):self.view.invalidate()
