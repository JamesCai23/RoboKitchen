"""Optional CPU extension for public SDK reports and exact contact sums."""
import os,sys,sysconfig,tempfile,subprocess,importlib.util
from pathlib import Path
import numpy as np

def bind(t):
    t.reports=None
    t.fast_vector=None
    t.point_count=0
    src=Path(__file__).with_name('packed.cpp')
    if not src.exists():return
    try:
        include=[Path(sysconfig.get_path("include")),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
        root=Path(os.environ.get('CPU_ROOT',str(src.parent)))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            lib=Path(tmp)/'_packed646.so'
            link=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-fno-fast-math',
                '-ffp-contract=off','-fno-builtin-pow',*['-I'+str(v) for v in include],str(src),
                '-o',str(lib),*link],env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp),check=True,timeout=35)
            spec=importlib.util.spec_from_file_location('_packed646',lib)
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
        print('01C3 ordered Python contact path',error,flush=True)
        return
    t.reports=ext
    t.packed_rules=[];t.packed_meta=[];t.packed_blocks=[]
    print('01C3 ordered native fold; vector tuples',t.fast_vector is not None,flush=True)

def begin(t):
    if t.reports is not None:
        t.point_count=0
        t.packed_blocks.clear()

def collect(t,headers,data):
    both=t.combined
    if not both and not t.pending:return
    from .contact import _pair
    def resolve(i,j):
        p=_pair(t,i,j)
        pair,touch,a,b,sign,enable=p
        t.pairs[i,j]=p+(len(t.packed_rules),t.keys.get(a,-1),t.keys.get(b,-1))
        rule,meta=describe(t,a,b)
        t.packed_rules.append(rule);t.packed_meta.append(meta)
    h=t.h
    block=t.reports.collect(headers,data,t.pairs,resolve,
          h.hits if both else None,h.touch if both else None,t.fast_vector,t.pending,getattr(t,"force_plan",None))
    if block:
        x=np.frombuffer(block,dtype=np.float64).reshape(-1,12)
        t.packed_blocks.append(x)
        t.point_count+=len(x)

def describe(t,a,b):
    from .contact import FRICTION
    orig=a
    if a in t.links:a=t.food.IDS[t.links[a][0]]
    animal=station=flags=0
    if b in t.links:
        animal,station=t.links[b]; b=t.food.IDS[animal];flags=1
        if orig in ('pick1','pick2'):flags|=2
        if orig=='fork':flags|=4
        if orig.startswith(('robot_','chopstick','pick')) or orig in ('knife','fork','teaspoon','tablespoon'):flags|=8
        if orig.startswith('chopstick') or orig in ('fork','teaspoon','tablespoon'):flags|=16
    elif b=='lemon' and orig not in ('plate','world'):flags|=8
    if a.startswith('pick') and b=='germ':a='pick'
    if a.startswith('chopstick'):a='chopsticks'
    def key(a,face):return (a,b,station,face,orig if a in ('pick_lip','pick','chopsticks') else a)
    return ((flags,animal,FRICTION.get(a,.35),FRICTION.get('pick_lip',.35),
             key(a,0),key(a,1),key('pick_lip',0),key('pick_lip',1)), (animal,station))

def velocities(t,index,x):
    arm=x-t.pos[index]
    v=t.v[index]+np.cross(t.w[index],arm)
    v[index==-1]=0.
    return v

def zero():return np.zeros(15)

def reduce(t,dt):
    if not t.point_count:return
    from .contact import DT,_dot
    rows=t.packed_blocks[0] if len(t.packed_blocks)==1 else np.concatenate(t.packed_blocks)
    # Use the same contiguous station transforms, impulse rows and read order.
    b=rows[:,2].astype(np.intp)
    local=((rows[:,6:9]-t.pos[b])[:,None,:]@t.frame[b])[:,0,:]
    values=np.empty((len(rows),24))
    t.reports.project648(rows,t.pos,t.v,t.w,values,t.n*dt)
    values[:,2]=local[:,2]
    def lip(q,code):
        animal,station=t.packed_meta[code]
        vein=t.skin[animal][8]
        points=vein[1][vein[0].station==station]
        return len(points)>0 and np.min(np.linalg.norm(points-local[q],axis=1))<.003
    t.robot_food_N,t.mixed_work=t.reports.fold(values,t.packed_rules,t.loads,t.fork_z,zero,lip,
                                                t.robot_food_N,t.mixed_work,DT)
