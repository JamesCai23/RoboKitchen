"""Parallel numerical evaluation with USD confined to the Kit thread."""
import ctypes as ct
import subprocess
from pathlib import Path
import os
import numpy as np
from .model import THICK, SHEET_W, SHEET_L, BOARD, HOB, PLATE

contact=nearest=group_pixels=None

def build(folder):
    global kernel,contact,nearest,group_pixels,apply_limits,servos,joints,basket
    path=folder/'tissue.so'
    cmd=['g++','-std=c++17','-fPIC','-shared','-O3','-march=native','-fno-math-errno',
         str(Path(__file__).with_suffix('.cpp')),str(Path(__file__).with_name('contact.cpp')),
         str(Path(__file__).with_name('rays.cpp')),'-o',str(path)]
    subprocess.run(cmd,check=True,env=dict(os.environ,TMPDIR=str(folder.resolve())))
    lib=ct.CDLL(str(path.resolve()))
    # Keep the GIL for very short 44-body passes only. Large mesh and
    # registration kernels below still release it on separate workers.
    small=ct.PyDLL(str(path.resolve()))
    basket=small.basket
    basket.argtypes=[ct.c_void_p]*7+[ct.c_double]
    basket.restype=None
    servos=small.servos
    servos.argtypes=[ct.c_void_p]*7+[ct.c_int,ct.c_double]
    servos.restype=ct.c_double
    joints=small.joints
    joints.argtypes=[ct.c_void_p]*7+[ct.c_int]
    joints.restype=None
    group_pixels=lib.group_pixels
    group_pixels.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
    group_pixels.restype=ct.c_bool
    nearest=lib.nearest
    nearest.argtypes=[ct.c_int,ct.c_void_p]*2+[ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_double,ct.c_void_p,ct.c_void_p]
    nearest.restype=ct.c_bool
    apply_limits=small.apply_limits
    apply_limits.argtypes=[ct.c_void_p]*5+[ct.c_double]
    apply_limits.restype=None
    contact=small.contact
    contact.argtypes=[ct.c_void_p]*21+[ct.c_int]*4
    contact.restype=None
    kernel=lib.evaluate
    kernel.argtypes=[ct.c_int]+[ct.c_void_p]*11+[ct.c_int]+[ct.c_void_p]*4
    kernel.restype=ct.c_int

def prepare(s):
    j=s.j
    fiber=1+.051*s.big+.024*s.bundle+.068*s.fine+.031*s.fold+.017*s.sine
    lip=np.exp(-((s.lip-.00084)/.00089)**2)
    seam=np.exp(-((s.length-SHEET_L[j]+.0021+.00036*s.big)/.00122)**2)
    s.data=np.ascontiguousarray(np.column_stack((s.length,s.x,s.fat,s.fold,s.big,s.fine,
        s.bundle,s.edge,s.thin,s.texture,fiber,lip,seam,s.lacunae,s.raw)),dtype='d')
    s.hull=np.ascontiguousarray(s.hull,dtype='d')
    s.point_attr=s.obj.GetPointsAttr()
    s.color_attr=s.obj.GetDisplayColorPrimvar()
    s.path=str(s.obj.GetPath())
    s.sites=np.empty((len(s.data),8),dtype='d')
    s.totals=np.empty(25,dtype='d')
    s.scratch=[None,None]
    s.const_ptrs=(s.data.ctypes.data,s.hull.ctypes.data)
    s.work_ptrs=(s.sites.ctypes.data,s.totals.ctypes.data)
    assert s.data.shape[1]==17 and len(s.hull)==180

def dispatch(art):
    # Copy a single contiguous set of the actual 8 x (13 state + 84 field)
    # inputs after physics. No worker reads the live Kitchen or USD stage.
    spare=getattr(art,'spare',None)
    if spare is not None:
        spare.result()
        art.spare=None
    k=art.k
    rows=np.empty((8,97),dtype=np.float64)
    rows[:,0]=k.wound;rows[:,1]=k.angle;rows[:,2]=1000*k.evaporated/k.food_g[:8]
    rows[:,3]=THICK;rows[:,4]=SHEET_W;rows[:,5:8]=k.p[:8]
    rows[:,8]=np.where(k.p[:8,1]<-2.4,np.where(k.p[:8,0]<1.25,BOARD[2],PLATE[2]),HOB[2])
    rows[:,9]=k.normal[:8];rows[:,10]=np.minimum(1.,k.oiled/.29)
    rows[:,11]=k.dry[1:,3]/np.maximum(.0001,k.coat)
    rows[:,12]=k.tack
    for i,v in enumerate((k.temp,k.inner,k.set_fraction,k.brown,k.skin_water,k.contact_time,k.film_g)):
        rows[:,13+i*12:25+i*12]=v
    rows.flags.writeable=False
    jobs=[]
    for sheet,row in zip(art.sheets,rows):
        key=row.tobytes()
        if getattr(sheet,'last_input',None)==key:
            jobs.append(None)
        else:
            jobs.append(art.pool.submit(compute,sheet,row[:13],row[13:].reshape(7,12)))
            sheet.last_input=key
    return jobs

def target(s,slot,n):
    # Allocate the *next* private Vt buffer only. Never reuse published
    # memory, including on an exact no-change comparison against the stage.
    pair=s.scratch[slot]
    if pair is None:
        from pxr import Vt,Gf
        dst=Vt.Vec3fArray(n)
        dst[0]=Gf.Vec3f(1.,2.,3.)
        view=np.asarray(dst)
        if (view.dtype!=np.float32 or view.shape!=(n,3) or not view.flags.c_contiguous
                or getattr(view.base,'obj',None) is not dst or tuple(view[0])!=(1.,2.,3.)):
            dst,view=None,np.empty((n,3),np.float32)
        pair=s.scratch[slot]=(dst,view)
    return pair

def reserve(sheets):
    # Storage only, no inputs for the next tick. Done while Kit uses
    # the current *different* Vt arrays. Dispatch always joins this job.
    for s in sheets:
        for slot in (0,1):
            if s.scratch[slot] is None:target(s,slot,len(s.data)*2)

def compute(s,state,fields):
    # Inner colour saturates at 46/67 C. With those interpolation
    # endpoints all saturated to the same side, only thermometry changes.
    old=getattr(s,'input_fields',None)
    prev=getattr(s,'last_output',None)
    n=len(s.data)
    if old is not None and np.array_equal(old[0],state):
        before=old[1]
        if np.array_equal(before,fields):return prev
        if (np.array_equal(before[2:],fields[2:]) and
            (state[0]<=1.e-6 or np.array_equal(before[1],fields[1]) or
             (before[1].min()>=67 and fields[1].min()>=67) or
             (before[1].max()<=46 and fields[1].max()<=46))):
            temp=np.empty(2*n)
            kernel(n,*s.const_ptrs,state.ctypes.data,fields.ctypes.data,None,None,temp.ctypes.data,
                   None,None,*s.work_ptrs,2,None,None,None,None)
            temp.flags.writeable=False
            s.input_fields=(state,fields)
            s.last_output=(*prev[:2],temp,*prev[3:])
            return s.last_output
    pts=np.empty((2*n,3));temp=np.empty(2*n);cooked=np.empty(n);stats=np.empty(7)
    rebuild=old is None or state[:2].tobytes()!=old[0][:2].tobytes()
    previous=(None,None,None) if prev is None else (prev[0].ctypes.data,prev[5].ctypes.data,prev[1].ctypes.data)
    xyz,display=target(s,0,2*n)
    rgb,color=target(s,1,2*n)
    changed=kernel(n,*s.const_ptrs,state.ctypes.data,fields.ctypes.data,pts.ctypes.data,
                   color.ctypes.data,temp.ctypes.data,cooked.ctypes.data,stats.ctypes.data,
                   *s.work_ptrs,int(rebuild),display.ctypes.data,*previous)
    if not changed&1:pts=prev[0]
    from .geometry import vf
    if changed&2:
        s.scratch[0]=None
        s.vt_points=xyz if xyz is not None else vf(display)
        if xyz is None:display=np.asarray(s.vt_points)
    else:display=prev[5]
    if changed&4:
        s.scratch[1]=None
        s.vt_color=rgb if rgb is not None else vf(color)
        if rgb is None:color=np.asarray(s.vt_color)
    else:color=prev[1]
    pts.flags.writeable=False
    temp.flags.writeable=False
    s.input_fields=(state,fields)
    s.last_output=(pts,color,temp,cooked,stats,display)
    return s.last_output

def commit(art,s,result):
    j=s.j;k=art.k
    pts,color,temp,cooked,stats,display=result
    old=getattr(s,'submitted',None)
    if old is not result:
        for i,prop in enumerate((s.spec,s.coat,s.clearwidth)):
            if old is None or np.float32(stats[i])!=np.float32(old[4][i]):prop.Set(float(stats[i]))
        if old is None or display is not old[5]:s.point_attr.Set(s.vt_points)
        if old is None or color is not old[1]:s.color_attr.Set(s.vt_color)
        s.submitted=result
    if old is not result or s.indexed_hits!=len(k.scatter.deposits[j]):
        s.deposit(art,pts[:len(cooked)],temp[:len(cooked)],cooked)
    art.fields[s.path]=(pts,temp)
    art.skin.append(dict(roll=int(j),pickup_g=float(k.coat[j]),wet_fraction=stats[3],
        surface_roughness=stats[0],max_film_mm=stats[4],meniscus_mm=stats[5],
        support_gap_mm=stats[6] if k.normal[j]>.005 else None))
