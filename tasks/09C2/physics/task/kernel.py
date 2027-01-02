"""Unchanged mesh topology and crack law, fused vertex loops for unloaded dough."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pxr import Sdf,Gf
from pathlib import Path
import numpy as np
from .scene import vectors
lib=ct.CDLL(str(Path.cwd()/'skin.so'))
for k,args in [('evaluate','ip'),('nearest','ipippp'),('register_rays','ipppp')]:
    f=getattr(lib,k);f.argtypes=[ct.c_int if a=='i' else ct.c_void_p for a in args];f.restype=None

lib.translated.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
lib.translated.restype=ct.c_int
lib.bearing.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
lib.bearing.restype=None
lib.conduction.argtypes=[ct.c_int,ct.c_void_p,ct.c_double,ct.c_void_p]
lib.conduction.restype=None

def closest(v,points):
    v=np.ascontiguousarray(v,'d')
    points=np.ascontiguousarray(points,'d')
    i=np.empty(len(points),'i');d=np.empty(len(points),'d')
    lib.nearest(len(v),v.ctypes.data,len(points),points.ctypes.data,i.ctypes.data,d.ctypes.data)
    return i,d

def prepare(skin):
    skin.fixed=[];skin.handles={}
    def attach(obj,zone):
        skin.handles[id(obj)]=(obj.GetPointsAttr(),obj.GetDisplayColorPrimvar(),str(obj.GetPath()),zone)
    for o,inside,side,p,rad,g,hump,fissure,seam,scale,relief,cav,chisel in skin.blocks:
        u=p[:,2]
        rim=np.clip((rad-.61+.08*g+.06*hump)/.38,0,1)
        zone=np.where(u<.13,1,np.where((rad>.775)|(u<.36),0,3))
        data=np.column_stack((p,g,hump,fissure,rim,chisel,np.clip((u-.23)*2,0,1),
                              np.clip(u*4,0,1),zone,.21*rim+.11*g-.10*hump+.09*chisel))
        attach(o,zone);attach(inside,np.full(len(scale),2))
        col=np.array([.79,.54,.276])*(1-.53*cav[:,None]-.12*abs(relief[:,None])*8)
        inside.GetDisplayColorPrimvar().Set(vectors(np.clip(col,.003,1.)))
        skin.fixed.append((o,inside,side,np.ascontiguousarray(data),seam.astype('i'),scale,relief))
    skin.chips=[]
    for o,coords,centers,side,shade,zone in skin.bits:
        attach(o,np.full(len(coords),zone))
        skin.chips.append((o,np.ascontiguousarray(np.column_stack((centers,coords,side,shade)))))
    skin.last=None

    # One topology per ID, with no area or visible food until actual pickup.
    # Native segmentation can register all six persistent paths before exposure.
    parts=[]
    for _,_,_,data,seam,scale,relief in skin.fixed:
        parts.extend([(len(data),data.ctypes.data,0,0,0),
                      (len(scale),scale.ctypes.data,len(seam),seam.ctypes.data,relief.ctypes.data)])
    parts.extend((len(data),data.ctypes.data,0,0,0) for _,data in skin.chips)
    skin.parts=np.array(parts,dtype=np.uintp)
    size=sum(row[0] for row in parts)
    skin.points=np.zeros((size,3),'f')
    skin.colors=np.zeros_like(skin.points)
    skin.dirty=np.zeros(6,'u1')
    skin.views=[]
    start=0
    for j,(v,d,path,zone) in enumerate(skin.handles.values()):
        end=start+len(zone)
        region=slice(start,end)
        skin.views.append((v,d,path,np.ascontiguousarray(zone,'u1'),region))
        v.Set(vectors(skin.points[region]))
        if j not in (1,3):d.Set(vectors(skin.colors[region]))
        start=end
    assert start==size
    skin.fields=[]


class Surfaces:
    def __init__(self):
        # Start before the main thread narrows its affinity to the control core.
        # Worker threads never touch USD or advance a physical state.
        from threading import Barrier
        self.prepared=None
        ready=Barrier(8)
        self.pool=ThreadPoolExecutor(8,thread_name_prefix='cookie')
        warm=[self.pool.submit(ready.wait) for _ in range(8)]
        for job in warm:job.result()

    def begin(self,skins,b):
        # Start from this control's already solved state. The numerical
        # workers never touch USD and finish before publishing any vertex.
        if self.prepared is not None:raise RuntimeError('surface work already submitted')
        if not b.n:return
        s=np.column_stack((b.pos,b.radius(),b.thick(),b.spread,b.damage,b.crack,b.melt,b.brown,b.set))
        jobs=[];changed=[];contact=[]
        for skin in skins[:b.n]:
            i=skin.i
            if b.indent[i]>0 or (b.contact_tip is not None and b.contact_tip[0]==i):
                contact.append(skin)
                continue
            state=s[i].tobytes()
            prev=skin.last
            if state==prev:continue
            # Only crack, browning and set affect skin colour. Chocolate
            # responds to melt. The crumb colours belong to fixed pore anatomy.
            crust=prev is None or state[56:64]!=prev[56:64] or state[72:]!=prev[72:]
            chips=prev is None or state[64:72]!=prev[64:72]
            world=np.empty(skin.points.shape,'d')
            changed.append((skin,state,world))
            jobs.append((skin.parts.ctypes.data,s[i].ctypes.data,world.ctypes.data,
                         skin.points.ctypes.data,skin.colors.ctypes.data,skin.dirty.ctypes.data,
                         prev is None,int(crust)+2*int(chips)))
        pending=[]
        args=None
        if jobs:
            args=np.asarray(jobs,np.uintp)
            if len(jobs)<4:lib.evaluate(len(jobs),args.ctypes.data)
            else:
                # Short, ordered two-body blocks let the main thread publish
                # complete geometry while later independent vertices run.
                for i in range(0,len(jobs),2):
                    chunk=args[i:i+2]
                    pending.append(self.pool.submit(lib.evaluate,len(chunk),chunk.ctypes.data))
        # Retain pointer owners through worker completion.
        self.prepared=(s,args,pending,contact,changed)

    def update(self,skins,b):
        if self.prepared is None:self.begin(skins,b)
        if self.prepared is None:return
        s,args,pending,contact,changed=self.prepared
        self.prepared=None
        # Loaded faces use the original world-space local steel and punch law.
        # paint() invalidates last, forcing a full commit after contact.
        for skin in contact:skin.paint(b)
        from pxr import Vt
        pack=Vt.Vec3fArray.FromNumpy
        with Sdf.ChangeBlock():
            for index,(skin,state,world) in enumerate(changed):
                if pending and not index%2:pending[index//2].result()
                skin.fields=[]
                # World vertices and all tints are freshly computed above.
                # The current support may have induced pure rigid motion.
                # Keep the six prim paths, with a per-coordinate equality
                # guard on the single common native translation. No epsilon.
                here=b.pos[skin.i]
                reuse=False
                if skin.anchor is not None:
                    delta=(here-skin.anchor).astype('f')
                    if np.array_equal(here-skin.anchor,delta):
                        reuse=bool(lib.translated(len(skin.points),skin.resident.ctypes.data,
                                                  skin.points.ctypes.data,delta.ctypes.data))
                restore=skin.offset
                if reuse:
                    skin.translation.Set(Gf.Vec3d(*map(float,delta)))
                    skin.offset=True
                    skin.reused+=1
                else:
                    if restore:skin.translation.Set(Gf.Vec3d(0.))
                    skin.offset=False
                    skin.anchor=here.copy()
                    if not hasattr(skin,'resident'):skin.resident=np.empty_like(skin.points)
                    np.copyto(skin.resident,skin.points)
                    skin.uploads+=1
                for flags,(v,d,path,zone,r) in zip(skin.dirty.tolist(),skin.views):
                    if not reuse and (restore or flags&1):v.Set(pack(skin.points[r]))
                    if flags&2:d.Set(pack(skin.colors[r]))
                    skin.fields.append((path,world[r],zone))
                skin.last=state
