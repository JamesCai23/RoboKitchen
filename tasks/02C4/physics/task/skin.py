"""Render the original 12-sided, five-ring-per-edge material surface in float32 USD precision."""
import numpy as np
import ctypes as ct
same_bytes=ct.CDLL(None).memcmp
same_bytes.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
same_bytes.restype=ct.c_int
from ctypes import c_void_p
import linecontact
RINGS=5
SIDES=12
native=linecontact.lib.skin
native.argtypes=[c_void_p]*7
native.restype=None
wide=linecontact.lib.skin_wide
wide.argtypes=[c_void_p]*8
wide.restype=None
def noodle_skin(rod,out=None):
    assert rod.k==13 and rod.n==180
    if out is None:out=tuple(np.empty((263520,3),dtype=np.float32) for _ in range(3))
    source=rod.x,rod.u,rod.sauce,rod.phase
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in source)
    native(*(a.ctypes.data for a in (*source,*out)))
    return out

from ctypes import c_int
update=linecontact.lib.tissue
update.argtypes=[c_int]+[c_void_p]*9
update.restype=None

class Tissue:
    def __init__(self,k):
        self.kind=np.select([k.meat,k.veg,k.fungus],[1,2,3],0).astype('i4')
        self.offset=np.cumsum([0]+[len(p['vertices']) if m else 0 for p,m in zip(k.parts,self.kind)],dtype='i4')
        self.source=[np.ascontiguousarray(np.vstack([p[key] for p,m in zip(k.parts,self.kind) if m]),float)
                     for key in ('vertices','base')]
        assert all(a.shape==(self.offset[-1],3) for a in self.source)
        self.values=[a.astype('f') for a in self.source]
        self.state=np.zeros((len(k.parts),3))
        self.previous=np.full((2,len(k.parts),3),np.nan)
        # Bounds for the optical error checks in tissue(). If a future
        # mesh exceeds this scale, the tolerances must be re-derived.
        for i in np.flatnonzero(self.kind):
            a,b=self.offset[i:i+2]
            assert abs(self.source[0][a:b]).max() < (.020 if self.kind[i]==1 else .070)
            assert abs(self.source[1][a:b]).max() < 2.
        self.dirty=np.zeros(len(k.parts),np.uint8)
        self.args=[a.ctypes.data for a in (self.kind,self.offset,*self.source,self.state,
                                            self.previous,*self.values,self.dirty)]
    def sample(self,k):
        # Fields for meat, vegetable and fungus, respectively.
        self.state[:,0]=np.where(k.meat,k.setmeat,np.where(k.veg,k.veg_soft,k.collapse))
        self.state[:,1]=np.where(k.meat,k.brown,np.where(k.veg,k.glaze,k.water_deficit))
        self.state[:,2]=np.where(k.meat,k.water_deficit,k.soft)
        return self.state.copy()
    def edits(self,attrs,state):
        from pxr import Vt
        args=self.args.copy()
        args[4]=state.ctypes.data
        update(len(self.kind),*args)
        result=[]
        for i in np.flatnonzero(self.dirty):
            a,b=self.offset[i:i+2]
            for j,attr in enumerate(attrs[i]):
                if self.dirty[i]&(1<<j):
                    result.append((attr,Vt.Vec3fArray.FromNumpy(self.values[j][a:b])))
        return result

class StrandSurface:
    """One unshared Vt allocation per changed channel. Never recycle a published array."""
    def __init__(self,r,initial):
        from pxr import Vt
        self.array=Vt.Vec3fArray
        self.previous=initial
        self.count=initial[0].shape[0]
        self.sides=12
        self.probe=np.empty_like(initial[0])
        self.phase=r.phase
        self.dry=not r.sauce.any()
        self.inputs=tuple(a.copy() for a in (r.x,r.u,r.sauce,r.phase))
        # GfVec3f is an interleaved float triple. Validate the native output
        # ABI on private reset geometry before using it on the stage.
        self.direct=False
        try:
            arrays,views=self.allocate(True)
            noodle_skin(r,views)
            if all(np.array_equal(np.asarray(v),a) for v,a in zip(arrays,initial)):
                self.direct=True
        except (ValueError,TypeError,BufferError):
            pass
        print('SURFACE_DIRECT',self.direct,self.count,flush=True)
    def allocate(self,color):
        # The C++ constructor writes only into brand new, mutable, private
        # Vt arrays. The NumPy overlays are read-only (comparison/clearance).
        # No Set() or Vt copy is allowed until native construction is done.
        arrays=tuple(self.array(self.count) if i!=1 or color else None for i in range(3))
        views=tuple(np.asarray(v) if v is not None else None for v in arrays)
        for a in views:
            if a is not None and (a.shape!=(self.count,3) or a.dtype!=np.float32
                    or not a.flags.c_contiguous or a.flags.owndata or a.base is None):
                raise BufferError('Vt storage layout')
        return arrays,views
    def build(self,r,sides=12):
        assert sides in (8,12)
        changed=sides!=self.sides
        self.sides=sides
        self.count=360*61*sides
        source=r.x,r.u,r.sauce,r.phase
        # Exact source check covers the whole transported frame, moisture,
        # underside film tint and phase. A changing position can change all
        # three output channels, even at constant uptake.
        if not changed and all(a.shape==b.shape and a.dtype==b.dtype and a.flags.c_contiguous and
               not same_bytes(a.ctypes.data,b.ctypes.data,a.nbytes)
               for a,b in zip(source,self.inputs)):
            return [],self.previous[0] if sides==12 else self.probe
        for a,b in zip(source,self.inputs):np.copyto(b,a)
        dry=not r.sauce.any()
        # Without film the per-ring colour is a function of the fixed phase alone.
        color=changed or not (dry and self.dry and r.phase is self.phase)
        if self.direct:
            arrays,views=self.allocate(color)
        else:
            arrays=(None,)*3
            views=tuple(np.empty((self.count,3),np.float32) if i!=1 or color else None for i in range(3))
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in source)
        args=[a.ctypes.data if a is not None else None for a in (*source,*views)]
        if sides==12:native(*args)
        else:wide(*args,self.probe.ctypes.data)
        edits=[]
        last=list(self.previous)
        for i,a in enumerate(views):
            if a is None:continue
            # The views are C-contiguous float32 triples of fixed length.
            # Compare in place, with an early exit at the first changed byte.
            if not changed and not same_bytes(a.ctypes.data,last[i].ctypes.data,a.nbytes):continue
            last[i]=a
            edits.append((i,arrays[i] if arrays[i] is not None else self.array.FromNumpy(a)))
        self.previous=tuple(last)
        self.dry=dry
        self.phase=r.phase
        return edits,views[0] if sides==12 else self.probe

def dynamic(m,surface,cache):
    """Charge and stream can move with constant topology or disappear."""
    from pxr import Vt
    visible=surface is not None
    if cache.get('visible')!=visible:
        m.GetVisibilityAttr().Set('inherited' if visible else 'invisible')
        cache['visible']=visible
    if not visible:return None
    pts,faces,report=surface
    if len(faces)!=cache.get('count'):
        m.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
        cache['count']=len(faces)
    for key,value,create,cast in (
        ('points',np.ascontiguousarray(pts,'f'),m.CreatePointsAttr,Vt.Vec3fArray),
        ('faces',np.ascontiguousarray(faces.ravel(),np.int32),m.CreateFaceVertexIndicesAttr,Vt.IntArray),
        ('bounds',np.array([pts.min(0),pts.max(0)],'f'),m.CreateExtentAttr,Vt.Vec3fArray)):
        if key not in cache or not np.array_equal(value,cache[key]):
            create().Set(cast.FromNumpy(value))
            cache[key]=value
    return report


class OpticalMesh:
    """One prim and one material. Only radial tessellation changes with projected scale."""
    def __init__(self,r,initial,faces):
        from face_order import FaceOrder,topology
        from pxr import Vt
        self.surface=StrandSurface(r,initial)
        coarse=topology(8)
        self.orders={s:FaceOrder(f,r.x,s) for s,f in ((8,coarse),(12,faces))}
        self.counts={s:Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32))
                     for s,f in ((8,coarse),(12,faces))}
    def radial_count(self,r,lens):
        sides=12
        if lens is not None:
            eye,forward=lens
            # Hermite correction <=0.62 mm. Bound all rings, including caps.
            radius=.0009*(1+.28*r.u.max())
            depth=(r.x.reshape(-1,3)@forward).min()-eye@forward-.00062-radius
            # 960 px focal length and worst-case perspective Jacobian
            # over the sensor diagonal. Octagon sagitta bounds the change
            # from the inscribed dodecagon, retaining smooth radial normals.
            if depth>0 and 1.23*960*.076121*radius < .52*depth:sides=8
        return sides
    def build(self,r,lens):
        sides=self.radial_count(r,lens)
        # Each bundle has a persistent local triangle stream, including
        # both end caps. The optical scale test above is unchanged.
        return self.surface.build(r,sides)
