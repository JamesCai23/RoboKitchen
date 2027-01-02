"""Spatial batches of entire physical halves. No culling or surface approximation."""
import numpy as np
from pxr import Vt
from face_order import topology

GROUPS=6
PER=360//GROUPS

def reference(sides):
    # Each triangle uses just one material half, including both cut caps.
    f=topology(sides)
    return np.ascontiguousarray(f[f[:,0]<PER*61*sides],np.int32)

def components(a,order):
    # Re-index detached *final float32* triples. No arithmetic on vertex data.
    a=np.asarray(a).reshape(360,-1,3)
    assert a.dtype==np.float32 and a.flags.c_contiguous
    for group,which in enumerate(order.reshape(GROUPS,PER)):
        v=Vt.Vec3fArray(PER*a.shape[1])
        out=np.asarray(v)
        # Same writable-private-array contract as StrandSurface.allocate.
        if out.flags.c_contiguous and not out.flags.owndata and out.base is not None and out.dtype==a.dtype:
            if not out.flags.writeable:
                import ctypes as ct
                ptr=ct.cast(out.ctypes.data,ct.POINTER(ct.c_float))
                out=np.ctypeslib.as_array(ptr,shape=(out.size,)).reshape(out.shape)
            np.take(a,which,axis=0,out=out.reshape(PER,-1,3),mode='clip')
        else:v=Vt.Vec3fArray.FromNumpy(a[which].reshape(-1,3))
        yield group,v

class Scatter:
    def __init__(self):
        self.order=None
        self.sides=12
        self.keys={}
        for s in (8,12):
            f=reference(s)
            self.keys[s]=(Vt.IntArray.FromNumpy(f.ravel()),
                          Vt.IntArray.FromNumpy(np.full(len(f),3,'i4')))
    def publish(self,r,sides,order,probe):
        # Construct all three channels directly in brand-new private Vt
        # allocations. No live scene or previously published buffer is writable.
        from batch import kernel,P,c_int,ptr
        if getattr(self,'direct_order',None) is not order:
            assert order.shape==(360,) and np.array_equal(np.sort(order),np.arange(360))
            self.direct_order=order
            inverse=np.argsort(order)
            self.which=inverse//PER
            self.local=(inverse%PER).astype(np.uintp)[:,None]
            self.fill=kernel('batch_skin',c_int,*([P]*6))
        assert sides in (8,12)
        count=PER*61*sides
        edits=[(j,i,Vt.Vec3fArray(count))for i in range(3) for j in range(GROUPS)]
        view=[np.asarray(v)for _,_,v in edits]
        assert all(a.dtype==np.float32 and a.shape==(count,3) and a.flags.c_contiguous and
                   not a.flags.owndata and a.base is not None for a in view)
        dest=np.array([a.ctypes.data for a in view],np.uintp).reshape(3,GROUPS).T
        pointers=np.ascontiguousarray(dest[self.which]+self.local*(61*sides*12),np.uintp)
        fields=r.x,r.u,r.sauce,r.phase
        assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in fields)
        assert [a.size for a in fields]==[14040,4680,4680,360]
        assert probe.dtype==np.float32 and probe.shape==(263520,3) and probe.flags.c_contiguous
        self.fill(sides,*ptr(*fields,probe,pointers))
        if self.sides!=sides:
            self.sides=sides
            for j in range(GROUPS):
                edits.extend((j,i,v)for i,v in enumerate(self.keys[sides],3))
        return edits
    def changed(self,channels,surface,order):
        if self.order is not order:
            assert order.shape==(360,) and np.array_equal(np.sort(order),np.arange(360))
            self.order=order
            # Publish every channel, including a formerly constant colour,
            # when the observed service split changes the material indexing.
            channels=list(enumerate(surface.previous))
        edits=[]
        for i,value in channels:
            if i<3:
                edits.extend((j,i,part)for j,part in components(value,order))
        if self.sides!=surface.sides:
            self.sides=surface.sides
            for j in range(GROUPS):
                edits.extend((j,i,v)for i,v in enumerate(self.keys[self.sides],3))
        return edits
