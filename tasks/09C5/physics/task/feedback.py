"""Per-world buffers. Never reuse a force or a contact across substeps."""
import ctypes as ct
import numpy as np
from .finish import _lib
D=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
_span=_lib.contact_span
_span.argtypes=[ct.c_int,D,ct.c_int,I,D,D,D,ct.c_double,D]
_span.restype=ct.c_int
_force=_lib.feedback
_force.argtypes=[ct.c_int]*5+[ct.c_void_p]*11
_force.restype=None
_resolve=_lib.resolve_tools
_resolve.argtypes=[ct.c_int]+[ct.c_void_p]*8
_resolve.restype=ct.c_double

class Feedback:
    def __init__(self,w):
        self.n=len(w.names)
        self.ids=(self.n,*(w.index[k] for k in ('sticks','strainer','skimmer')))
        self.inertia=np.ascontiguousarray(w.inertia,dtype='d')
        self.mass=np.ascontiguousarray(w.mass,dtype='d')
        self.force,self.torque,self.reaction=np.empty((3,self.n,3))
        # Native get_masses() and zeros_like(mass) may be float32. Retain
        # the rounded live contents and widen once per loaded control.
        self.contents=np.ascontiguousarray(w.contents,dtype='d')
        self.drive=np.empty(3)
        # Private stable buffers. Refresh control goals per tick, and both
        # measured channels per substep, including when native tensors are float32.
        self.p=np.empty((self.n,7))
        self.v=np.empty((self.n,6))
        self.goal=np.empty_like(self.force)
        self.quat=np.empty((self.n,4))
        self.f32,self.t32=np.empty((2,self.n,3),'f')
        self.actuator,self.load=np.zeros((2,self.n,3))
        self.inputs=tuple(a.ctypes.data for a in (self.p,self.v,self.goal,self.quat,
            self.mass,self.contents,self.inertia,self.force,self.torque,self.reaction,self.drive))
        self.limits=tuple(a.ctypes.data for a in (self.force,self.torque,self.reaction,self.v,
            self.actuator,self.load,self.f32,self.t32))
        self.out=np.empty(2)
        self.edges=[]
        for h,edges in zip(w.scene.hulls,w.paper_edges):
            ix=np.full(len(h.points),-1,dtype=np.int32)
            ix[h.vertices]=np.arange(len(h.vertices))
            mapped=ix[edges]
            if mapped.min()<0:raise ValueError('non-hull edge')
            self.edges.append(np.unique(np.sort(mapped,axis=1),axis=0))
        assert self.mass.size==self.n and self.inertia.shape==(self.n,3,3)

    def begin(self,w):
        self.goal[:]=w.targets
        self.quat[:]=w.orient
        self.contents[:]=w.contents
        self.actuator.fill(0.)
        self.load.fill(0.)

    def tools(self,w,p,v):
        self.p[:]=p
        self.v[:]=v
        _force(*self.ids,w.grip is not None,*self.inputs)
        return self.force,self.torque,self.reaction,self.drive

    def resolve(self):
        return _resolve(self.n,*self.limits)

    def bounds(self,w,j,rot,delta,radius):
        pts=w.hull[j]
        edges=self.edges[j]
        assert pts.shape[1:]==(3,) and rot.shape==(3,3) and delta.shape==w.axis.shape==(3,)
        status=_span(len(pts),pts,len(edges),edges,rot,delta,w.axis,radius,self.out)
        if status==0:return 0.,0.
        if status>0:return self.out[0],self.out[1]

class ForceBatch:
    """Own fixed, contiguous numeric buffers for repeated indexed loads.

    The installed NumPy frontend constructs identical descriptors each call.
    Bind them once when supported. The values change before every application.
    """
    def __init__(self,view,ids,forces,torques=None):
        self.view=view
        self.ids=ids
        self.f=forces
        self.t=torques
        arrays=(forces,torques,ids)
        assert ids.dtype==np.uint32 and ids.flags.c_contiguous and ids.size in (1,view.count)
        assert ids.max()<view.count
        for a in arrays[:2]:
            if a is not None:
                assert a.shape==(view.count,3) and a.dtype==np.float32 and a.flags.c_contiguous
        self.apply=getattr(getattr(view,'_backend',None),'apply_forces_and_torques_at_position',None)
        desc=getattr(getattr(view,'_frontend',None),'get_tensor_desc',None)
        if self.apply and desc:
            self.args=(desc(forces),None if torques is None else desc(torques),None,desc(ids),True)
        else:
            self.apply=None

    def send(self):
        if self.apply is None:
            self.view.apply_forces_and_torques_at_position(self.f,self.t,None,self.ids,True)
        elif not self.apply(*self.args):
            raise RuntimeError('PhysX failed to apply indexed loads')
