"""Separate the icing on the two loaded pancakes from independent supports.

A finite-volume cell never changes physical identity. Each of the two mesh
indices below points back to its original bed row. The thermal field is sampled
from the live solver even for a mechanically stationary receiver.
"""
from types import SimpleNamespace
import numpy as np
from .sugar import CrystalMesh, crystal_template, topology
from .surfaces import Surface


class Supported:
    """Immutable positions, pigment and topology, with one current T per cell."""
    def __init__(self,shape,T):
        self.geometry=shape
        self.placement=None
        self.optical_source=None
        self.faces=shape.faces
        self.cell_C=np.ascontiguousarray(T,dtype='f4')
        self.cell_C.flags.writeable=False

    @property
    def a(self):
        # Expanded ten-channel mesh for inspection and the general camera.
        values=self.geometry.a.copy()
        values.reshape(-1,14,10)[:,:,6]=self.cell_C[:,None]
        values.flags.writeable=False
        return values


class Patch:
    def __init__(self,library,bed,index):
        self.index=index
        self.kernel=CrystalMesh(library)
        self.template=crystal_template()
        self.faces=None
        self.static=None
        self.conditions=None
        # Neighbours are always on the same physical receiver. Missing edges
        # retain -1, including every exposed boundary next to the cut.
        mapping=np.full(bed.count+1,-1,'i4')
        mapping[index]=np.arange(len(index),dtype='i4')
        links=bed.neighbours[index]
        local=mapping[links]
        if not np.array_equal(local>=0,links>=0):
            raise RuntimeError('cross-support crystal edge')
        self.bed=SimpleNamespace(count=len(index),points=bed.points[index],sites=bed.sites[index],
                                 fields=bed.fields[index],neighbours=local,mass=bed.mass[index])
        self.receivers=set(self.bed.sites.tolist())

    def shape(self,s,coating=None):
        b=self.bed
        b.temp=s.sugar_layer.temp[self.index]
        # The same receiver geometry and optical transfer inputs are required.
        # Temperature never participates in this cache.
        if coating is None:
            key=tuple((r.id,*r.p,r.thickness,r.bend,r.face,r.set.tobytes(),r.brown.tobytes())
                      for r in s.rounds if r.id in self.receivers)
            if self.static is not None and key==self.conditions:
                return Supported(self.static,b.temp)
        source=SimpleNamespace(sugar_layer=b,rounds=s.rounds,bite=s.bite)
        pts,col,split,offset=self.kernel.receivers(source)
        if self.faces is None:
            self.faces=topology(b.neighbours,split)
            self.faces.flags.writeable=False
        values=self.kernel.vertices(self.template,pts,b,col,split,offset)
        if coating is not None:
            coating.apply(s.pickup,values,split,s.bite,s.landing,self.sites,self.parent)
            return Surface(values,self.faces)
        if np.any(split):
            raise RuntimeError('separated icing on an independent receiver')
        values.flags.writeable=False
        self.conditions=key
        self.static=Surface(values,self.faces)
        return Supported(self.static,b.temp)


class Serving:
    def __init__(self,s,lib):
        self.source=s.sugar_layer
        self.pickup=s.pickup
        bed=self.source
        self.layout={k:getattr(bed,k)[:bed.count].copy()
                     for k in ('mass','sites','fields','neighbours','points')}
        contact=s.pickup.bed_mask.copy()
        contact[s.pickup.sites]=True
        self.supported=Patch(lib,bed,np.flatnonzero(~contact))
        active=self.loaded=Patch(lib,bed,np.flatnonzero(contact))
        active.sites=np.flatnonzero(active.bed.sites==s.pickup.base.r.id)
        active.parent=active.bed.sites==s.bite.parent.id

    def matches(self,s):
        b=s.sugar_layer
        return (self.source is b and self.pickup is s.pickup and
                all(np.array_equal(v,getattr(b,k)[:b.count]) for k,v in self.layout.items()))

    def emit(self,s,coating,meshes):
        meshes['Powder']=self.supported.shape(s)
        meshes['PowderContact']=self.loaded.shape(s,coating)
