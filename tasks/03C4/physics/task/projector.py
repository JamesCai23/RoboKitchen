"""Fast mapping from the instantaneous finite-volume fields to live USD and aligned sensors."""
import ctypes
import numpy as np
from pxr import UsdGeom,UsdShade,Sdf,Vt
from .anatomy import Mesh
from .fork_surface import KnifeRim, lip_profile
from .stage import array,ints,write_geometry,attribute,FT,fibre_uv
from .objects import oil,dry

CORNERS=np.indices((2,2,2)).reshape(3,-1).T.astype(bool)

def packed(x):return np.ascontiguousarray(x,np.int32)
def doubles(x):return np.ascontiguousarray(x,np.float64)
def keys(points):
    q=np.rint((points+.5)*1.e6).astype(np.int64)
    code=(q[:,0]<<42)+(q[:,1]<<21)+q[:,2]
    return packed(np.unique(code,return_inverse=True)[1].ravel())

class Projection:
    def __init__(self,lib,f):
        self.lib=lib
        lib.tissue_samples.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*15+[ctypes.c_int]+[ctypes.c_void_p]*2
        lib.tissue_samples.restype=None
        lib.smooth.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*4
        lib.smooth.restype=None
        self.f=f
        from .fibrils import fixed_pigment
        fixed_pigment(f)
        self.pigment=doubles(f.optics)
        self.display=None
        lib.visible_buffer.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*11
        lib.visible_buffer.restype=None
        m=f.base
        self.uv=np.asarray(fibre_uv(m.uvw,int(f.key[-2:])))
        lib.compact_faces.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*3
        lib.compact_faces.restype=ctypes.c_int
        lib.refresh_normals.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
        lib.refresh_normals.restype=ctypes.c_int
        lib.weld_surface.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3
        lib.weld_surface.restype=None
        self.lip=doubles(lip_profile(f))
        # A vertex only sees the two gaps adjacent to its myotome.
        # Retain complete geometry in the material model and a sparse index
        # of the extra vertices that could enter the display at a fracture.
        shell=np.zeros(len(m.xyz),bool)
        shell[m.face[~f.inside]]=True
        self.shell=packed(np.flatnonzero(shell))
        self.internal=[packed(np.flatnonzero((~shell)&(m.block==j))) for j in range(f.shape[1])]
        self.lookup=f.lookup
        self.weights=f.coefficients
        lib.sample_T.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
        lib.sample_T.restype=None
        self.orig=doubles(np.column_stack((m.xyz,m.rgb,m.rough,f.cook_map)))
        self.faces=packed(m.face)
        self.closed=np.ascontiguousarray(f.inside,np.uint8)
        self.normals=np.empty_like(m.xyz,np.float32)
        self.weld=keys(m.xyz)
        self.knife_rim=KnifeRim(f)
        self.xyz=np.empty_like(m.xyz,np.float32)
        self.rgb=np.empty_like(m.xyz,np.float32)
        self.rough=np.empty_like(m.rough,np.float32)
        self.C=np.empty_like(m.rough,np.float32)
        self.faces_out=np.empty_like(self.faces)
        self.compacted=np.empty_like(self.faces)
        self.indices=np.empty(len(self.xyz),np.int32)
        self.published_faces=None
        self.bounds=None
        self.length=np.zeros(1,np.int32)
        self.shift=np.zeros(len(m.xyz))
        self.m=Mesh(self.xyz,None,self.rgb,self.rough,m.uvw,packed(m.region),packed(m.block))
        self.history=None
        self.old_gap=None
        self.grains=None
        self.grain_shape=None
        self.grain_sent=None
        self.grain_pose=None
        self.index=None
        self.bary=None
        self.local_grain=None
        self.grain_normals=None
        lib.crystals.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12
        lib.crystals.restype=None
        self.sparse=False
        self.exterior_only=False
        self.tick=-1
        self.generation=0
        self.sent=-1
        self.live_optics=False
        self.detail=np.zeros(4,np.float32)
        self.last_film=None
        self.finish_dirty=True
        self.last_nfaces=len(m.face)-int(f.inside.sum())
    def sample(self,tick,*,present=False):
        if tick==self.tick and (present or not self.sparse):return self.m,self.C
        full_refresh=not present and getattr(self,"sparse",False)
        self.sparse=present
        self.tick=tick
        f=self.f
        opened=int(f.gap.max()>0)
        # Omit only completely occluded interfaces whose opening has not
        # changed. A request for the complete body always evaluates all of it.
        ids=None
        n=len(self.xyz)
        unchanged=self.old_gap is not None and np.array_equal(f.gap,self.old_gap)
        self.exterior_only=bool(present and self.display is not None and unchanged)
        if self.exterior_only:
            ids=self.emitted.ctypes.data
            n=len(self.emitted)
        elif present:
            # When a gap changes the set of potentially visible walls is
            # rederived, even when the preceding frame had no visible slit.
            cols=np.flatnonzero(np.any(f.gap>0,axis=(0,2)))
            blocks=np.union1d(cols,cols+1)
            candidates=np.concatenate([self.shell]+[self.internal[j] for j in blocks])
            ids=candidates.ctypes.data
            n=len(candidates)
            self.shift.fill(0.)
        thickness=f.coat['olive_oil']/(910*f.area)+f.coat['juice']/(1000*f.area)
        # Reuse invariant topology only while the actual material and gap are unchanged.
        state=np.concatenate((f.set.ravel(),f.dry.ravel(),f.brown.ravel(),f.gap.ravel(),thickness.ravel()))
        if full_refresh or self.history is None or opened or not unchanged or not np.array_equal(state,self.history):
            self.history=state
            fields=f.cell_data()
            opening=doubles(np.pad(f.gap,((0,0),(1,1),(0,0))))
            args=(self.lookup,self.weights,self.faces,self.closed,self.orig,fields,opening,
                  self.xyz,self.rgb,self.rough,self.C,self.faces_out,self.length,self.shift)
            pigment=self.pigment.ctypes.data if np.any(f.set) else None
            lips=self.lip.ctypes.data if opened and f.work.any() else None
            self.lib.tissue_samples(n,0 if self.exterior_only else len(self.faces),
                *[a.ctypes.data for a in args],ids,opened,pigment,lips)
            # No optical approximation in the solver, on an opening or
            # on a change of film/deposition. The registered thermal field
            # is evaluated above on every vertex, including both wet lips.
            self.detail.fill(0)
            if self.live_optics and self.exterior_only and np.array_equal(thickness,self.last_film) and (
                    not f.grains or self.index is not None and len(f.grains)==len(self.index)):
                d=self.display
                values=(self.emitted,self.xyz,self.rgb,self.rough,d.xyz,d.rgb,d.rough,self.detail)
                self.lib.render_detail(n,*[q.ctypes.data for q in values])
            self.last_film=thickness
            self.finish_dirty=not self.detail[3]
            self.m.face=self.faces_out[:int(self.length[0])]
            self.generation+=1
        else:
            self.lib.sample_T(n,self.lookup.ctypes.data,self.weights.ctypes.data,f.temperature.ctypes.data,self.C.ctypes.data,ids)
        if f.grains:
            # Deposition is append-only. Each crystal retains its triangle and barycentric
            # weights. Only reuse its rigidly attached geometry if the tissue did not move.
            shape=(self.generation,len(f.grains))
            if self.index is None or len(f.grains)!=len(self.index):
                # Individual crystal shape is invariant after deposition. Keep
                # prism coordinates in the tangent frame of its support face.
                self.grains=f.grains_mesh(self.m,self.C)
                self.index=packed([g[2] for g in f.grains])
                self.bary=doubles([g[3] for g in f.grains])
                g,temp=self.grains
                self.grain_normals=np.empty_like(g.xyz,np.float32)
                smooth_args=(packed(g.face),np.ascontiguousarray(g.xyz,'f4'),
                             np.arange(len(g.xyz),dtype='i4'),self.grain_normals)
                self.lib.smooth(len(g.xyz),len(g.face),*[q.ctypes.data for q in smooth_args])
                weights=self.bary[:,:,None]
                tri=self.xyz[self.index].astype(np.float64)
                base=(tri*weights).sum(1)
                a,b,c=tri.transpose(1,0,2)
                N=np.cross(b-a,c-a)
                N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-13)
                X=np.cross(N,[0.,1.,0.])
                X/=np.maximum(np.linalg.norm(X,axis=1)[:,None],1e-13)
                basis=np.stack((X,np.cross(N,X),N),axis=2)
                self.local_grain=doubles((g.xyz.reshape(-1,10,3)-base[:,None])@basis)
                self.local_normal=doubles(self.grain_normals.reshape(-1,10,3)@basis)
            elif self.grain_shape!=shape:
                g,temp=self.grains
                args=(self.xyz,self.C,self.index,self.bary,self.local_grain,self.local_normal,g.xyz,temp,self.grain_normals,self.rgb,g.transmission,g.rgb)
                self.lib.crystals(len(self.index),*[a.ctypes.data for a in args])
            else:
                temp=(self.C[self.index]*self.bary).sum(1)
                self.grains=(self.grains[0],np.repeat(temp,10))
            self.grain_shape=shape
        return self.m,self.C
    def map_visible(self,tick):
        # CPU material calculation on one cut. No USD or simulator access.
        m,c=self.sample(tick,present=True)
        self.topology=False
        # Active vertices are exactly the union of currently referenced faces.
        # Retain all seam sides in the material model. Any newly exposed vertex
        # returns with its actual position, thermal state and material identity.
        if self.sent!=self.generation:
            gap_changed=self.old_gap is None or not np.array_equal(self.f.gap,self.old_gap)
            if self.display is None or (gap_changed and not np.array_equal(self.published_faces,m.face)):
                self.published_faces=m.face.copy()
                count=self.lib.compact_faces(len(self.xyz),len(m.face),m.face.ctypes.data,
                    self.indices.ctypes.data,self.compacted.ctypes.data)
                ids=self.emitted=self.indices[:count]
                faces=self.compacted[:len(m.face)]
                n=len(ids)
                def vectors():return np.empty((n,3),np.float32)
                def scalars():return np.empty(n,np.float32)
                self.display=Mesh(vectors(),faces,vectors(),scalars(),m.uvw[ids],m.region[ids],m.block[ids])
                self.display_normals=vectors()
                self.display_C=scalars()
                self.topology=True
            if gap_changed:
                # Vertices not referenced by any face contribute no normals.
                if self.f.gap.max()>0:
                    self.lib.weld_surface(len(self.emitted),self.emitted.ctypes.data,
                                          self.xyz.ctypes.data,self.weld.ctypes.data)
                self.old_gap=self.f.gap.copy()
            d=self.display
            prior=None if self.topology or gap_changed else d.xyz.ctypes.data
            smooth_args=(m.face,self.xyz,self.weld,self.normals,self.emitted)
            self.moved=self.lib.refresh_normals(len(self.xyz),len(m.face),len(self.emitted),
                *[q.ctypes.data for q in smooth_args],prior)
            if self.moved:self.knife_rim.apply(self.normals)
            # refresh_normals compared every emitted float32 position. When
            # none moved the topology and local shading normals also match.
            args=(self.emitted,self.xyz,self.normals,self.rgb,self.rough,self.C,
                  d.xyz if self.moved else None,self.display_normals,d.rgb,d.rough,self.display_C)
            self.lib.visible_buffer(len(self.emitted),*[q.ctypes.data if q is not None else None for q in args])
            if self.moved:
                self.extents=[[float(op(a)) for a in d.xyz.T] for op in (np.min,np.max)]
                lo,hi=self.extents
                self.bounds=np.column_stack((np.where(CORNERS,hi,lo),np.ones(8)))
        else:
            np.take(c,self.emitted,out=self.display_C)
        if self.grains and self.grain_sent!=self.grain_shape:
            # A change of substrate colour also increments generation. Only
            # geometry depends on the three support positions of each grain.
            pts=np.ascontiguousarray(self.grains[0].xyz,np.float32)
            self.grain_moved=(self.grain_pose is None or
                              not np.array_equal(pts,self.grain_pose[0]) or
                              not np.array_equal(self.grain_normals,self.grain_pose[1]))
            if self.grain_moved:
                self.grain_pose=(pts.copy(),self.grain_normals.copy())
                self.grain_extent=np.array([pts.min(axis=0),pts.max(axis=0)])
    def publish(self,stage,tick):
        if self.tick!=tick:raise RuntimeError('unsampled material')
        base='/Salmon/'+self.f.key
        g=UsdGeom.Mesh.Get(stage,base+'/tissue')
        if self.sent!=self.generation:
            d=self.display
            if self.topology:
                faces=d.face
                g.GetFaceVertexCountsAttr().Set(ints(np.full(len(faces),3,np.int32)))
                g.GetFaceVertexIndicesAttr().Set(ints(faces))
                prim=g.GetPrim()
                prim.GetAttribute('primvars:materialUVW').Set(array(self.display.uvw))
                prim.GetAttribute('primvars:st').Set(Vt.Vec2fArray.FromNumpy(self.uv[self.emitted]))
                prim.GetAttribute('primvars:tissueIndex').Set(ints(self.display.region))
                prim.GetAttribute('primvars:myotome').Set(ints(self.display.block))
            if self.moved:
                g.GetPointsAttr().Set(array(d.xyz))
                g.GetNormalsAttr().Set(array(self.display_normals))
                g.GetExtentAttr().Set(array(self.extents))
            if self.finish_dirty:
                g.GetPrim().GetAttribute('primvars:displayColor').Set(array(d.rgb))
                g.GetPrim().GetAttribute('primvars:roughness').Set(Vt.FloatArray.FromNumpy(d.rough))
            self.sent=self.generation
        if not self.live_optics:
            g.GetPrim().GetAttribute('primvars:temperature_C').Set(Vt.FloatArray.FromNumpy(self.display_C))
        if self.grains:
            path=base+'/deposits'
            dst=UsdGeom.Mesh.Get(stage,path)
            if not dst:
                dst=UsdGeom.Mesh.Define(stage,path)
                mat=UsdShade.Material.Get(stage,'/Salmon/Looks/Nonmetal')
                UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)
            if self.grain_sent is None or self.grain_sent[1]!=self.grain_shape[1]:
                write_geometry(dst,*self.grains,vertex_normals=self.grain_normals)
                if self.live_optics:dst.GetPrim().GetAttribute('primvars:temperature_C').Block()
            else:
                if self.grain_sent!=self.grain_shape:
                    if self.grain_moved:
                        dst.GetPointsAttr().Set(array(self.grain_pose[0]))
                        dst.GetNormalsAttr().Set(array(self.grain_pose[1]))
                        dst.GetExtentAttr().Set(array(self.grain_extent))
                    if self.finish_dirty:
                        dst.GetPrim().GetAttribute('primvars:displayColor').Set(array(self.grains[0].rgb))
                if not self.live_optics:
                    dst.GetPrim().GetAttribute('primvars:temperature_C').Set(
                        Vt.FloatArray.FromNumpy(np.ascontiguousarray(self.grains[1],np.float32)))
            self.grain_sent=self.grain_shape

class Fields:
    def __init__(self,lib,kitchen):
        self.visible={f.key:Projection(lib,f) for f in kitchen.fish}
        self.dose=kitchen.available.copy()
        self.mapping=None
    def bind_optics(self,stage):
        # NativeDelivery.project consumes current display_C and grains[1]
        # directly. The optical shader never reads temperature. Block the
        # reset value in the session so it cannot be mistaken for a live probe.
        for p in self.visible.values():
            p.lib.render_detail.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*8
            p.lib.render_detail.restype=None
            p.live_optics=True
            stage.GetPrimAtPath('/Salmon/'+p.f.key+'/tissue').GetAttribute('primvars:temperature_C').Block()
    def start_mapping(self,h):
        if self.mapping is not None:raise RuntimeError('unconsumed tissue projection')
        self.mapping={p:h.sink.compute.submit(p.map_visible,h.tick) for p in self.visible.values()}
    def publish(self,stage,h):
        if self.mapping is None:
            for v in self.visible.values():v.map_visible(h.tick)
        # A change of face count only authors existing attributes. A new
        # deposit prim must be defined outside the notice coalescing block.
        stable=all(not p.f.grains or p.grain_sent is not None for p in self.visible.values())
        if stable:
            # New prim creation remains ordered below. For existing meshes
            # upload the finished cuts while the opened one is still solving.
            cuts=list(self.visible.values())
            if self.mapping:
                cuts.sort(key=lambda p:(not self.mapping[p].done(),bool(p.f.gap.any())))
            with Sdf.ChangeBlock():
                for p in cuts:
                    if self.mapping:self.mapping[p].result(timeout=5.)
                    p.publish(stage,h.tick)
        else:
            for p in self.visible.values():
                if self.mapping:self.mapping[p].result(timeout=5.)
                p.publish(stage,h.tick)
        self.mapping=None
        for lot,kg in h.kitchen.available.items():
            if self.dose[lot]==kg:continue
            bowl='oil_bowl' if lot=='olive_oil' else 'seasoning_bowl'
            dst=UsdGeom.Mesh.Get(stage,'/Salmon/'+bowl+'/'+lot)
            if kg<=1e-10:dst.MakeInvisible()
            else:write_geometry(dst,oil(kg) if lot=='olive_oil' else dry(lot,kg),21.)
            self.dose[lot]=kg
