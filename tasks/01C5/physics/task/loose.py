"""One immutable surface per parent, one position stream for the whole bed."""
import numpy as np
from pxr import UsdGeom as G, UsdShade as S, Vt
from . import accel, skin

accel.kernel.grain_motion.restype=None

class Motion:
    def __init__(self,fields,positions,live,changed,key='meal'):
        ids,(_,low,high),_,_,_=fields
        n=len(ids)
        assert (len(live)==n and ids.dtype==np.int64 and positions.dtype==np.float64
                and positions.shape==(len(positions),3) and 0<=ids[0]<=ids[-1]<len(positions)
                and low.dtype==high.dtype==np.float32 and low.shape==high.shape==(n,3))
        self.fields=fields
        self.live=live
        self.scales=None
        if changed(key+'Mask',live.tobytes()):
            self.scales=Vt.Vec3fArray.FromNumpy(np.repeat(live,3).astype('f'))
        out=accel.output3(n)
        box=np.empty((2,3),'f')
        ptr=accel.ptr
        accel.kernel.grain_motion(n,ptr(ids),ptr(live),ptr(positions),ptr(low),ptr(high),ptr(out),ptr(box))
        owner=getattr(out.base,'obj',None)
        self.positions=owner if isinstance(owner,Vt.Vec3fArray) else Vt.Vec3fArray.FromNumpy(out.ravel())
        self.box=Vt.Vec3fArray.FromNumpy(box.ravel())

class Bed:
    def __init__(self,scene,path,fields,mat):
        ids,(offsets,low,high),colors,faces,normals=fields
        self.mesh=q=G.PointInstancer.Define(scene.s,path)
        self.positions=q.CreatePositionsAttr()
        self.scales=q.CreateScalesAttr()
        self.extent=q.CreateExtentAttr()
        self.indices=q.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(ids),dtype='i')))
        self.ids=q.CreateIdsAttr(Vt.Int64Array.FromNumpy(ids))
        # Fracture never changes instance membership. As for the old mesh,
        # dormant slots have zero area and no load, visibility or temperature.
        self.key=path.rsplit("/",1)[-1]
        p=np.zeros(3,"f")
        self.positions.Set(Vt.Vec3fArray.FromNumpy(np.tile(p,len(ids))))
        self.scales.Set(Vt.Vec3fArray.FromNumpy(np.zeros(3*len(ids),"f")))
        self.extent.Set(Vt.Vec3fArray.FromNumpy(np.tile(p,2)))
        self.live=np.zeros(len(ids),bool)
        self.fields=fields
        self.planes=skin.planes(fields)
        paths=[]
        width=offsets.shape[1]
        nf=len(faces)//len(ids)
        topology=Vt.IntArray.FromNumpy(faces[:nf].ravel())
        counts=Vt.IntArray(nf,3)
        # One shared topology, individual anatomy and tint. A rigid local
        # mesh without explicit normals keeps the original smooth shading.
        for j,ident in enumerate(ids):
            name=path+'/grain_'+str(ident)
            part=G.Mesh.Define(scene.s,name)
            paths.append(part.GetPath())
            part.CreateSubdivisionSchemeAttr('none')
            part.CreateDoubleSidedAttr(True)
            part.CreateFaceVertexCountsAttr(counts)
            part.CreateFaceVertexIndicesAttr(topology)
            part.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(offsets[j].ravel()))
            sl=slice(j*width,(j+1)*width)
            if normals is not None:
                part.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals[sl].ravel()))
                part.SetNormalsInterpolation(G.Tokens.vertex)
            part.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors[sl].ravel()))
            part.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((low[j],high[j])).ravel()))
            S.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
        q.CreatePrototypesRel().SetTargets(paths)
        scene.models[self.key]=[q,None,None,mat]
        scene.paths[path]=self.key
        scene.resident.add(self.key)
        self.path=path
        self.paths=tuple(map(str,paths))
        self.thermal_paths=None

    def publish(self,scene,move):
        if move.fields is not self.fields:raise RuntimeError('particle identity changed')
        if move.scales is not None:
            scene.publish(self.scales,move.scales)
            self.thermal_paths=None
        self.live=move.live
        scene.publish(self.positions,move.positions)
        scene.publish(self.extent,move.box)
        scene.version[self.key]=scene.version.get(self.key,0)+1
        scene.boxcache.pop(self.key,None)
        return self.mesh

    def snapshot(self,temps):
        # Only live IDs can identify a current surface. Rebind on either
        # a real mask change or a new parent temperature.
        temperature=temps[self.path]
        if self.thermal_paths is None or self.last_temp!=temperature:
            from itertools import compress
            self.thermal_paths=dict.fromkeys(compress(self.paths,self.live),temperature)
            self.last_temp=temperature
        temps.update(self.thermal_paths)
        # Read composed, immutable USD values on the stage owner only.
        # Keep their Vt storage alive until the writer's real completion.
        return (self.fields,self.paths,self.live,np.asarray(self.positions.Get()),
                np.asarray(self.extent.Get()),self.planes)
