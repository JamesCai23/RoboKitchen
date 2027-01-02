"""Direct spray visibility and hydraulic interception on the loaded washware."""
import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from pxr import UsdGeom
from .spec import A, NAMES, PATH

NOZZLE_Z=A[2]+.013
AXIS=np.array([0.,0.,1.])
u,v=np.meshgrid(np.linspace(-1,1,53),np.linspace(-1,1,53))
disc=np.column_stack((u.ravel(),v.ravel(),np.zeros(u.size)))
disc=disc[np.sum(disc[:,:2]**2,axis=1)<1.]
MOUTHS={NAMES.index('Chowder'):disc*.063,NAMES.index('Ramen'):disc*.046}

def surface(prim):
    """Tessellate the visible USD surface in its own coordinates."""
    if prim.IsA(UsdGeom.Mesh):
        mesh=UsdGeom.Mesh(prim)
        vertices=np.asarray(mesh.GetPointsAttr().Get(),float)
        indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        triangles=[];interior=[];offset=0
        # Eight inner bands of 128 faces in the authored turning profile.
        inside_faces=8*128 if prim.GetName()=='Glaze' else 0
        for i,count in enumerate(counts):
            face=indices[offset:offset+count]
            triangles.extend((face[0],face[j],face[j+1]) for j in range(1,count-1))
            interior.extend([i<inside_faces]*(count-2));offset+=count
        return vertices,np.array(triangles),interior
    import trimesh.creation
    if prim.IsA(UsdGeom.Cylinder):
        cyl=UsdGeom.Cylinder(prim)
        mesh=trimesh.creation.cylinder(radius=cyl.GetRadiusAttr().Get(),
                                       height=cyl.GetHeightAttr().Get(),sections=64)
        vertices=mesh.vertices
        axis=cyl.GetAxisAttr().Get()
        if axis=='X':vertices=vertices[:,[2,0,1]]
        if axis=='Y':vertices=vertices[:,[1,2,0]]
    elif prim.IsA(UsdGeom.Cube):
        mesh=trimesh.creation.box(extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()]*3)
        vertices=mesh.vertices
    else:return None
    return vertices,mesh.faces,[False]*len(mesh.faces)

def visible_parts(stage,name):
    root=stage.GetPrimAtPath(PATH[name])
    xf=UsdGeom.XformCache()
    for prim in root.GetChildren():
        if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':
            continue
        arrays=surface(prim)
        if arrays is None:continue
        pts,tri,interior=arrays
        matrix=np.asarray(xf.ComputeRelativeTransform(prim,root)[0])
        yield prim,pts@matrix[:3,:3]+matrix[3,:3],tri,interior

class Surface:
    def __init__(self,stage,name):
        self.body=NAMES.index(name)
        vertices=[];faces=[];inside=[];offset=0
        self.part_names=[];part_index=[]
        for prim,pts,tri,interior in visible_parts(stage,name):
            vertices.append(pts)
            faces.append(tri+offset);inside.extend(interior);offset+=len(pts)
            part_index.extend([len(self.part_names)]*len(tri));self.part_names.append(str(prim.GetPath()))
        xyz=np.ascontiguousarray(np.concatenate(vertices),dtype='f')
        self.vertices=xyz
        self.faces=np.ascontiguousarray(np.concatenate(faces),dtype='i')
        self.scene=EmbreeScene()
        self.triangles=TriangleMesh(self.scene,xyz,self.faces)
        self.interior=np.asarray(inside,dtype=bool)
        self.part_index=np.asarray(part_index,dtype=np.int16)
        self.centre=(xyz.min(0)+xyz.max(0))*.5
        self.half=(xyz.max(0)-xyz.min(0))*.5+1e-6

    def bounds(self,L):
        # The pose array is newly owned on every physical fetch. All casts
        # and the current exposure can share this exact transformed box.
        if getattr(self,'pose_owner',None) is L.pose:return self.world_box
        rotation=L.M[self.body]
        centre=L.pose[self.body,:3]+rotation@self.centre
        half=np.abs(rotation)@self.half
        self.world_box=(centre-half,centre+half)
        self.pose_owner=L.pose
        return self.world_box

    def cast(self,L,origins,directions,limits,output=False):
        rot=L.M[self.body]
        local=np.ascontiguousarray((origins-L.pose[self.body,:3])@rot,dtype='f')
        rays=np.ascontiguousarray(np.broadcast_to(directions,origins.shape)@rot,dtype='f')
        return self.scene.run(local,rays,dists=np.asarray(limits,dtype='f').copy(),
                              query='INTERSECT' if output else 'DISTANCE',output=1 if output else None)

class WashLoad:
    def __init__(self,stage):
        self.surfaces={NAMES.index(n):Surface(stage,n) for n in ('Chowder','Ramen','Rack','CrossLadle')}

        arm=np.concatenate([pts for _,pts,_,_ in visible_parts(stage,'Arm')])
        self.sweep_radius=float(np.linalg.norm(arm[:,:2],axis=1).max())
        self.sweep_top=float(arm[:,2].max())

    def clearance(self,L):
        """Signed margin to the full swept clearance cylinder, in metres.

        Bound the entire visible ladle surface. A negative margin means metal
        projects below the top of the envelope and inside its full radius.
        """
        ladle=self.surfaces[NAMES.index('CrossLadle')]
        arm=NAMES.index('Arm')
        points=(ladle.vertices@L.M[ladle.body].T+
                (L.pose[ladle.body,:3]-L.pose[arm,:3]))@L.M[arm]
        radius=self.sweep_radius;top=self.sweep_top
        def signed(points):
            return np.maximum(np.linalg.norm(points[...,:2],axis=-1)-radius,points[...,2]-top)
        radial=np.linalg.norm(points[:,:2],axis=1)
        upper=float(np.maximum(radial-radius,points[:,2]-top).min())
        lower=float(points[:,2].min()-top)
        tol=.000015
        if upper-lower<=tol:return lower,upper
        nearest=int(np.argmin(radial))
        if radial[nearest]>0:
            direction=points[nearest,:2]/radial[nearest]
            # Every triangle lies above the same radial support plane as
            # its vertices. This often certifies the withdrawn rack directly.
            support=float((points[:,:2]@direction).min())-radius
            lower=max(lower,support)
            if upper-lower<=tol:return min(lower,upper),upper
        tri=points[ladle.faces]
        for _ in range(18):
            xy=tri[:,:,:2]
            end=np.roll(xy,-1,axis=1)
            edge=end-xy
            dots=np.sum(edge*xy,axis=2)
            length2=np.sum(edge**2,axis=2)
            t=np.clip(-dots/np.maximum(length2,1e-30),0,1)
            radial=np.linalg.norm(xy+t[:,:,None]*edge,axis=2).min(1)
            signs=xy[:,:,0]*end[:,:,1]-xy[:,:,1]*end[:,:,0]
            encloses=(np.abs(signs.sum(1))>1e-18)&((signs.min(1)>=0)|(signs.max(1)<=0))
            radial[encloses]=0
            bounds=np.maximum(radial-radius,tri[:,:,2].min(1)-top)
            lower=min(upper,float(bounds.min()))
            active=bounds<upper-tol
            if not np.any(active):return min(upper-tol,lower),upper
            a,b,c=tri[active].transpose(1,0,2)
            ab=(a+b)*.5;bc=(b+c)*.5;ca=(c+a)*.5
            upper=min(upper,float(signed(np.concatenate([ab,bc,ca])).min()))
            tri=np.concatenate([np.stack(vertices,axis=1) for vertices in
                                ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
        raise RuntimeError('Ladle clearance failed to converge')

    def exposure(self,L):
        result=[]
        for j,disc in MOUTHS.items():
            rot=L.M[j]
            mouth=disc@rot.T+L.pose[j,:3]
            mask=(np.sum((mouth[:,:2]-A[:2])**2,axis=1)<.192**2)&(mouth[:,2]>NOZZLE_Z)
            if rot[2,2]<=0 or not np.any(mask):
                result.append(0.);continue
            origins=mouth[mask].copy();origins[:,2]=NOZZLE_Z
            target=self.surfaces[j]
            limit=np.full(len(origins),target.bounds(L)[1][2]-NOZZLE_Z+1e-5)
            hit=target.cast(L,origins,AXIS,limit,True)
            ids=hit['primID'];depth=hit['tfar']
            clear=(ids>=0)&target.interior[np.maximum(ids,0)]
            for k,other in self.surfaces.items():
                if k==j:continue
                lo,hi=other.bounds(L)
                candidate=clear & np.all((origins[:,:2]>=lo[:2])&(origins[:,:2]<=hi[:2]),axis=1)
                candidate&=(hi[2]>=NOZZLE_Z)&(NOZZLE_Z+depth>=lo[2])
                if np.any(candidate):
                    # Embree leaves tfar at its supplied limit when there is
                    # no hit. Use the primitive ID to distinguish that case.
                    obstacle=other.cast(L,origins[candidate],AXIS,depth[candidate]+1e-6,True)
                    clear[candidate]=obstacle['primID']<0
            result.append(100.*np.count_nonzero(clear)/len(disc)*float(rot[2,2]))
        return result

    def intercept(self,L,start,end):
        delta=end-start
        length=np.linalg.norm(delta,axis=1)
        directions=np.divide(delta,length[:,None],out=np.zeros_like(delta),where=length[:,None]>0)
        nearest=length.copy();owner=np.full(len(start),-1);normals=np.zeros_like(delta)
        triangles=np.full(len(start),-1)
        lower=np.minimum(start,end);upper=np.maximum(start,end)
        for j,body in self.surfaces.items():
            lo,hi=body.bounds(L)
            ii=np.flatnonzero(np.all((lower<=hi)&(upper>=lo),axis=1)&(length>0))
            if not len(ii):continue
            hit=body.cast(L,start[ii],directions[ii],nearest[ii],True)
            valid=(hit['primID']>=0)&(hit['tfar']<=nearest[ii]+1e-8)
            ix=ii[valid]
            nearest[ix]=hit['tfar'][valid];owner[ix]=j
            triangles[ix]=hit['primID'][valid]
            normals[ix]=hit['Ng'][valid]@L.M[j].T
        hits=owner>=0
        normals[hits]/=np.linalg.norm(normals[hits],axis=1)[:,None]
        fraction=np.divide(nearest,length,out=np.ones_like(length),where=length>0).clip(0,1)
        return owner,fraction,normals,triangles
