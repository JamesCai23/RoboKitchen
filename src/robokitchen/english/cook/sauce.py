"""One continuous free surface, partitioned among observed material parcels.

Temperature, shade and normals are computed *before* splitting the mesh.
Only the nearest measured parcel in world XYZ may own each exposed face.
A buried parcel can own zero faces and will then remain invisible to the
mast. The rendered surface does not change the collision or heat integrators.
"""
import numpy as np
from scipy.spatial import cKDTree
from .surface import upload,liquid_skin,vertex_normals


def patches(centers,vertices,faces):
    tree=cKDTree(centers)
    assignment=tree.query(vertices[faces].mean(axis=1))[1]
    for i in range(len(centers)):
        selected=np.flatnonzero(assignment==i)
        ids,inv=np.unique(faces[selected],return_inverse=True)
        yield selected,ids,inv.reshape(-1,3)


def shade(centers,v,colors):
    n=min(3,len(centers))
    d,near=cKDTree(centers).query(v,k=list(range(1,n+1)))
    # Normalize after subtracting the closest distance to avoid a dark edge
    # on deep cups with more than one layer of particles.
    wt=np.exp((d[:,:1]-d)/.013)
    pigment=np.sum(colors[near]*wt[:,:,None],axis=1)/wt.sum(1)[:,None]
    uv=v[:,:2]-centers[near[:,0],:2]
    detail=np.sin(uv[:,0]*1103.)*np.cos(uv[:,1]*1499.)
    return np.clip(pigment*(1.+.043*detail[:,None]),0.,1.)**2.2


def draw(t,parts,pos,base,origin,radius,level):
    volumes=np.array([p.grams-p.vapor for p in parts])*1.e-6
    temps=np.array([p.C for p in parts])
    coag=np.array([p.set_frac for p in parts])
    blank=np.zeros(len(parts))
    v,f,_,_,temp,m=liquid_skin(pos,base,volumes,temps,blank,blank,coag,
                      grain=.0022,boundary=(origin,radius),width_m=.046,
                      level=level,subcell=True)
    if not len(f):
        return None
    colors=np.array([np.array(getattr(p,'tint_rgb',p.rgb))*(1-p.brown)+np.array([.32,.104,.048])*p.brown
                     for p in parts])
    rgb=shade(pos,v,colors)
    faces=attach(t,parts,pos,v,f,temp,rgb)
    return dict(volume_ml=m*1.e6,error_ml=(m-volumes.sum())*1.e6,cells=len(parts),
                source_faces=faces,ownership='nearest 3-D parcel on the reconstructed surface')



def attach(t,parts,pos,v,f,temp,rgb):
    """Carry the corresponding fields on exactly the same visible triangles."""
    from pxr import UsdGeom
    normals=vertex_normals(v,f)
    faces={}
    for p,(where,ids,tris) in zip(parts,patches(pos,v,f),strict=True):
        faces[p.name]=len(where)
        mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
        if not len(ids):
            p.xyz=np.empty((0,3))
            p.field=np.empty(0)
            mesh.MakeInvisible()
            continue
        center,r=t.k.read(p.name)
        p.xyz=(v[ids]-center)@r
        p.field=temp[ids]
        mesh.MakeVisible()
        mesh.CreateDoubleSidedAttr(True)
        upload(mesh,p.xyz,tris,rgb[ids],normals=normals[ids]@r)
    return faces
