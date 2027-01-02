"""Subdivide the existing paired cut grids. Keep a welded skin/flesh boundary.
Model a thin transparent glaze as an offset and a second dielectric lobe.
"""
import numpy as np
from scipy.sparse import coo_matrix
from .root import BOARD,albedo

def refine(vertices,shape,n=3):
    points=vertices.reshape(*shape,3)
    for axis in (0,1):
        v=np.moveaxis(points,axis,0)
        u=np.arange((len(v)-1)*n+1)/n
        i=np.minimum(u.astype(int),len(v)-2)
        points=np.moveaxis(v[i]+(v[i+1]-v[i])*(u-i)[:,None,None],0,axis)
    a=np.arange(np.prod(points.shape[:2])).reshape(points.shape[:2])
    faces=np.stack([a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,1:]],axis=-1).reshape(-1,4)
    points=points.reshape(-1,3)
    quads=points[faces]
    normal=np.cross(quads[:,2]-quads[:,0],quads[:,3]-quads[:,1])
    flip=np.einsum('ij,ij->i',normal,quads.mean(1))<0
    faces[flip]=faces[flip,::-1]
    return points,faces

def patches(p):
    shape=[(13,33),(8,33),(8,33),(13,8),(13,8)]
    grids=[refine(v,s) for (v,f),s in zip(p['local'],shape)]
    pts=np.vstack([v for v,f in grids])
    _,first,index=np.unique(np.round(pts,9),axis=0,return_inverse=True,return_index=True)
    index=index.ravel()
    start=np.cumsum([0]+[len(v) for v,f in grids])
    faces=np.vstack([index[f+offset] for (v,f),offset in zip(grids,start)])
    xyz=pts[first]
    edges=np.stack([faces,np.roll(faces,-1,axis=1)],axis=2).reshape(-1,2)
    a,b=edges[edges[:,0]!=edges[:,1]].T
    # Laplacian smoothing joins both sides of each cut edge as starch gels.
    links=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(xyz),)*2).tocsr()
    denom=np.maximum(1.,np.asarray(links.sum(axis=1)))
    smooth=xyz.copy()
    for _ in range(4):
        smooth=.47*smooth+.53*(links@smooth)/denom
    delta=smooth-xyz
    edge=np.linalg.norm(delta,axis=1,keepdims=True)
    delta*=np.minimum(1.,.00085/np.maximum(edge,1.e-10))
    q=(xyz+delta)[faces]
    n=np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1])
    normal=np.zeros_like(xyz)
    for idx in faces.T:np.add.at(normal,idx,n)
    normal/=np.maximum(1.e-12,np.linalg.norm(normal,axis=1,keepdims=True))
    # Continuous material coordinates keep the starchy texture registered
    # through tumbling, even across a shared longitudinal cut.
    coord=xyz+p['start']-BOARD
    x,y,z=(1000.*coord).T
    flecks=np.sin(.83*x+1.43*z+1.3*np.sin(y*.62))*np.cos(.47*z-1.91*y+.43*x)
    cells=np.sin(2.7*y+2.3*x+1.9*z)*np.sin(2.6*z-1.77*y+.71*x)
    fibers=np.sin(1.83*y+.19*x+1.4*np.sin(z*.43)+2.09*z)
    field=(.5*flecks+.32*cells+.18*fibers)[:,None]
    rim=np.minimum(1.,edge/.00025)
    texture=delta+normal*(.00018*field-.000045*cells[:,None]**6)
    film=normal*(1.+.20*field+.14*rim)
    for k,((v,f),a,b) in enumerate(zip(grids,start,start[1:])):
        select=index[a:b]
        c=albedo(v+p['start']-BOARD,k==0)
        yield v,f,c,texture[select],film[select],rim[select],field[select]

def finish(item,mat,i):
    _,_,skin,v,c,texture,film,rim,field=item
    brown=1.-np.exp(-mat.brown[i])
    gel=1.-np.exp(-2.*mat.cook[i])
    dry=1.-mat.shellwater[i]/(.066*mat.m[i])
    soften=.73*gel+.27*dry
    thickness=mat.film_m[i]
    # Beer-Lambert attenuation through the local thickness of caramel.
    absorption=np.exp(-thickness*(1.+.2*field+.14*rim)*np.array([98.,490.,1150.]))
    if skin:
        pigment=c*(1.+brown*np.array([.04,-.2,-.18]))
    else:
        pigment=c*(1.+gel*np.array([.015,-.04,-.36]))
        pigment*=1.+brown*np.array([-.035,-.34,-.69])
        pigment*=1.-brown*rim*np.array([.30,.53,.57])
    pigment*=1.+(.10+.19*dry)*field
    return v+texture*soften+film*thickness,np.clip(pigment*absorption,0,1)

def render_groups(p):
    """Keep disjoint vertex/normal islands, grouped by their existing material.

    The four cut grids use one identical shader and skin temperature on this
    rigid body. Index offsets concatenate faces without joining any borders.
    """
    skin,*grids=patches(p)
    yield skin
    starts=np.cumsum([0]+[len(g[0]) for g in grids[:-1]])
    faces=np.concatenate([g[1]+start for start,g in zip(starts,grids)])
    yield tuple(faces if j==1 else np.concatenate(column)
                for j,column in enumerate(zip(*grids)))
