"""A free 3-D surface for measured, tilted and pouring wet parcels.

March a tetrahedral grid through a compact density field. Select its level
by the volume of the reconstructed closed surface. Nothing advances or
repositions a body here. This is an observation model, not a fluid solver.
"""
from itertools import product
import numpy as np
from scipy.spatial import cKDTree

# Six tetrahedra share the lower-left / upper-right cube diagonal.
CORNERS=np.array(list(product((0,1),repeat=3)))
TETS=np.array([[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]])


def boundary(x,f,shape,level):
    offsets=np.ravel_multi_index(CORNERS.T,shape)
    m=(f>level).reshape(shape)
    state=sum(m[a:shape[0]-1+a,b:shape[1]-1+b,c:shape[2]-1+c].astype('u1') for a,b,c in CORNERS)
    start=np.ravel_multi_index(np.where((state>0)&(state<8)),shape)
    if not len(start):
        raise ValueError('no finite support')
    ids=(start[:,None,None]+offsets[TETS][None]).reshape(-1,4)
    hot=(f[ids]>level)
    count=hot.sum(1)
    edges=[]; towards=[]
    for j in (1,2,3):
        a=ids[count==j]
        if len(a)==0: continue
        b=a[f[a]>level].reshape(-1,j)
        c=a[f[a]<=level].reshape(-1,4-j)
        direction=x[c[:,0]]-x[b[:,0]]
        # Unique crossing edges directed from the interior to the exterior.
        e=(b[:,:,None]*len(x)+c[:,None,:]).reshape(len(a),-1)
        if j==2:
            edges.extend([e[:,[0,1,3]],e[:,[0,3,2]]])
            towards.extend([direction,direction])
        else:
            edges.append(e)
            towards.append(direction)
    pair,inv=np.unique(np.vstack(edges),return_inverse=True)
    a,b=pair//len(x),pair%len(x)
    u=(f[a]-level)/(f[a]-f[b])
    p=x[a]+u[:,None]*(x[b]-x[a])
    faces=inv.reshape(-1,3)
    A,B,C=p[faces].transpose(1,0,2)
    flip=(np.cross(B-A,C-A)*np.vstack(towards)).sum(1)<0.
    faces[flip]=faces[flip,::-1]
    volume=float(np.abs((np.cross(B-A,C-A)*A).sum(1)@np.where(flip,-1.,1.))/6.)
    return p,faces,volume


def stream(x,ml,temperature,grain=.0028,vessel=None,support=.0225):
    """Metric XYZ, per-parcel millilitres and degrees C."""
    x=np.asarray(x)
    ml=np.asarray(ml)
    total=float(ml.sum()*1e-6)
    if not (len(x)>0 and np.all(ml>0) and len(ml)==len(x)):
        raise ValueError('empty volume')
    if np.max(np.ptp(x,axis=0))>.235:raise ValueError('separate distant clusters')
    origin=x.mean(0)
    centres=x-origin
    lo=centres.min(0)-support-grain
    hi=centres.max(0)+support+grain
    axes=[np.arange(a,b,grain) for a,b in zip(lo,hi)]
    shape=tuple(map(len,axes))
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    f=np.zeros(len(grid))
    tree=cKDTree(centres)
    near=cKDTree(grid).sparse_distance_matrix(tree,support,output_type='coo_matrix')
    weights=ml[near.col]*np.maximum(0.,1.-(near.data/support)**2)**3
    np.add.at(f,near.row,weights)
    if vessel is not None:
        position,basis,scale=vessel[:3]
        scale_z=vessel[3] if len(vessel)>3 else 1.
        # The open lip must permit flow beyond the vessel. Clip only below
        # the mouth and inside the base. The cup is round and tapered.
        local=(grid+origin-position)@basis
        z=local[:,2]
        reach=scale*np.interp(z/scale_z,[0.,.006,.090,.094],[.046,.049,.059,.060])
        signed=np.minimum(z,reach-np.linalg.norm(local[:,:2],axis=1))
        f*=np.clip(.5+np.maximum(signed,z-.093*scale_z)/grain,0.,1.)
    quota=round(total/grain**3)
    if quota>=np.count_nonzero(f):
        raise ValueError('insufficient compact support')
    lo=0.;hi=f.max()
    level=float(np.partition(f,-quota)[-quota])
    best=None
    for _ in range(12):
        v,faces,volume=boundary(grid,f,shape,level)
        error=abs(volume/total-1)
        if best is None or best[0]>error:
            best=error,v,faces,volume
        if error<.001:break
        if volume>total:lo=level
        else:hi=level
        level=(lo+hi)/2.
    error,v,faces,volume=best
    if error>.005:raise ValueError('volume closure failed')
    d,idx=tree.query(v,k=min(8,len(x)))
    d=d.reshape(len(v),-1)
    idx=idx.reshape(len(v),-1)
    w=ml[idx]*np.maximum(0.,1.-(d/support)**2)**3
    if (w.sum(1)<=0.).any():raise ValueError('surface without tracked parcel')
    field=(np.asarray(temperature)[idx]*w).sum(1)/w.sum(1)
    return v+origin,faces,field,volume*1.e6
