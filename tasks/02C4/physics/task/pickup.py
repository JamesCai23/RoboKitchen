"""Fork contact sampled on material edges, with load-limited slip and back reaction."""
import numpy as np
from batch import fork_samples,fractions
from recipe import PLATES,TINE_X,TINE_Y,TINE_Z

def approach(r,food=None,radii=None):
    x=r.x.reshape(-1,3)
    center=PLATES[0]
    sel=(np.linalg.norm(x[:,:2]-center[:2],axis=1)<.046)&(x[:,2]>.896)&(x[:,2]<1.00)
    pool=x[sel]
    if not len(pool):raise RuntimeError('No accessible pasta on first plate')
    # Prefer an unblocked upper layer of sauced spaghetti. Aim the fork
    # slightly below the free surface to insert the tips before rolling.
    candidates=pool[::max(1,len(pool)//80)]
    dr=np.linalg.norm(candidates[:,None,:2]-pool[None,:,:2],axis=-1)
    ceiling=np.max(np.where(dr<.012,pool[:,2],0),axis=1)
    cover=(dr<.016)&(pool[:,2]>=ceiling[:,None]-.012)
    score=cover.sum(1)-200*np.linalg.norm(candidates[:,:2]-center[:2],axis=1)
    if food is not None:
        gap=np.linalg.norm(candidates[:,None,:2]-food[None,:,:2],axis=-1)-radii[None,:]
        score-=6*((gap<.009)&(food[:,2]+radii>ceiling[:,None]-.005)&(radii>.003)).sum(axis=1)
    i=score.argmax()
    return np.r_[candidates[i,:2],max(.898,ceiling[i]-.008)]

def grab(r,pose):
    r.normal_reaction=np.zeros(3)
    r.normal_moment=np.zeros(3)
    center,rot=pose
    x=r.x.reshape(-1,3)
    seg,samples=fork_samples(r,center,rot)
    if not len(seg):return
    gap,d,radius=samples[:,:3].T
    axis,n=samples[:,3:6],samples[:,6:9]
    # Even a frictionless tine displaces the material. Return the
    # opposing normal load to the physical fork, including in negatives.
    ix=gap.reshape(-1,len(fractions)).argmin(1)+np.arange(len(seg))*len(fractions)
    ix=ix[gap[ix]<0.]
    if len(ix):
        i=seg[ix//len(fractions)]
        t=fractions[ix%len(fractions),None]
        outward=rot.apply(n[ix]/np.maximum(1e-8,d[ix,None]))
        impulse=outward*np.minimum(.115,-.47*gap[ix,None]/.0125)
        v=r.v.reshape(-1,3)
        np.add.at(v,i,(1-t)*impulse);np.add.at(v,i+1,t*impulse)
        # Only the two interpolated masses on an actual incident edge enter
        # this sum. Preserve film order and both original momentum updates.
        ends=i[:,None]+np.array([0,1])
        m=r.mass*(1+r.u.ravel()[ends])+.001*sum(f.ravel()[ends] for f in r.film.values())
        forces=-impulse*((1-t)*m[:,:1]+t*m[:,1:])/.0125
        r.normal_reaction=forces.sum(0)
        # Use the mass-weighted application points of both endpoint kicks.
        arms=((1-t)*m[:,:1]*(x[i]-center)+t*m[:,1:]*(x[i+1]-center))
        r.normal_moment=-np.cross(arms,impulse).sum(0)/.0125
    if getattr(r,'tack',1.)==0.:return
    # Require actual overlap. A contact patch may carry only one half rod,
    # and vice versa. Sauce tack plus rolling friction limits the force.
    if r.hold is not None and len(r.hold)>=14:return
    u=r.u.ravel()[seg].repeat(len(fractions))
    sauce=r.sauce.ravel()[seg].repeat(len(fractions))
    eligible=np.flatnonzero((gap<=0)&(u>.70)&(sauce>.16))
    order=eligible[np.argsort(gap[eligible])]
    occupied=set() if r.hold is None else set(r.hold//r.k)
    patches=[] if r.hold is None else list(r.hold_offset)
    for j in order:
        if len(patches)>=14:break
        edge=seg[j//len(fractions)]
        if edge//r.k in occupied:continue
        anchor=axis[j]+n[j]*(radius[j]/max(1.e-9,d[j]))
        if patches and np.min(np.linalg.norm(np.asarray(patches)-anchor,axis=1))<.0027:continue
        patches.append(anchor);occupied.add(edge//r.k)
        limit=.018+.018*sauce[j]+.012*min(1.,-gap[j]/.0012)
        r.hold=np.append([] if r.hold is None else r.hold,edge).astype(int)
        r.hold_frac=np.r_[r.hold_frac,fractions[j%len(fractions)]]
        r.patch_limit=np.r_[r.patch_limit,limit]
        r.hold_offset=np.asarray(patches)
        r.catches.append(dict(edge=int(edge),fraction=float(r.hold_frac[-1]),penetration_m=float(-gap[j]),
                              anchor_local_m=anchor.tolist(),limit_N=float(limit),sauce=float(sauce[j])))
def patches(r,pose):
    if pose is None or r.hold is None or not len(r.hold):return np.empty((0,10))
    center,rot=pose
    target=center+rot.apply(r.hold_offset)
    out=np.empty((len(target),10))
    out[:,0]=r.hold;out[:,1]=r.hold_frac;out[:,2]=r.patch_limit
    out[:,3:6]=target;out[:,6:]=0
    return out

def react(r,patch,pose,dt,feedback=None):
    r.fork_force[:]=0;r.fork_torque[:]=0;r.patch_data=patch.tolist()
    if pose is not None:
        r.fork_force+=getattr(r,'normal_reaction',0.)
        r.normal_reaction=np.zeros(3)
    if not len(patch):return
    r.grip_at=pose[0].tolist()
    if feedback is None:
        force=patch[:,6:9]
        r.fork_force-=force.sum(0)
        r.fork_torque=-np.cross(patch[:,3:6]-pose[0],force).sum(0)
        r.gripN+=float(np.linalg.norm(force,axis=1).sum())
        velocity=r.v.reshape(-1,3)
        u=r.hold_frac[:,None]
        r.gripW+=float((force*((1-u)*velocity[r.hold]+u*velocity[r.hold+1])).sum()*dt)
    else:
        # Applied wrench uses the original material-step arms. The slip
        # test below always uses the actual post-kick positions.
        force,moment,load,energy=feedback
        r.fork_force+=force
        r.fork_torque=moment.copy()
        r.gripN+=load
        r.gripW+=energy
    keep=patch[:,9]<.0019
    r.slips+=int((~keep).sum())
    r.fork_gap=float(patch[keep,9].max()) if keep.any() else None
    if not keep.all():
        for attr in ('hold','hold_frac','hold_offset','patch_limit'):
            setattr(r,attr,getattr(r,attr)[keep])

def topped(k,fallback):
    """Find a reachable, mixed mouthful on the free surface of the first bowl."""
    from scipy.spatial import cKDTree
    r=k.rods;x=r.x.reshape(-1,3)
    i=np.flatnonzero((np.linalg.norm(x[:,:2]-PLATES[0,:2],axis=1)<.042)&
                     (x[:,2]>.90)&(r.sauce.ravel()>.2))
    if not len(i):return fallback
    p=x[i];near=cKDTree(p[:,:2]).query_ball_point(p[:,:2],.009)
    top=np.array([p[a,2].max() for a in near])
    candidates=p[p[:,2]>top-.0018].copy()
    candidates[:,2]-=.005
    food=k.food.xyz
    score=np.zeros(len(candidates))
    for mask,w in [(k.meat,1.25),(k.kind=='grated_cheese',1.),(k.kind=='parsley',1.15)]:
        pts=food[mask]
        if not len(pts):continue
        # Prefer all three toppings in reach of the same curved tines,
        # above the pasta rather than buried in the underlying ragù.
        d=candidates[:,None]-pts
        cost=np.linalg.norm(d+[0,0,.007],axis=2)+np.maximum(0.,d[:,:,2])*2.
        score+=w*np.minimum(1.2,np.exp(-(cost/.010)**2).sum(1))
        score-=.045*cost.min(1)*1000
    block=k.veg|k.fungus
    if block.any():
        dist=np.linalg.norm(candidates[:,None]-food[block],axis=2)
        score-=.54*(dist<.017).sum(1)
    score+=.012*(candidates[:,2]-.90)*1000
    return candidates[score.argmax()]
