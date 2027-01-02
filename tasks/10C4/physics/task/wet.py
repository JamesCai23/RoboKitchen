"""Cross sections of the emulsion between neighbouring material samples."""
import numpy as np
from . import winding

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-14)

def midpoints(x):
    d=np.diff(x,axis=1)
    v=np.concatenate([d[:,:1],.5*(d[:,1:]+d[:,:-1]),d[:,-1:]],1)
    lines=np.empty((len(x),2*x.shape[1]-1,3))
    lines[:,::2]=x
    lines[:,1::2]=.5*(x[:,:-1]+x[:,1:])+.125*(v[:,:-1]-v[:,1:])
    return lines

def distance(lines,tips):
    """Exact minimum axis distance per span, including the hemispheres."""
    a=lines[:,:-1,None,:]-tips
    e=np.diff(lines,axis=1)[:,:,None,:]
    best=np.full(a.shape[:-1],np.inf)
    for n,z in [(2,0),(3,0),(3,winding.LENGTH)]:
        b=a-[0,0,z]
        t=np.clip(-(b[...,:n]*e[...,:n]).sum(-1)/(np.square(e[...,:n]).sum(-1)+1e-20),0,1)
        d=a+t[...,None]*e
        d[...,2]-=np.clip(d[...,2],0,winding.LENGTH)
        best=np.minimum(best,np.linalg.norm(d,axis=-1))
    return best.min(-1)-winding.TIP

def mesh(s,m=16):
    p=s.p
    lines=midpoints(p.x)
    fork=s.action=='twist'
    near=np.zeros(p.x.shape[:2],bool)
    stats={}
    if fork or s.effector=='tongs':
        # No cubic overshoot inside the contact region. The span chords
        # here are the rods used in the collision solver.
        local=p.x-s.tool
        span=p.fork.pose[4] if fork else s.opening
        near=(np.linalg.norm(local[:,:,:2],axis=-1)<span+.032)&(local[:,:,2]>-.039)&(local[:,:,2]<.112)
        close=near[:,1:]|near[:,:-1]
        lines[:,1::2][close]=((p.x[:,1:]+p.x[:,:-1])*.5)[close]
    t=unit(np.gradient(lines,axis=1))
    b=np.zeros_like(t)
    b[:,0]=unit(np.cross(t[:,0],[.001,1,.001]))
    for i in range(1,len(t[0])):
        w=b[:,i-1]
        b[:,i]=unit(w-t[:,i]*np.sum(w*t[:,i],axis=1)[:,None])
    theta=np.arange(m)[None,None,:,None]*2*np.pi/m
    normal=b[:,:,None,:]*np.cos(theta)+np.cross(t,b)[:,:,None,:]*np.sin(theta)
    def field(x):
        y=np.empty(lines.shape[:2])
        y[:,::2]=x
        y[:,1::2]=.5*(x[:,1:]+x[:,:-1])
        return y[:,:,None,None]
    coat=field(s.coating)
    strand=np.arange(len(lines))[:,None,None,None]
    arclen=np.arange(lines.shape[1])[None,:,None,None]
    ripple=np.sin(.48*arclen+strand*8.33+.87*np.sin(.32*arclen+strand))
    curvature=np.gradient(t,axis=1)[:,:,None,:]
    concave=np.maximum(0.,np.sum(normal*curvature,axis=-1,keepdims=True))
    # Pool by gravity and curvature. A cross-section at an active boundary
    # is squeezed round. Its angular integral is unchanged.
    pool=1.-.31*normal[...,2:3]+.10*ripple+.12*np.cos(theta+strand*7.62)+.55*concave
    pool=1.+(pool-1.)*(1.-field(near.astype(float)))
    pool/=pool.mean(axis=2,keepdims=True)
    base=.00092+.00045*p.h
    radius=np.sqrt(base**2+np.maximum(0.,field(p.radius**2)-base**2)*pool)
    if fork and near.any():
        # Bound every triangle by the convex hull of its two enclosing
        # section balls. Drain locally compressed sauce to the other
        # sections of that strand. Never cut into the hydrated core.
        ids=np.flatnonzero(near.any(1))
        limit=distance(lines[ids],p.fork.tines())
        room=np.minimum(np.pad(limit,((0,0),(0,1)),constant_values=1.),
                        np.pad(limit,((0,0),(1,0)),constant_values=1.))
        cap=room[:,:,None,None]-.000002
        r=radius[ids]
        sq=np.maximum(base**2,np.minimum(r, np.maximum(cap,0.))**2)
        free=(cap>r+.0005)
        weights=np.ones_like(r)*free
        weights[:,[0,-1]]*=.5
        missing=r**2-sq
        missing[:,[0,-1]]*=.5
        delta=missing.sum((1,2),keepdims=True)/np.maximum(1.,weights.sum((1,2),keepdims=True))
        radius[ids]=np.sqrt(sq+delta*free)
        high=radius[ids].max(axis=(2,3))
        lower=limit-np.maximum(high[:,1:],high[:,:-1])
        stats.update(min_span_gap_m=lower.min(),spans_through_steel=int((lower<0).sum()),
                     peak_coating_compression_m=float(np.max(r-radius[ids])),rods_near_steel=len(ids))
    q=lines[:,:,None,:]+normal*radius
    along=t[:,:,None,:]+normal*np.gradient(radius,axis=1)/.00545
    surf=unit(np.cross(np.roll(q,-1,axis=2)-np.roll(q,1,axis=2),along))
    sat=1.-np.exp(-coat*pool*3.3)
    core=np.array([.70,.36,.047])+p.h*np.array([.06,.116,.05])
    yolk=np.array([.97,.73,.315])+.022*ripple+.014*np.cos(strand*1.83+theta)
    return q,surf,sat,core,yolk,stats


def native_mesh(s,jitter,buffers=None):
    """Full-resolution material cross sections and vertex data for USD."""
    p=s.p
    n=len(p.x)
    if p.x.shape!=(384,25,3) or jitter.size!=n or p.radius.shape!=(n,25) or s.coating.shape!=(n,25):
        raise ValueError("strand topology changed")
    q,normals,colors=buffers or (np.empty((n,49,16,3),dtype=np.float32) for _ in range(3))
    metrics=np.empty((n,5))
    mode=2 if s.action=='twist' else int(s.effector=='tongs')
    span=p.fork.pose[4] if mode==2 else s.opening
    p.f.surface(n,p.x,p.radius,s.coating,jitter,np.ascontiguousarray(s.tool),p.fork.tines(),
                p.h,span,mode,q,normals,colors,metrics)
    bound=metrics[:,0]>0
    checks={}
    if bound.any():
        checks=dict(min_span_gap_m=metrics[bound,1].min(),spans_through_steel=int(metrics[:,2].sum()),
                    peak_coating_compression_m=metrics[bound,3].max(),rods_near_steel=int(bound.sum()))
    return q,normals,colors,metrics[:,4].sum()/(n*49*16),checks
