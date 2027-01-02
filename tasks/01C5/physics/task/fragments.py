"""Material coordinates for the loose bed. Never cache a solved pose."""
from functools import lru_cache
import numpy as np
from .mill import seed, plates

@lru_cache(None)
def shell(n,b):
    # Two single poles in place of the thin rings of slivers on a grit.
    # Stagger the rings, keeping a continuous closed fracture surface.
    a=np.arange(n)*2*np.pi/n + (np.arange(b)%2)[:,None]*np.pi/n
    z=np.linspace(-1.,1.,b+2)[1:-1,None]
    r=np.sqrt(1-z*z)
    v=np.stack(np.broadcast_arrays(r*np.cos(a),r*np.sin(a),z),-1).reshape(-1,3)
    v=np.vstack((v,[0.,0.,-1.],[0.,0.,1.]))
    f=[]
    for k in range(n):
        j=(k+1)%n
        f.extend([(n*b,j,k),(n*b+1,(b-1)*n+k,(b-1)*n+j)])
        for row in range(b-1):
            u=row*n+k
            w=row*n+j
            f.extend([(u,w,u+n),(w,w+n,u+n)] if row%2==0 else
                     [(u,w,w+n),(u,w+n,u+n)])
    return v,np.array(f,'i')

@lru_cache(None)
def repeats(n,count,bands):
    v,f=shell(count,bands)
    return (f+np.arange(n,dtype='i')[:,None,None]*len(v)).reshape(-1,3)

def tissue(m):
    # One irregular split centre and attached millimetre-size crumbs. The
    # other coloured cut seeds are streaks within the same parent surface.
    r=np.random.default_rng(seed+371)
    n=len(m.P)
    unit,faces=shell(11,6)
    grit,small=shell(5,2)
    a=len(unit)
    count=5
    offsets=(np.sign(unit)*np.abs(unit)**.80)[None]*[.00565,.00565,.0046]
    offsets=offsets*(1+r.normal(0,.115,(n,a,1)))
    # Each split has its own cleavage plane and orientation.
    edge=r.uniform(.0019,.0045,(n,1))
    offsets[:,:,0]=np.minimum(offsets[:,:,0],edge+r.normal(0,.00035,(n,a)))
    cut=offsets[:,:,0]>edge-.00035
    attach=r.integers(0,a,(n,count))
    sizes=r.uniform(.0006,.00165,(n,count,1,1))*r.uniform(.60,1.33,(n,count,1,3))
    bits=offsets[np.arange(n)[:,None],attach,None]+grit*sizes*r.uniform(.71,1.24,(n,count,len(grit),1))
    offsets=np.concatenate((offsets,bits.reshape(n,-1,3)),axis=1)
    angle=r.uniform(-np.pi,np.pi,(n,1))
    x,y=offsets[:,:,:2].copy().transpose(2,0,1)
    offsets[:,:,0]=x*np.cos(angle)-y*np.sin(angle)
    offsets[:,:,1]=x*np.sin(angle)+y*np.cos(angle)
    albedo=r.uniform(.78,1.10,(n,1,1))*np.array([179.,165.,111.])
    albedo[m.lot=='red_onion']=[159,90,111]
    albedo[m.lot=='parsley']=[65,91,31]
    c=albedo*r.uniform(.82,1.19,(n,a,1))
    c[cut]=.5*c[cut]+[111.,90.,55.]
    q=r.random((n,a))
    c[q<.044]=[64.,86.,33.]
    c[q>.981]=[132.,61.,72.]
    crumbs=c[np.arange(n)[:,None],attach]
    crumbs[r.random((n,count))<.13]=[61,80,24]
    c=np.concatenate((c,np.repeat(crumbs,len(grit),axis=1)),axis=1)
    f=np.concatenate((faces,repeats(count,5,2)+a))
    # Each undeformed shell and its five attached fragments only translate.
    # Calculate area-weighted directions once in the parent's coordinates.
    # The palms still use the deformed world geometry below.
    from . import accel
    stride=offsets.shape[1]
    faces=(f+np.arange(n,dtype='i')[:,None,None]*stride).reshape(-1,3)
    normal=accel.normals(offsets.reshape(-1,3),faces).reshape(n,stride,3)
    return offsets,np.clip((c/255.)**2.2,0,1).astype('f'),faces,normal

def split_fields(m):
    from .accel import local_bounds
    offsets,colours,faces,directions=m.tissue
    ids=np.flatnonzero(m.core)
    return (ids,local_bounds(offsets[ids].astype("f")),colours[ids].reshape(-1,3),
            faces[:len(ids)*(len(faces)//len(offsets))],directions[ids].reshape(-1,3))

def bed(m,mask,changed):
    offsets,colours,faces,directions=m.tissue
    stride=offsets.shape[1]
    if m.groups is None:
        # Each parent has immutable local triangles, tint and directions.
        # Keep the four reserved garnish IDs out of the mill entirely.
        if not hasattr(m,'split_fields'):m.split_fields=split_fields(m)
        from .loose import Motion
        live=mask[m.split_fields[0]]
        if changed('meal',(live.tobytes(),m.P.tobytes())):
            yield 'meal',Motion(m.split_fields,m.P,live,changed),.62,0
        else:yield 'meal',None,.62,0
        return
    # After actual material partition, a hand only deforms its own portion.
    # Never drag a single BVH from blade to plate over all four portions.
    for g in range(4):
        ids=np.flatnonzero(mask & (m.groups==g))
        if not len(ids):continue
        key='meal'+str(g)
        p=m.P[ids]
        comp=m.comp[g]
        signature=ids.tobytes()
        if not changed(key,(signature,p.tobytes(),comp)):
            yield key,None,.62,0
            continue
        normal=None
        if not comp:
            from .accel import parcels,gather3
            v,_=parcels(offsets,p,ids)
            if changed(key+'N',signature):
                normal=gather3(directions,ids)
        else:
            v=offsets[ids]
            # As the palms close the bed spreads into the neighbouring
            # interstices. Limit vertical relief at actual supporting faces.
            v[:,:,:2]*=1.+.17*comp
            v+=p[:,None]
            v=v.reshape(-1,3)
            z=v[:,2]
            relief=.00046*(1+np.sin(819*v[:,0]+g)*np.cos(923*v[:,1]))
            # While still airborne the upper boundary follows the bed,
            # never a target pose. Do not push a face past its own parcel.
            floor=plates[g,2]
            middle=max(floor+m.height_pat,np.average(p[:,2],weights=m.m[ids]))
            centers=np.repeat(p[:,2],stride)
            lo=np.minimum(centers,middle-m.height_pat+relief)
            hi=np.maximum(centers,middle+m.height_pat-relief)
            z+=comp*(np.clip(z,lo,hi)-z)
            np.maximum(z,floor,out=z)
        from .accel import gather3
        c=gather3(colours,ids) if changed(key+'C',signature) else None
        triangles=faces[:len(ids)*(len(faces)//len(offsets))]
        yield key,((v,triangles,c) if comp else (v,triangles,c,normal)),.62,0
