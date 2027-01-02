"""Subcell features of the deposited parcels in the material frame."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, zoom
from model import plates, sat

from functools import lru_cache
from kernels import support

@lru_cache(maxsize=18)
def local_shape(tag,n,vertices,triangles,angles):
    verts=np.frombuffer(vertices,dtype='d').reshape(-1,3)
    faces=np.frombuffer(triangles,dtype='i').reshape(-1,3)
    yaw=np.frombuffer(angles,dtype='d')

    # Mesoscopic crumb -> torn, pitted interior and toasted exterior.
    # The packet centre, damage, size, temperature and spin stay with it.
    m=len(verts)
    g=np.random.default_rng(9331+17*m+n)
    nucleus=tag not in ('grist','fines')
    if not nucleus:
        from optics import random_shape
        return random_shape(verts,faces,n,yaw,g)
    # Perturb angular spacing, keeping the end caps together.
    u=verts[None]+g.uniform(-1,1,(n,m,3))*(.10 if nucleus else .145)*(1-abs(verts[None,:,2:])**3)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    phase=g.uniform(-np.pi,np.pi,(4,n,1))
    x,y,z=u.transpose(2,0,1)
    cleft=np.maximum(0,np.cos(4.2*x+3.5*z+phase[0]+np.sin(4*y+phase[1])))**4
    ridge=np.cos(5.2*y-1.2*z+phase[1])*np.sin(5*z+2*x+phase[2])
    grit=g.uniform(-1.,1.,(n,m))
    cavity=sat((-grit-.47)*2.3)
    scale=1+.22*ridge-.32*cleft+.135*grit-.15*cavity
    # Sheared facets, flattened flakes, chipped corners. Split hollows are
    # geometric so light reaches their sides at grazing incidence.
    local=np.sign(u)*np.abs(u)**.79*scale[...,None]
    local[:,:,0]+=.31*z*np.cos(phase[2])
    local[:,:,1]+=.28*x*np.sin(phase[3])
    local[:,:,2]*=g.uniform(.69,1.15,(n,1))
    tilt=g.uniform(-1.2,1.2,(n,1))
    local[:,:,1],local[:,:,2]=(local[:,:,1]*np.cos(tilt)-local[:,:,2]*np.sin(tilt),
                               local[:,:,2]*np.cos(tilt)+local[:,:,1]*np.sin(tilt))
    co,si=np.cos(yaw[:,None]),np.sin(yaw[:,None])
    local[:,:,0],local[:,:,1]=local[:,:,0]*co-local[:,:,1]*si,local[:,:,1]*co+local[:,:,0]*si
    shade=1+.29*grit+.21*ridge-.20*cleft-.14*cavity
    coat=1.-sat(.5*ridge+.65*cleft)[...,None]*[.07,.25,.41]
    idx=faces[None]+np.arange(n,dtype='i')[:,None,None]*m
    hole=(g.random(idx.shape[:2])<.127) if nucleus else None
    return local,shade,coat,idx,hole

def fracture(surface,tag,p,r,c,temp,verts,faces,yaw):
    n,m=len(p),len(verts)
    local,shade,coat,idx,hole=local_shape(tag,n,verts.tobytes(),faces.tobytes(),yaw.tobytes())
    v=p[:,None]+local*r[:,None]
    color=c[:,None]*shade[...,None]
    color*=coat
    if hole is not None:
        # Excavate pores in the deformed triangle, retaining its edges.
        q,f=np.nonzero(hole)
        tri=idx[q,f]
        corner=v.reshape(-1,3)[tri];middle=corner.mean(1)
        normal=np.cross(corner[:,1]-corner[:,0],corner[:,2]-corner[:,0])
        normal/=np.maximum(1.e-12,np.linalg.norm(normal,axis=1,keepdims=True))
        depth=np.minimum(.00127,.39*np.linalg.norm(corner[:,0]-corner[:,1],axis=1))
        floor=middle[:,None]+.51*(corner-middle[:,None])-depth[:,None,None]*normal[:,None]
        inner=np.arange(floor.size//3,dtype='i').reshape(-1,3)+n*m
        walls=[]
        for j in range(3):
            k=(j+1)%3
            walls.extend([np.stack((tri[:,j],tri[:,k],inner[:,k]),1),
                          np.stack((tri[:,j],inner[:,k],inner[:,j]),1)])
        idx=np.vstack([idx[~hole],inner,*walls])
        v=np.vstack((v.reshape(-1,3),floor.reshape(-1,3)))
        color=np.vstack([color.reshape(-1,3),np.repeat(c[q]*[.41,.33,.26],3,axis=0)])
        t=np.r_[np.repeat(temp,m),np.repeat(temp[q],3)]
    else:t=np.repeat(temp,m)
    surface.mesh(tag,v,idx,color.reshape(-1,3),t)

def soften(b,v,x,rho,theta,phase):
    # Roll the two cut rims inwards as turgor is lost. Let the two
    # unsupported ends sag under gravity, limited by the actual porcelain.
    ids=np.flatnonzero(b.served)
    if not len(ids):return
    h=b.h
    plate=np.array([int(b.flesh.owner[i][-1]) for i in ids])
    rel=v[ids]-plates[plate,None,None,:]
    rad=np.linalg.norm(rel[...,:2],axis=-1)
    floor=np.interp(rad,[0,.066,.078,.09,.096],[.005,.007,.015,.030,.048])
    soft=h.soft[ids,None,None]*sat(h.juice[ids,None,None]/1.68)
    load=sat(b.service.damage[ids,None,None]/.002)
    axis=x[ids];az=phase[ids]
    thin=sat(abs(axis)/.036)
    corner=abs(2*rho-1)**5*abs(theta*16/np.pi)**2
    crease=np.sin(460*axis+az+1.5*np.sin(5*rho+az))
    sag=thin**1.67*(.003+.003*load+.0017*np.sin(az+127*axis))
    pulp=soft*(.00122*np.cos(178*axis+az+3*rho)+.00049*crease)
    anchor=b.flesh.p[ids,None,None,:]
    delta=v[ids]-anchor
    v[ids,:, :,0]+=pulp*np.sin(az)-.042*corner*soft*delta[...,0]
    v[ids,:, :,1]+=pulp*np.cos(az)-.042*corner*soft*delta[...,1]
    dz=soft*(-sag-(.31*corner+.037*load)*delta[...,2])+.61*pulp
    v[ids,:,:,2]=np.maximum(floor+.00006,v[ids,:,:,2]+dz)

def contact_skin(data,crumb=None,previous=None):
    # Exposed, refined supports in a 1 mm grid inside the solver cells.
    # Preserve a small capillary bridge over open crumb pores.
    if crumb is None:
        a=np.arange(-96,97)*.001
        x,y=np.meshgrid(a,a)
        z=np.broadcast_to(np.interp(np.hypot(x,y),[0,.066,.078,.09,.096],
                                  [.005,.007,.015,.030,.048]),(4,len(a),len(a))).copy()
        for key in ('flour','sugar','butter','salt','grist','fines','oats','oatFold'):
            for v,*_ in data.get(key,()):support(z,v,plates)
        return z
    z=crumb.copy()
    for key in ('flesh','cut','serum','fibres'):
        for v,*_ in data.get(key,()):support(z,v,plates)
    if previous is None:return gaussian_filter(maximum_filter(z,(1,3,3)),(0,.91,.91))
    # The first axis is plate identity, with neither dilation nor heat
    # propagation between dishes. Compare the complete 1 mm support.
    result=np.empty_like(z)
    for i,bed in enumerate(z):
        old=previous.get(i)
        if old is None or not np.array_equal(old[0],bed):
            old=bed.copy(),gaussian_filter(maximum_filter(bed,3),.91)
            previous[i]=old
        result[i]=old[1]
    return result

def wet_surface(f,skin):
    # The FV thickness includes filled pores. Reconstruct the liquid-air
    # interface from the conserved free-surface head and the fine support.
    from kernels import fine,smooth as gaussian_filter
    bulk=fine(f.bed.z)
    h=fine(f.h)
    head=gaussian_filter(bulk+h,1.38)
    base=gaussian_filter(.77*skin+.23*bulk,1.16)
    # State-dependent contact line. On a steep face the same volume covers
    # more true surface area. Cream retained below peaks fills the pores.
    gy,gx=np.gradient(base,.001)
    area=np.sqrt(1+gx*gx+gy*gy)
    coat=gaussian_filter(h,1.08)
    wet=sat((coat-.000042)/.00049)
    wet=wet*wet*(3-2*wet)
    depth=wet*(.77*np.maximum(0,head-base)+.23*coat)
    # Do not flood dry hollows merely because the contact surface steps down.
    depth=np.minimum(depth,1.55*coat)
    depth*=f.vol.sum()/(depth.sum()*1.e-6)
    normal=depth/area
    top=base+depth
    # Surface tension rounds the thick liquid, leaving thin wet trails and
    # a continuous rolled contact line against both fruit and ceramic.
    smooth=gaussian_filter(top,1.62)
    top=top+(smooth-top)*sat(normal/.002)*.83
    top=np.maximum(base+.21*depth,top)
    height=(top-base)*wet
    height*=f.vol.sum()/(height.sum()*1.e-6)
    return base,base+height,height/area
