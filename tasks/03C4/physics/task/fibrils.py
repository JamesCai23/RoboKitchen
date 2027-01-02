"""Anatomical fibre direction and hydrated tissue optics in true material coordinates.
No control state, image coordinates or new bodies. Both sides share the intact sheet.
"""
import numpy as np

def direction(cut,u,v,w):
    # Correlated bundles curve into the oblique connective sheet. A few larger
    # fascia branches split, with hydrated pink tissue between the strands.
    p=cut.phase
    x=88*u-26*w+4.1*np.sin(4.7*u+9.5*v+1.9*w+p)
    x+=1.45*np.sin(10*u+7.1*w+1.5*p)+.87*np.sin(13*v+14*u-3*w)
    x+=.8*cut.fan(u,v,w)
    fine=2.67*x+1.17*np.sin(9*w+19*u+p)+4.*np.sin(5.7*u-3.*w)
    filaments=(.5+.5*np.cos(fine))**2
    bridge=(.5+.5*np.sin(x))**1.75
    fork=(.5+.5*np.sin(1.47*x+3.3*np.cos(4*w+3*u)+p))**3
    return filaments,bridge,fork

def septum(cut,m):
    # Corrugated microtopography is present *before* any fork action. Refine
    # every hidden paired sheet identically, keeping the four original rims
    # fixed. Coincident, opposite-winding walls therefore enclose zero volume.
    # Each original edge receives one midpoint except external boundary edges,
    # which remain as built. Add a centroid fan with matching shared vertices.
    u,v,w=m.uvw.T
    inside=(v>1.e-9)&(v<1.-1.e-9)
    faces=m.face
    selection=np.flatnonzero(inside[faces].all(1)&(np.ptp(v[faces],axis=1)<1.e-11))
    # Resolve upper muscle where the smaller bundles intersect the fascia.
    # Keep lower membrane intact and reuse all original surface vertices.
    selection=selection[np.min(w[faces[selection]],axis=1)>.63]
    chosen=faces[selection]
    # Winding cannot influence the positions assigned to either side.
    # Both faces of a septum share the same diagonal, with opposite winding.
    e=chosen[:,[0,1,1,2,2,0]].reshape(-1,2)
    e=np.sort(e,axis=1)
    unique,inv,counts=np.unique(e,return_inverse=True,return_counts=True,axis=0)
    edges=unique[counts==2]
    add=np.where(counts==2,np.cumsum(counts==2)-1+len(u),-1)[inv].reshape(-1,3)
    mid=np.stack([chosen,add],axis=-1).reshape(-1,6)
    centres=np.arange(len(chosen))+len(u)+len(edges)
    tri=[]
    for k in range(3):
        a=mid[:,2*k]
        b=mid[:,2*k+1]
        c=mid[:,(2*k+2)%6]
        ok=b>=0
        tri.append(np.column_stack((a,np.where(ok,b,c),centres)))
        tri.append(np.column_stack((b[ok],c[ok],centres[ok])))
    keep=np.ones(len(faces),bool)
    keep[selection]=False
    m.face=np.concatenate([faces[keep],*tri],axis=0)
    # Barycentric addition preserves the material mapping on the closed surfaces.
    def mean(x):return np.concatenate([x,x[edges].mean(1),x[chosen].mean(1)])
    m.xyz=mean(m.xyz);m.uvw=mean(m.uvw)
    m.rgb=mean(m.rgb);m.rough=mean(m.rough)
    m.block=np.r_[m.block,m.block[edges[:,0]],m.block[chosen[:,0]]]
    m.region=np.r_[m.region,np.full(len(edges)+len(chosen),2,np.int32)]
    ids=np.unique(np.r_[chosen.ravel(),np.arange(len(u),len(m.xyz))])
    u,v,w=m.uvw[ids].T
    thin,clump,fork=direction(cut,u,v,w)
    dist=np.minimum(np.minimum(u,1.-u),np.minimum(1.-w,w-27./42.))
    fade=np.clip(dist/.052,0.,1.)
    # Up to 0.27 mm. The same sign on both halves leaves the solver gap
    # and mass unchanged. No branch can lift the undisturbed outside rim.
    relief=(.000145*(2*clump-1.)+.000078*(2*thin-1.)+.000046*(2*fork-1.))
    m.xyz[ids,1]+=fade*relief
    m.region[ids]=np.where(clump>.8,1,2).astype(np.int32)

def fixed_pigment(f):
    if not hasattr(f,'optics'):
        u,v,w=f.base.uvw.T
        a,b,c=direction(f.cut,u,v,w)
        lipid=f.cook_map[:,1]
        strands=np.clip(.52*lipid+.19*b+.09*c+.21*a+.29*f.cook_map[:,0],0.,1.)
        ridges=np.clip(.23*b+.56*a+.21*c,0.,1.)
        stain=.90+.10*strands
        f.optics=np.column_stack([stain,.38+.51*strands,.27+.61*strands,
                                   .42+.29*ridges+.14*(1.-strands)])

def flesh(f,mesh,ids):
    # A fixed spatial pigment field. Coagulation, remaining water and the
    # existing oil layer regulate scatter and the specular lobe continuously.
    if not np.any(f.set):return
    if ids is None:ids=np.arange(len(mesh.xyz))
    fixed_pigment(f)
    idx=f.lookup[ids,12:16]
    weights=f.coefficients[ids,:8].reshape(-1,4,2).sum(2)
    fixed=np.sum(f.set.ravel()[idx]*weights,axis=1)
    loss=np.sum(f.dry.ravel()[idx]*weights,axis=1)
    stain=f.optics[ids]
    mesh.rgb[ids]*=1.-fixed[:,None]*(1.-stain[:,:3])
    mesh.rough[ids]=np.clip(mesh.rough[ids]*(1.-fixed*(1.-stain[:,3])*(1.-.38*loss)),.055,.78)
