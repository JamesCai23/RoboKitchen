"""Metric free-surface reconstruction for the observed 01C1 coarse parcels.

This is a renderer of measured moving volumes, not a replacement fluid solver.
It cannot create contact, add food, set rigid poses or issue a command. Each
vertex has a material temperature for the instance / depth registered camera.
"""
import numpy as np
from scipy.spatial import cKDTree

from .bodies import vectors


def liquid_skin(centers,base,volume,C,egg,mix,fixed,grain=.002,boundary=None,width_m=.057,level=False,curd_ids=None,subcell=False,support_profile=None,breakup=False):
    """Quadratic compact kernels, integrated separately to the surviving m³."""
    c = np.asarray(centers,dtype=float)
    lower = c[:,:2].min(0)-.063
    upper = c[:,:2].max(0)+.063
    if np.max(upper-lower)>.39:
        raise ValueError('disconnected material cluster')
    # Smooth a mobile liquid further than a set curd. Fixed-seed harmonics
    # represent roughness within each parcel rather than a camera-space texture.
    xx,yy = np.meshgrid(*(np.arange(a,b,grain) for a,b in zip(lower,upper)))
    xy = np.c_[xx.ravel(),yy.ravel()]
    reach = min(.062,1.56*width_m) if curd_ids is not None else width_m
    dist,ix = cKDTree(xy).query(c[:,:2],k=min(len(xy),int(np.pi*(reach/grain+2)**2)))
    fraction = np.asarray(fixed)[:,None]
    width = width_m*(1-.36*fraction)
    uv = xy[ix]-c[:,None,:2]
    xx0,yy0 = uv[:,:,0],uv[:,:,1]
    phase = np.arange(len(c))[:,None]*1.756
    q = dist/width
    if curd_ids is not None:
        # A material parcel carries its fold axis across transfers. On setting,
        # anisotropic flow creates scalloped margins and thick, bent folds.
        # Width is bounded; the clipped kernel is renormalized per parcel.
        phase = np.asarray(curd_ids,dtype=float)[:,None]*2.39996323
        a,b=np.cos(phase),np.sin(phase)
        u=a*xx0+b*yy0
        w=a*yy0-b*xx0
        bend=.0029*np.sin(257*u+phase)+.0016*np.cos(409*u-1.6*phase)
        xx0=u
        yy0=w+fraction*bend
        size=1.+fraction*(.09+.16*np.cos(phase*1.84))
        stretch=1.+fraction*(.32+.16*np.sin(1.372*phase))
        theta=np.arctan2(w,u)
        rim=1+fraction*(.09*np.sin(theta*3+phase)+.075*np.sin(theta*5-1.3*phase))
        q=np.hypot(u/stretch,yy0*stretch)/(width*size*rim)
    ridge = np.sin(336*xx0+phase+1.37*np.sin(221*yy0))+np.cos(484*yy0+phase+.84*np.sin(354*xx0))
    fringe = np.sin(741*xx0+903*yy0+phase)*np.cos(891*yy0-phase)
    kernel = np.maximum(0,1-q*q)**2*(1+fraction*(.235*ridge+.135*fringe))
    if curd_ids is not None:
        # Relax the edges into the remaining mobile liquid. No extra volume.
        lip=np.maximum(0,1-(dist/reach)**2)**3
        roll=(np.sin(274*yy0+1.5*np.sin(xx0*153)+phase)+1.)*.5
        kernel *= 1.+fraction*(.64*roll**2-.26)
        kernel *= np.clip((reach-dist)/.003,0.,1.)
        kernel += (.033+.1*(1-fraction))*lip
    if breakup:
        # Remove the thin continuous halo as each parcel sets. A soft
        # shoulder leaves the measured parcel mass in thicker discrete
        # folds instead of needle peaks on an unbroken surface.
        set_weight=np.clip((fraction-.17)/.48,0.,1.)
        mask=np.clip((kernel-.052)/.11,0.,1.)
        kernel*=1.-set_weight*(1.-mask)
        kernel=kernel/(1.+1.46*set_weight*kernel)
    if boundary is not None:
        origin,radius = boundary
        rad = np.linalg.norm(xy[ix]-origin,axis=2)
        kernel *= np.clip((radius-rad)/.003,0.,1.)
        if support_profile is not None:
            # Curds cannot spread uphill as an indefinitely thin film.
            # Compare the rise at a grid vertex with the local material head
            # before conservative per-parcel quadrature.
            wall=np.interp(rad,*support_profile)
            here=np.interp(np.linalg.norm(c[:,:2]-origin,axis=1),*support_profile)
            head=volume[:,None]/(np.pi*width**2)
            kernel*=np.clip(1.-np.maximum(0.,wall-here[:,None])/(2.*head+.00025),0.,1.)
            kernel*=np.clip((kernel-.004*fraction)/.020,0.,1.)
        dry = kernel.sum(axis=1)==0
        kernel[dry,0] = 1.
    kernel /= kernel.sum(axis=1,keepdims=True)
    h = kernel*(volume[:,None]/grain**2)
    def scatter(field):
        return np.bincount(ix.ravel(),weights=field.ravel(),minlength=len(xy))
    height = scatter(h)
    scale = 1./np.maximum(1e-13,height)
    zfloor = scatter(h*base[:,None])*scale
    temp = scatter(h*C[:,None])*scale
    # Degenerate perimeter cells collapse to the local support plane.
    zfloor[height<1e-12] = base[cKDTree(c[:,:2]).query(xy[height<1e-12])[1]]
    if level and boundary is not None:
        # Level the still-fluid fraction within the wetted footprint, leaving
        # settled edges and immobile curds intact. Conserve integral and heat.
        radius_xy = np.linalg.norm(xy-origin,axis=1)
        nearest = cKDTree(c[:,:2]).query(xy)[0]
        footprint = np.clip((radius-radius_xy)/.005,0.,1.)*np.clip((.066-nearest)/.016,0.,1.)
        mobile = .68*(1.-np.clip(fixed,0.,1.))**2
        if breakup:
            mobile *= np.clip((.50-fixed)/.31,0.,1.)
        flowing = scatter(h*mobile[:,None])
        total_flow = flowing.sum()
        if total_flow>0 and footprint.sum()>0:
            film = footprint*(total_flow/footprint.sum())
            old = height-flowing
            height = old+film
            def carry(field,values):
                return (old*field+film*np.average(values,weights=volume*mobile))/np.maximum(height,1.e-13)
            temp = carry(temp,C)
            zfloor = carry(zfloor,base)
        else:
            def carry(field,values):
                return field
    p = np.c_[xy,zfloor+height]
    ind = np.arange(len(p)).reshape(xx.shape)
    a,b,v,d = (x.ravel() for x in (ind[:-1,:-1],ind[:-1,1:],ind[1:,:-1],ind[1:,1:]))
    tri = np.concatenate([np.c_[a,b,d],np.c_[a,d,v]])
    if not (subcell and boundary is not None):
        tri = tri[height[tri].min(1)>1.e-5]
    # Material, not time or the command phase, determines colour and opacity.
    yolk = scatter(h*egg[:,None])*scale
    raw = np.array([1.,.968,.826]) + yolk[:,None]*[0.,-.34,-.758]
    blend = scatter(h*mix[:,None])*scale
    coag = scatter(h*fraction)*scale
    if level and boundary is not None:
        blend = carry(blend,mix)
        coag = carry(coag,fixed)
        raw = np.array([1.,.968,.826])+carry(yolk,egg)[:,None]*[0.,-.34,-.758]
    cooked = np.array([.975,.768,.308])+coag[:,None]*[.002,.087,.152]
    rgb = (1-blend[:,None])*raw + blend[:,None]*cooked
    z = height/max(.002,np.mean(height[height>.002]) if (height>.002).any() else 0.)
    rgb *= (.947+.037*np.tanh(z-1))[:,None]
    if curd_ids is not None:
        crest=scatter(h*fraction*(roll-.5))*scale
        rgb += crest[:,None]*np.array([.06,.135,.25])
    if breakup:
        # Darker yellow in the creases, paler on raised, set surfaces.
        rgb*=1.-np.clip(coag,0.,1.)[:,None]*np.array([.034,.103,.231])
        rib=np.tanh((height-.005)/.0035)*np.clip(coag,0.,1.)
        rgb+=rib[:,None]*[.028,.064,.113]
    if subcell and boundary is not None:
        p,tri,temp,rgb=close_wet_edge(p,tri,temp,height,rgb,zfloor,origin,radius)
    owner = cKDTree(c[:,:2]).query(p[tri,:2].mean(1))[1]
    return p,tri,owner,np.clip(rgb,0,1)**2.2,temp,float(height.sum()*grain**2)


def vertex_normals(v,f):
    n = np.zeros_like(v)
    a,b,c = v[f].transpose(1,0,2)
    fn = np.cross(b-a,c-a)
    for j in range(3):
        np.add.at(n,f[:,j],fn)
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
    return n


def upload(mesh,v,f,rgb,*,normals=None):
    from pxr import Vt
    mesh.CreatePointsAttr().Set(vectors(v))
    mesh.CreateExtentAttr().Set(vectors([v.min(0),v.max(0)]))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray(len(f),3))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),dtype='i')))
    n = vertex_normals(v,f) if normals is None else normals
    mesh.CreateNormalsAttr().Set(vectors(n))
    mesh.CreateDisplayColorAttr().Set(vectors(rgb))


def paint_eggs(t):
    from pxr import UsdGeom
    parts = t.plan.parts[:-1]
    bodies = [t.k.read(p.name) for p in parts]
    x = np.array([b[0] for b in bodies])
    volume = np.array([(p.grams-p.vapor)*1.e-6/1.032 for p in parts])
    bottom = x[:,2] - np.array([p.height*.5 for p in parts])
    c = np.array([p.C for p in parts])
    mixed = np.array([p.mix for p in parts])
    fixed = np.array([p.set_frac for p in parts])
    labels = np.array([float(p.group=='egg') for p in parts])
    if np.max(np.ptp(x,axis=0))>.26 or cKDTree(x[:,:2]).query(x[:,:2],k=2)[0][:,1].min()<.009:
        return {'skin':'separated hulls'}
    v,f,owner,rgb,temps,total = liquid_skin(x,bottom,volume,c,labels,mixed,fixed)
    if len(np.unique(owner))!=len(parts):
        return {'skin':'separated hulls'}
    for i,(p,(center,r)) in enumerate(zip(parts,bodies)):
        ids,inv = np.unique(f[owner==i],return_inverse=True)
        local = (v[ids]-center)@r
        mesh = UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
        upload(mesh,local,inv.reshape(-1,3),rgb[ids])
        p.xyz,p.field = local,temps[ids]
    return {'skin':'measured parcels','volume_ml':total*1.e6,'integral_error_ml':(total-volume.sum())*1.e6,
            'max_height_mm':float(1000*(v[:,2].max()-bottom.mean()))}


def close_wet_edge(vertices,grid,field,depth,colors,floor,origin,radius,threshold=1.e-5):
    """Subcell clipping of the wet footprint with shared material-space edges.

    Keep the original quadrature for volume. The zero-depth periphery extends
    only to the interpolated vessel wall or the wet/dry transition. No extra
    thermal source is introduced outside the supported liquid.
    """
    wet=depth>threshold
    count=wet[grid].sum(axis=1)
    interior=grid[count==3]
    mixed=grid[(count>0)&(count<3)]
    if not len(mixed):
        return vertices,interior,field,colors
    faces=[interior]
    n=len(vertices)
    # Each pair is directed outwards so adjacent triangles share one vertex.
    crossing=mixed[:,[0,1,1,2,2,0]].reshape(-1,2)
    crossing=crossing[wet[crossing[:,0]]!=wet[crossing[:,1]]]
    crossing=np.where(wet[crossing[:,:1]],crossing,crossing[:,::-1])
    encoded=np.unique(crossing[:,0]*n+crossing[:,1])
    i,j=encoded//n,encoded%n
    start=vertices[i,:2]
    delta=vertices[j,:2]-start
    a=delta[:,0]**2+delta[:,1]**2
    b=((start-origin)*delta).sum(axis=1)
    c=((start-origin)**2).sum(axis=1)-radius**2
    hit_wall=(-b+np.sqrt(np.maximum(0.,b*b-a*c)))/a
    limit=(depth[i]-threshold)/np.maximum(1.e-12,depth[i]-depth[j])
    weight=np.minimum(hit_wall,np.clip(limit,.02,.98))
    # Close at the local support plane, using the inner neighbour's
    # temperature and colour rather than dry cells with no physical owner.
    edge=np.c_[start+delta*weight[:,None],floor[i]]
    def add(a,b):
        return n+np.searchsorted(encoded,a*n+b)
    for num in (1,2):
        tri=mixed[wet[mixed].sum(axis=1)==num]
        if not len(tri):
            continue
        inside=wet[tri]
        first=np.argmax(inside&~np.roll(inside,1,axis=1),axis=1)
        u,v,w=tri[np.arange(len(tri))[:,None],(first[:,None]+np.arange(3))%3].T
        if num==1:
            faces.append(np.c_[u,add(u,v),add(u,w)])
        else:
            faces.append(np.c_[u,v,add(v,w)])
            faces.append(np.c_[u,add(v,w),add(u,w)])
    return np.vstack([vertices,edge]),np.vstack(faces),np.r_[field,field[i]],np.vstack([colors,colors[i]])
