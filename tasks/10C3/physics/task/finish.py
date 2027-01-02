"""Service surfaces. SI positions and projected volumes, masses in grams."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from .batch import RHO, stations, rx, ry, rz
from .grain import sauce_fields, emulsion_color


def peanuts(mesh):
    """One connected kernel or cotyledon per measured parcel, with a broken end."""
    b = mesh.b
    a,t = np.meshgrid(np.arange(36)*(2*np.pi/36),np.linspace(-np.pi/2,np.pi/2,27))
    u = np.sin(t)
    for i in np.flatnonzero(b.kind==4):
        rng = np.random.default_rng(43011+i)
        rand = rng.uniform
        split = rng.random()<.73
        chip = rng.random()<.37
        length = rand(5.25,7.45) if not chip else rand(4.05,5.6)
        width = rand(3.05,3.93)
        thick = rand(2.5,3.05) if not split else rand(2.12,2.64)
        waist,curve,phase = rand(.02,.155),rand(-.48,.55),rand(0,6.28)
        # A tapered embryo end, shallow waist and asymmetric toasted shoulders.
        radius = np.cos(t)**.82*(1-waist*np.exp(-((u+.09)/.29)**2))
        radius *= 1-rand(.025,.155)*u+.035*np.sin(5*u+phase)
        radius *= 1+.028*np.cos(3*a+2*u+phase)+.016*np.sin(6*a-4*u)
        x = length*u
        y = width*np.cos(a)*radius
        z = thick*np.sin(a)*radius
        pulp = np.zeros_like(z)
        if split:
            # Flatten just the cleavage side. The pale channel flares near
            # the germ and disappears before reaching the rounded perimeter.
            channel = np.exp(-((y-.22*np.sin(4*u+phase))/.50)**2)
            germ = np.exp(-((x-.56*length)/1.19)**2-((y+.14)/.79)**2)
            lip = .86-.18*u+.08*y+.16*radius-.25*channel-.46*germ
            pulp = np.clip((z-lip+.32)/.65,0,1)
            z = .5*(z+lip-np.hypot(z-lip,.24))+.64
        cut = np.zeros_like(z)
        if chip:
            bevel = -length*.68+rand(-.31,.31)*y+rand(-.22,.22)*z
            # Chipped, uneven fracture with a small rolled rim.
            bevel += .10*np.sin(5*y+phase)*np.cos(4*z-2*y)
            cut = np.clip((bevel-x+.35)/.60,0,1)
            x = .5*(x+bevel+np.hypot(x-bevel,.27))-.14*length
        y += curve*(u*u-.28)+.13*np.sin(4*u+phase)
        z += .17*np.sin(3*u+phase)+.09*np.cos(y*1.3+phase)
        grain = np.sin(6*y+1.3*x+phase)*np.sin(4*x-2*z)+.55*np.cos(9*y+6*z+phase)
        z += grain*.064
        roast = rand(.72,1.19)*(.94+.144*np.sin(1.16*x+.77*y+phase)+.09*grain)
        roast *= 1-.16*u**4+.071*np.cos(3*a+phase)
        outside = np.array([.76,rand(.305,.42),rand(.079,.148)])*roast[...,None]
        inside = np.array([.955,.688,.362])*(.93+.055*grain+.04*np.cos(1.8*y+x))[...,None]
        if split:
            inside *= (1-.28*germ-.135*channel)[...,None]
        col = outside+(inside-outside)*np.maximum(pulp,cut)[...,None]
        # Angles are the same per-piece frame in the hopper and on the food.
        roll = rand(-.74,.74) + (np.pi if split and rng.random()<.18 else 0)
        # A broken kernel can lie crosswise to its parcel axis. Keep the
        # scatter in material coordinates, from pickup through release.
        skew = rand(-1.46,1.46)
        R = rz(b.angles[i]+skew)@ry(rand(-.29,.29))@rx(roll)
        p = np.stack([x,y,z],-1)*.001
        mesh.add('kernel',4000+i,b.p[i]+p@R.T,b.surface[i],col)


def normals(p,faces,weld):
    """Angle changes on the wet film should reflect light across triangle edges."""
    if weld:
        # Match the two parametric copies of a quarter-section seam.
        v = np.rint(p*1.e6).astype('int64')
        _,index = np.unique((v[:,0]<<42)+(v[:,1]<<21)+v[:,2],return_inverse=True)
        index = index.ravel()
    else:
        index = np.arange(len(p))
    a,b,c = (p[faces[:,k]] for k in range(3))
    d = np.cross(b-a,c-a)
    group = index[faces].ravel()
    n = np.stack([np.bincount(group,weights=np.repeat(axis,3),minlength=len(p))
                  for axis in d.T],axis=1)[index]
    size = np.linalg.norm(n,axis=1)
    n[size<1.e-16] = [0,0,1]
    return np.ascontiguousarray(n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-16),'f')


from functools import lru_cache
@lru_cache(None)
def bowl_grid(stride=1):
    import cv2
    cv2.setNumThreads(1)
    x=np.linspace(-.09,.09,361)[::stride]
    X,Y=np.meshgrid(x,x)
    radius=np.hypot(X,Y)
    floor=np.interp(radius,[.053,.058,.063,.073,.083,.089,.091],
                    [.008,.009,.014,.028,.044,.057,.059])
    return X,Y,radius,floor,x[1]-x[0]

@lru_cache(None)
def topcoat(j):
    x=np.linspace(-.09,.09,361)
    X,Y=np.meshgrid(x,x)
    fields=sauce_fields(np.stack([X,Y,np.zeros_like(X)],-1),200+j)
    prng=np.random.default_rng(10539+j)
    coarse=gaussian_filter(prng.standard_normal(X.shape),9.9)
    coarse/=coarse.std()
    return fields,coarse,emulsion_color(fields)*np.clip(1+.043*coarse,.86,1.12)[...,None]
def service_surface(mesh,j,stride=1):
    """A free boundary over the measured pile with a yield meniscus.

    The mixed rice and solids form a porous bed. Resolve the bed's upper
    envelope from the projected mesh, normalize packing by actual inventory,
    then integrate only unoccupied column space. Film stays on the substrate.
    Its projected mass per area sets local retention of the common pool.
    """
    b = mesh.b
    free = b.pool(j)
    center = stations[j,:2]
    # Match the ceramic profile in Surface.vessels including the curved rim.
    X,Y,radius,floor,dx=bowl_grid(stride)

    # The grain tips, roots and wilted blades all bound the pore volume.
    from .material import lib,libmask
    import cv2
    def blur(x,s):return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT)
    # Keep the spatial scales in metres on either lattice.
    def maximum(x,n):
        width=2*round((n-1)/2/stride)+1
        return cv2.dilate(x,np.ones((width,width),'uint8'))
    top = np.zeros_like(X)
    for p in mesh.bed[j]:
        v=np.ascontiguousarray(p,'f')
        lib().bed(len(v),v.ctypes.data,None,top.ctypes.data,*center,b.z[j],len(X))
    top = np.maximum(floor,maximum(top,7))
    height = np.maximum(0,top-floor)
    deposit = np.zeros_like(X)
    for shell,mass in mesh.films[j]:
        v=np.ascontiguousarray(shell,'f');w=np.ascontiguousarray(mass,'f')
        lib().bed(len(v),v.ctypes.data,w.ctypes.data,deposit.ctypes.data,*center,b.z[j],len(X))
    attached = deposit.sum()
    # A narrow adhering ridge resolves into a broader collar in the valleys.
    wet = blur(deposit,.0046/dx)/(dx*dx)
    coverage = -np.expm1(-wet/870.)  # 0.87 kg/m² projected coating
    ceiling = blur(maximum(top,19),.0045/dx)
    # The retention length is limited by gravity and the available wetting
    # layer. Offset tips stay proud, depressions between close faces fill.
    # Wicking between adjacent faces is strongest in sheltered saddles.
    # Smooth the local depression so individual rice grains do not stamp
    # peaks onto the free surface.
    hollow = np.maximum(0,ceiling-blur(top,.0026/dx))
    capacity = .024*coverage + np.minimum(.009,hollow)*np.sqrt(coverage)
    adhesion = blur(coverage,.0018/dx)
    # Irregular coconut curds and small oil lenses break up the reflection.
    fields,coarse,col=topcoat(j)
    if stride>1:
        fields=(fields[0][::stride,::stride],)
        coarse=coarse[::stride,::stride]
        col=col[::stride,::stride]
    ripple = fields[0] + .00035*coarse*(.45+.55*adhesion)
    ripple += min(.002,b.film[j])*np.cos(232*radius-b.phase+coarse*.29)
    # As in Batch.level use 1 g/ml as the effective solid displacement.
    area = dx*dx
    packing = min(.98,(b.solid(j)*1.e-6+attached/RHO)/max(area*height.sum(),1.e-12))
    # Use the equivalent displaced column, capped by the actual local
    # envelope. The rice bed bears the reduced sauce above the porcelain.
    support = floor+packing*height
    z=np.empty_like(X)
    cov=np.sqrt(coverage)
    args=(ceiling,capacity,cov,ripple,support,z)
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in args)
    mid=lib().level(X.size,*(a.ctypes.data for a in args),free/(RHO*area))
    grams=RHO*area*np.maximum(0,z-support).sum()
    # Clip only the dry cells under the porcelain. Adjacent faces meet the
    # actual sloping wall. Never close the surface across the rim.
    from .surface import grid
    f = grid(*z.shape,False)
    live=(z>floor).ravel()
    f=f[libmask(f,live.astype('f'))]
    if not len(f):return
    p = np.stack([X+center[0],Y+center[1],z+b.z[j]],axis=-1)

    t = np.clip(radius/min(.063,.035+.028*(free/150)**.36),0,1)
    T = b.T[j]-(b.T[j]-21)*(.006+.022*t*t)+.05*(b.heat[j]-b.T[j])*(1-t)
    mesh.add('roux',500+j,p,T,col,False,faces=f)
    mask = (z>floor)&(z>top-.001)&(z>mid+.003)
    b.mesh_pool[str(j)] = dict(grid_m=dx,attached_g=attached,free_g=free,integrated_free_g=grams,
        bed_fraction=packing,level_mm=mid*1000,max_rise_mm=(z-mid).max()*1000,
        raised_gap_area_cm2=mask.sum()*area*1.e4)
