"""Flexible lobed laminae with a short petiole and branching raised ribs."""
import numpy as np
from grid import lib

def leaf_shape(theta):
    # Radial outline about the blade junction. The long taper on the
    # proximal side shares vertices with the stem.
    a=np.linspace(-np.pi,np.pi,128,endpoint=False)[None,None,:]
    r=np.linspace(.001,1,15)[None,:,None]
    t=theta[:,None,None]
    phi=a+.052*np.sin(3*a+t)+.035*np.cos(7*a-2*t)
    scallop=(1-.41*np.abs(np.sin(2.5*phi))**7-.14*np.abs(np.sin(8*phi+t))**6)
    scallop*=1-.066*np.sin(21*phi+t)**6+.061*np.sin(4*phi+t)
    stem=np.exp(-((np.pi-abs(a))/.062)**4)
    radius=r*(scallop*(.78+.31*np.cos(a))+.89*stem)
    x=radius*np.cos(a)-.075*r
    y=radius*np.sin(a)*(1+.14*np.sin(t))+.084*np.sin(t)*x*x
    mid=np.abs(y-.084*np.sin(t)*x*x)
    ribs=np.minimum(mid,np.abs(mid-.82*(x+.3)))
    veins=np.exp(-(ribs/.032)**2)+.55*np.exp(-((mid-.84*(x-.13))/.025)**2)
    fold=.38*abs(y)+.19*np.sin(5*phi+t)*r+.13*np.sin(3*x+t)*y+.055*veins
    return np.stack([x,y,fold],-1),veins

def leaf_contact(f,ground,h):
    # Wet sliding friction damps lateral motion. Each lamina exerts a
    # bounded contact impulse on its neighbours. A convex yolk deflects
    # the light leaves down its sides. The gel resists their small reaction.
    ids=np.flatnonzero(ground & f.leaf)
    if not len(ids):return
    xy=f.p[ids,:2]; sup=f.support[ids]
    from plan import PLATES
    yolks=np.flatnonzero(f.yolk & (f.support>=0) & (f.support<=2))
    radius=np.array([f.yolk_radii(k)[0] for k in yolks])
    dv=np.empty((len(ids),2))
    args=(np.ascontiguousarray(xy),sup,f.leaf_radius[ids],np.ascontiguousarray(f.p[yolks,:2]),
          f.support[yolks],radius,PLATES,dv)
    lib.leaf_push(len(ids),len(yolks),*(x.ctypes.data for x in args))
    f.v[ids,:2]+=dv
    f.leaf_impulse[ids]+=dv*f.mass[ids,None]

def leaf_floor(f,base,vessel):
    # One gather for the pan and both plates. Keep the same local domes,
    # measured heights and support IDs, without three pairwise arrays.
    leaves=np.flatnonzero(f.leaf & ~f.bound & ~f.caught)
    if not len(leaves):return
    ids=np.flatnonzero((f.yolk|f.tom)&(f.support>=0)&(f.support<=2))
    if not len(ids):return
    radii=np.cbrt(f.mass[ids,None]/1000)*f.shape[ids]*[.66,.62,.61]
    radii[:,:2]*=1+.04*f.soft[ids,None]
    radii[:,2]*=1-.53*f.soft[ids]
    bottom=f.p[ids,2].copy()
    for j in np.flatnonzero(f.yolk[ids]):
        k=ids[j]
        radii[j]=f.yolk_radii(k)
        radii[j,2]*=.5
        bottom[j]=f.p[k,2]-.7*f.thick[k]+radii[j,2]
    lib.leaf_caps(len(leaves),len(ids),*(a.ctypes.data for a in
        (leaves,ids,vessel,f.support,f.p,radii,bottom,base)))
