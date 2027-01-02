"""Reconstruct the finite-volume free surfaces on a common half-pitch mesh."""
import numpy as np
from .pastry import cut_profile,field
from .spreads import X,step,temperature,depth

# Cubic B-spline. The refinement stencil sums to two along each axis,
# including the extra exterior nodes. A single isolated column retains
# its volume and energy and has no negative lobes.
axis=np.arange(-len(X)-2,len(X)+3)*step/2
x,y=np.meshgrid(axis,axis)
u=np.abs(axis[:,None]-X[0])/step
W=np.where(u<1,(4-6*u*u+3*u**3)/6,np.maximum(0,2-u)**3/6)
assert np.allclose(W.sum(0),2.)

def refine(a):
    return W@a@W.T

total=refine(np.ones_like(X))

def layers(f):
    from .kernels import lib
    from .pastry import surface,limit,anatomy
    a=anatomy(f.base.index)
    floor=np.empty_like(x)
    assert floor.shape==(87,87) and a.w.shape==(97,97)
    warp=a.w*a.R
    section=surface(f.base,f.upper)
    lib.cut_floor(f.base.r,f.base.rise,f.upper,limit(f.base),warp.ctypes.data,section.ctypes.data,floor.ctypes.data)
    # Sum layers on the identical grid. Smooth the occupied free surface,
    # leaving the torn face detailed at the wetting line.
    if not hasattr(f,'smooth'):
        f.smooth=np.divide(refine(f.z),total,out=np.zeros_like(x),where=total>0)
    T,melt,wet=np.empty_like(x),np.empty_like(x),np.empty(x.shape,'?')
    for j in (0,1):
        if f.g[j].sum()<.0001:continue
        lib.film(j,*(a.ctypes.data for a in (W,f.g[j],f.energy[j],f.smooth,floor,T,melt,wet)))
        yield j,floor,T,wet,melt
