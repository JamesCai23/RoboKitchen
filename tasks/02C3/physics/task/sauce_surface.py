"""Glazed mixing bowl with a rolled bearing rim and a wet, moving free surface."""
import math
import numpy as np
from functools import lru_cache
from . import geometry
from .vessel import R, RHO, BRIM, LEDGE, LIP, FOOT, SHELL, height


def profile():
    return [(0,-.007),(.033,-.007),(.034,-.009),(.035,-FOOT),(.040,-FOOT),
            (.041,-.0095),(.042,-.007),(.046,-.006),(.049,-.0045),(.051,-.001),
            (SHELL,.004),(SHELL,.0245),(.0524,.026),(.0529,LEDGE),
            (LIP-.0005,LEDGE),(LIP,.0278),(LIP,.0288),(.0585,.0298),
            (.055,.0318),(.051,.033),(.049,.0328),(.0483,.0321),(R,.031),
            (R,0),(0,0)]


@lru_cache(None)
def surface_grid(lathe):
    # The projected area of each triangle is invariant under vertical
    # displacement. Accumulate one third on each incident vertex once.
    n=144
    # Leave a 25 micrometre wetting film at the wall, below a pixel.
    rmax=R-.000025
    v,f=lathe([(0,0),(rmax,0)]+[(r,0) for r in np.linspace(rmax,0.,75)],n)
    tri=np.concatenate([f[2*n:,:3],f[2*n:][:,[0,2,3]]])
    a,b,d=v[tri].transpose(1,0,2)
    area=((b[:,0]-a[:,0])*(d[:,1]-a[:,1])-(b[:,1]-a[:,1])*(d[:,0]-a[:,0]))*.5
    weights=np.bincount(tri.ravel(),np.repeat(area/3,3),minlength=len(v))[2*n:]
    return v,f,rmax,weights,area.sum()

def emulsion(c,lathe):
    h=height(c.cream.g)
    tilt=c.cream.slope()
    base,f,rmax,weights,area=surface_grid(lathe)
    v=base.copy()
    top=v[-len(weights):]
    amplitude=min(1.,h/.007)
    def relief(x,y):
        r=np.hypot(x,y)/rmax
        # Material follows the first moment of the emulsion, pinned at
        # the wall. Spoon grooves and folded-in lumps ride the same flow.
        x=x-(1-r*r)*c.cream.offset[0]*1.9
        y=y-(1-r*r)*c.cream.offset[1]*1.9
        a=np.arctan2(y,x)
        q=np.hypot(x+.003,y-.004)
        ridge=np.sin(360*q-2*a+.57*np.sin(154*x+117*y))
        grooves=(.00148*ridge+.00056*ridge**3)*np.minimum(1.,r*6)*(1-r**4)
        folded=.0014*np.sin(147*x-57*y+.81*np.cos(185*y))*np.cos(132*y+26*x)
        coarse=.00077*np.sin(423*x+235*y)*np.cos(332*y-118*x)+.00035*np.cos(765*x-403*y)*np.sin(856*y+111*x)
        mousse=.00014*np.sin(1361*x-1132*y)*np.cos(1622*y)
        meniscus=.0019*np.exp((r-1)*31)
        return amplitude*(meniscus+(1-.83*r**5)*(folded+coarse+mousse+c.mix*grooves))
    def level(x,y):
        return h+x*tilt[0]+y*tilt[1]+relief(x,y)
    geometry.emulsion(top,h,tilt,rmax,c.cream.offset,c.mix,amplitude)
    # Integrate the actual projected triangles and shift the free surface
    # by a constant for exact volume at the current dispensed mass.
    V=weights@top[:,2]
    dh=(c.cream.g*.001/RHO-V)/area
    top[:,2]+=dh
    free=BRIM-float(np.max(top[:,2]))
    c.sauce_surface=dict(visible_volume_ml=(V+area*dh)*1.e6,
        min_depth_m=float(top[:,2].min()),freeboard_m=free,wet_radius_m=rmax,
        tilt=tilt,mean_height_m=h+dh)
    if top[:,2].min()<=0 or free<=0:raise RuntimeError('uncontained tartare')
    return (v,f),lambda x,y:level(x,y)+dh
