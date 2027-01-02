"""Tipped open vessels and a closed-loop rice wash, SI positions and grams."""
import numpy as np
from math import pi,sin,cos,sqrt
from .anatomy import pitch
from .support import bed
G=9.81
densities=dict(oil=.92,jug=1.029,dairy=1.03,grain=.77,mince=.6,spice=.53,herbs=.14,finish=.14)
X=np.linspace(-.995,.995,160)
weights=np.sqrt(1-X*X)
weights/=weights.sum()

def depths(r,H,angle,litres_ml):
    # Hydrostatic free plane cut by cylindrical side and floor in cup coordinates.
    slope=np.tan(min(1.564,angle))
    target=litres_ml*1e-6/(pi*r*r)
    lo,hi=-r*slope,H+r*slope
    for _ in range(32):
        c=(lo+hi)*.5
        if np.clip(c+X*r*slope,0,H)@weights<target:lo=c
        else:hi=c
    return c,slope

def jug_surface(r,H,angle,ml):
    # The depth integral clips at both the floor and the rim. Keep the
    # saturated part too: it is a flowing sheet right up to the low edge.
    c,d=depths(r,H,angle,ml)
    lo=max(-r,-c/d)
    shoulder=min(r,(H-c)/d)
    x=np.unique(np.r_[np.linspace(lo,shoulder,49),np.linspace(shoulder,r,49)])[:,None]
    y=np.sqrt(np.maximum(0.,r*r-x*x))*np.linspace(-1,1,49)
    return x,y,np.clip(c+d*x,0,H)

class Pour:
    """Pouring is driven by live vessel poses."""
