"""Inside profile shared by the lathe, finite volume, wet boundary and food."""
import numpy as np
from .lots import sites
from math import pi,cos
from bisect import bisect_left

R,H=sites['b0'][3:]
PROFILE=[(R,H-.001),(.959*R,.65*H),(.87*R,.247*H),(.655*R,.001),(.655*.9*R,0.),(0.,0.)]
RAD,Z=np.array(PROFILE[:-1][::-1]).T
# Inscribe the liquid in the actual 88-sided porcelain. Allow 0.17 mm
# for the moving contact line. Integrate the same frusta for displacement.
RIN=RAD*cos(pi/88)-.00017
def radius(z):
    return np.interp(z,Z,RIN)
levels=np.linspace(0,Z[-1],1201)
areas=pi*radius(levels)**2
ml=np.r_[0.,np.cumsum((areas[1:]+areas[:-1])*.5*levels[1]*1.e6)]
def fill(volume):
    i=max(1,min(len(ml)-1,bisect_left(ml,volume)))
    z=(i-1+(volume-ml[i-1])/(ml[i]-ml[i-1]))*levels[1]
    return float(radius(z)),float(z)
