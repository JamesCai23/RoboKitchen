"""Shared metric cross sections. All masses in grams, distances in m."""
from math import pi, cos, sin, tan, atan, sqrt
import numpy as np
RHO=920000.
# Pressed elliptical sump. The rest of the sheet is above its floor.
WX,WY=.029,.0205
DEPTH=.017
DECK=.003+DEPTH
AREA=pi*WX*WY
# Turned stainless spoon, paraboloidal interior and outer surface.
SX,SY=.0225,.0155
OX,OY=.0231,.0161
GAUGE=.00055
RISE=.0068
LIP=RISE+GAUGE
CAP=.5*pi*SX*SY*RISE*RHO
DISP=.5*pi*OX*OY*LIP
def bowl_capacity(theta):
    # Plane through the low rim cuts a translated similar paraboloid.
    return CAP*max(0.,1-tan(theta)*SX/(2*RISE))**4
def bowl_tilt(g):
    return atan(2*RISE/SX*(1-min(1.,max(0.,g/CAP))**.25))
def contact_plane(g,dz,inside):
    z=g/(RHO*AREA)
    if not inside or dz>=z or g<=0:return z,0.,0.
    # Displaced volume before overflow, including the cavity. Captured liquid
    # is removed from g. Root is monotone since the bowl fits inside the well.
    lo=z;hi=z+DISP/AREA
    for _ in range(22):
        z=(lo+hi)*.5
        r2=min(1.,max(0.,(z-dz)/LIP))
        if z*AREA-DISP*r2*r2<g/RHO:lo=z
        else:hi=z
    return z,sqrt(r2),DISP*r2*r2
def lip_xyz(a,r,z):
    return np.array([r*cos(a)+z*sin(a),0,z*cos(a)-r*sin(a)])
# Open dosing cup. Integrate vertical chords at the pouring threshold.
CX,CZ,CH=.026,.012,.036
x=np.linspace(-1,1,401)
w=np.sqrt(1-x*x)
angles=np.linspace(0,pi/2,901)
capacity=(np.clip(CH-(1-x[None,:])*CX*np.tan(angles[:,None]),0,CH)@w)*(RHO*pi*CX**2/w.sum())
def cup_capacity(theta):
    return float(np.interp(theta,angles,capacity))
def cup_tilt(g):
    return float(np.interp(g,capacity[::-1],angles[::-1]))
def cup_section(g,theta):
    # Integrate columns to recover the current flat liquid surface, even
    # when below the spill threshold during tilt and return.
    m=tan(theta)*CX
    low,high=-m,CH-m
    for _ in range(21):
        c=(low+high)*.5
        v=np.dot(w,np.clip(c+x*m,0,CH))*RHO*pi*CX**2/w.sum()
        if v<g:low=c
        else:high=c
    return c,m
