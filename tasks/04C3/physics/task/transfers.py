"""Open measuring cups. The load stays on the source until it crosses the low lip."""
import math
import numpy as np

# Dimensions refer to the wet cavity, from the flat inner base.
RIM=.0225
HEIGHT=.030
BOWL_R=.060
BOWL_H=.045
DENSITY=dict(salt=1.2,black_pepper=.52,sake=.99,sugar=.60,soy_sauce=1.18,
             grated_ginger=1.,potato_starch=.68,vegetable_oil=.92,sauce=1.06)
def lip(center,angle,r,h):
    c,s=math.cos(angle),math.sin(angle)
    return center+[-r*c-h*s,0,h*c-r*s]
def retained(r,h,tilt,density):
    # Volume below the downslope lip. Integrate circular strips of a tilted cup.
    if tilt>=math.pi/2:return 0.
    if tilt<=0:return math.pi*r*r*h*density*1e6
    return float(np.dot(WEIGHTS,np.maximum(0.,h-r*(1+X)*math.tan(tilt))))*r*r*math.pi*density*1e6
X=(np.arange(48)+.5)/24-1
WEIGHTS=np.sqrt(1-X*X)
WEIGHTS/=WEIGHTS.sum()
def arc(items,dt,catch):
    kept=[]
    for name,m,x,v,target,r in items:
        v[2]-=9.81*dt
        x+=v*dt
        if x[2]>target[2]:kept.append((name,m,x,v,target,r))
        else:catch(name,m,x,v,target,r)
    return kept
