"""Planar drive trajectories for the opposite service worktop."""
import numpy as np
import math

# Separate coverage record for the toast preparation board, see
# pancake/toast-check.json. Existing stove-view.json covers pot tasks only.
FRY_PARKING={'03C2':(-.720,-.720,192.)}
PARKING={
    '01C2':(-.095,-1.05,84.), '01C4':(-.095,-1.05,84.),
    '02C1':(.375,-1.54,169.),'02C2':(.300,-1.465,108.),
    '03C3':(-.720,-.720,189.),
    '04C3':(.89,-1.105,9.),'04C4':(.89,-1.105,9.),
    '05C2':(.535,-.820,183.),'05C3':(.535,-.820,183.),
    '06C1':(.136,-.502,-93.),'06C3':(.211,-.502,-93.),
    '07C4':(-.660,1.340,-108.),
    '08C1':(0.,-.757,90.),'08C4':(0.,-.757,90.),
}
PREHEAT={key:[PARKING[key],(-.095,-1.05,138.)] for key in ('01C2','01C4')}
PREHEAT['02C1']=[PARKING['02C1'],(.375,-1.54,108.)]
PATHS={}
for keys,source,dest in [
        (['07C2','07C3'],(-.36,1.34,-117.),(.52,1.245,-42.)),
        (['09C1','09C3','09C4'],(-.225,-.885,99.),(.09,-.76,-57.)),
        (['10C1','10C3','10C4'],(1.44,-.685,111.),(1.51,-2.068,264.))]:
    for key in keys:
        PARKING[key]=source
        PATHS[key]=[source,dest]


def sequence(path):
    for a,b in zip(path,path[1:]):
        n=max(22,math.ceil(math.dist(a[:2],b[:2])/.008),math.ceil(abs(a[2]-b[2])/1.35))
        for j in range(1,n+1):
            u=j/n
            s=u**3*(10.+u*(-15.+6.*u))
            yield tuple(x+s*(y-x) for x,y in zip(a,b))
