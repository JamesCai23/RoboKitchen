"""09E-f. Bounded ladle motion and same-bowl recovery after the stock drains.

The carrier is the only controlled rigid body. Ground truth contact and
location are used to diagnose this assisted trajectory, never exposed as
additional robot observations or as a scoring shortcut.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

VERSION='wetted-nose-g1'

def inspect(row,i):
    from .ladle import F,BX,BY,B,Z,RADIUS,L,hit
    xyz=row['xyz_m']
    r=np.array(row['rot'][L])
    rel=(np.asarray([xyz[n] for n in F])-xyz[L])@r
    # Include the rolled side rails. A piece clear of the lip in flight is
    # counted as unconfirmed until it lands and rests in the correct bowl.
    touch=[n for n in F if hit(row,n,L)>0]
    inside=[n for n,(x,y,z) in zip(F,rel) if abs(x)<.047 and abs(y)<.063 and -.003<z<.065]
    batch=F[8*i:8*i+8]
    arrived=[n for n in batch if math.dist(xyz[n][:2],(BX[i],BY))<RADIUS
             and .012<xyz[n][2]-Z<.068]
    return dict(version=VERSION,bowl=B[i],touch=touch,near_cup=inside,
                missing=[n for n in batch if n not in arrived],
                delivered=len(arrived),cup_ml=row['liquid_ml']['cup'])

def commands(trial):
    # A 111-degree pour leaves a 20-degree downhill slope along the end
    # wall. Pitch further to overcome static friction at the narrow nose.
    if not trial:
        return [('tip',.133,.158,138.,0.,.67)]
    # Loosen bridges across the nose, rolling the tool alternately about
    # its long axis. The load remains above this bowl for the entire retry.
    sign=1 if trial==1 else -1
    return [('recover',.118,.156,91.,sign*13.,.48),
            ('swing',.128,.156,121.,-sign*10.,.44),
            ('tip',.134,.158,138.,0.,.47)]

def command(x,y,z,pitch,roll):
    from .ladle import Z
    return np.array([x,y,Z+z]),Rotation.from_euler('XY',[-pitch,roll],degrees=True).as_matrix()

def finish(t,i):
    from .ladle import BX
    for trial in range(3):
        for phase,y,h,pitch,roll,d in commands(trial):
            p,R=command(BX[i],y,h,pitch,roll)
            t.move(phase,p,d,R)
        t.tick('drain',10)
        report=inspect(t.last,i)
        t.mark('drain_%d_%d'%(i,trial))
        if not (report['near_cup'] or report['touch'] or report['missing'] or report['cup_ml']>1):
            return True
    return False
