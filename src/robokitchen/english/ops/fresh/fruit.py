"""Ripe selection and uncut spares for order 05P."""
import numpy as np
from . import visual as v,room
from .handling import transfer,Hold,impulse

SPARE=('OtherApple','OtherPear')
DRAWER='ProduceDrawer'
CENTRE=np.array([0.,.263,0.])
MASSES=(.162,.177)


def build(stage,base):
    drawer=v.body(stage,DRAWER,base+CENTRE)
    v.box(stage,drawer,(.100,.209),.057,v.IVORY)
    v.rect(stage,drawer,'pull',(0,.111,.03),(.055,.012,.016),v.SILVER)
    for i,n in enumerate(SPARE):
        p=base+[(-1 if not i else 1)*.196,.074,room.BOARD+.0346]
        root=v.body(stage,n,p,MASSES[i])
        v.rect(stage,root,'hull',(0,0,0),(.045,.046,.068),None)
        from .orchard import spare
        spare(stage,root,i)


def put_away(t,base):
    holds=[Hold(n,m,(.012,.012),5.) for n,m in zip(SPARE,MASSES)]
    dest={n:base+CENTRE+[0.,.046 if i else -.046,.042] for i,n in enumerate(SPARE)}
    transfer(t,holds,dest,base[2]+.213,'store_intact',durations=(.62,.96,.71))


def spared(r,i):
    p=np.subtract(r['xyz_m'][SPARE[i]],r['xyz_m'][DRAWER])
    return bool(abs(p[0])<.024 and abs(p[1])<.078 and abs(p[2]-.038)<.003 and
                impulse(r,SPARE[i],DRAWER)>0.)
