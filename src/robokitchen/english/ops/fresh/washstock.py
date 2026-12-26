"""Skin-level traces of dirt and moisture attached to individual food bodies."""
import math
import numpy as np
from . import visual as v


def marks(stage,node,part,i):
    """Irregular clods on curved produce. No mass or force contribution."""
    salt=np.random.default_rng(7365+i)
    grit=[]
    damp=v.Surface()
    for group,size in enumerate((.00133,.00116,.00096)):
        d=v.Surface()
        for j in range(4):
            a=salt.uniform(.02,math.pi-.02)
            if part.form=='round':
                x=salt.uniform(-.0045,.0045)
                y=.01692*math.cos(a)
                z=.01692*math.sin(a)
            else:
                b=salt.uniform(.19,1.29)
                x=part.shape[0]*(.0141*math.sin(b)-.007)
                y=.013*math.cos(b)*math.cos(a)
                z=.013*math.cos(b)*math.sin(a)
            r=size*salt.uniform(.64,1.37)
            colour=salt.uniform(.65,1.21)
            d.lump((x,y,z),(r*.81,r,r*.69),(.109*colour,.054*colour,.017*colour),
                   7,5,yaw=a,seed=j+i,jitter=.116)
            if j<3:
                damp.lump((x,y,z),(.00053,.00049,.0006),(.433,.596,.578),7,4)
        grit.append(d.emit(stage,node,'Soil'+str(group)))
    film=damp.emit(stage,node,'Dew')
    from ..shape import material
    material(stage,film,'SurfaceMoisture',(.423,.572,.559),.088,.116)
    film.CreateDisplayOpacityAttr([.45])
    film.MakeInvisible()
    return part.lot,grit,film


def update(action):
    # A decaying residue follows the same per-lot dose as the measured ledger.
    for lot,grit,film in action.mud:
        dose=sum(action.spray.rinsed[lot])
        f=math.exp(-dose/6.)
        for mesh,minimum in zip(grit,(.67,.16,.012)):
            if f<minimum:mesh.MakeInvisible()
            else:mesh.MakeVisible()
        if dose>1:film.MakeVisible()
        else:film.MakeInvisible()
