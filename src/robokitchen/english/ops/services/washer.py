"""Project helper extracted from services/washer.py."""
from . import bodies
import numpy as np

def guide(stage,name,b,i):
    from pxr import Gf,UsdPhysics as P
    initial=b.rack_slots[i]
    prim=bodies.body(stage,name,initial,1.12)
    rail=(.23,.26,.28)
    for j,y in enumerate(np.linspace(-.155,.155,17)):
        bodies.shape(stage,prim,'rail%02d'%j,(-.066,y,-.004),(.37,.005,.008),rail)
    for x,s in ((-.25,'back'),(.113,'front')):
        bodies.shape(stage,prim,s,(x,0.,.009),(.006,.33,.034),rail)
    for y,s in ((-.164,'left'),(.164,'right')):
        bodies.shape(stage,prim,s,(-.066,y,.009),(.366,.006,.034),rail)
    slide=P.PrismaticJoint.Define(stage,prim.GetPath().AppendChild('guide'))
    slide.CreateAxisAttr('X')
    slide.CreateBody1Rel().SetTargets([prim.GetPath()])
    slide.CreateLocalPos0Attr(Gf.Vec3f(*initial))
    slide.CreateLocalPos1Attr(Gf.Vec3f(0.))
    slide.CreateLowerLimitAttr(0.)
    slide.CreateUpperLimitAttr(.42)
    return prim
