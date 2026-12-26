"""Project helper extracted from services/prep_scene.py."""


def attach(stage,name,first,second,local0,local1):
    from pxr import Gf,UsdPhysics as P
    joint=P.FixedJoint.Define(stage,'/World/'+name)
    joint.CreateBody0Rel().SetTargets([first.GetPath()])
    joint.CreateBody1Rel().SetTargets([second.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,local0)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float,local1)))
    joint.CreateJointEnabledAttr(True)
    joint.CreateCollisionEnabledAttr(False)
    return joint
