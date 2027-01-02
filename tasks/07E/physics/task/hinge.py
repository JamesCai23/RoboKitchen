"""Prepare the packet chiller for an open-door start and a two-sided seal."""
from pxr import Gf, UsdGeom, UsdPhysics, Sdf

def configure(p,schema,prefix,**attrs):
    p.AddAppliedSchema(schema)
    types={float:Sdf.ValueTypeNames.Float,int:Sdf.ValueTypeNames.Int,bool:Sdf.ValueTypeNames.Bool,str:Sdf.ValueTypeNames.Token}
    for k,v in attrs.items():
        p.CreateAttribute(prefix+':'+k,types[type(v)],custom=False).Set(v)

def contact_skin(p):
    configure(p,'PhysxCollisionAPI','physxCollision',contactOffset=.00035,restOffset=0.)

def prepare(stage):
    door=stage.GetPrimAtPath('/World/Chiller')
    rotation=Gf.Rotation(Gf.Vec3d(0,0,1),92)
    pivot=Gf.Vec3d(1.902,2.023,1.334);arm=Gf.Vec3d(-.052,0,0)
    door.GetAttribute('xformOp:orient').Set(Gf.Quatf(rotation.GetQuat()))
    door.GetAttribute('xformOp:translate').Set(pivot+rotation.TransformDir(arm))
    joint=UsdPhysics.RevoluteJoint.Get(stage,'/World/Chiller/joint')
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(pivot));joint.GetLocalPos1Attr().Set(Gf.Vec3f(-arm))
    stage.GetAttributeAtPath('/World/Chiller/joint.physics:upperLimit').Set(95.)
    UsdPhysics.MassAPI(door).CreateCenterOfMassAttr(Gf.Vec3f(-.297,.018,0))
    for name,x in [('Latch',-.597),('Hinge',.003)]:
        bead=UsdGeom.Cube.Define(stage,'/World/Chiller/Seal'+name)
        bead.CreateSizeAttr(1);bead.AddTranslateOp().Set((x,.0375,0))
        bead.AddScaleOp().Set((.009,.012,2.36));bead.CreateDisplayColorAttr([(.061,.069,.065)])
        UsdPhysics.CollisionAPI.Apply(bead.GetPrim());contact_skin(bead.GetPrim())
        path='/World/Strike'+name
        at=(1.85+x,2.06445,1.334)
        support=UsdGeom.Xform.Define(stage,path);support.AddTranslateOp().Set(at)
        UsdPhysics.RigidBodyAPI.Apply(support.GetPrim());UsdPhysics.MassAPI.Apply(support.GetPrim()).CreateMassAttr(.085)
        pad=UsdGeom.Cube.Define(stage,path+'/Gasket');pad.CreateSizeAttr(1)
        pad.AddScaleOp().Set((.009,.0015,2.36));pad.CreateDisplayColorAttr([(.19,.21,.19)])
        UsdPhysics.CollisionAPI.Apply(pad.GetPrim());contact_skin(pad.GetPrim())
        joint=UsdPhysics.PrismaticJoint.Define(stage,path+'/Bellows')
        joint.CreateAxisAttr('Y');joint.CreateBody1Rel().SetTargets([support.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*at));joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
        joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(.0034)
        spring=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear');spring.CreateTypeAttr('force')
        spring.CreateTargetPositionAttr(0.);spring.CreateStiffnessAttr(2600.);spring.CreateDampingAttr(17.);spring.CreateMaxForceAttr(15.)
    configure(door,'PhysxContactReportAPI','physxContactReport',threshold=0.)
    return door
