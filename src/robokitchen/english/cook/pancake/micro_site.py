"""Kitchen 05 session-only conversion of its toaster shell to a microwave.

No native microwave exists. Preserve the curved steel sides and chrome/black
finishes, cut an aperture, and install a load plate, independent door and
power dial. The appliance is set 220 mm further back at reset, keeping the
door sweep away from the existing groceries. All distances in metres.
"""
from math import cos,sin,radians
import numpy as np

CASE='miniOven'
DOOR='ENMicroDoor'
DIAL='ENMicroPower'
BOWL='ENMix'
CENTER=np.array([-.425,2.153,.911])
ANGLE=-12.
HINGE=np.array([-.198,-.176,.131])
POWER=np.array([.169,-.177,.134])
PLATE=np.array([-.035,0.,.033])
OPEN=-92.
# Closed door, vertical pull bar, two supports in the hinge frame.
DOOR_BOXES=(
    ((.164,0.,0.),(.328,.012,.219),'black'),
    ((.297,-.036,0.),(.018,.018,.172),'chrome'),
    ((.297,-.021,.072),(.015,.033,.010),'chrome'),
    ((.297,-.021,-.072),(.015,.033,.010),'chrome'))
SHELL_BOXES=(
    ('Deck',(0.,0.,.011),(.424,.320,.022)),
    ('Lintel',(0.,0.,.254),(.424,.320,.023)),
    ('Left',(-.204,0.,.133),(.016,.320,.222)),
    ('Panel',(.171,0.,.133),(.082,.320,.222)),
    ('Back',(-.033,.154,.133),(.326,.012,.222)))


def rotation(deg):
    a=radians(deg)
    return np.array(((cos(a),-sin(a),0.),(sin(a),cos(a),0.),(0.,0.,1.)))


def world(x):
    return CENTER+rotation(ANGLE)@np.asarray(x)


def load_route(start):
    p=world([-.035,-.37,.099])
    return [np.r_[start[:2],1.224],np.array([start[0],p[1],1.224]),np.r_[p[:2],1.224],
            p,world([-.035,0.,.099]),world(PLATE+[0.,0.,.0053])]


def _bind(shape,mat):
    from pxr import UsdShade
    stage=shape.GetPrim().GetStage()
    m=UsdShade.Material.Get(stage,'/World/Finish/'+mat)
    if not m:
        raise ValueError('missing shell finish '+mat)
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(m)


def _collider(shape,usd_only):
    from pxr import UsdPhysics as P
    P.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
    if not usd_only:
        from pxr import PhysxSchema as X
        col=X.PhysxCollisionAPI.Apply(shape.GetPrim())
        col.CreateContactOffsetAttr(.0005)
        col.CreateRestOffsetAttr(0.)


def _box(stage,path,pos,dims,finish,usd_only):
    from pxr import UsdGeom,Gf
    prim=UsdGeom.Cube.Define(stage,path)
    prim.CreateSizeAttr(1.)
    prim.AddTranslateOp().Set(Gf.Vec3d(*pos))
    prim.AddScaleOp().Set(Gf.Vec3f(*dims))
    _bind(prim,finish)
    _collider(prim,usd_only)
    return prim


def _joint(stage,part,anchor,axis,limits,kg,usd_only):
    from pxr import Gf,UsdGeom,UsdPhysics as P
    root=UsdGeom.Xform.Define(stage,'/World/'+part)
    root.AddTranslateOp().Set(Gf.Vec3d(*world(anchor)))
    root.AddRotateZOp().Set(ANGLE)
    prim=root.GetPrim()
    P.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
    P.MassAPI.Apply(prim).CreateMassAttr(kg)
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        X.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
    joint=P.RevoluteJoint.Define(stage,'/World/'+part+'/joint')
    joint.CreateBody0Rel().SetTargets(['/World/'+CASE])
    joint.CreateBody1Rel().SetTargets([prim.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,anchor)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.))
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateAxisAttr(axis)
    joint.CreateLowerLimitAttr(float(limits[0]))
    joint.CreateUpperLimitAttr(float(limits[1]))
    drive=P.DriveAPI.Apply(joint.GetPrim(),'angular')
    drive.CreateTypeAttr('force')
    drive.CreateStiffnessAttr(14. if axis=='Z' else .34)
    drive.CreateDampingAttr(1.2 if axis=='Z' else .016)
    drive.CreateMaxForceAttr(1.5 if axis=='Z' else .08)
    return drive.CreateTargetPositionAttr(0.)


def _aperture(root):
    """Keep all original bevels and material. Only the front planar quad goes."""
    from pxr import UsdGeom
    mesh=UsdGeom.Mesh(root.GetChild('p2553'))
    v=np.asarray(mesh.GetPointsAttr().Get())
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    faces=np.split(ids,np.cumsum(counts)[:-1])
    remove=[i for i,f in enumerate(faces) if np.ptp(v[f,0])>.25 and
            np.ptp(v[f,2])>.19 and np.max(abs(v[f,1]+.161))<.00001]
    if len(remove)!=1 or mesh.GetNormalsInterpolation()!='vertex':
        raise ValueError('unexpected 05 shell topology')
    del faces[remove[0]]
    mesh.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
    mesh.GetFaceVertexIndicesAttr().Set(np.concatenate(faces).tolist())


def install(stage,usd_only=False):
    from pxr import Gf,UsdGeom,UsdPhysics as P
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise ValueError('session layer required')
    root=stage.GetPrimAtPath('/World/'+CASE)
    if not root or not root.HasAPI(P.RigidBodyAPI):
        raise ValueError('missing kitchen 05 toaster')
    if not np.allclose(root.GetAttribute('xformOp:translate').Get(),[-.425,1.933,.912]):
        raise ValueError('unexpected appliance position')
    root.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*CENTER))
    # A fixed mount prevents repeated door actuation from walking the machine.
    anchor=P.FixedJoint.Define(stage,'/World/MicroMount')
    anchor.CreateBody1Rel().SetTargets([root.GetPath()])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float,CENTER)))
    angle=radians(ANGLE)/2
    anchor.CreateLocalRot0Attr(Gf.Quatf(cos(angle),0.,0.,sin(angle)))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1.))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0.))
    _aperture(root)
    # Old filled collision box, glass face, middle knob, shelves and handle.
    for i in (2554,2555,2557,2559,2560,2561,2562,2563):
        root.GetChild('p'+str(i)).SetActive(False)
    for name,pos,size in SHELL_BOXES:
        _box(stage,'/World/'+CASE+'/'+name,pos,size,'steel',usd_only)
    plate=UsdGeom.Cylinder.Define(stage,'/World/'+CASE+'/LoadPlate')
    plate.CreateRadiusAttr(.122)
    plate.CreateHeightAttr(.011)
    plate.AddTranslateOp().Set(Gf.Vec3d(*list(PLATE-[0.,0.,.0055])))
    _bind(plate,'skin')
    _collider(plate,usd_only)
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
    door=_joint(stage,DOOR,HINGE,'Z',(OPEN,0.),.38,usd_only)
    for i,(p,d,mat) in enumerate(DOOR_BOXES):
        _box(stage,'/World/'+DOOR+'/Trim'+str(i),p,d,mat,usd_only)
    dial=_joint(stage,DIAL,POWER,'Y',(0.,90.),.034,usd_only)
    knob=UsdGeom.Cylinder.Define(stage,'/World/'+DIAL+'/Wheel')
    knob.CreateAxisAttr('Y')
    knob.CreateRadiusAttr(.019)
    knob.CreateHeightAttr(.032)
    _bind(knob,'chrome')
    _collider(knob,usd_only)
    _box(stage,'/World/'+DIAL+'/Notch',(0.,-.016,.011),(.003,.002,.014),'black',usd_only)
    return door,dial
