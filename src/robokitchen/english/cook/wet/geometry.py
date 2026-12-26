"""Real, open mixing vessel and an inclined wooden spoon with a thin leading lip."""
import numpy as np
from ..bodies import ring,vectors


def configure(obj,mass,center,inertia,usd_only):
    from pxr import UsdPhysics as P,Gf
    m = P.MassAPI.Apply(obj)
    m.CreateMassAttr(mass)
    m.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        rb = X.PhysxRigidBodyAPI.Apply(obj)
        rb.CreateSolverPositionIterationCountAttr(16)
        rb.CreateSolverVelocityIterationCountAttr(4)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateAngularDampingAttr(1.25)
        for child in obj.GetChildren():
            if child.HasAPI(P.CollisionAPI):
                c = X.PhysxCollisionAPI.Apply(child)
                c.CreateContactOffsetAttr(.0003)
                c.CreateRestOffsetAttr(0.)


def cup(stage,name,center,usd_only=False,scale=1.,scale_z=1.):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    profile = [(.042,-.005),(.05,-.005),(.054,.001),(.064,.088),(.066,.092),(.064,.094),
               (.060,.094),(.059,.09),(.049,.006),(.046,0.)]
    def loft(n):
        return np.array([np.c_[ring(n,r*scale),np.full(n,z*scale_z if z>0 else z)] for r,z in profile])
    v,f = _surface(loft(96))
    shell = loft(28)
    clouds = [np.vstack([np.c_[ring(32,.05*scale),np.full(32,z)] for z in (-.005,0.)])]
    for j in range(28):
        clouds.append(shell[1:,:][:,[j,(j+1)%28]].reshape(-1,3))
    obj = body(stage,name,center,np.eye(3),.255,clouds,(v,f))
    configure(obj,.255,(0.,0.,.036),(.00054*scale,.00054*scale,.00072*scale**2),usd_only)
    col = np.where((np.linalg.norm(v[:,:2],axis=1)>.052)[:,None],[.046,.227,.246],[.86,.888,.803])
    col[v[:,2]>.089] = [.56,.78,.71]
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(col))
    return obj


def spoon(stage,name,origin,usd_only=False,broad=False):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    # Head points along +x. The shallow curved blade wedges below a parcel.
    a = np.linspace(0,2*np.pi,48,endpoint=False)
    sections = []
    for z,rx,ry,cx in [(.000,.019,.014,0),(.002,.026,.017,0),(.0035,.026,.017,0),
                     (.005,.023,.014,-.003),(.009,.016,.012,-.008),(.022,.009,.009,-.011),
                     (.036,.008,.007,-.014),(.137,.007,.006,-.019),(.165,.008,.007,-.02),
                     (.175,.007,.006,-.02),(.178,.004,.004,-.02)]:
        x = rx*np.cos(a)+cx
        y = ry*np.sin(a)
        sections.append(np.c_[x,y,z+np.maximum(0,-x-.003)*(.50 if z<.022 else 0)])
    if broad:
        # A wide, slightly concave wooden turner. The low bevel is continuous
        # across the front so two or more parcels can be carried together.
        for ring_i,points in enumerate(sections[:5]):
            points[:,0] += np.sign(np.cos(a))*(np.abs(np.cos(a))**.54-np.abs(np.cos(a)))*.017
            y=np.sin(a)
            points[:,1]=np.sign(y)*np.abs(y)**.55*[.026,.031,.031,.029,.024][ring_i]
            points[:,2]+=.004*np.abs(points[:,1]/.031)**5
    # Feather the first 12 mm of the cutting lip. The same bevel is in the
    # collision hull, so a loaded scoop can slide below a mobile parcel.
    for points in sections[:5]:
        xx = points[:,0]
        leading = np.clip((.026-xx)/.021,.06,1.)
        points[:,2] *= leading
    v,f = _surface(np.array(sections))
    hulls = [np.vstack(sections[:5]),np.vstack(sections[4:7]),np.vstack(sections[6:])]
    obj = body(stage,name,origin,np.eye(3),.037,hulls,(v,f))
    configure(obj,.037,(-.013,0.,.062),(.000123,.000126,.000007),usd_only)
    x,y,z = v.T
    grain = .89+.09*np.sin(2150*y+62*z+3*np.sin(157*x))+.04*np.sin(4600*y+800*x+170*z)
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(grain[:,None]*[.60,.303,.096]))


def particle(stage,p,origin,usd_only=False,friction=.18):
    from pxr import UsdGeom as G,UsdPhysics as P,Gf
    from robokitchen.english.cook.bridge.mesh import _surface,_mesh
    path = '/World/'+p.name
    root = G.Xform.Define(stage,path)
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float,origin)))
    root.AddOrientOp().Set(Gf.Quatf(1))
    P.RigidBodyAPI.Apply(root.GetPrim()).CreateRigidBodyEnabledAttr(True)
    r = p.radius
    shape = G.Sphere.Define(stage,path+'/shape_0')
    shape.CreateRadiusAttr(r)
    shape.CreateVisibilityAttr('invisible')
    shape.CreatePurposeAttr('guide')
    P.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
    theta = np.linspace(-1.54,1.54,13)
    v,f = _surface(np.array([np.c_[ring(24,r*np.cos(a)),np.full(24,r*np.sin(a))] for a in theta]))
    mesh = _mesh(stage,path+'/surface',v,f,True)
    p.xyz,p.original = v,(v,f)
    p.color = mesh.CreateDisplayColorPrimvar('vertex')
    p.color.Set(vectors(np.tile(np.array(p.rgb)**2.2,(len(v),1))))
    kg = p.grams*.001
    configure(root.GetPrim(),kg,(0.,0.,0.),(.4*kg*r*r,)*3,usd_only)
    if not usd_only:
        from pxr import PhysxSchema as X,UsdShade
        rb = X.PhysxRigidBodyAPI.Apply(root.GetPrim())
        rb.CreateAngularDampingAttr(4.)
        rb.CreateLinearDampingAttr(.75)
        rb.CreateMaxDepenetrationVelocityAttr(.16)
        mat = UsdShade.Material.Define(stage,'/World/ENCustard')
        phys = P.MaterialAPI.Apply(mat.GetPrim())
        phys.CreateStaticFrictionAttr(friction*1.3)
        phys.CreateDynamicFrictionAttr(friction)
        phys.CreateRestitutionAttr(.0)
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat,materialPurpose='physics')


def brushed_steel(stage):
    """Replace the mirror finish on the bowl by brushed steel in this session."""
    from pxr import UsdShade as S, Sdf,Gf
    mat=S.Material.Define(stage,'/World/ENServingSteel')
    shader=S.Shader.Define(stage,'/World/ENServingSteel/Steel')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.84)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.43)
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.56,.586,.60))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    for obj in stage.GetPrimAtPath('/World/bowl').GetChildren():
        if obj.GetName().startswith('turned_'):
            S.MaterialBindingAPI.Apply(obj).Bind(mat,bindingStrength=S.Tokens.strongerThanDescendants)
