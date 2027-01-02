"""Compose the locked kitchen and author washware on a separate stage layer."""
from pathlib import Path
import math
import numpy as np
from pxr import Gf,Sdf,Usd,UsdGeom as U,UsdPhysics as P,UsdShade as Sh,Vt
from .spec import *
from . import surfaces

def material(s,k,color,rough,metal=0,opacity=1,ior=1.51):
    m=Sh.Material.Define(s,'/World/WashLooks/'+k)
    sh=Sh.Shader.Define(s,m.GetPath().AppendChild('Surface'))
    sh.CreateIdAttr('UsdPreviewSurface')
    for name,typ,val in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal),('opacity',Sdf.ValueTypeNames.Float,opacity),('ior',Sdf.ValueTypeNames.Float,ior)]:
        sh.CreateInput(name,typ).Set(val)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m

def bind(shape,m):
    Sh.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(m)

def block(s,path,center,span,m,collision=True):
    c=U.Cube.Define(s,path);c.CreateSizeAttr(1.)
    c.AddTranslateOp().Set(Gf.Vec3d(*center));c.AddScaleOp().Set(Gf.Vec3f(*span));bind(c,m)
    if collision:P.CollisionAPI.Apply(c.GetPrim())
    return c

def rack_lens(stage,lens,seal):
    # The opal cover stands proud of the steel rear liner. Its radiused lip
    # seals a moulded, shallowly prismatic face against a dark gasket.
    ny,nz=73,27
    u,v=np.meshgrid(np.linspace(-1.,1.,ny),np.linspace(-1.,1.,nz))
    radius=.009
    dz=np.maximum(0.,abs(v)*.042-(.042-radius))
    corners=radius-np.sqrt(np.maximum(0.,radius**2-dz**2))
    y=u*(.070-corners);z=v*.042
    taper=np.clip((1-abs(u))/.12,0,1)*np.clip((1-abs(v))/.18,0,1)
    relief=.00067*(1-u**2)*(1-v**2)+taper*.00019*(1+np.cos(2*pi*y/.004))
    front=np.column_stack((-.7084+relief.ravel(),-.272+y.ravel(),.329+z.ravel()))
    edge=np.r_[np.arange(ny),np.arange(2*ny-1,ny*nz,ny),np.arange(ny*nz-2,(nz-1)*ny-1,-1),np.arange((nz-2)*ny,0,-ny)]
    rim=front[edge].copy();behind=rim.copy();behind[:,0]=-.711
    i=np.arange(len(rim));n=(i+1)%len(rim);a=np.arange((nz-1)*ny).reshape(-1,ny)[:,:-1].ravel()
    faces=np.stack((a,a+1,a+1+ny,a+ny),1).tolist()
    faces+=np.stack((edge[n],edge[i],len(front)+i,len(front)+n),1).tolist()
    faces.append((len(front)+i[::-1]).tolist())
    inverse=np.asarray(U.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/washer')).GetInverse())
    def cover(name,world,polys,finish):
        m=U.Mesh.Define(stage,'/World/washer/'+name)
        local=world@inverse[:3,:3]+inverse[3,:3]
        from pxr import Vt
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype('f')))
        m.CreateFaceVertexCountsAttr([len(f) for f in polys])
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.concatenate(polys).astype('i')))
        m.CreateSubdivisionSchemeAttr('none');bind(m,finish);P.CollisionAPI.Apply(m.GetPrim())
    cover('LampCover',np.vstack((front,behind)),faces,lens)
    outer=rim.copy();outer[:,1:]=[-.272,.329]+(outer[:,1:]-[-.272,.329])*[1.039,1.063]
    outer[:,0]=-.7091
    back_outer=outer.copy();back_outer[:,0]=-.71095
    back_inner=rim.copy();back_inner[:,0]=-.71095
    seals=[]
    for a,b in [(0,1),(1,2),(2,3),(3,0)]:
        seals.extend(np.stack((a*len(i)+i,b*len(i)+i,b*len(i)+n,a*len(i)+n),1))
    cover('LampSeal',np.vstack((rim,outer,back_outer,back_inner)),seals,seal)

def wash_light(s,seal,lens):
    # A sealed side light rakes across the space between the two wire racks.
    # The press fit and optical cover stay fixed in the factory side liner.
    angles=np.linspace(-pi/2,pi/2,17)
    around=np.r_[angles,angles+pi];ends=np.r_[np.ones(17),-np.ones(17)]
    def capsule(name,layers,mat):
        n=len(around);base=np.arange(n);nxt=(base+1)%n
        points=[];faces=[base[::-1]]
        for j,(y,length,radius) in enumerate(layers):
            points.extend(np.column_stack((-.476+ends*length+radius*np.cos(around),
                                         np.full(n,y),.492+radius*np.sin(around))))
            if j:
                faces.extend(np.stack(((j-1)*n+base,(j-1)*n+nxt,j*n+nxt,j*n+base),1))
        faces.append((len(layers)-1)*n+base)
        mesh=U.Mesh.Define(s,'/World/WashSideLight/'+name)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype='f')))
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.concatenate(faces).astype('i')))
        mesh.CreateSubdivisionSchemeAttr('none');bind(mesh,mat);P.CollisionAPI.Apply(mesh.GetPrim())
    capsule('Gasket',[(.057,.069,.009),(.0544,.069,.009),(.0536,.069,.0077)],seal)
    capsule('Diffuser',[(.0536,.068,.0073),(.0526,.068,.0071),(.0518,.068,.0059)],lens)

def shell(s,path,profile,m,n=96,flutes=0,closed_profile=False):
    a=np.arange(n)*2*pi/n
    rings=[]
    for r,z in profile:
        rad=r*(1+flutes*np.cos(24*a)*(0.15+0.85*np.sin(pi*min(1,max(0,z/.054)))**2))
        rings.append(np.column_stack((rad*np.cos(a),rad*np.sin(a),np.full(n,z))))
    points=np.concatenate(rings).astype('f')
    # Vessel profiles terminate at their central discs. A tubular fitting
    # closes around its wall section and leaves both bore openings unobstructed.
    j=np.arange(len(points) if closed_profile else len(points)-n,dtype='i')
    nxt=j//n*n+(j+1)%n
    idx=np.stack((j,nxt,(nxt+n)%len(points),(j+n)%len(points)),-1)
    counts=np.full(len(j),4,dtype='i');corners=idx.ravel()
    if not closed_profile:
        first=np.arange(n-1,-1,-1,dtype='i')
        last=np.arange(len(points)-n,len(points),dtype='i')
        corners=np.concatenate((corners,first,last))
        counts=np.r_[counts,np.int32(n),np.int32(n)]
    mesh=U.Mesh.Define(s,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(corners))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    surface=points.reshape(len(rings),n,3)
    tangent=np.roll(surface,-1,axis=1)-np.roll(surface,1,axis=1)
    profile_tangent=(np.roll(surface,-1,axis=0)-np.roll(surface,1,axis=0)
                     if closed_profile else np.gradient(surface,axis=0))
    normals=np.cross(tangent,profile_tangent)
    normals/=np.maximum(1.e-14,np.linalg.norm(normals,axis=-1,keepdims=True))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1,3).astype('f')))
    mesh.SetNormalsInterpolation('vertex')
    mesh.CreateSubdivisionSchemeAttr('none');bind(mesh,m)
    return mesh

def build(file,refs):
    refs=Path(refs).absolute()
    s=Usd.Stage.CreateNew(str(file));s.GetRootLayer().subLayerPaths=[str(refs/'runtime/scenes/kitchen_05/scene.usda')]
    U.SetStageUpAxis(s,U.Tokens.z);U.SetStageMetersPerUnit(s,1.)
    world=s.GetPrimAtPath('/World');s.SetDefaultPrim(world)
    # Leave the fitted kitchen intact. Clear loose props from this washing session.
    import json
    for k in json.loads((refs/'runtime/scenes/kitchen_05/interaction.json').read_text())['loose']:
        s.OverridePrim(k).SetActive(False)
    for p in list(world.GetChildren()):
        if p.HasAPI(P.RigidBodyAPI) and p.GetName() not in HINGES:
            P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
            joint=p.GetChild('joint')
            if joint:P.Joint(joint).CreateJointEnabledAttr(False)
    P.Scene.Define(s,'/World/Gravity').CreateGravityMagnitudeAttr(9.81)
    steel=material(s,'BrushedSteel',(.49,.51,.52),.22,.92)
    pad=material(s,'DrainSilicone',(.115,.215,.205),.66)
    stone=material(s,'CartTop',(.26,.27,.255),.38)
    glass=material(s,'ClearGlass',(.82,.94,.93),.045,0,.15)
    ceramics=[material(s,'Glaze'+str(j),col,.16) for j,col in enumerate([(.74,.78,.73),(.64,.73,.71),(.73,.70,.62),(.78,.76,.70)])]
    block(s,'/World/Cart/Top',(.485,.622,.896),(.43,.66,.036),stone)
    for j,(x,y) in enumerate([(.30,.35),(.67,.35),(.30,.90),(.67,.90)]):
        block(s,'/World/Cart/Leg'+str(j),(x,y,.439),(.026,.026,.878),steel)
    mat_contact=surfaces.physical_material(s,'SiliconeContact',.84,.69,.032)
    glass_contact=surfaces.physical_material(s,'GlassContact',.38,.27,.12)
    ceramic_contact=surfaces.physical_material(s,'CeramicContact',.54,.4,.08)
    steel_contact=surfaces.physical_material(s,'SpunSteelContact',.43,.32,.11)
    surfaces.mat(s,pad,mat_contact)
    surfaces.surface_finish(s,U.Mesh.Get(s,'/World/Mat/Moulding'),'silicone',0,.63)
    for i,k in enumerate(BODIES):
        path=PATHS[k]
        root=U.Xform.Define(s,path)
        if i<6:
            stem=i<2
            aid,actor=('stem_a','StemA') if stem else ('ramekin0','Ramekin0')
            root.GetPrim().GetReferences().AddReference(str(refs/('runtime/assets/en_05m_'+aid+'/model.usdc')),'/Asset/'+actor)
            for c in list(root.GetPrim().GetChildren()):
                if c.HasAPI(P.CollisionAPI):U.Imageable(c).MakeInvisible()
                else:c.SetActive(False)
            if stem:surfaces.vessel(s,path,i,glass_contact)
        root.ClearXformOpOrder()
        root.AddTranslateOp(opSuffix='reset').Set(Gf.Vec3d(*RESET[i]))
        P.RigidBodyAPI.Apply(root.GetPrim());mass=P.MassAPI.Apply(root.GetPrim())
        mass.CreateMassAttr(float(MASS[i]));mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,float(HEIGHT[i]*.45)))
        if i<2:
            prof=[(.00001,.002),(.026,.002),(.029,0),(.031,.0002),(.032,.003),(.0327,.014),(.0358,.1018),(.03598,.1034),(.0356,.104),(.0348,.104),(.0344,.1034),(.0338,.10),(.0306,.011),(.029,.007),(.026,.005),(.00001,.005)]
            shell(s,path+'/Tumbler',prof,glass)
        elif i<6:
            body=shell(s,path+'/Porcelain',[(.00001,.003),(.029,.003),(.030,0),(.034,0),(.036,.004),(.044,.013),(.051,.030),(.055,.049),(.056,.052),(.0556,.054),(.0534,.054),(.052,.052),(.048,.031),(.040,.015),(.031,.009),(.022,.007),(.00001,.007)],ceramics[i-2],120,.008+.00045*(i-2))
            surfaces.vessel(s,path,i,ceramic_contact,body)
            surfaces.surface_finish(s,body,'glaze',i,.175)
            surfaces.set_mass_properties(root,surfaces.solid_properties(body),MASS[i])
        else:
            finish=material(s,'SpunFinish'+str(i),(.56,.575,.58),.23,.94)
            body=shell(s,path+'/SpunSteel',[(.00001,.0015),(.052,.0015),(.055,0),(.058,0),(.061,.002),(.067,.005),(.081,.012),(.086,.0128),(.088,.012),(.088,.0136),(.086,.014),(.081,.0137),(.066,.006),(.060,.0035),(.055,.003),(.00001,.003)],finish)
            surfaces.surface_finish(s,body,'spun',i,.225)
            surfaces.set_mass_properties(root,surfaces.solid_properties(body),MASS[i])
            # The pressing stands on its annular foot. Faceted convex strips
            # follow both faces of the flange and the turned metal edge.
            foot=[(.052,.0015),(.055,0),(.058,0),(.061,.002),(.067,.005),(.066,.006),(.060,.0035),(.055,.003),(.052,.003)]
            lip=[(.067,.005),(.081,.012),(.086,.0128),(.088,.012),(.088,.0136),(.086,.014),(.081,.0137),(.066,.006)]
            for j in range(32):
                a=2*pi*j/32
                surfaces.wedge(s,path+'/Lip'+str(j),a,pi/32,lip,steel_contact)
                surfaces.wedge(s,path+'/FootRing'+str(j),a,pi/32,foot,steel_contact)
            c=U.Cylinder.Define(s,path+'/Foot');c.CreateRadiusAttr(.052);c.CreateHeightAttr(.0015);c.AddTranslateOp().Set(Gf.Vec3d(0,0,.00225));P.CollisionAPI.Apply(c.GetPrim());c.MakeInvisible()
            Sh.MaterialBindingAPI.Apply(c.GetPrim()).Bind(steel_contact,materialPurpose='physics')
    from . import wet
    wet.install(s)
    from . import sink,rims
    sink.install(s)
    rims.install(s,glass_contact)
    from .appliance import install
    install(s,steel,pad)
    schema=Sdf.ValueTypeNames
    for k in ALL:
        p=s.GetPrimAtPath(PATHS[k])
        p.AddAppliedSchema('PhysxContactReportAPI');p.CreateAttribute('physxContactReport:threshold',schema.Float,False).Set(0.)
        p.AddAppliedSchema('PhysxRigidBodyAPI');p.CreateAttribute('physxRigidBody:enableCCD',schema.Bool,False).Set(True)
        p.CreateAttribute('physxRigidBody:sleepThreshold',schema.Float,False).Set(0.)
        if k in BODIES[2:6]:
            # Resolve the multi-wire manifold within the existing 25 ms step.
            p.CreateAttribute('physxRigidBody:solverPositionIterationCount',schema.UInt,False).Set(48)
            p.CreateAttribute('physxRigidBody:solverVelocityIterationCount',schema.UInt,False).Set(8)
    for p in s.Traverse():
        if p.HasAPI(P.CollisionAPI):
            p.AddAppliedSchema('PhysxCollisionAPI')
            lip=p.GetParent().GetName() in BODIES[2:6] and p.GetName().startswith('rim')
            # Establish contacts before the next descent increment. The 45 um
            # rest tolerance is local to the glaze, well below the lip bevel.
            p.CreateAttribute('physxCollision:contactOffset',schema.Float,False).Set(.001 if lip else .0004)
            p.CreateAttribute('physxCollision:restOffset',schema.Float,False).Set(.000045 if lip else 0.)
    p=s.GetPrimAtPath('/World/Gravity');p.AddAppliedSchema('PhysxSceneAPI')
    for name,typ,value in [('timeStepsPerSecond',schema.UInt,20*SUB),('enableCCD',schema.Bool,True),('enableSceneQuerySupport',schema.Bool,True),('enableGPUDynamics',schema.Bool,False),('broadphaseType',schema.Token,'MBP')]:
        p.CreateAttribute('physxScene:'+name,typ,False).Set(value)
    from pxr import UsdLux
    sky=UsdLux.DomeLight.Define(s,'/World/KitchenDaylight')
    sky.CreateIntensityAttr(320.)
    sky.CreateColorAttr(Gf.Vec3f(.91,.96,1.))
    lens=material(s,'RackLampDiffuser',(.44,.50,.52),.37)
    lens_shader=Sh.Shader.Get(s,lens.GetPath().AppendChild('Surface'))
    lens_shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.33,.38,.40))
    gasket=material(s,'LensGasket',(.062,.070,.069),.60)
    rack_lens(s,lens,gasket);wash_light(s,gasket,lens)
    for name,eye,aim,width,height,power in [
            ('SinkRim',(.22,.16,1.56),(-.41,.42,.79),.54,.30,3100.),
            ('RackFill',(.36,-.14,.67),(-.45,-.15,.44),.46,.40,2900.),
            ('RearRackLamp',(-.7071,-.272,.329),(-.45,-.272,.329),.135,.077,4800.),
            ('WashSideWindow',(-.476,.0515,.492),(-.474,-.275,.446),.143,.0126,13500.),
            ('CavityLight',(-.36,.040,.702),(-.46,-.225,.322),.205,.028,12500.)]:
        lamp=UsdLux.RectLight.Define(s,'/World/'+name)
        lamp.CreateWidthAttr(width);lamp.CreateHeightAttr(height);lamp.CreateIntensityAttr(power)
        lamp.CreateColorAttr(Gf.Vec3f(.96,.985,1.))
        world_from_light=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0,0,1)).GetInverse()
        lamp.AddTransformOp().Set(world_from_light)
    s.GetRootLayer().Save()
