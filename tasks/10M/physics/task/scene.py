import numpy as np
from pathlib import Path
from pxr import Usd, UsdGeom as G, UsdShade as S, UsdPhysics as P, Gf,Vt,UsdLux
from .spec import *
from .geometry import xform,rigid,shell,surface,pan,gratin,grip,gauges,box,damp_support

def build(s,out,refs):
    # Keep original meshes, working rack rods, kitchen colliders and oven hinge.
    for p in s.GetPrimAtPath('/World').GetChildren():
        if p.HasAPI(P.RigidBodyAPI) and str(p.GetPath()) not in (PATH['door'],PATH['dial']):
            P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
            j=p.GetChild('joint')
            if j:P.Joint(j).CreateJointEnabledAttr(False)
    root=xform(s,ROOT,(0,0,0))
    phys=S.Material.Define(s,ROOT+'/Materials/Friction')
    material=P.MaterialAPI.Apply(phys.GetPrim())
    material.CreateStaticFrictionAttr(1.05);material.CreateDynamicFrictionAttr(.86);material.CreateRestitutionAttr(.01)
    sc=P.Scene.Define(s,ROOT+'/Gravity');sc.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));sc.CreateGravityMagnitudeAttr(9.81)
    pan(s,'hot',RACK,surface(s,'OxidizedSteel',(.31,.255,.182),.36,.79),phys)
    pan(s,'cold',COLD,S.Material.Get(s,'/World/Surface/inox'),phys)
    gratin(s,PATH['hot'],out)
    wet=s.OverridePrim(PATH['wet'])
    wet.GetReferences().AddReference(str((refs/'assets/en_10m_damp_pad/model.usdc').resolve()),'/Asset/DampPad')
    G.Xformable(wet).ClearXformOpOrder()
    G.Xformable(wet).AddTranslateOp(opSuffix='placement').Set(Gf.Vec3d(*DAMP))
    P.RigidBodyAPI.Apply(wet);P.MassAPI.Apply(wet).CreateMassAttr(MASS['wet'])
    matwet=surface(s,'WetGraphite',(.046,.094,.099),.23)
    damp_support(s,wet,matwet,out)
    dry=rigid(s,PATH['dry'],DRY,MASS['dry'])
    cork=surface(s,'Cork',(.28,.143,.059),.88)
    shell(s,PATH['dry']+'/Cork',[(.138,.099,.016,0),(.141,.102,.018,.002),(.141,.102,.018,.014),(.139,.100,.018,.016)],cork)
    box(s,PATH['dry']+'/Support',(0,0,.008),(.276,.198,.016),phys)
    # fine cork granules across the pad as a textured top with rounded edges
    from PIL import Image
    from .geometry import ring,mesh
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(SEED);g=rng.normal(0,1,(352,512));flecks=gaussian_filter(g,1.8);flecks/=flecks.std()
    im=np.clip(np.array([154,101,55])+((g*11+flecks*14)[...,None]),0,255).astype('u1')
    dest=out/'cork.png';Image.fromarray(im).save(dest)
    r=ring(.1389,.0999,.018)
    mesh(s,PATH['dry']+'/CorkGrain',[(x,y,.01602) for x,y in r],[tuple(range(len(r)))],surface(s,'CorkGrain',(.4,.24,.12),.87,texture=dest),[(.5+x/.278,.5+y/.2) for x,y in r])
    rubber=surface(s,'OvenSilicone',(.062,.143,.121),.66)
    for k in ('left','right'):
        grip(s,k,rubber,phys)
        wrist=P.Joint.Define(s,PATH[k]+'/GuidedWrist')
        wrist.CreateBody1Rel().SetTargets([PATH[k]])
        wrist.CreateLocalPos0Attr(Gf.Vec3f(*PARK[int(k=='right')]))
        for axis in ('rotX','rotY','rotZ'):
            limit=P.LimitAPI.Apply(wrist.GetPrim(),axis)
            limit.CreateLowAttr(1.);limit.CreateHighAttr(-1.)
    # High-temperature jamb seals at the native door's inner face.
    seal=surface(s,'GraphiteGasket',(.022,.025,.024),.76)
    for k,x in [('Left',1.085),('Right',1.795)]:
        jamb=ROOT+'/Jamb'+k
        xform(s,jamb,(x,.0441,.714))
        shell(s,jamb+'/Seal',[(.008,.006,.004,-.026),(.010,.008,.005,-.021),(.010,.008,.005,.021),(.008,.006,.004,.026)],seal)
        box(s,jamb+'/Stop',(0,0,0),(.019,.016,.043),phys)
    # Local practical oven lamp plus area light facing the counter.
    for name,xyz,rad,intensity,col in [('Fill',(1.4,-1.45,1.83),.48,1800,(1,.94,.86))]:
        l=UsdLux.SphereLight.Define(s,ROOT+'/'+name);l.CreateRadiusAttr(rad);l.CreateIntensityAttr(intensity);l.CreateColorAttr(Gf.Vec3f(*col));l.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        l.GetPrim().CreateAttribute('inputs:enableColorTemperature',__import__('pxr').Sdf.ValueTypeNames.Bool).Set(False)
    light=UsdLux.RectLight.Define(s,ROOT+'/OvenLight')
    light.CreateWidthAttr(.28);light.CreateHeightAttr(.135);light.CreateIntensityAttr(8500.)
    light.CreateColorAttr(Gf.Vec3f(1.,.89,.73));light.AddTranslateOp().Set(Gf.Vec3d(1.44,.30,.745))
    needles=gauges(s,out)
    steam=G.Points.Define(s,ROOT+'/Condensate');steam.CreateDisplayColorAttr([(.80,.83,.86)]);steam.CreateDisplayOpacityAttr([.078])
    lamp=G.Sphere.Define(s,ROOT+'/BakePilot')
    lamp.CreateRadiusAttr(.006)
    lamp.AddTranslateOp().Set(Gf.Vec3d(1.44,.026,.830))
    pilot=surface(s,'AmberPilot',(.10,.034,.008),.20)
    S.MaterialBindingAPI.Apply(lamp.GetPrim()).Bind(pilot)
    from pxr import Sdf
    emission=S.Shader.Get(s,pilot.GetPath().AppendChild('Surface')).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f)
    return needles,steam,emission,{}

def prepare_physx(s):
    from pxr import PhysxSchema as X
    xp=X.PhysxSceneAPI.Apply(s.GetPrimAtPath(ROOT+'/Gravity'))
    xp.CreateEnableGPUDynamicsAttr(False)
    xp.CreateSolverTypeAttr('TGS');xp.CreateEnableCCDAttr(True);xp.CreateEnableStabilizationAttr(False)
    for name,collider,stiffness,damping,friction in (
            ('CorkContact',PATH['dry']+'/Support',65000.,95.,.67),
            ('SiliconeContact',PATH['wet']+'/mat',36000.,70.,.72)):
        m=S.Material.Define(s,ROOT+'/Materials/'+name)
        pm=P.MaterialAPI.Apply(m.GetPrim());pm.CreateStaticFrictionAttr(friction);pm.CreateDynamicFrictionAttr(.8*friction);pm.CreateRestitutionAttr(0.)
        native=X.PhysxMaterialAPI.Apply(m.GetPrim())
        native.CreateCompliantContactStiffnessAttr(stiffness);native.CreateCompliantContactDampingAttr(damping)
        native.CreateCompliantContactAccelerationSpringAttr(False)
        S.MaterialBindingAPI.Apply(s.GetPrimAtPath(collider)).Bind(m,materialPurpose='physics')
    xp.CreateTimeStepsPerSecondAttr(20*SUB)
    xp.CreateBroadphaseTypeAttr('MBP')
    for k,pth in PATH.items():
        p=s.GetPrimAtPath(pth)
        if p.HasAPI(P.RigidBodyAPI):
            body=X.PhysxRigidBodyAPI.Apply(p);body.CreateSleepThresholdAttr(0.);body.CreateSolverPositionIterationCountAttr(14)
            body.CreateSolverVelocityIterationCountAttr(5);body.CreateAngularDampingAttr(.12)
            if k in ('dry','wet','hot','cold'):
                body.CreateSolverPositionIterationCountAttr(28);body.CreateSolverVelocityIterationCountAttr(9)
                body.CreateEnableCCDAttr(True)
                body.CreateMaxDepenetrationVelocityAttr(.5)
                # Tray mass includes the cohesive meal, not only the metal shell.
                a,b,h,cz={'hot':(.258,.177,.033,.019),'cold':(.256,.175,.031,.012),
                          'dry':(.276,.198,.016,.008),'wet':(.242,.174,.015,.0075)}[k]
                mass=MASS[k];mp=P.MassAPI(p);mp.CreateCenterOfMassAttr(Gf.Vec3f(0,0,cz))
                mp.CreateDiagonalInertiaAttr(Gf.Vec3f(mass*(b*b+h*h)/12,mass*(a*a+h*h)/12,mass*(a*a+b*b)/12))
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        for child in Usd.PrimRange(p):
            if child.HasAPI(P.CollisionAPI):
                shape=X.PhysxCollisionAPI.Apply(child);shape.CreateContactOffsetAttr(.002 if k in ('dry','wet') or child.GetName()=='Base' else .0005);shape.CreateRestOffsetAttr(0.)
    for k in ('DropIn','Quartz'):
        for c in s.GetPrimAtPath('/World/'+k).GetChildren():
            if c.HasAPI(P.CollisionAPI):
                sh=X.PhysxCollisionAPI.Apply(c);sh.CreateContactOffsetAttr(.0005);sh.CreateRestOffsetAttr(0.)

def visual_state(instruments,plant):
    needles,steam,emission,previous=instruments
    duty=min(1.,plant.heater/1600.)
    if previous.get('duty')!=duty:
        emission.Set(Gf.Vec3f(3.8*duty,1.1*duty,.06*duty));previous['duty']=duty
    for needle,reading,span in zip(needles,(plant.rh_probe,plant.rack_probe),(100.,160.)):
        needle.Set(130*min(1,max(0,reading/span))-155)
    if not plant.mist and previous.get('mist_count')==0:return
    previous['mist_count']=len(plant.mist)
    xyz=np.asarray([p[:3] for p in plant.mist],dtype='f').reshape(-1,3)
    steam.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    steam.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.asarray([p[4] for p in plant.mist],dtype='f')))
