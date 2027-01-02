from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from pxr import Gf, UsdGeom as G, UsdPhysics as P, UsdShade as S, PhysxSchema as X
from .geometry import *
from .spray import Spray
from .contact import prism, RAIL, SPAN, TIP, LAND, COM, INERTIA, PAD, SLOT

def build(stage, ref):
    st=stage
    G.Xform.Define(st,ROOT)
    if not any(p.IsA(P.Scene) for p in st.Traverse()):
        physics=P.Scene.Define(st,ROOT+"/Physics")
    else:
        physics=P.Scene(next(p for p in st.Traverse() if p.IsA(P.Scene)))
    physics.CreateGravityDirectionAttr(vec([0,0,-1]))
    physics.CreateGravityMagnitudeAttr(9.81)
    # Keep the TGS iterations and contact geometry.
    # Reserve the assigned graphics device for independent image products.
    cpu=X.PhysxSceneAPI.Apply(physics.GetPrim())
    cpu.CreateSolverTypeAttr("TGS")
    cpu.CreateEnableGPUDynamicsAttr(False)
    cpu.CreateBroadphaseTypeAttr("MBP")
    solver=dict(scene=str(physics.GetPrim().GetPath()),gpu=bool(cpu.GetEnableGPUDynamicsAttr().Get()),
                broadphase=cpu.GetBroadphaseTypeAttr().Get(),type=cpu.GetSolverTypeAttr().Get())
    if solver['gpu'] or solver['broadphase']!='MBP' or solver['type']!='TGS':
        raise RuntimeError(('Unexpected physical backend',solver))
    print('PHYSICS_08P',solver,flush=True)
    steel=material(st,"Wire",(.55,.59,.62),.22,.86)
    orange=material(st,"Sienna",(.55,.13,.028),.31)
    teal=material(st,"Teal",(.022,.27,.24),.29)
    roughness=[]
    pulp=material(st,"MoistPulp",(0,0,0),.23,field=True)
    glass=material(st,"ClearPolymer",(.80,.92,.96),.12,.02,.19)
    seal=material(st,"Silicone",(.17,.26,.25),.48)
    base=material(st,"Polypropylene",(.71,.78,.75),.43)
    basket_paths=[basket(st,"Dirty",DIRTY,(steel,orange)),basket(st,"Clean",CLEAN,(steel,teal))]
    for i,xy in enumerate((DIRTY,CLEAN)):
        # A perforated spray rose on each existing tap delivers a distributed rinse.
        p=ROOT+"/Rose"+str(i)
        shell(st,p,[(.114,.092,.021,0),(.115,.093,.021,.004),(.045,.032,.014,.014)],steel,True)
        G.Xformable(st.GetPrimAtPath(p)).AddTranslateOp().Set(Gf.Vec3d(*xyz(xy,1.120)))
    water=material(st,"Water",(.62,.85,.95),.07,.03,.37)
    streams=[Spray(st,i,xy,water) for i,xy in enumerate((DIRTY,CLEAN))]
    boardmat=S.Material.Get(st,"/World/Finishes/Maple")
    if not boardmat: boardmat=material(st,"Board",(.52,.30,.14),.57)
    shell(st,ROOT+"/PrepBoard",[(.282,.307,.018,TABLE),(.283,.307,.018,BOARD-.003),(.280,.304,.017,BOARD)],boardmat,True)
    G.Xformable(st.GetPrimAtPath(ROOT+"/PrepBoard")).AddTranslateOp().Set(Gf.Vec3d(.219,-2.348,0))
    mat_support=box(st,ROOT+"/BoardSupport",(.219,-2.348,(TABLE+BOARD)/2),(.558,.605,BOARD-TABLE))
    lids=[container(st,i,(glass,seal,teal if i==0 else orange,base)) for i in range(2)]
    food_bodies=[]; bonds=[]
    for idx in range(14):
        name="Cuticle"+str(idx)
        skin=material(st,name,(0,0,0),.33,field=True)
        roughness.append(S.Shader.Get(st,ROOT+"/Looks/"+name+"/Surface").GetInput("roughness"))
        n,rad,length,init,board=layout(idx)
        parent=[]
        for j in range(n):
            b=food(st,(skin,pulp),idx,j,n,rad,length,init,board)
            X.PhysxContactReportAPI.Apply(st.GetPrimAtPath(b.path)).CreateThresholdAttr(0.)
            parent.append(b); food_bodies.append(b)
        for a,b in zip(parent,parent[1:]):
            joint=P.FixedJoint.Define(st,ROOT+"/Bond_"+str(idx)+"_"+str(a.j))
            joint.CreateBody0Rel().SetTargets([a.path])
            joint.CreateBody1Rel().SetTargets([b.path])
            joint.CreateLocalPos0Attr(vec([a.h,0,0]))
            joint.CreateLocalPos1Attr(vec([-b.h,0,0]))
            joint.CreateJointEnabledAttr(True)
            bonds.append(NS(a=a,b=b,joint=joint,intact=True,work=0.,depth=0.,idx=idx,force=0.))
    # Narrow silicone supports along both sides of the cut. They let
    # the edge reach the board below the lowest fibres without embedding
    # steel in the board. One continuous set of pads per parallel lane.
    mat=S.Material.Define(st,ROOT+"/Looks/WetBoard")
    api=P.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(.13);api.CreateDynamicFrictionAttr(.09)
    X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("min")
    rubber=material(st,"BoardGrips",(.17,.28,.24),.56)
    for i,b in enumerate(food_bodies):
        b.board[2]+=PAD
        if b.idx==1:continue
        pad_y=-2.461 if b.idx==0 else b.board[1]
        pad_len=.090 if b.idx==0 else .038
        # Extend pads to the outside of the terminal pieces.
        lo=b.board[0]-b.h+(SLOT/2 if b.j else 0)
        hi=b.board[0]+b.h-(SLOT/2 if b.j+1<b.count else 0)
        pad=box(st,ROOT+"/SupportPad"+str(i),[(lo+hi)/2,pad_y,BOARD+PAD/2],
                [hi-lo,pad_len,PAD],rubber)
        S.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(mat,materialPurpose="physics")
    refknife=ROOT+"/Cutter"
    prim=G.Xform.Define(st,refknife).GetPrim()
    prim.GetReferences().AddReference(str(ref/"runtime/assets/en_08p_cherry_knife/model.usdc"))
    knife=refknife+"/CherryKnife"
    kp=st.GetPrimAtPath(knife)
    # Fit three long-ground blades on the original handle. 46 mm clear
    # below the crossbar, including the grip colliders. All edits here
    # are asset construction before attachment.
    blade_mat=S.MaterialBindingAPI(kp.GetChild("blade0")).ComputeBoundMaterial()[0]
    for ch in list(kp.GetChildren()):
        name=ch.GetName()
        if name.startswith("blade"):
            ch.SetActive(False)  # remove original square stock, visuals and physics together
        elif name=="rail" or name.startswith("grip"):
            t=ch.GetAttribute("xformOp:translate")
            v=list(t.Get());v[2]+=RAIL-.026;t.Set(Gf.Vec3d(*v))
            collide(ch)
        elif name.startswith("Rounded_grip"):
            g=G.Mesh(ch)
            pts=np.array(g.GetPointsAttr().Get())
            pts[:,2]+=RAIL-.026
            g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    wet=S.Material.Define(st,ROOT+"/Looks/HonedSteel")
    api=P.MaterialAPI.Apply(wet.GetPrim())
    api.CreateStaticFrictionAttr(.045)
    api.CreateDynamicFrictionAttr(.035)
    api.CreateRestitutionAttr(0.)
    X.PhysxMaterialAPI.Apply(wet.GetPrim()).CreateFrictionCombineModeAttr("min")
    S.MaterialBindingAPI.Apply(mat_support.GetPrim()).Bind(mat,materialPurpose="physics")
    for i,x in enumerate(EDGE):
        path=knife+"/Ground"+str(i)
        mesh(st,path,*prism(x),blade_mat)
        # The centre cutting lip is a compliant tissue/steel interface in
        # cutting.solve. Steel above it, and full-height toe and heel lands
        # through to the support board, are hard unilateral PhysX contacts.
        for part,y0,y1,z0 in (("Web",-LAND,LAND,TIP),("Toe",-SPAN,-LAND,0.),("Heel",LAND,SPAN,0.)):
            m=mesh(st,path+part,*prism(x,y0,y1,z0),None)
            m.CreateVisibilityAttr("invisible")
            pr=m.GetPrim()
            collide(pr)
            X.PhysxCollisionAPI(pr).CreateContactOffsetAttr(.00014)
            P.MeshCollisionAPI.Apply(pr).CreateApproximationAttr("convexHull")
            S.MaterialBindingAPI.Apply(pr).Bind(wet,materialPurpose="physics")
    mass=P.MassAPI(kp)
    mass.CreateCenterOfMassAttr(vec(COM))
    mass.CreateDiagonalInertiaAttr(vec(INERTIA))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    knifepark=np.array([.219,-2.585,BOARD+.001])
    kp.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*knifepark))
    X.PhysxContactReportAPI.Apply(kp).CreateThresholdAttr(0.)
    valves=["/World/WindowValve","/World/IslandValve"]
    drives=[]
    for path in valves:
        drive=P.DriveAPI.Apply(st.GetPrimAtPath(path+"/actuator"),"angular")
        drive.CreateTypeAttr("force"); drive.CreateMaxForceAttr(.48)
        drive.CreateStiffnessAttr(.022); drive.CreateDampingAttr(.0018); drive.CreateTargetPositionAttr(0.)
        drives.append(drive)
    return NS(solver=solver,food=food_bodies,bonds=bonds,lids=lids,knife=knife,park=knifepark,baskets=basket_paths,valves=valves,drives=drives,streams=streams,roughness=roughness)
