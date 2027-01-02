"""Kitchen 09 session fixtures. Dimensions are in metres, Z up."""
from pathlib import Path
import math
import numpy as np
from pxr import Gf, Vt, Sdf, UsdGeom as U, UsdPhysics as P, UsdShade as S

ROOT = "/World/"
Z = .915
BOWL = np.array([-1.40, .185, Z+.004])
TRAYS = np.array([[-.695,.19,Z+.006],[-1.055,.19,Z+.006]])
OVEN = np.array([[-.164,.31,.428],[.164,.31,.428]])
RACK = np.array([.98,.18,Z+.042])
PLATE = np.array([1.50,.18,Z+.012])
HOME = {"Wood": [-1.23,.35,1.09], "Spoon":[-1.17,.36,1.10],
        "Blade":[.58,.21,1.07], "Probe":[1.5,.39,1.10]}
LOT = ["salted_butter","muscovado","granulated_sugar","vanilla_extract","egg","plain_flour","bicarbonate","salt","chocolate_chips"]
GRAM = np.array([150.,80.,80.,10.,55.,225.,2.5,1.5,200.])
# Large egg contents in a cup, as in the filmed wet addition.
CUPS=["Butter","BrownSugar","WhiteSugar","Vanilla","Egg","Sieve","Chips"]
GROUPS=[[0],[1],[2],[3],[4],[5,6,7],[8]]
# Stay between the tall pantry at x=-1.848 and the left baking sheet.
CUPHOME=np.array([[-1.75,.061],[-1.59,.048],[-1.739,.214],[-1.627,.188],[-1.734,.353],[-1.565,.443],[-1.337,.439]])
RAD=[.071,.059,.058,.032,.052,.082,.077]
COL=np.array([[.93,.72,.29],[.33,.15,.057],[.93,.88,.78],[.095,.034,.008],[.90,.47,.06],[.87,.80,.64],[.94,.92,.85],[.92,.91,.85],[.065,.022,.012]])
STEEL=(.42,.46,.49)
PAPER=(.64,.48,.32)
# Dimensions of the horizontal offset spatula. The last 5 mm taper to the edge.
HALF_X,HALF_Y,HALF_Z,BEVEL=.012,.027,.00023,.005
def make_blade(s,path):
    x,y,h=HALF_X,HALF_Y,HALF_Z
    cross=[(-y,-h),(y,-h),(y,-h+.00006),(y-BEVEL,h),(-y,h)]
    verts=[(a,b,c) for a in (-x,x) for b,c in cross]
    faces=[[4,3,2,1,0],[5,6,7,8,9]]+[[j,(j+1)%5,(j+1)%5+5,j+5] for j in range(5)]
    bind(s,mesh(s,path+"/Steel",verts,faces,STEEL),"bright")
    box(s,path+"/Contact",(0,-BEVEL/2,0),(2*x,2*y-BEVEL,2*h),STEEL,True,True)
    bind(s,box(s,path+"/Neck",(0,-y-.002,.012),(.012,.004,.024),STEEL,False),"bright")
    grip=rings(s,path+"/Grip",[(.001,-.065),(.008,-.061),(.009,-.05),(.008,.04),(.007,.061),(.001,.064)],(.26,.098,.032),32,(1.14,.83))
    loc(grip,(0,-y-.065,.024));grip.AddRotateXOp().Set(90.)
    bind(s,grip,'oak')

def vectors(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))

def loc(obj,p):
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))

def collision(prim):
    from pxr import PhysxSchema
    P.CollisionAPI.Apply(prim)
    api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(.0012)
    api.CreateRestOffsetAttr(0.)

def box(s,path,p,dim,color,collide=True,hide=False):
    o=U.Cube.Define(s,path);o.CreateSizeAttr(1.)
    loc(o,p);o.AddScaleOp().Set(Gf.Vec3f(*map(float,dim)))
    o.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide: collision(o.GetPrim())
    if hide:o.MakeInvisible()
    return o

def mesh(s,path,v,f,color):
    o=U.Mesh.Define(s,path)
    o.CreatePointsAttr(vectors(v));o.CreateFaceVertexCountsAttr([len(x) for x in f])
    o.CreateFaceVertexIndicesAttr([int(i) for face in f for i in face])
    o.CreateSubdivisionSchemeAttr("none");o.CreateDoubleSidedAttr(True)
    c=o.CreateDisplayColorPrimvar("constant" if np.ndim(color)==1 else "vertex")
    c.Set(vectors(np.atleast_2d(color)))
    return o

def rings(s,path,profile,color,n=64,ellipse=(1,1)):
    a=np.arange(n)*2*np.pi/n
    v=np.concatenate([np.column_stack((ellipse[0]*r*np.cos(a),ellipse[1]*r*np.sin(a),np.full(n,z))) for r,z in profile])
    faces=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(len(profile)-1) for j in range(n)]
    return mesh(s,path,v,faces,color)

def bind(s,o,key):
    mat=S.Material.Get(s,"/World/Finish/"+key)
    if mat:S.MaterialBindingAPI.Apply(o.GetPrim()).Bind(mat)

def body(s,name,p,m,rotate=False):
    from pxr import PhysxSchema
    o=U.Xform.Define(s,ROOT+name);loc(o,p)
    prim=o.GetPrim();P.RigidBodyAPI.Apply(prim)
    ma=P.MassAPI.Apply(prim);ma.CreateMassAttr(float(m))
    ma.CreateCenterOfMassAttr(Gf.Vec3f(0));ma.CreateDiagonalInertiaAttr(Gf.Vec3f(float(m*.003)))
    api=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    api.CreateLockedRotAxisAttr(6 if rotate else 7)
    api.CreateSleepThresholdAttr(0.);api.CreateMaxLinearVelocityAttr(1.8)
    return ROOT+name

def bowl(s,path,r,h,color,metal=False):
    profile=[(.001,0),(.45*r,0),(.63*r,.13*h),(.86*r,.55*h),(r,h),(1.01*r,h+.002),
             (.97*r,h+.002),(.84*r,.55*h),(.61*r,.14*h),(.43*r,.003),(.001,.003)]
    o=rings(s,path,profile,color)
    if metal:bind(s,o,"bright")
    return o

def build(s):
    # Remove loose countertop props from the working lanes. Retain the cooker and kitchen.
    import json
    refs=Path.cwd().parent/'references/runtime/scenes/kitchen_09'
    for path in json.loads((refs/'interaction.json').read_text())['loose']:
        s.GetPrimAtPath(path).SetActive(False)
    physics=P.Scene.Define(s,"/World/physics");physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
    # The closed oven has an opaque front. Light its interior for the inset view.
    from pxr import UsdLux
    lamp=UsdLux.SphereLight.Define(s,'/World/OvenLamp')
    loc(lamp,(0.,.18,.732));lamp.CreateRadiusAttr(.022)
    lamp.CreateIntensityAttr(11000.);lamp.CreateColorAttr(Gf.Vec3f(1.,.86,.68))
    for j in range(22):
        collision(s.GetPrimAtPath('/World/Cooker/Wire%d'%j))
    bowl(s,"/World/MixingBowl",.123,.102,(.68,.77,.79))
    loc(U.Xformable(s.GetPrimAtPath('/World/MixingBowl')),BOWL)
    masses={}
    for i,(name,xy,r) in enumerate(zip(CUPS,CUPHOME,RAD)):
        masses[name]=.09 if i!=5 else .16  # dry tare, payload coupled in native.step
        path=body(s,name,[*xy,Z+.004],masses[name],True)
        bowl(s,path+"/Cup",r,r*.86,(.82,.85,.83),i==5)
        box(s,path+"/Foot",(0,0,.001),(r*.75,r*.75,.002),STEEL,True,True)
        if i==5:
            for j in range(-8,9):
                y=j*.008; l=2*math.sqrt(max(0,r*r-y*y))
                box(s,path+"/Wire%d"%(j+8),(0,y,.001),(l,.0009,.001),STEEL,False)
    for i,p in enumerate(TRAYS):
        name="Tray"+str(i);masses[name]=.34;path=body(s,name,p,.34)
        bind(s,box(s,path+"/Bed",(0,0,0),(.314,.206,.008),STEEL),"bright")
        for j,(x,y,w,d) in enumerate([(0,.103,.316,.003),(0,-.103,.316,.003),(.157,0,.003,.206),(-.157,0,.003,.206)]):
            if j==1:continue  # low, open front of the baking sheet for level entry
            bind(s,box(s,path+"/Rim"+str(j),(x,y,.004),(w,d,.008),STEEL),"bright")
        # Liner is a rigid thin sheet, translated by force, then resting on the sheet pan.
        name="Paper"+str(i);masses[name]=.012
        path=body(s,name,[p[0],.451,Z+.003],.012)
        box(s,path+"/Parchment",(0,0,0),(.306,.198,.0014),PAPER)
    for name,p in HOME.items():
        mass={"Wood":.060,"Spoon":.035,"Blade":.09,"Probe":.045}[name]
        masses[name]=mass;path=body(s,name,p,mass,name=="Spoon")
        wood=name=="Wood"
        if name in ("Wood","Spoon"):
            head=rings(s,path+"/Head",[(.0001,-.002),(.012,-.0015),(.021,.002),(.024,.007),(.023,.0085),(.016,.003),(.0001,.0001)],
                       (.39,.17,.054) if wood else STEEL,48,(.78,1.16))
            if not wood:bind(s,head,"bright")
            h=box(s,path+"/Handle",(0,.076,.009),(.010,.12,.007),(.34,.14,.044) if wood else STEEL,False)
            if wood:bind(s,h,"oak")
            else:bind(s,h,"bright")
            box(s,path+"/Contact",(0,0,0),(.026,.035,.0035),STEEL,True,True)
        elif name=="Blade":
            make_blade(s,path)
        else:
            box(s,path+"/Foot",(0,0,0),(.009,.014,.004),STEEL)
            box(s,path+"/Stem",(0,0,.032),(.005,.006,.060),STEEL,False)
    xr=U.Xform.Define(s,"/World/CoolingRack");loc(xr,RACK)
    for i in range(59):
        bind(s,box(s,"/World/CoolingRack/Wire%02d"%i,((i-29)*.011,0,-.002),(.0027,.223,.004),STEEL),"bright")
    for j,y in enumerate([-.106,.106]):
        bind(s,box(s,"/World/CoolingRack/Rail%d"%j,(0,y,-.006),(.658,.005,.006),STEEL),"bright")
        for k,x in enumerate([-.316,.316]):
            box(s,"/World/CoolingRack/Foot%d%d"%(j,k),(x,y,-.024),(.006,.008,.037),STEEL)
    # Flat serving platter with a rolled edge below the withdrawal plane.
    # Keep the final steel pass clear, including the near row of cookies.
    profile=[(.0001,-.008),(.063,-.008),(.064,-.012),(.069,-.012),
             (.070,-.008),(.099,-.006),(.109,-.004),(.111,-.002),
             (.111,-.001),(.110,0),(.107,0),(.105,0),(.104,0),(.101,0),
             (.098,0),(.093,0),(.0001,0)]
    glaze=np.tile([.80,.747,.659],(len(profile),112,1))
    glaze[8:11]=[.50,.209,.18];glaze[12]=[.69,.375,.33]
    glaze[13:15]*=(.95+.05*np.cos(np.arange(112)*np.pi/2))[None,:,None]
    plate=rings(s,"/World/Plate",profile,glaze.reshape(-1,3),112)
    loc(plate,PLATE)
    return masses

def slot(i):
    j=i%15
    return np.array([((j%5)-2)*.059,((j//5)-1)*.061,0.])

def rack_slot(i):
    return RACK+slot(i)*[1,-1,1]+[(-.16 if i<15 else .16),0,0]

def bowl_contact(s):
    # The native stirrer and scoop meet a solid bottom and the inclined wall.
    box(s,"/World/BowlFoot",BOWL+[0,0,.001],(.11,.11,.003),STEEL,True,True)
    for j in range(20):
        theta=j*math.tau/20
        for k,(r,z) in enumerate([(.079,.028),(.100,.059),(.117,.090)]):
            p=BOWL+[r*math.cos(theta),r*math.sin(theta),z]
            o=box(s,f"/World/BowlWall{j}_{k}",p,(.004,r*.32,.03),STEEL,True,True)
            o.AddRotateZOp().Set(float(np.degrees(theta)))
            # Rotation precedes local scale.
            o.SetXformOpOrder([o.GetOrderedXformOps()[i] for i in (0,2,1)])
    m=S.Material.Define(s,"/World/RecipeGlass");shader=S.Shader.Define(s,"/World/RecipeGlass/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    for key,typ,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(.75,.88,.91)),
                          ('opacity',Sdf.ValueTypeNames.Float,.18),('roughness',Sdf.ValueTypeNames.Float,.07),
                          ('ior',Sdf.ValueTypeNames.Float,1.48)]:
        shader.CreateInput(key,typ).Set(value)
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    S.MaterialBindingAPI.Apply(s.GetPrimAtPath("/World/MixingBowl")).Bind(m)
