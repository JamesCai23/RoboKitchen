"""Compose the assigned kitchen, a sprung two-level rack and two drawn-steel pans. Metres."""
from pathlib import Path
import math,os
from pxr import Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S, Gf, Sdf, UsdLux

W='/World/'
R=W+'Cassette'
TRAYS=('Tray1','Tray2')
GRIPS=('GripL','GripR')
START=((-0.70,-.515,.427),(.70,-.515,.584))
LEVEL=(.425,.582)
LUG_X=.226
LUG_Y=-.012
GRIP_X=.249
PARK=((-0.37,-.765,.444),(.37,-.765,.444))
NAMES=('Cassette','CatchL','CatchR','Door','Bake','Rotor',*TRAYS,*GRIPS)
MASS=dict(Cassette=1.18,CatchL=.060,CatchR=.060,Door=3.16,Bake=.084,Rotor=.09,Tray1=.51,Tray2=.56,GripL=.64,GripR=.64)
SEGS=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
def vec(p):return Gf.Vec3f(*map(float,p))
def translate(g,p):g.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
def bind(s,g,mat):
    m=S.Material.Get(s,W+'Finish/'+mat)
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
def material(s,name,color,rough,metal=0,emit=None,opacity=None):
    path=W+'Finish/'+name
    mat=S.Material.Define(s,path); sh=S.Shader.Define(s,path+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    for k,t,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,vec(color)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal)]:
        sh.CreateInput(k,t).Set(v)
    if emit is not None:sh.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(vec(emit))
    if opacity is not None:sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
def rigid(s,name,p):
    g=G.Xform.Define(s,W+name);translate(g,p)
    P.RigidBodyAPI.Apply(g.GetPrim());P.MassAPI.Apply(g.GetPrim()).CreateMassAttr(MASS[name])
    return W+name
def box(s,path,pos,size,mat=None,coll=True):
    g=G.Cube.Define(s,path);g.CreateSizeAttr(1);translate(g,pos);g.AddScaleOp().Set(Gf.Vec3f(*size))
    if mat:bind(s,g,mat)
    else:g.CreateVisibilityAttr().Set('invisible')
    if coll:P.CollisionAPI.Apply(g.GetPrim())
    return g
def tube(s,path,a,b,r,mat,coll=False):
    a=Gf.Vec3d(*a);b=Gf.Vec3d(*b);v=b-a
    c=G.Cylinder.Define(s,path);c.CreateRadiusAttr(r);c.CreateHeightAttr(v.GetLength());translate(c,(a+b)*.5)
    c.AddOrientOp(G.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0,0,1),v.GetNormalized()).GetQuat())
    bind(s,c,mat)
    if coll:P.CollisionAPI.Apply(c.GetPrim())
    return c
def mesh(s,path,pts,faces,mat,coll=False):
    g=G.Mesh.Define(s,path);g.CreatePointsAttr([vec(p) for p in pts])
    g.CreateFaceVertexCountsAttr([len(f) for f in faces]);g.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True);bind(s,g,mat)
    if coll:P.CollisionAPI.Apply(g.GetPrim());P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
    return g
def joint(s,path,cls,axis,body,anchor,low,high):
    j=cls.Define(s,path);j.CreateAxisAttr(axis);j.CreateBody1Rel().SetTargets([body])
    j.CreateLocalPos0Attr(vec(anchor))
    if low is not None:j.CreateLowerLimitAttr(low);j.CreateUpperLimitAttr(high)
    return j
def drive(j,kind,k,d,cap,target):
    a=P.DriveAPI.Apply(j.GetPrim(),kind)
    a.CreateTypeAttr('force');a.CreateStiffnessAttr(k);a.CreateDampingAttr(d);a.CreateMaxForceAttr(cap);a.CreateTargetPositionAttr(target)
def rounded_pan(s,name,idx):
    root=rigid(s,name,START[idx])
    # Successive rounded sections describe underside, flared wall and rolled hollow lip.
    rings=[(.193,.155,.014,0),(.198,.160,.018,.002),(.205,.167,.022,.021),
           (.213,.175,.023,.024),(.215,.177,.025,.022),(.214,.176,.024,.0195),
           (.211,.173,.022,.020),(.205,.167,.021,.022),(.197,.159,.017,.004),(.193,.155,.014,.002)]
    pts=[];faces=[];n=36
    for hx,hy,r,z in rings:
        for corner in range(4):
            signx,signy=[(1,1),(-1,1),(-1,-1),(1,-1)][corner]
            for v in range(9):
                theta=(corner+v/8)*math.pi/2
                pts.append((signx*(hx-r)+r*math.cos(theta),signy*(hy-r)+r*math.sin(theta),z))
    for i in range(len(rings)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n
            faces.append((a,b,b+n,a+n))
    faces.extend([tuple(reversed(range(n))),tuple(range((len(rings)-1)*n,len(rings)*n))])
    mesh(s,root+'/RolledSheet',pts,faces,'BakingSteel'+str(idx))
    box(s,root+'/FloorContact',(0,0,.0011),(.388,.308,.0022))
    for si,sign in enumerate((-1,1)):
        box(s,root+'/SideContact'+str(si),(sign*.203,0,.014),(.006,.321,.021))
        box(s,root+'/EndContact'+str(si),(0,sign*.164,.014),(.394,.006,.021))
        box(s,root+'/Ear'+str(si),(sign*LUG_X,LUG_Y,.021),(.038,.058,.005),'brushed')
def setup_grip(s,base,i):
    name=GRIPS[i];p=rigid(s,name,PARK[i]);side=(-1,1)[i]
    # Reuse the packet jaws individually, preserving their mouth and stops. Discard connecting transport bar.
    asset=(base/'runtime/assets/en_09m_low_bake_mitts/model.usdc').resolve()
    orig=Usd.Stage.Open(str(asset));part='/Asset/LowBakeMitts/'
    for name in ('under','cover','spring','stop0','stop1','band'):
        original=(name[:-1]+str(i)+name[-1]) if name.startswith('stop') else name+str(i)
        offset=(-side*.137,0,-.035 if name=='cover' else -.021)
        holder=G.Xform.Define(s,p+'/'+name);translate(holder,offset)
        q=s.OverridePrim(str(holder.GetPath())+'/Insert');q.GetReferences().AddReference(str(asset),part+original)
        bounds=G.BBoxCache(0,['default','render']).ComputeWorldBound(orig.GetPrimAtPath(part+original)).ComputeAlignedRange()
        lo,hi=bounds.GetMin(),bounds.GetMax()
        centre=[(lo[a]+hi[a])*.5+offset[a] for a in range(3)]
        size=[hi[a]-lo[a] for a in range(3)]
        G.Imageable(q).CreateVisibilityAttr().Set('invisible')
        moulded_plate(s,p+'/'+name+'Skin',centre,size,'silicone' if name!='band' else 'carbon')
    # Open, two-layer elastomer finger pocket. The inner wall can be seen through its cuff.
    rings=[(.003,.035,.008,.006),(.009,.040,.017,.012),(.026,.042,.019,.018),
           (.045,.039,.020,.022),(.050,.037,.019,.023),(.051,.034,.016,.023),
           (.047,.032,.014,.023),(.027,.033,.011,.018),(.012,.024,.006,.012)]
    pts=[];faces=[];n=40
    for x,ry,rz,zc in rings:
        for j in range(n):
            t=2*math.pi*j/n
            pts.append((side*x,ry*math.cos(t),zc+rz*math.sin(t)))
    for k in range(len(rings)-1):
        for j in range(n):
            a=k*n+j;b=k*n+(j+1)%n
            faces.append((a,b,b+n,a+n))
    faces.extend([tuple(range(n)),tuple(reversed(range((len(rings)-1)*n,len(rings)*n)))])
    mesh(s,p+'/Cuff',pts,faces,'silicone')
    for j in range(3):
        x=side*(.014+.008*j)
        tube(s,p+'/MouldRib'+str(j),(x,-.020,.030+.002*j),(x,.020,.030+.002*j),.0014,'carbon')
    box(s,p+'/PalmContact',(side*.025,0,.004),(.040,.065,.007))
    mass=P.MassAPI.Get(s,p)
    mass.CreateCenterOfMassAttr(vec((0,0,0)));mass.CreateDiagonalInertiaAttr(vec((.008,.009,.008)))
def moulded_plate(s,path,c,size,mat):
    hx,hy,hz=[v*.5 for v in size];r=min(.0035,hx*.55,hy*.55,hz*.7)
    pts=[];faces=[];n=20
    for z,inset in ((-hz,r*.60),(-hz+.4*r,r*.1),(-hz+r,0),(hz-r,0),(hz-.4*r,r*.1),(hz,r*.6)):
        for k,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for j in range(5):
                a=(k+j/4)*math.pi/2
                pts.append((c[0]+sx*(hx-r)+(r-inset)*math.cos(a),c[1]+sy*(hy-r)+(r-inset)*math.sin(a),c[2]+z))
    for k in range(5):
        for j in range(n):
            a=k*n+j;b=k*n+(j+1)%n;faces.append((a,b,b+n,a+n))
    faces.extend([tuple(reversed(range(n))),tuple(range(5*n,6*n))]);mesh(s,path,pts,faces,mat)
def build(path,refs):
    base=Path(refs).resolve()
    s=Usd.Stage.CreateNew(str(Path(path).absolute()))
    s.GetRootLayer().subLayerPaths=[str(base/'runtime/scenes/kitchen_09/scene.usda')]
    G.SetStageUpAxis(s,G.Tokens.z);G.SetStageMetersPerUnit(s,1.)
    for p in list(s.Traverse()):
        if p.HasAPI(P.RigidBodyAPI) and p.GetName() not in ('Door','Bake'):
            P.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Set(False)
            for child in p.GetChildren():
                if child.IsA(P.Joint):child.SetActive(False)
    cooker=W+'Cooker/'
    for p in list(s.GetPrimAtPath(W+'Cooker').GetChildren()):
        if p.GetName().startswith(('Rack','Wire','Display')):p.SetActive(False)
    for k,c,r,m in [('brushed',(.42,.445,.46),.25,.88),('BakingSteel0',(.33,.36,.39),.3,.85),('BakingSteel1',(.27,.29,.31),.38,.82),('silicone',(.112,.166,.164),.74,.04),('carbon',(.033,.043,.043),.64,.03),('enamel',(.26,.27,.27),.43,.21)]:
        material(s,k,c,r,m)
    P.Scene.Define(s,W+'OvenPhysics').CreateGravityMagnitudeAttr(9.81)
    # Rack has genuine runout at the back, a keeper on each side and an independent sprung follower.
    # The native fixed ledge tops are at z=0.3985000005 m. Both runners
    # start supported and short of their detents along the direction of travel.
    rack=rigid(s,'Cassette',(0,0,.39851))
    for i,sign in enumerate((-1,1)):
        x=sign*.339
        for n,y in enumerate((.068,.504)):
            tube(s,rack+'/Weld%d%d'%(i,n),(x,y,.008),(sign*.337,y,.023),.005,'brushed',True)
        box(s,rack+'/Runner'+str(i),(x,.287,.006),(.020,.452,.012),'brushed')
        box(s,W+'RearStop'+str(i),(x,.548,.425),(.026,.008,.062),'enamel')
        for j,y in enumerate((.068,.504)):
            tube(s,rack+'/Stanchion%d%d'%(i,j),(sign*.337,y,.020),(sign*.337,y,.178),.004,'brushed',True)
        # Sliding rail stays between its actual bearing ledges; side cheek prevents lateral escape.
        box(s,W+'Cheek'+str(i),(sign*.351,.297,.415),(.003,.43,.033),'brushed')
        for j,y in enumerate((.181,.327)):
            box(s,W+'Keeper%d%d'%(i,j),(sign*.348,y,.4183),(.007,.026,.010),'brushed')
        prof=[(.459,.015),(.472,.021),(.477,.017),(.485,.017),(.492,.022),(.504,.0125),(.515,.0125)]
        for j,((a,za),(b,zb)) in enumerate(zip(prof,prof[1:])):
            pts=[(xx,yy,zz) for xx in (x-.006,x+.006) for yy,top in ((a-.097,za),(b-.097,zb)) for zz in (.010,top)]
            name=rack+'/Cam%d%d'%(i,j)
            faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
            mesh(s,name,pts,[tuple(reversed(f)) for f in faces],'brushed')
            angle=math.atan2(zb-za,b-a);thickness=.0036
            centre=(x,(a+b)*.5-.097+.5*thickness*math.sin(angle),(za+zb)*.5-.5*thickness*math.cos(angle))
            face=G.Cube.Define(s,name+'Face');face.CreateSizeAttr(1);translate(face,centre)
            face.AddRotateXOp().Set(math.degrees(angle));face.AddScaleOp().Set(vec((.012,math.hypot(b-a,zb-za),thickness)))
            face.CreateVisibilityAttr().Set('invisible');P.CollisionAPI.Apply(face.GetPrim())
        ball='Catch'+('L','R')[i];anchor=(x,.411,.417)
        root=rigid(s,ball,anchor)
        g=G.Sphere.Define(s,root+'/Ball');g.CreateRadiusAttr(.0045);bind(s,g,'bright');P.CollisionAPI.Apply(g.GetPrim())
        tube(s,root+'/Pin',(0,0,.0025),(0,0,.021),.0033,'brushed')
        j=joint(s,root+'/Bore',P.PrismaticJoint,'Z',root,anchor,-.006,.016)
        drive(j,'linear',420.,2.6,7.,-.001)
        tube(s,W+'Housing'+str(i),(x,.411,.428),(x,.411,.447),.0067,'graphite')
    for i,h in enumerate(LEVEL):
        local=h-.3994
        for j,x in enumerate((-.310,.310)):
            tube(s,rack+'/Rim%d%d'%(i,j),(x,.065,local-.005),(x,.506,local-.005),.005,'brushed',True)
        for j,y in enumerate((.068,.157,.248,.341,.431,.504)):
            tube(s,rack+'/Cross%d%d'%(i,j),(-.338,y,local-.006),(.338,y,local-.006),.004,'brushed',True)
        for j in range(15):
            x=(j-7)*.041
            if j in (3,7,11):
                # Rolled flat-top bearer sections replace three longitudinal wires; each is
                # welded onto the crossmembers and presents a finite steel bearing surface.
                centre=(x,.285,local-.006)
                moulded_plate(s,rack+'/Bearer%d_%d'%(i,j),centre,(.017,.438,.012),'brushed')
                box(s,rack+'/BearerContact%d_%d'%(i,j),centre,(.0145,.435,.012))
            else:
                tube(s,rack+'/Wire%d_%d'%(i,j),(x,.066,local-.0025),(x,.504,local-.0025),.0025,'bright',True)
    for i,name in enumerate(TRAYS):
        rounded_pan(s,name,i);x,y,z=START[i]
        tabletop=(x,y,z-.014);extent=(.51,.410,.028)
        moulded_plate(s,W+'StagingTopFinish'+str(i),tabletop,extent,'brushed')
        box(s,W+'StagingTop'+str(i),tabletop,extent)
        for j,(dx,dy) in enumerate(((-.21,-.17),(.21,-.17),(-.21,.17),(.21,.17))):
            tube(s,W+'StagingLeg%d%d'%(i,j),(x+dx,y+dy,.008),(x+dx,y+dy,z-.028),.012,'brushed')
            tube(s,W+'StagingFoot%d%d'%(i,j),(x+dx,y+dy,0),(x+dx,y+dy,.014),.017,'carbon')
        setup_grip(s,base,i)
        gx,gy,gz=PARK[i]
        box(s,W+'GripRest'+str(i),(gx,gy,gz-.026),(.15,.136,.018),'enamel')
        tube(s,W+'RestPost'+str(i),(gx,gy,.008),(gx,gy,gz-.035),.013,'brushed')
        tube(s,W+'RestFoot'+str(i),(gx,gy,0),(gx,gy,.012),.056,'carbon')
    door=G.Xformable(s.GetPrimAtPath(W+'Door'));door.AddRotateXOp().Set(86.)
    P.RevoluteJoint.Get(s,W+'Door/Mount').CreateUpperLimitAttr(87.)
    # Glazed aperture and four structural sections replace the baseline's full opaque slab.
    for n in ('Frame','Frame_shape'):s.GetPrimAtPath(W+'Door/'+n).SetActive(False)
    for i,(x,z,dx,dz) in enumerate(((0,.051,.83,.098),(0,.504,.83,.092),(-.382,.279,.066,.36),(.382,.279,.066,.36))):
        centre=(x,0,z);size=(dx,.042,dz)
        moulded_plate(s,W+'Door/Surround'+str(i),centre,size,'navy')
        box(s,W+'Door/SectionContact'+str(i),centre,size)
    material(s,'OvenGlass',(.22,.27,.27),.12,.12,opacity=.26)
    glazing=S.Material.Get(s,W+'Finish/OvenGlass')
    glass=S.Shader.Define(s,W+'Finish/OvenGlass/Dielectric')
    glass_mdl=Path(__file__).resolve().parent/'mdl'/'OmniGlass.mdl'
    glass.SetSourceAsset(Sdf.AssetPath(os.path.relpath(glass_mdl,Path(path).resolve().parent)),'mdl')
    glass.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    for name,typ,val in [('glass_color',Sdf.ValueTypeNames.Float3,vec((.95,.985,.975))),
                         ('glass_ior',Sdf.ValueTypeNames.Float,1.49),('depth',Sdf.ValueTypeNames.Float,.12),
                         ('frosting_roughness',Sdf.ValueTypeNames.Float,.014),('thin_walled',Sdf.ValueTypeNames.Bool,False)]:
        glass.CreateInput(name,typ).Set(val)
    output=glass.CreateOutput('out',Sdf.ValueTypeNames.Token)
    glazing.CreateSurfaceOutput('mdl').ConnectToSource(output)
    glazing.CreateVolumeOutput('mdl').ConnectToSource(output)
    bind(s,G.Mesh.Get(s,W+'Door/Window'),'OvenGlass')
    box(s,W+'Door/OuterPaneContact',(0,-.024,.276),(.676,.009,.356))
    moulded_plate(s,W+'Door/InnerGlass',(0,0,.276),(.702,.008,.37),'OvenGlass')
    box(s,W+'Door/InnerPane',(0,0,.276),(.702,.008,.37))
    for i,(x,z,dx,dz) in enumerate(((-.344,.276,.024,.371),(.344,.276,.024,.371),(0,.095,.688,.014),(0,.457,.688,.014))):
        moulded_plate(s,W+'Door/GlazingBead'+str(i),(x,-.023,z),(dx,.012,dz),'carbon')
    # Actual compressed seal plane and shoulders at the door edge.
    for i,x in enumerate((-.382,.382)):
        box(s,W+'Jamb'+str(i),(x,.010,.476),(.048,.018,.531),'enamel')
        tube(s,W+'SealSide'+str(i),(x,-.002,.214),(x,-.002,.737),.004,'carbon',True)
    for i,z in enumerate((.214,.737)):
        box(s,W+'GasketReturn'+str(i),(0,.013,z),(.766,.026,.016),'enamel')
        tube(s,W+'SealCross'+str(i),(-.382,-.002,z),(.382,-.002,z),.004,'carbon',True)
    rotor=rigid(s,'Rotor',(0,.557,.52))
    motor_mass=P.MassAPI.Get(s,rotor);motor_mass.CreateCenterOfMassAttr(vec((0,0,0)))
    motor_mass.CreateDiagonalInertiaAttr(vec((.000087,.00017,.000087)))
    joint(s,rotor+'/Axle',P.RevoluteJoint,'Y',rotor,(0,.557,.52),None,None)
    tube(s,rotor+'/Boss',(0,-.009,0),(0,.009,0),.018,'brushed',True)
    for i in range(7):
        a=i*2*math.pi/7
        def blade(r,b,y):return (r*math.cos(a+b),y,r*math.sin(a+b))
        mesh(s,rotor+'/Vane'+str(i),[blade(.015,-.1,-.002),blade(.064,-.30,-.007),blade(.072,.13,0),blade(.041,.27,.005),blade(.015,.15,.003)],[(0,1,2,3,4)],'brushed')
    tube(s,W+'AirProbeMount',(.354,.51,.635),(.343,.51,.635),.008,'graphite')
    tube(s,W+'AirProbeStem',(.344,.51,.635),(.288,.51,.635),.0031,'brushed')
    tube(s,W+'AirProbe',(.29,.51,.635),(.19,.51,.635),.0024,'bright')
    tube(s,rack+'/RackProbeClip',(.310,.446,.1776),(.310,.464,.1776),.0068,'brushed')
    tube(s,rack+'/RackProbe',(.31,.454,.172),(.245,.454,.18),.0022,'bright')
    panel(s)
    rear_heater(s)
    light=UsdLux.SphereLight.Define(s,W+'CavityLight');translate(light,(.25,.24,.725));light.CreateRadiusAttr(.022);light.CreateIntensityAttr(4000);light.CreateColorAttr(vec((1,.85,.68)))
    for part in ('Rear','Liner0','Liner2','Base'):
        bind(s,G.Gprim(s.GetPrimAtPath(cooker+part)),'enamel')
    fill=UsdLux.RectLight.Define(s,W+'OvenWorkLight')
    # Flush under the existing left shelf, whose lower bound is 1.38679 m.
    translate(fill,(-.95,.20,1.386))
    fill.CreateWidthAttr(.38);fill.CreateHeightAttr(.17);fill.CreateIntensityAttr(6400)
    material(s,'LampGlass',(.84,.79,.65),.32,emit=(1.8,1.52,.98))
    for i,side in enumerate((-1,1)):
        lamp=UsdLux.RectLight.Define(s,W+'SideLamp'+str(i))
        translate(lamp,(side*.343,.305,.68))
        lamp.AddOrientOp(G.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0,0,-1),Gf.Vec3d(-side,0,-.43).GetNormalized()).GetQuat())
        lamp.CreateHeightAttr(.057);lamp.CreateWidthAttr(.19);lamp.CreateIntensityAttr(18500)
        lamp.CreateColorAttr(vec((1,.88,.72)))
        box(s,W+'LampCover'+str(i),(side*.35,.305,.68),(.006,.192,.055),'LampGlass',False)
    contact_finishes(s)
    s.GetRootLayer().Save()
def panel(s):
    box(s,W+'MeterPanel',(0,-.018,.839),(.198,.016,.092),'carbon',False)
    for ch,cx in enumerate((-.048,.045)):
        for j in range(3):
            x=cx+(j-1)*.020
            for k,(dx,dz,hh) in zip('abcdefg',[(0,.017,1),(.007,.009,0),(.007,-.009,0),(0,-.017,1),(-.007,-.009,0),(-.007,.009,0),(0,0,1)]):
                box(s,W+'Meter%d%d%s'%(ch,j,k),(x+dx,-.028,.841+dz),(.013 if hh else .0026,.0012,.0026 if hh else .014),'carbon',False)
    for label,cx,band in [('AIR',-.048,'175-185 C'),('RACK',.045,'160-185 C')]:
        lettering(s,label+'Name',label,cx,.876,.0018)
        lettering(s,label+'Band',band,cx,.814,.00125)
    material(s,'ActiveSegment',(.41,.67,.37),.34,emit=(.48,1,.31))
    material(s,'OnLamp',(.64,.19,.018),.36,emit=(1,.26,.03))
    box(s,W+'Pilot',(.092,-.027,.840),(.006,.002,.010),'carbon',False)
GLYPHS={
    'A':('010','101','111','101','101'),'I':('111','010','010','010','111'),'R':('110','101','110','101','101'),
    'C':('111','100','100','100','111'),'K':('101','101','110','101','101'),'T':('111','010','010','010','010'),
    '0':('111','101','101','101','111'),'1':('010','110','010','010','111'),'5':('111','100','111','001','111'),
    '7':('111','001','010','010','010'),'8':('111','101','111','101','111'),'6':('111','100','111','101','111'),
    '-':('000','000','111','000','000'),' ':('000',)*5}
def lettering(s,name,text,x,z,scale):
    pts=[];faces=[]
    x-=len(text)*2*scale
    for j,char in enumerate(text):
        for row,line in enumerate(GLYPHS[char]):
            for i,on in enumerate(line):
                if on=='0':continue
                left=x+(4*j+i)*scale;top=z-row*scale
                n=len(pts);pts.extend([(left,-.0272,top),(left+scale,-.0272,top),(left+scale,-.0272,top-scale),(left,-.0272,top-scale)])
                faces.append((n,n+3,n+2,n+1))
    mesh(s,W+name,pts,faces,'chalk')
def rear_heater(s):
    # Sheathed tubular element behind a spun steel guard around the fan.
    pts=[];faces=[];nr=72;na=10
    for i in range(nr):
        a=(i/(nr-1)*1.88+.06)*math.pi
        for j in range(na):
            b=j/na*2*math.pi;r=.086+.003*math.cos(b)
            pts.append((r*math.cos(a),.565+.003*math.sin(b),.523+r*math.sin(a)))
        if i:
            for j in range(na):
                n=(i-1)*na+j;k=(i-1)*na+(j+1)%na
                faces.append((n,k,k+na,n+na))
    mesh(s,W+'BakeElement',pts,faces,'graphite')
    for side in (-1,1):
        tube(s,W+('BaffleL' if side<0 else 'BaffleR'),(side*.085,.548,.482),(side*.085,.548,.565),.004,'brushed')
    for i in range(9):
        z=.523+(i-4)*.016;half=math.sqrt(max(.0001,.085**2-(z-.523)**2))
        tube(s,W+'FanGuard'+str(i),(-half,.548,z),(half,.548,z),.0012,'brushed')
def contact_finishes(s):
    mats={}
    for key,static,dynamic,restitution in [('Bearing',.145,.10,.015),('Sheet',.36,.26,.025),('Elastomer',.83,.65,.06)]:
        mat=S.Material.Define(s,W+'Finish/'+key)
        api=P.MaterialAPI.Apply(mat.GetPrim());api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic);api.CreateRestitutionAttr(restitution);mats[key]=mat
    for p in s.Traverse():
        if not p.HasAPI(P.CollisionAPI):continue
        path=str(p.GetPath());key=None
        if path.startswith(tuple(W+k for k in ('Cassette/Runner','Cassette/Cam','Catch','RearStop','Cheek','Cooker/Rail'))):key='Bearing'
        elif path.startswith(tuple(W+k for k in ('Tray','Cassette/','StagingTop'))):key='Sheet'
        elif path.startswith(tuple(W+k for k in ('Grip','Seal'))):key='Elastomer'
        if key:S.MaterialBindingAPI.Apply(p).Bind(mats[key],materialPurpose='physics')
