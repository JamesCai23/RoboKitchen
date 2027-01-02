"""The complete cell is composed over the original metre-scale kitchen."""
import math
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdLux,UsdPhysics,Gf,Sdf,Vt
from .spec import *
from .hinge import prepare as hinge, contact_skin, configure

def finish(s,name,col,rough=.4,metal=0.,opacity=1.):
    m=UsdShade.Material.Define(s,'/World/Finishes/'+name)
    sh=UsdShade.Shader.Define(s,m.GetPath().AppendChild('Surface')); sh.CreateIdAttr('UsdPreviewSurface')
    for key,typ,val in [('diffuseColor','Color3f',Gf.Vec3f(*col)),('roughness','Float',rough),('metallic','Float',metal),
                        ('opacity','Float',opacity),('ior','Float',1.51)]:
        sh.CreateInput(key,getattr(Sdf.ValueTypeNames,typ)).Set(val)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m

def bind(p,m):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(m)

def mesh(s,path,pts,faces,mat):
    obj=UsdGeom.Mesh.Define(s,path)
    xyz=np.asarray(pts,dtype='f').reshape(-1,3)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    obj.CreateFaceVertexCountsAttr([len(a) for a in faces])
    obj.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    obj.CreateSubdivisionSchemeAttr('none');obj.CreateDoubleSidedAttr(True)
    obj.CreateExtentAttr([Gf.Vec3f(*xyz.min(0).tolist()),Gf.Vec3f(*xyz.max(0).tolist())]);bind(obj.GetPrim(),mat)
    return obj

def proxy(s,path,xyz,dims):
    g=UsdGeom.Cube.Define(s,path);g.CreateSizeAttr(1);g.AddTranslateOp().Set(tuple(xyz));g.AddScaleOp().Set(tuple(dims))
    g.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    contact_skin(g.GetPrim())
    return g

def ringmesh(s,path,rings,mat):
    n=len(rings[0])
    faces=[list(reversed(range(n)))]
    for j in range(len(rings)-1):
        for i in range(n):
            h=j*n+i;k=j*n+(i+1)%n
            faces.append((h,k,k+n,h+n))
    faces.append(list(range((len(rings)-1)*n,len(rings)*n)))
    return mesh(s,path,np.vstack(rings),faces,mat)

def rounded(s,path,c,d,mat,r=.003,collide=True):
    c=np.array(c);d=np.array(d);r=min(r,*list(d*.44));rings=[]
    for z,shrink in [(-d[2]/2,r*.66),(-d[2]/2+r*.4,r*.12),(-d[2]/2+r,0),(d[2]/2-r,0),(d[2]/2-r*.4,r*.12),(d[2]/2,r*.66)]:
        ring=[]
        for i,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for a in np.linspace(i*math.pi/2,(i+1)*math.pi/2,5):
                ring.append(c+[sx*(d[0]/2-r)+(r-shrink)*math.cos(a),sy*(d[1]/2-r)+(r-shrink)*math.sin(a),z])
        rings.append(ring)
    shape=ringmesh(s,path,rings,mat)
    if collide:proxy(s,path+'Collision',c,d)
    return shape

def rigid(s,key):
    p=UsdGeom.Xform.Define(s,PATHS[key]);p.AddTranslateOp().Set(tuple(START[key]))
    UsdPhysics.RigidBodyAPI.Apply(p.GetPrim())
    a=UsdPhysics.MassAPI.Apply(p.GetPrim());a.CreateMassAttr(MASS[key]);a.CreateCenterOfMassAttr(Gf.Vec3f(0))
    return p

def oval(s,path,center,radii,mat,egg=False):
    rings=[];angles=np.linspace(0,2*math.pi,48,endpoint=False)
    for t in np.linspace(-math.pi/2+.003,math.pi/2-.003,33):
        z=math.sin(t);r=math.cos(t)*(1-.145*z if egg else 1)
        ring=np.column_stack((r*np.cos(angles),r*np.sin(angles),np.full(len(angles),z)))
        rings.append(ring*radii+center)
    sh=ringmesh(s,path,rings,mat)
    if egg:
        pts=np.vstack(rings)
        normals=(pts-np.asarray(center))/(np.asarray(radii)**2)
        normals[:,2]+=.10*(1-((pts[:,2]-center[2])/radii[2])**2)/radii[2]
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        sh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype('f')));sh.SetNormalsInterpolation('vertex')
    return sh

def carrier(s,refs,m):
    for key,asset,parent,body in [('Holder','egg_holder','Carrier','EggHolder'),('Cloth','towel','Drying','Towel')]:
        p=UsdGeom.Xform.Define(s,'/World/'+parent)
        p.GetPrim().GetReferences().AddReference(str(refs/'runtime/assets'/('en_07e_'+asset)/'model.usdc'))
        p.AddTranslateOp().Set(tuple(START[key]))
        b=s.GetPrimAtPath(PATHS[key]);UsdPhysics.MassAPI.Apply(b).CreateMassAttr(MASS[key])
        for ch in b.GetChildren():
            UsdGeom.Imageable(ch).CreateVisibilityAttr('invisible')
    # Retain the source base. Replace its vertical fences with convex
    # radial sectors matching the measured moulded well surface.
    body=s.GetPrimAtPath(PATHS['Holder'])
    for child in body.GetChildren():
        if child.GetName().startswith('cup'):child.SetActive(False)
    soft=UsdShade.Material.Define(s,'/World/Finishes/PressedFibreContact')
    material=UsdPhysics.MaterialAPI.Apply(soft.GetPrim())
    material.CreateStaticFrictionAttr(.60);material.CreateDynamicFrictionAttr(.48);material.CreateRestitutionAttr(0.)
    configure(soft.GetPrim(),'PhysxMaterialAPI','physxMaterial',compliantContactStiffness=1700.,
              compliantContactDamping=12.,compliantContactAccelerationSpring=False)
    def cushioning(prim):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(soft,UsdShade.Tokens.strongerThanDescendants,'physics')
    cushioning(s.GetPrimAtPath(PATHS['Holder']+'/holder'))
    faces=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    for i,(x,y) in enumerate(CUPS):
        for j in range(10):
            a=j*math.tau/10;b=(j+1)*math.tau/10
            for band,(r0,r1) in enumerate(((.006,.017),(.017,.0263))):
                plan=[(r0,b),(r0,a),(r1,a),(r1,b)]
                rim=[(x+r*math.cos(t),y+r*math.sin(t),.0078+.0197*min(1,r/.026)**2.7) for r,t in plan]
                floor=[(u,v,.0065) for u,v,_ in rim]
                g=mesh(s,PATHS['Holder']+f'/Well{i}_{j}_{band}',floor+rim,faces,m['pulp'])
                g.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(g.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
                cushioning(g.GetPrim())
    # Continuous moulded shell with rolled seat lips around each intact egg.
    xs=np.linspace(-.094,.094,75);ys=np.linspace(-.0625,.0625,51)
    u,v=np.meshgrid(xs,ys);z=np.full(u.shape,.0275)
    for x,y in CUPS:
        r=np.sqrt((u-x)**2+(v-y)**2)/.026
        z=np.minimum(z,.0078+.0197*np.minimum(1,r)**2.7)
    z+=.00027*np.sin(440*u)*np.cos(590*v)
    vs=np.column_stack((u.ravel(),v.ravel(),z.ravel()));n=len(xs)
    faces=[(i,i+1,i+n+1,i+n) for j in range(len(ys)-1) for i in range(j*n,j*n+n-1)]
    underside=vs.copy();underside[:,2]=np.maximum(.0002,vs[:,2]*.96-.0073)
    perimeter=list(range(n))+[j*n+n-1 for j in range(1,len(ys))]+list(range(len(vs)-2,len(vs)-n-1,-1))+[j*n for j in range(len(ys)-2,0,-1)]
    lower=[tuple(len(vs)+i for i in reversed(f)) for f in faces]
    skirt=[(i,i+len(vs),j+len(vs),j) for i,j in zip(perimeter,perimeter[1:]+perimeter[:1])]
    mesh(s,PATHS['Holder']+'/MouldedFibre',np.vstack((vs,underside)),faces+lower+skirt,m['pulp'])
    for i,k in enumerate(EGGS):
        rigid(s,k);p=PATHS[k]
        sh=oval(s,p+'/Shell',[0,0,0],RAD[i],m['shell'+str(i)],True)
        uv=[(0.,0.)]*48
        shift=i*.1732
        for row in range(32):
            for col in range(48):
                x=col/48+shift;y=row/32
                uv.extend([(x,y),(x+1/48,y),(x+1/48,y+1/32),(x,y+1/32)])
        uv.extend([(0.,1.)]*48)
        UsdGeom.PrimvarsAPI(sh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,'f')))
        UsdPhysics.CollisionAPI.Apply(sh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(sh.GetPrim()).CreateApproximationAttr('convexHull')
        oval(s,p+'/Albumen',[0,0,0],RAD[i]-.00045,m['albumen'],True)
        oval(s,p+'/Yolk',[0,.001,-.003],np.array([.014,.014,.014]),m['yolk'])
    # The original folded-towel collider has compliant loft. Its reported
    # loads drive the local weave compression and pore uptake in the solver.
    towel=UsdShade.Material.Define(s,'/World/Finishes/CottonContact')
    cotton=UsdPhysics.MaterialAPI.Apply(towel.GetPrim())
    cotton.CreateStaticFrictionAttr(.46);cotton.CreateDynamicFrictionAttr(.33);cotton.CreateRestitutionAttr(0.)
    configure(towel.GetPrim(),'PhysxMaterialAPI','physxMaterial',compliantContactStiffness=1450.,
              compliantContactDamping=9.,compliantContactAccelerationSpring=False)
    for prim in Usd.PrimRange(s.GetPrimAtPath(PATHS['Cloth'])):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(towel,UsdShade.Tokens.strongerThanDescendants,'physics')
    u,v=np.meshgrid(np.linspace(-.099,.099,87),np.linspace(-.134,.134,97))
    u+=.0025*np.sin(19*v+.8)+.0012*np.sin(110*v)*(abs(u)/.099)**5
    v+=.0017*np.sin(46*u)
    z=.014+.00045*np.sin(u*550)*np.cos(v*720)+.0015*np.cos(v*51+u*20)
    z+=.004*np.exp(-((u+.075)/.014)**2)*(.5+.5*np.sin(v*19))
    z+=.0018*np.cos(80*u+15*v)*(abs(v)/.135)**3
    vs=np.column_stack((u.ravel(),v.ravel(),z.ravel()));n=u.shape[1]
    faces=[(i,i+1,i+n+1,i+n) for j in range(u.shape[0]-1) for i in range(j*n,j*n+n-1)]
    mesh(s,PATHS['Cloth']+'/Weave',vs,faces,m['linen'])
    # A continuous accordion section exposes the folded cotton plies at the edge.
    per=list(range(n))+[j*n+n-1 for j in range(1,u.shape[0])]+list(range(len(vs)-2,len(vs)-n-1,-1))+[j*n for j in range(u.shape[0]-2,0,-1)]
    outline=vs[per];rings=[]
    for level,spread in ((0.,.976),(.15,1.),(.31,.973),(.48,.997),(.63,.977),(.80,.999),(1.,1.)):
        ring=outline.copy();ring[:,:2]*=spread;ring[:,2]=np.maximum(.0001,ring[:,2]*level);rings.append(ring)
    rim=len(per)
    walls=[(j*rim+i,j*rim+(i+1)%rim,(j+1)*rim+(i+1)%rim,(j+1)*rim+i) for j in range(len(rings)-1) for i in range(rim)]
    mesh(s,PATHS['Cloth']+'/Hem',np.vstack(rings),walls,m['linen'])

def carton(s,k,m):
    rigid(s,k);p=PATHS[k];split=k=='Leaker'
    # Paperboard walls surround the milk. The outlet is a real slit between
    # the bottom flap and the printed face, on the aisle-facing wall.
    w=.073;d=.073;lo=-.100;hi=.063
    for side in [-1,1]:
        rounded(s,p+('/East' if side>0 else '/West'),(side*w/2,0,(hi+lo)/2),(.0011,d,hi-lo),m['board'],.0003,False)
    rounded(s,p+'/Spine',(0,d/2,(hi+lo)/2),(w,.0011,hi-lo),m['board'],.0003,False)
    rounded(s,p+'/Bottom',(0,0,lo+.0005),(w,d,.001),m['board'],.0003,False)
    for j,(a,b) in enumerate([(lo,lo+.020),(lo+.022 if split else lo+.020,hi)]):
        rounded(s,p+'/Front'+str(j),(0,-d/2,(a+b)/2),(w,.0014,b-a),m['board'],.0004,False)
    if split:
        # Only a five-millimetre section of the folded seam has delaminated.
        for suffix,a,b in [('Left',-w/2,-.0135),('Right',-.0085,w/2)]:
            rounded(s,p+'/BondedFlap'+suffix,((a+b)/2,-d/2,lo+.021),(b-a,.0015,.002),m['board'],.00025,False)
    shoulder=[(-w/2,-d/2,hi),(w/2,-d/2,hi),(w/2,d/2,hi),(-w/2,d/2,hi)]
    ridge=[(-w/2,-.001,.089),(w/2,-.001,.089),(w/2,.001,.089),(-w/2,.001,.089)]
    pleats=[(-w/2+.005,-.002,hi+.009),(w/2-.004,.001,hi+.010)]
    faces=[(0,1,5,4),(2,3,7,6),(4,5,6,7),
           (3,0,8),(0,4,8),(4,7,8),(7,3,8),(1,2,9),(2,6,9),(6,5,9),(5,1,9)]
    mesh(s,p+'/Gable',shoulder+ridge+pleats,faces,m['board'])
    # The sealed ridge is pressed paper with transverse embossing along its length.
    ridgepts=[];ridgefaces=[]
    for i,x in enumerate(np.linspace(-w/2,w/2,85)):
        bulge=.0013+.00024*math.cos(i*math.pi/2)
        z=.100+.00035*math.sin(i*.83+(1 if split else 0))
        ridgepts.extend([(x,-bulge,.0886),(x,bulge,.0886),(x,bulge,z),(x,-bulge,z)])
        if i:
            for h in range(4):ridgefaces.append((4*i-4+h,4*i-4+(h+1)%4,4*i+(h+1)%4,4*i+h))
    ridgefaces.extend([(0,3,2,1),(336,337,338,339)])
    mesh(s,p+'/Crimp',ridgepts,ridgefaces,m['ink'])
    length=.071;bottom=-.099;fill=(790. if split else 820.)*1e-6/length**2
    rings=[[(a*length/2,b*length/2,z) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]] for z in (0.,fill)]
    contents=ringmesh(s,p+'/Contents',rings,m['milk'])
    contents.AddTranslateOp().Set((0,0,bottom));contents.AddScaleOp().Set((1.,1.,1.))
    face=mesh(s,p+'/Print',[(-.035,-.0374,-.073),(.035,-.0374,-.073),(.035,-.0374,.061),(-.035,-.0374,.061)],[(0,1,2,3)],m['label'])
    UsdGeom.PrimvarsAPI(face).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set([(0,0),(1,0),(1,1),(0,1)])
    proxy(s,p+'/Core',(0,0,-.011),(w+.001,d+.001,.178))

def tray(s,path,c,dx,dy,mat):
    x,y,z=c
    rounded(s,path+'/Pan',(x,y,z-.003),(dx,dy,.006),mat,.004)
    for side in [-1,1]:
        lab='A' if side<0 else 'B'
        rounded(s,path+'/FlangeX'+lab,(x+side*(dx-.004)/2,y,z+.010),(.005,dy,.022),mat)
        rounded(s,path+'/FlangeY'+lab,(x,y+side*(dy-.004)/2,z+.010),(dx,.005,.022),mat)

def bellows(x,face,z):
    back=2.07122;front=face+.00075
    profile=[(-.0038,0),(-.005,.21),(-.0033,.44),(-.0048,.73),(-.004,1),
             (.004,1),(.0048,.73),(.0033,.44),(.005,.21),(.0038,0)]
    return np.asarray([(x+dx,front+(back-front)*u,z+dz) for dz in (-1.179,1.179) for dx,u in profile],'f')

def build(stage,refs):
    s=stage;refs=Path(refs).resolve()
    # Stage metadata belongs to the session root, even with a metre kitchen sublayer.
    UsdGeom.SetStageMetersPerUnit(s,1.0);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    s.SetDefaultPrim(s.GetPrimAtPath('/World'))
    for path in ['/World/ColdStock0','/World/ColdStock1','/World/Towers/Shelf7_1']:
        s.GetPrimAtPath(path).SetActive(False)
    # Preserve the kitchen furnishings as static context.
    for p in list(s.Traverse()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() not in ('WaterValve','Chiller'):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.IsA(UsdPhysics.Joint) and p.GetParent().GetName() not in ('WaterValve','Chiller'):
            UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
    hinge(s)
    mats={'board':((.86,.83,.72),.49,0,1),'ink':((.027,.18,.23),.32,0,1),'milk':((.91,.90,.84),.12,0,1),
          'glass':((.64,.84,.78),.08,.12,.34),'pane':((.97,.99,.98),.025,0,.11),
          'rubber':((.064,.075,.071),.65,0,1),'steel':((.55,.60,.62),.27,.88,1),'liner':((.74,.80,.79),.30,.02,1),
          'pulp':((.32,.247,.16),.95,0,1),'linen':((.26,.39,.41),.94,0,1),'label':((.9,.9,.9),.46,0,1),
          'albumen':((.72,.69,.55),.13,0,.55),'yolk':((.85,.39,.042),.29,0,1),'water':((.68,.82,.89),.08,0,.56)}
    for i in range(6):
        mats['shell'+str(i)]=((.70+i*.026,.48+i*.031,.31+i*.029),.64,0,1)
    m={k:finish(s,k,*v) for k,v in mats.items()}
    # Thin wetting layer over glass. Milk optical depth controls scattering
    # continuously as the finite-volume film dilutes and its thickness changes.
    m['wet']=finish(s,'wet',(.94,.93,.86),.055,0.,1.)
    wet=UsdShade.Shader(s.GetPrimAtPath('/World/Finishes/wet/Surface'))
    wet.GetInput('ior').Set(1.333)
    transparency=UsdShade.Shader.Define(s,'/World/Finishes/wet/LocalOpacity')
    transparency.CreateIdAttr('UsdPrimvarReader_float')
    transparency.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayOpacity')
    wet.GetInput('opacity').ConnectToSource(transparency.ConnectableAPI(),'result')
    for name,ior,color,rough in [('glass',1.515,(.94,.986,.966),.028),('pane',1.510,(.998,.999,.998),.004),('water',1.333,(.993,.998,1.),.032)]:
        material=m[name];shader=UsdShade.Shader.Define(s,material.GetPath().AppendChild('Transmission'))
        shader.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
        shader.SetSourceAssetSubIdentifier('OmniGlass','mdl')
        for k,typ,val in [('glass_ior','Float',ior),('glass_color','Color3f',Gf.Vec3f(*color)),
                           ('frosting_roughness','Float',rough),('thin_walled','Bool',False)]:
            shader.CreateInput(k,getattr(Sdf.ValueTypeNames,typ)).Set(val)
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    for i in range(6):
        path='/World/Finishes/shell'+str(i);shader=UsdShade.Shader(s.GetPrimAtPath(path+'/Surface'))
        grain=UsdShade.Shader.Define(s,path+'/Cuticle');grain.CreateIdAttr('UsdUVTexture')
        grain.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(Path(__file__).with_name('shell_grain.png').resolve()))
        grain.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
        grain.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
        grain.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*mats['shell'+str(i)][0],1))
        uv=UsdShade.Shader.Define(s,path+'/Coordinates');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        grain.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        shader.GetInput('diffuseColor').ConnectToSource(grain.ConnectableAPI(),'rgb')
    sh=UsdShade.Shader(s.GetPrimAtPath('/World/Finishes/label/Surface'))
    tex=UsdShade.Shader.Define(s,'/World/Finishes/label/Print');tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(Path(__file__).with_name('carton.png').resolve()))
    uv=UsdShade.Shader.Define(s,'/World/Finishes/label/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    sh.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
    rigid(s,'Shelf');p=PATHS['Shelf']
    rounded(s,p+'/Glass',(0,0,0),(.548,.482,.009),m['glass'])
    for i,y in enumerate((-.239,.239)):rounded(s,p+'/Trim'+str(i),(0,y,0),(.549,.007,.010),m['steel'])
    for i,x in enumerate((1.273,1.833)):
        name='/World/Rail'+('Left','Right')[i]
        rounded(s,name+'/Seat',(x,2.357,.8625),(.044,.488,.015),m['steel'])
        rounded(s,name+'/Lip',(x+(-.015,.015)[i],2.357,.872),(.003,.489,.027),m['steel'])
    rigid(s,'Catch')
    # The narrow inlet reaches under the open bay. The rest of the pan
    # clears the adjacent closed cabinet and the latch-side gasket.
    lip=[(-.190,-.180),(.190,-.180),(.190,.346),(.091,.346),(.091,.180),(-.190,.180)]
    outline=[lip[0],lip[1],(.190,.180),*lip[2:]]
    count=len(outline);top=[(0,1,2,5,6),(2,3,4,5)]
    faces=[tuple(reversed(f)) for f in top]+[tuple(i+count for i in f) for f in top]
    faces+=[(i,(i+1)%count,(i+1)%count+count,i+count) for i in range(count)]
    mesh(s,'/World/Catch/Pan',[(x,y,z) for z in (-.006,0.) for x,y in outline],faces,m['steel'])
    proxy(s,'/World/Catch/PanCollision',(0,0,-.003),(.380,.360,.006))
    proxy(s,'/World/Catch/PanInletCollision',(.1405,.263,-.003),(.099,.166,.006))
    for i,((x0,y0),(x1,y1)) in enumerate(zip(lip,lip[1:]+lip[:1])):
        rounded(s,'/World/Catch/Flange'+str(i),((x0+x1)*.5,(y0+y1)*.5,.009),
                (max(.004,abs(x1-x0)),max(.004,abs(y1-y0)),.020),m['steel'],.0017)
    slide=UsdPhysics.PrismaticJoint.Define(s,'/World/Catch/Guide')
    slide.CreateAxisAttr('Y');slide.CreateBody1Rel().SetTargets([PATHS['Catch']])
    slide.CreateLocalPos0Attr().Set(Gf.Vec3f(*CATCH));slide.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
    slide.CreateLowerLimitAttr(-.86);slide.CreateUpperLimitAttr(.002)
    brake=UsdPhysics.DriveAPI.Apply(slide.GetPrim(),'linear');brake.CreateTypeAttr('force')
    brake.CreateTargetVelocityAttr(0.);brake.CreateStiffnessAttr(0.);brake.CreateDampingAttr(12.);brake.CreateMaxForceAttr(5.)

    tray(s,'/World/Temporary',STAGE,.504,.34,m['liner'])
    for k in ('Catch','Temporary'):
        xyz=CATCH if k=='Catch' else STAGE
        for i in [-1,1]:
            center=np.array([xyz[0]+i*.08,xyz[1],xyz[2]/2-.004])
            if k=='Catch':center-=CATCH
            rounded(s,f'/World/{k}/Stand'+('A' if i<0 else 'B'),center,(.020,.034,xyz[2]-.008),m['steel'])
    rounded(s,'/World/ClothStand/Top',tuple(CLOTH-[0,0,.005]),(.24,.31,.010),m['steel'])
    for i,x in enumerate((.658,1.198)):
        rounded(s,'/World/WashRack/Bar'+str(i),(x,.52,.956),(.019,.54,.018),m['steel'])
    for i,z in enumerate((.32,2.34)):
        plate='/World/HingeBracket'+str(i)
        # Bolt the fixed leaf to the side return behind the gasket. The
        # rotating arm passes beneath the leaf and turns about its pin.
        rounded(s,plate+'/Return',(1.885,2.102,z+.017),(.084,.013,.014),m['steel'])
        rounded(s,plate+'/Leaf',(1.910,2.060,z+.017),(.025,.093,.014),m['steel'])
        pin=UsdGeom.Cylinder.Define(s,plate+'/Pin');pin.CreateRadiusAttr(.0055);pin.CreateHeightAttr(.041)
        pin.AddTranslateOp().Set((1.902,2.023,z+.004));bind(pin.GetPrim(),m['steel'])
        UsdPhysics.CollisionAPI.Apply(pin.GetPrim());contact_skin(pin.GetPrim())
        rounded(s,'/World/Chiller/OffsetArm'+str(i),(.026,.003,z-1.334),(.057,.013,.014),m['steel'],.002,False)
    # Match the replacement frame and observation pane with five bearing
    # surfaces. The packet supplies the hinge, door actor and handle.
    s.GetPrimAtPath('/World/Chiller/Face').SetActive(False)
    s.GetPrimAtPath('/World/Chiller/FaceContact').SetActive(False)
    for label,c,d in [('Lower',(-.297,.016,-.851),(.603,.031,.717)),('Upper',(-.297,.016,.629),(.603,.031,1.161)),
                      ('StileL',(-.567,.016,-.224),(.062,.031,.54)),('StileR',(-.026,.016,-.224),(.062,.031,.54))]:
        rounded(s,'/World/Chiller/'+label,c,d,m['steel'],.004)
    rounded(s,'/World/Chiller/ObservationPane',(-.297,.016,-.224),(.483,.006,.54),m['pane'],.005)
    carton(s,'Leaker',m);carton(s,'Intact',m);carrier(s,refs,m)
    for name in ['MilkFilm','WaterFilm','Drops','CapturedMilk','Jet','EggMilk','Runoff']:
        g=UsdGeom.Mesh.Define(s,FILM_PATHS[name]);g.CreateDoubleSidedAttr(True);g.CreateSubdivisionSchemeAttr('none')
        bind(g.GetPrim(),m['wet' if name in ('WaterFilm','MilkFilm') else 'water' if name in ('Jet','Runoff') else 'milk'])
    for name,x in [('Left',1.2511),('Right',1.8540)]:
        rounded(s,'/World/ColdLiner/'+name,(x,2.360,.89),(.0018,.58,.791),m['liner'],.0006,False)
    rounded(s,'/World/ColdLiner/Back',(1.553,2.651,.89),(.602,.003,.791),m['liner'],.001,False)
    rounded(s,'/World/ColdLiner/Ceiling',(1.553,2.367,1.288),(.597,.535,.003),m['liner'],.001,False)
    led=UsdLux.RectLight.Define(s,'/World/ColdLiner/Strip')
    led.AddTranslateOp().Set((1.552,2.184,1.273));led.AddRotateXOp().Set(-18.)
    led.CreateWidthAttr(.52);led.CreateHeightAttr(.046);led.CreateIntensityAttr(8500)
    for suffix in ('Latch','Hinge'):
        key='Strike'+suffix;x,y,z=START[key]
        rounded(s,'/World/SealMount'+suffix+'/Retainer',(x,2.0721,z),(.012,.0017,2.361),m['steel'],.0007)
        section=bellows(x,y,z)
        count=len(section)//2
        faces=[tuple(reversed(range(count))),tuple(range(count,2*count))]
        faces.extend((i,(i+1)%count,(i+1)%count+count,i+count) for i in range(count))
        mesh(s,'/World/SealMount'+suffix+'/Bellows',section,faces,m['rubber'])
    for name in NAMES:
        p=s.GetPrimAtPath(PATHS[name])
        configure(p,'PhysxRigidBodyAPI','physxRigidBody',sleepThreshold=0.,enableCCD=True,solverPositionIterationCount=12,solverVelocityIterationCount=4)
        configure(p,'PhysxContactReportAPI','physxContactReport',threshold=0.)
        for ch in Usd.PrimRange(p):
            if ch.HasAPI(UsdPhysics.CollisionAPI):
                contact_skin(ch)
    phys=UsdPhysics.Scene.Define(s,'/World/OperationPhysics');phys.CreateGravityDirectionAttr((0,0,-1));phys.CreateGravityMagnitudeAttr(9.81)
    configure(phys.GetPrim(),'PhysxSceneAPI','physxScene',timeStepsPerSecond=round(1/STEP),enableGPUDynamics=False,enableCCD=True,broadphaseType='MBP')
