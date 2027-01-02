"""Kitchen assembly. Native body and hinge transforms are authored at reset only."""
import math, os
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom as Geom, UsdPhysics as P, UsdShade, UsdLux, Vt
from spec import *

def vec(v):
    return Gf.Vec3f(*map(float,v))

def material(stage,name,color,rough,metal=0):
    prefix=ROOT+'/Materials/'+name
    m=UsdShade.Material.Define(stage,prefix)
    sh=UsdShade.Shader.Define(stage,prefix+'/surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    for k,t,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,vec(color)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal)]:
        sh.CreateInput(k,t).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m

def bind(geom,m):
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(m)

def collide(g):
    P.CollisionAPI.Apply(g.GetPrim())
    if g.GetPrim().IsA(Geom.Mesh):
        P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('none')
    return g

def body(s,k,position,mass):
    x=Geom.Xform.Define(s,path(k));x.AddTranslateOp().Set(Gf.Vec3d(*position))
    P.RigidBodyAPI.Apply(x.GetPrim());P.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass)
    return x

def box(s,p,c,size,m=None,collision=True):
    g=Geom.Cube.Define(s,p)
    g.CreateSizeAttr(1);g.AddTranslateOp().Set(Gf.Vec3d(*c));g.AddScaleOp().Set(vec(size))
    if m:bind(g,m)
    else:g.MakeInvisible()
    if collision:collide(g)
    return g

def mesh(s,p,points,faces,m):
    g=Geom.Mesh.Define(s,p)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype='f')))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    if m:bind(g,m)
    return g

def revolve(s,p,center,profile,m,glazed=False):
    n=144 if glazed else 56
    points=[(center[0]+r*math.cos(i*2*math.pi/n),center[1]+r*math.sin(i*2*math.pi/n),center[2]+z) for r,z in profile for i in range(n)]
    faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(len(profile)-1) for i in range(n)]
    if glazed:faces.extend((tuple(reversed(range(n))),tuple(range((len(profile)-1)*n,len(profile)*n))))
    g=mesh(s,p,points,faces,m)
    if glazed:
        from appearance import uv
        rz=np.asarray(profile);d=np.diff(rz,axis=0);distance=np.linalg.norm(d,axis=1)
        d/=distance[:,None];axis=np.vstack((d[:1],d[:-1]+d[1:],d[-1:]))
        axis/=np.linalg.norm(axis,axis=1)[:,None]
        t=np.arange(n)*math.tau/n
        norm=np.stack((axis[:,1,None]*np.cos(t),axis[:,1,None]*np.sin(t),
                       np.broadcast_to(-axis[:,0,None],(len(profile),n))),axis=-1)
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(norm.reshape(-1,3).astype('f')));g.SetNormalsInterpolation('vertex')
        along=np.r_[0,np.cumsum(distance)]/distance.sum()
        st=[v for j in range(len(profile)-1) for i in range(n) for v in
            ((i/n,along[j]),((i+1)/n,along[j]),((i+1)/n,along[j+1]),(i/n,along[j+1]))]
        st.extend((i/n,0.) for i in reversed(range(n)));st.extend((i/n,1.) for i in range(n))
        uv(g,st,'faceVarying')
    return g

def moulded_tray(s,mat):
    from scipy.spatial import Delaunay
    # The six shell-contact depressions share the webs of a thermoformed insert.
    center=np.asarray(TRAY[:2]);half=np.array([.067,.094]);radius=.010
    xy=[];loops=[]
    for ix,iy,angle in [(1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)]:
        corner=center+np.array([ix,iy])*(half-radius)
        for t in np.linspace(math.radians(angle),math.radians(angle+90),8):
            xy.append(corner+radius*np.array([math.cos(t),math.sin(t)]))
    loops.append(list(range(len(xy))))
    for socket in SOCKETS:
        start=len(xy)
        for i in range(56):
            t=i*math.tau/56
            xy.append(np.asarray(socket[:2])+.027*np.array([math.cos(t),math.sin(t)]))
        loops.append(list(range(start,start+56)))
    xy=np.asarray(xy);tri=Delaunay(xy).simplices
    mid=xy[tri].mean(axis=1)
    holes=np.asarray(SOCKETS)[:,:2]
    keep=(np.linalg.norm(mid[:,None,:]-holes,axis=2)>.027*math.cos(math.pi/56)).all(axis=1)
    top=tri[keep].tolist();n=len(xy)
    faces=top+[[n+c,n+b,n+a] for a,b,c in top]
    for i,ring in enumerate(loops):
        for a,b in zip(ring,ring[1:]+ring[:1]):
            faces.append([b,a,n+a,n+b] if i==0 else [a,b,n+b,n+a])
    bottom=np.full(n,TRAY[2]+.0164);bottom[loops[0]]=TRAY[2]+.010
    pts=np.vstack((np.c_[xy,np.full(n,TRAY[2]+.018)],np.c_[xy,bottom]))
    collide(mesh(s,path('tray')+'/moulded_web',pts,faces,mat))

def joint(s,k,parent,child,p0,p1,axis,limits):
    j=P.RevoluteJoint.Define(s,ROOT+'/joints/'+k)
    j.CreateBody0Rel().SetTargets([path(parent)]);j.CreateBody1Rel().SetTargets([path(child)])
    j.CreateLocalPos0Attr(vec(p0));j.CreateLocalPos1Attr(vec(p1));j.CreateAxisAttr(axis)
    j.CreateLowerLimitAttr(limits[0]);j.CreateUpperLimitAttr(limits[1])
    return j

def resistance(j, inertia, drag, stiffness=0., bound=.35):
    # Native implicit hinge friction and finite inertia of the reinforced binding.
    # USD angular drives use degrees. The input coefficients are per radian.
    from pxr import PhysxSchema as X
    api=X.PhysxJointAPI.Apply(j.GetPrim())
    if hasattr(api,'CreateArmatureAttr'):
        api.CreateArmatureAttr(float(inertia))
    drive=P.DriveAPI.Apply(j.GetPrim(),'angular')
    drive.CreateDampingAttr(math.radians(drag))
    drive.CreateStiffnessAttr(math.radians(stiffness))
    drive.CreateMaxForceAttr(bound)

def packet_reference(s,k,refs,name,child):
    g=Geom.Xform.Define(s,path(k))
    g.GetPrim().GetReferences().AddReference(relative_asset(refs,name),'/Asset/'+child)
    g.ClearXformOpOrder()
    return g

def build(out,refs):
    s=Usd.Stage.CreateNew(str(Path(out).absolute()))
    s.GetRootLayer().subLayerPaths=[os.path.relpath(Path(refs,'runtime/scenes/kitchen_01/scene.usda').resolve(),Path(out).absolute().parent)]
    Geom.SetStageMetersPerUnit(s,1.0);Geom.SetStageUpAxis(s,Geom.Tokens.z)
    s.SetDefaultPrim(s.GetPrimAtPath('/World'))
    kitchen=s.GetDefaultPrim()
    # Keep the window, ceiling, working surface and refrigerator lighting.
    # Display-case and material-study lamps otherwise cast a strong blue wash on the eggs.
    for light in s.GetPrimAtPath('/World/lights').GetChildren():
        if light.GetName() not in ('sky','softbox','fill','kitchen','task','cold'):light.SetActive(False)
        elif light.GetName()=='cold':
            UsdLux.LightAPI(light).CreateColorAttr().Set(Gf.Vec3f(.96,.98,1.))
    # Empty the working shelf and dining surface. Preserve room, installed cabinetry,
    # native refrigerator, table and lighting. Park unused articulated fixtures at reset.
    retained={'room','physics','looks','lights','dining','cold_storage','fridge','freezer','range','dishwasher','over_range','microwave','oven','washer_door','case_over_fridge','over_fridge_left','over_fridge_right'}
    for prim in list(kitchen.GetChildren()):
        name=prim.GetName()
        if name not in retained and not name.startswith(('case_','corner_','spices_','sink_','right_','plates_','cups_','tea_','cans_','sauces_','utensils_')):
            prim.SetActive(False)
        elif prim.HasAPI(P.RigidBodyAPI) and name!='fridge':
            P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
            for child in prim.GetChildren():
                if child.IsA(P.Joint):child.SetActive(False)
    door=s.GetPrimAtPath('/World/fridge')
    a=math.radians(90+94)/2
    door.GetAttribute('xformOp:orient').Set(Gf.Quatf(math.cos(a),0,0,math.sin(a)))
    hinge=P.DriveAPI(s.GetPrimAtPath('/World/fridge/joint'),'angular')
    hinge.CreateStiffnessAttr(0);hinge.CreateDampingAttr(0)
    seal_material=UsdShade.MaterialBindingAPI(s.GetPrimAtPath('/World/fridge/panel_0850')).ComputeBoundMaterial()[0]
    for rail,dx in enumerate(GASKET_X):
        pts=[];faces=[]
        for j,z in enumerate(np.linspace(-.551,.551,19)):
            for h in range(16):
                a=math.tau*h/16
                pts.append((dx+.004*math.cos(a),GASKET_Y+.00050+.00075*math.sin(a),z))
                if j:
                    n=j*16+h;m=j*16+(h+1)%16;faces.append((n-16,m-16,m,n))
        faces.extend((tuple(reversed(range(16))),tuple(range(18*16,19*16))))
        mesh(s,'/World/fridge/gasket_rail'+str(rail),pts,faces,seal_material)
    Geom.Xform.Define(s,ROOT)
    mat={k:material(s,k,*v) for k,v in {
        'linen':((.40,.31,.19),.88),'webbing':((.085,.145,.105),.86),
        'socket':((.60,.65,.58),.39),'glaze':((.10,.29,.27),.22),
        'oak':((.36,.19,.08),.54),'eggshell':((.69,.46,.27),.62),
        'fruit':((.55,.035,.012),.27),'crust':((.38,.16,.041),.75)}.items()}
    from appearance import photograph_materials,produce,texmat,wood_panel
    texdir=Path(out).absolute().parent/'surface_textures'
    texdir.mkdir(exist_ok=True)
    photograph_materials(s,mat,texdir)
    texmat(s,mat['linen'],Path(refs,'runtime/materials/kitchen_01/texture/tote_cotton.png').resolve())
    texmat(s,mat['oak'],Path(refs,'runtime/materials/kitchen_01/texture/warm_oak_albedo.png').resolve(),Path(refs,'runtime/materials/kitchen_01/texture/dining_grain.png').resolve())
    from textile import floor_leaf,surface
    for key,sign in [('base',-1),('base_leaf',1)]:
        body(s,key,BASE,MASS[key])
        box(s,path(key)+'/sole_contact',(0,sign*DY/2,0),(DX*2,DY,.006))
        floor_leaf(s,key,sign,mat['linen'])
    spine=joint(s,'floor_fold','base','base_leaf',(0,0,SPINE),(0,0,SPINE),'X',(-1,SPINE_STOP))
    resistance(spine,.00024,.046)
    for side,direction in [('front',-1),('back',1),('left',-1),('right',1)]:
        axis='X' if side in ('front','back') else 'Y'
        x=0 if axis=='X' else direction*DX
        # The centre tapes are sewn to the front floor leaf. Their 9 mm wide
        # contact strips clear the mating floor hinge throughout its rotation.
        y=direction*DY if axis=='X' else -.009
        for level in range(2):
            key=side+str(level);parent=side+'0' if level else 'base_leaf' if side=='back' else 'base'
            pos=(BASE[0]+x,BASE[1]+y,BASE[2]+.003+BAND*(level+.5))
            body(s,key,pos,.0095 if axis=='X' else .013)
            if axis=='X':
                box(s,path(key)+'/rolled_hem',(0,0,BAND*.5-.002),(2*DX,.0035,.004))
                for seam,xx in enumerate((-.6*DX,.6*DX)):
                    box(s,path(key)+'/sewn_tape'+str(seam),(xx,0,-.002),(.012,.0028,BAND-.004))
            else:box(s,path(key)+'/sewn_panel',(0,0,0),(.002,.009,BAND))

            # The upper seam is lightly stayed. Both 49 mm sections lay down as
            # a leaf, with a compliant bend between them instead of a scissor trap.
            stop=WALL_STOP if axis=='X' else SIDE_STOP
            sign=direction if axis=='X' else -direction
            limits=(-.9,.9) if level else tuple(sorted((-7*sign,sign*stop)))
            j=joint(s,key,parent,key,(0,0,BAND/2) if level else (x,y,.003),(0,0,-BAND/2),axis,limits)
            if level:resistance(j,.00004,.004,.4)
            else:resistance(j,.00014,.024 if axis=='X' else .012)
    # The load-bearing tree retains exact hinge kinematics. The two returning
    # straps attach to the rim through finite-compliance D6 seam joints.
    P.ArticulationRootAPI.Apply(s.GetPrimAtPath(path('base')))
    handles(s,mat['webbing'])
    surface(s)
    from textile import Binding
    Binding(s)
    from gusset import draw
    draw(s)
    for k in EGGS:
        g=packet_reference(s,k,refs,'market_egg0','MarketEgg0')
        g.AddTranslateOp().Set(Gf.Vec3d(*START[k]))
        produce(s,k,EGGS.index(k),mat)
    for i,k in enumerate(TOMATOES):
        g=packet_reference(s,k,refs,'vine_tomato0','VineTomato0')
        g.AddTranslateOp().Set(Gf.Vec3d(*START[k]))
        produce(s,k,i,mat)
    g=packet_reference(s,'loaf',refs,'seed_loaf','SeedLoaf');g.AddTranslateOp().Set(Gf.Vec3d(*START['loaf']))
    P.MassAPI.Apply(g.GetPrim()).CreateMassAttr(MASS['loaf'])
    crust=s.GetPrimAtPath(path('loaf')+'/crust')
    P.CollisionAPI(crust).CreateCollisionEnabledAttr(False)
    bind(Geom.Mesh(crust),mat['loaf'])
    from appearance import refine_loaf,score_depth
    v=np.asarray(Geom.Mesh(crust).GetPointsAttr().Get()).copy()
    refine_loaf(Geom.Mesh(crust),v.copy())
    for seed in g.GetPrim().GetChildren():
        if seed.GetName().startswith('sesame'):
            attr=seed.GetAttribute('xformOp:translate');p=np.array(attr.Get())
            p[2]-=float(score_depth(*p))
            attr.Set(Gf.Vec3d(*p))
    from appearance import seed_surface
    seed_surface(s,g)
    body(s,'loaf_top',START['loaf_top'],MASS['loaf_top'])
    # The original crust has a complete 24-vertex ring exactly at z=46 mm.
    # Both constrained crumb volumes use that actual interface.
    rings=v.reshape(-1,24,3)
    for key,section,z0 in [('loaf',rings[:5],0.),('loaf_top',rings[4:],.046)]:
        pts=section.reshape(-1,3)-[0,0,z0]
        num=len(section)
        faces=[tuple(range(23,-1,-1)),tuple(range((num-1)*24,num*24))]
        faces.extend((j*24+i,j*24+(i+1)%24,(j+1)*24+(i+1)%24,(j+1)*24+i) for j in range(num-1) for i in range(24))
        inner=mesh(s,path(key)+'/crumb',pts,faces,None)
        inner.MakeInvisible();collide(inner);P.MeshCollisionAPI(inner.GetPrim()).CreateApproximationAttr('convexHull')
    j=P.PrismaticJoint.Define(s,ROOT+'/joints/crumb')
    j.CreateAxisAttr('Z');j.CreateBody0Rel().SetTargets([path('loaf')]);j.CreateBody1Rel().SetTargets([path('loaf_top')])
    j.CreateLocalPos0Attr(vec((0,0,.046)));j.CreateLowerLimitAttr(-.030);j.CreateUpperLimitAttr(.001)
    d=P.DriveAPI.Apply(j.GetPrim(),'linear');d.CreateStiffnessAttr(780);d.CreateDampingAttr(5);d.CreateMaxForceAttr(32)
    for i,c in enumerate(SOCKETS):
        collide(revolve(s,path('socket%d'%i)+'/cup',c,[(.001,0),(.024,0),(.027,.018),(.026,.019),(.022,.015),(.014,.006),(.002,.003)],mat['socket']))
    b=packet_reference(s,'bowl',refs,'produce_bowl','ProduceBowl')
    crock=Geom.Gprim(s.GetPrimAtPath(path('bowl')+'/crock')).GetDisplayColorAttr().Get()[0]
    lip_colour=Geom.Gprim(s.GetPrimAtPath(path('bowl')+'/rim00')).GetDisplayColorAttr().Get()[0]
    for p in list(b.GetPrim().GetChildren()):p.SetActive(False)
    b.AddTranslateOp().Set(Gf.Vec3d(*BOWL))
    P.RigidBodyAPI(b.GetPrim()).CreateKinematicEnabledAttr(False)
    bowl_profile=[(.001,.0033),(.052,.0033),(.055,.0029),
        (.056,.0005),(.057,.0001),(.060,.0001),(.061,.001),(.062,.0039),
        (.070,.0055),(.084,.012),(.101,.026),(.118,.042),(.121,.044),(.122,.047),
        (.121,.0484),(.119,.049),(.117,.0488),(.115,.048),(.099,.032),(.079,.016),
        (.070,.0105),(.061,.008),(.001,.008)]
    from appearance import glaze
    glaze(s,mat['glaze'],crock,lip_colour,bowl_profile,texdir)
    revolve(s,path('bowl')+'/stoneware',(0,0,0),bowl_profile,mat['glaze'],glazed=True)
    base=Geom.Cylinder.Define(s,path('bowl')+'/foot')
    base.CreateHeightAttr(.0079);base.CreateRadiusAttr(.061);base.AddTranslateOp().Set(Gf.Vec3d(0,0,.00405));base.MakeInvisible();collide(base)
    for i in range(24):
        a,beta=i*math.tau/24,(i+1)*math.tau/24
        pts=[(r*math.cos(t),r*math.sin(t),z) for r,z in [(.06,.004),(.121,.043),(.12,.048),(.06,.008)] for t in (a,beta)]
        proxy=mesh(s,path('bowl')+'/wall%d'%i,pts,[(0,2,4,6),(1,7,5,3),(0,1,3,2),(2,3,5,4),(4,5,7,6),(6,7,1,0)],None)
        proxy.MakeInvisible();collide(proxy);P.MeshCollisionAPI(proxy.GetPrim()).CreateApproximationAttr('convexHull')
    moulded_tray(s,mat['socket'])
    for k,c,size in [('bread_bin',BIN,(.267,.157,.115)),('bag_slot',SLOT,(.345,.243,.061))]:
        w,l,h=size
        for name,offset,dim in [('floor',(0,0,.006),(w,l,.012)),('back',(0,l/2,h/2),(w,.009,h)),('left',(-w/2,0,h/2),(.009,l,h)),('right',(w/2,0,h/2),(.009,l,h))]:
            wood_panel(s,path(k)+'/'+name,np.array(c)+offset,dim,mat['oak'])
        lip=.024 if k=='bread_bin' else .014
        wood_panel(s,path(k)+'/fingerlip',np.array(c)+(0,-l/2,lip/2),(w,.009,lip),mat['oak'])
    # Local softbox simulates an under-cabinet lamp. Native room lighting remains.
    for name,power,position in [('worklight',350,(.8,-2.45,2.35)),('shelflight',15,(-1.53,-2.18,1.16))]:
        l=UsdLux.SphereLight.Define(s,ROOT+'/'+name);l.CreateIntensityAttr(power);l.CreateRadiusAttr(.10 if name=='worklight' else .025)
        l.AddTranslateOp().Set(Gf.Vec3d(*position))
    s.GetRootLayer().Save()
    return s

def handles(s,mat):
    for side,y in [('front',-DY),('back',DY)]:
        curve=[(-.085,0),(-.079,.035),(-.059,.072),(-.028,.093),(.027,.096),(.055,.077),(.075,.045),(.084,0)]
        tab=math.copysign(TAB,y)
        origin=np.array(BASE)+[0,y+tab,2*BAND+.003-INSET]
        # Two short stitched tabs bridge the stand-off to the return pivot.
        for index,x in enumerate((curve[0][0],curve[-1][0])):
            box(s,path(side+'1')+'/tab%d'%index,(x,tab*.5,BAND/2-.005),(.012,abs(tab),.009),mat,False)
        prev=side+'1';pin0=np.array([curve[0][0],tab,BAND/2-INSET]);mid=None
        for i,((x0,z0),(x1,z1)) in enumerate(zip(curve,curve[1:])):
            a=origin+[x0,0,z0];b=origin+[x1,0,z1];mid=(a+b)/2
            k=side+'_strap'+str(i);body(s,k,mid,.008 if i==3 else .0035)
            # Broad face lies flat against the outer canvas on the return fold.
            tangent=(b-a)/np.linalg.norm(b-a)
            normal=np.array([tangent[2],0,-tangent[0]])*.006
            half=np.array([0,.0013,0])
            pts=[p-mid+u*half+v*normal for p in (a,b) for u,v in [(-1,-1),(1,-1),(1,1),(-1,1)]]
            shape=mesh(s,path(k)+'/woven',pts,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)
            shape.MakeInvisible();collide(shape);P.MeshCollisionAPI(shape.GetPrim()).CreateApproximationAttr('convexHull')
            if i==0:
                # Turn the loop around the line between its two sewing tabs.
                j=joint(s,k,prev,k,pin0,a-mid,'X',(-6,LOOP_STOP) if y<0 else (-LOOP_STOP,6))
                resistance(j,.00009,.010)
            else:
                j=joint(s,k,prev,k,pin0,a-mid,'Y',(-70,70))
                resistance(j,.000004,.00065,.024,.016)
            prev=k;pin0=b-mid
        # The returning webbing is sewn to the rim with finite tensile and shear
        # compliance. A rigid second hinge overconstrains the loop during folding.
        tie=P.Joint.Define(s,ROOT+'/joints/'+side+'_end')
        tie.CreateBody0Rel().SetTargets([path(prev)]);tie.CreateBody1Rel().SetTargets([path(side+'1')])
        tie.CreateLocalPos0Attr(vec(pin0));tie.CreateLocalPos1Attr(vec((curve[-1][0],tab,BAND/2-INSET)))
        for axis in ('transX','transY','transZ'):
            seam=P.DriveAPI.Apply(tie.GetPrim(),axis)
            seam.CreateStiffnessAttr(1050.);seam.CreateDampingAttr(2.7);seam.CreateMaxForceAttr(9.)
        tie.CreateExcludeFromArticulationAttr(True)
