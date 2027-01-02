"""Stage in metres, with the camera looking into the original kitchen refrigerator."""
from pathlib import Path
from math import sin,cos,pi
import numpy as np
from pxr import Usd,UsdGeom as U,UsdPhysics as P,UsdShade as S,UsdLux,Gf,Sdf,Vt

TOP=.965
SHELF=1.067
XS=(-.157,.157)
PAN_Y=-.17
PANS=[(x,PAN_Y,TOP+.023) for x in XS]
BOX_HEIGHT=(.044,.049)
BOXSTART=[(x, .003,TOP+.0002) for x in XS]
MASS={'BoxA':.027,'BoxB':.043}
NAMES=tuple(MASS)
ROOM=20.5
def path(k):return '/World/'+k

def material(stage,name,color,rough=.38,metal=0.,opacity=1.):
    m=S.Material.Define(stage,'/Finishes/'+name)
    sh=S.Shader.Define(stage,str(m.GetPath())+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    for key,typ,val in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal),('opacity',Sdf.ValueTypeNames.Float,opacity)]:
        sh.CreateInput(key,typ).Set(val)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m

def box(s,p,xyz,size,m=None,collision=False,hidden=False):
    g=U.Cube.Define(s,p);g.CreateSizeAttr(1.0)
    g.AddTranslateOp().Set(Gf.Vec3d(*xyz));g.AddScaleOp().Set(Gf.Vec3f(*size))
    if m:S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    if collision:P.CollisionAPI.Apply(g.GetPrim())
    if hidden:g.CreateVisibilityAttr('invisible')
    return g

def mesh(s,p,points,faces,m=None):
    g=U.Mesh.Define(s,p)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,'f')))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr(np.concatenate(faces).tolist())
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    if m:S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    return g

def solid_properties(points,faces,density):
    """Integrate the enclosed solid as signed tetrahedra about its local origin."""
    triangles=points[faces]
    volumes=np.einsum('ni,ni->n',triangles[:,0],np.cross(triangles[:,1],triangles[:,2]))/6
    volume_sum=volumes.sum()
    if abs(volume_sum)<1e-12:raise ValueError('Degenerate solid volume')
    sums=triangles.sum(axis=1)
    centre=volumes@sums/(4*volume_sum)
    second=sums.T@(volumes[:,None]*sums)
    for j in range(3):
        vertex=triangles[:,j]
        second+=vertex.T@(volumes[:,None]*vertex)
    central=second/(20*volume_sum)-np.outer(centre,centre)
    mass=density*abs(volume_sum)
    return mass,centre,mass*(np.eye(3)*np.trace(central)-central)

def ring(w,d,r,z):
    coords=[]
    for j,(ox,oy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for t in np.linspace(j*pi/2,(j+1)*pi/2,8):
            coords.append((ox*(w/2-r)+r*cos(t),oy*(d/2-r)+r*sin(t),z))
    return coords
def shell(s,p,rings,m):
    points=sum(rings,[]);n=len(rings[0])
    faces=[list(reversed(range(n)))]
    for j in range(len(rings)-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            faces.append([a,b,b+n,a+n])
    faces.append(list(range(len(points)-n,len(points))))
    return mesh(s,p,points,faces,m)
def slab(s,p,w,d,h,m,r=.009):
    bevel=min(.0007,.23*h);inset=min(.001,2*bevel)
    return shell(s,p,[ring(w-inset,d-inset,r,0),ring(w,d,r,bevel),ring(w,d,r,h-bevel),ring(w-inset,d-inset,r,h)],m)
def root(s,k,xyz,mass=None):
    r=U.Xform.Define(s,path(k));r.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if mass is not None:
        P.RigidBodyAPI.Apply(r.GetPrim());ma=P.MassAPI.Apply(r.GetPrim());ma.CreateMassAttr(mass)
        ma.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0))
    return str(r.GetPath())
def tub(s,p,w,d,h,m):
    rings=[ring(w-.006,d-.006,.009,0),ring(w-.004,d-.004,.010,.002),ring(w,d,.012,h-.001),
           ring(w,d,.012,h),ring(w-.003,d-.003,.011,h),ring(w-.007,d-.007,.008,.002)]
    shell(s,p+'/Moulding',rings,m)
    box(s,p+'/Floor',(0,0,.001),(w-.004,d-.004,.002),collision=True,hidden=True)
    wall_h=h-.002
    for i in (-1,1):
        box(s,p+('/Right' if i>0 else '/Left'),(i*(w/2-.0016),0,.002+wall_h/2),(.002,d-.012,wall_h),collision=True,hidden=True)
        box(s,p+('/Back' if i>0 else '/Front'),(0,i*(d/2-.0016),.002+wall_h/2),(w-.012,.002,wall_h),collision=True,hidden=True)

def build(file,refs):
    s=Usd.Stage.CreateNew(str(file));U.SetStageUpAxis(s,U.Tokens.z);U.SetStageMetersPerUnit(s,1)
    world=U.Xform.Define(s,'/World');s.SetDefaultPrim(world.GetPrim())
    room=U.Xform.Define(s,'/Kitchen')
    room.GetPrim().GetReferences().AddReference(str((refs/'runtime/scenes/kitchen_04/scene.usda').resolve()),'/World')
    room.AddTranslateOp().Set((-2.72,-1.30,0));room.AddRotateZOp().Set(90)
    # Use the cabinet in its open inspection position. Keep its actual shelf collider.
    door=s.GetPrimAtPath('/Kitchen/ColdDoor')
    door.GetAttribute('xformOp:orient').Set(Gf.Quatf(cos(52*pi/180),Gf.Vec3f(0,0,sin(52*pi/180))))
    for p in list(s.Traverse()):
        if p.GetPath().HasPrefix('/Kitchen'):
            if p.IsA(P.Joint):p.SetActive(False)
            elif p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    # Existing bottles share the forward shelf bay. Stage those same bottles
    # farther back on that shelf to provide a clear 172 mm package footprint.
    for k in ('Cooler0','Cooler1','Cooler2'):
        tr=s.GetPrimAtPath('/Kitchen/'+k).GetAttribute('xformOp:translate')
        tr.Set(tr.Get()+Gf.Vec3d(.215,0,0))
    P.Scene.Define(s,'/World/Gravity').CreateGravityMagnitudeAttr(9.81)
    finishes={k:material(s,k,*v) for k,v in {
       'Steel':((.53,.57,.59),.29,.81),'Resin':((.58,.67,.62),.36,0),
       'Box':((.77,.81,.73),.27,0),'Mat':((.41,.09,.057),.65,0),
       'Black':((.019,.026,.024),.37,0),'Film':((.78,.86,.85),.19,.02,.24),
       'Paper':((.92,.91,.82),.68,0)}.items()}
    # Clear inspection membrane bounded by a moulded 2–3 mm rim.
    # The universal preview surface also remains valid for offline USD.
    film=finishes['Film']
    optics=S.Shader.Define(s,str(film.GetPath())+'/Transmission')
    module=Path(__file__).with_name('clear_polymer.mdl').resolve(strict=True)
    optics.SetSourceAsset(Sdf.AssetPath(str(module)),'mdl')
    optics.SetSourceAssetSubIdentifier('clear_polymer','mdl')
    optics.CreateInput('refractive_index',Sdf.ValueTypeNames.Float).Set(1.49)
    optics.CreateOutput('out',Sdf.ValueTypeNames.Token)
    film.CreateSurfaceOutput('mdl').ConnectToSource(optics.ConnectableAPI(),'out')
    steel=finishes['Steel'];resin=finishes['Resin']
    p=root(s,'PrepCart',(0,-.03,TOP-.022))
    slab(s,p+'/Top',.735,.64,.022,steel)
    box(s,p+'/Support',(0,0,.011),(.732,.637,.022),collision=True,hidden=True)
    for i in (-1,1):
        for j in (-1,1):
            box(s,p+'/Leg%d%d'%(i+1,j+1),(i*.334,j*.281,-.475),(.029,.029,.95),steel)
    p=root(s,'Balance',(0,PAN_Y,TOP))
    slab(s,p+'/CommonHousing',.464,.144,.018,finishes['Black'])
    for j,L in enumerate('AB'):
        x=XS[j];p=root(s,'Scale'+L,(x,PAN_Y,TOP))
        box(s,p+'/LoadCell',(0,0,.0205),(.076,.044,.005),steel)
        p=root(s,'Pan'+L,PANS[j])
        slab(s,p+'/WeighingPan',.14,.105,.003,steel)
        box(s,p+'/Cell',(0,0,.0015),(.14,.105,.003),collision=True,hidden=True)
        p=root(s,'Box'+L,BOXSTART[j],MASS['Box'+L])
        tub(s,p,.112+j*.011,.084+j*.006,BOX_HEIGHT[j],finishes['Box'])
    light=UsdLux.RectLight.Define(s,'/World/TaskLight');light.CreateIntensityAttr(3800);light.CreateWidthAttr(.64);light.CreateHeightAttr(.4)
    light.AddTranslateOp().Set((-.19,-.2,1.98))
    s.GetRootLayer().Save()
    return s,finishes
