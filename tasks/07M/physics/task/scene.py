"""Compose only at reset. Geometry is authored in local metres."""
import numpy as np
import math,os
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf,Sdf,Vt,UsdLux
from .spec import *
from .surfaces import surface_basis,water_volume,floor_height
N=128
def material(s,key,rgb,metal,rough,opacity=1.):
    m=S.Material.Define(s,'/World/Finish/'+key)
    a=S.Shader.Define(s,m.GetPath().AppendChild('Surface'))
    a.CreateIdAttr('UsdPreviewSurface')
    for name,val in dict(diffuseColor=rgb,metallic=metal,roughness=rough,opacity=opacity,
                         emissiveColor=(0.,0.,0.),ior=1.333 if opacity<1 else 1.49,
                         clearcoat=.22 if metal<.9 else .04,clearcoatRoughness=.095).items():
        a.CreateInput(name,Sdf.ValueTypeNames.Color3f if type(val)==tuple else Sdf.ValueTypeNames.Float).Set(val)
    m.CreateSurfaceOutput().ConnectToSource(a.ConnectableAPI(),'surface')
def bind(s,obj,key):
    S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(S.Material.Get(s,'/World/Finish/'+key))
def pt(v):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f').reshape(-1,3))
def mesh(s,path,v,f,key,norm=None):
    g=G.Mesh.Define(s,path)
    v=np.asarray(v).reshape(-1,3);f=np.asarray(f,dtype='i')
    g.CreatePointsAttr(pt(v));g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),f.shape[1],'i')))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.flatten()))
    g.CreateSubdivisionSchemeAttr('none')
    if norm is not None:
        g.CreateNormalsAttr(pt(norm));g.SetNormalsInterpolation('vertex')
    g.CreateExtentAttr(pt([v.min(0),v.max(0)]))
    if key:bind(s,g,key)
    return g
def grid(s,path,v,key,closed=False,grain=0):
    v=np.asarray(v)
    i=np.arange(v.shape[0]*v.shape[1]).reshape(v.shape[:2])
    a=np.roll(i,-1,axis=1)
    f=np.stack((i,a,np.roll(a,-1,0),np.roll(i,-1,0)),axis=-1)
    t=np.roll(v,-1,1)-np.roll(v,1,1)
    b=np.roll(v,-1,0)-np.roll(v,1,0)
    if not closed:
        f=f[:-1]
        b[0]=v[1]-v[0];b[-1]=v[-1]-v[-2]
    n=np.cross(t,b);n/=np.maximum(1e-16,np.linalg.norm(n,axis=2,keepdims=True))
    if grain:
        n+=np.random.default_rng(7026).normal(0,grain,n.shape)
        n/=np.linalg.norm(n,axis=2,keepdims=True)
    return mesh(s,path,v,f.reshape(-1,4),key,n)
def lathe(s,path,profile,key,center=(0,0,0),n=N,closed=False,grain=0):
    a=np.arange(n)*2*np.pi/n
    r,z=np.array(profile).T[:,:,None]
    vs=np.stack((r*np.cos(a),r*np.sin(a),z+0*a),axis=-1)
    return grid(s,path,vs+center,key,closed,grain)
def ring(s,path,r,t,z,key,center=(0,0,0)):
    a=np.arange(12)*np.pi/6
    return lathe(s,path,list(zip(r+t*np.cos(a),z+t*np.sin(a))),key,center,closed=True)
def sweep(s,path,sections,key,x0=0,expo=.68):
    a=np.arange(40)*np.pi/20
    power=lambda v:np.sign(v)*abs(v)**expo
    v=np.array([np.stack((x0+width*power(np.cos(a)),np.full_like(a,-y),z+thick*power(np.sin(a))),-1)
                for y,z,width,thick in sections])
    # cross(tangent along section, tangent down stem) points out
    return grid(s,path,v,key)
def rounded(s,path,center,size,key,bevel=.001):
    x,y,z=center;w,d,h=np.array(size)/2
    b=min(bevel,h*.97)
    rings=[]
    for u in np.linspace(0,np.pi,10):
        r=bevel-b+b*np.sin(u)
        pts=[]
        for j,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
            for a in np.linspace(j*np.pi/2,(j+1)*np.pi/2,6):
                pts.append([x+sx*(w-bevel)+max(r,.00001)*np.cos(a),y+sy*(d-bevel)+max(r,.00001)*np.sin(a),z-(h-b)*np.sign(np.cos(u))-b*np.cos(u)])
        rings.append(pts)
    v=np.array(rings)
    for j in (0,-1):
        p=v[j].copy()
        p[:,:2]=[x,y]+.998*(p[:,:2]-[x,y])
        rings.insert(0,p) if j==0 else rings.append(p)
    # nearly coincident centre ring retains outward normals on the planar ends
    for j in (0,-1):
        p=np.array(rings[j]);p[:,:2]=[x,y]+.00001*(p[:,:2]-[x,y])
        rings.insert(0,p) if j==0 else rings.append(p)
    return grid(s,path,rings,key)
def invisible(g):
    g.CreateVisibilityAttr('invisible')
    P.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True)
def box(s,path,c,size,theta=0):
    g=G.Cube.Define(s,path);g.CreateSizeAttr(1)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float,c)))
    if theta:g.AddRotateZOp().Set(math.degrees(theta))
    g.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));invisible(g)
def indicator(s,j):
    path='/World/Indicator'+str(j)
    prim=s.GetPrimAtPath(path)
    G.Imageable(prim).MakeVisible()
    prim.GetChild('Signal').SetActive(False)
    x=AX[j]+(.109 if j==0 else -.109)
    y=.539
    from shapely import constrained_delaunay_triangles
    from shapely.geometry import LineString,box as polygon_box
    from shapely.ops import unary_union
    apertures=[]
    rounded(s,path+'/Frame',(x,y,.9379),(.123,.049,.0017),'Smoke',.0032)

    def lens(name,offset,lines):
        key=name+str(j)
        # At this opal concentration direct through-transmission is negligible.
        # Use the diffuse exit face with effective radiance from the light guide.
        material(s,key,(.036,.037,.038),.015,.34)
        s.GetAttributeAtPath('/World/Finish/'+key+'/Surface.inputs:ior').Set(1.49)
        vertices=[]; faces=[]
        # Each diffuser is a single mesh of shallow, rounded light pipes.
        for line in lines:
            xy=np.asarray(line,dtype=float)*.001
            xy[:,0]=x-offset-xy[:,0]
            xy[:,1]=y-xy[:,1]
            apertures.append(LineString(xy).buffer(.00179,quad_segs=5))
            tangent=np.gradient(xy,axis=0)
            tangent/=np.linalg.norm(tangent,axis=1)[:,None]
            perp=tangent[:,::-1]*[-1,1]
            angle=np.arange(10)*2*pi/10
            pipe=np.empty((len(xy),10,3))
            pipe[:,:,:2]=xy[:,None,:]+.00165*np.cos(angle)[None,:,None]*perp[:,None,:]
            pipe[:,:,2]=.94045+.00035*np.sin(angle)
            idx=np.arange(pipe.size//3).reshape(pipe.shape[:2])+len(vertices)
            nxt=np.roll(idx,-1,axis=1)
            faces.extend(np.stack((idx[:-1],nxt[:-1],nxt[1:],idx[1:]),axis=-1).reshape(-1,4))
            vertices.extend(pipe.reshape(-1,3))
        g=mesh(s,path+'/'+name,vertices,faces,key)
        g.CreateDoubleSidedAttr(True)
        # Real upward-facing backlight in a screened recess. The permanently
        # machined slots determine its silhouette at every electrical setting.
        emitter=UsdLux.RectLight.Define(s,path+'/Source'+name)
        emitter.AddTranslateOp().Set((x-offset,y,.93905))
        emitter.AddRotateXOp().Set(180.)
        emitter.CreateWidthAttr(.037);emitter.CreateHeightAttr(.034)
        emitter.CreateIntensityAttr(0.);emitter.CreateNormalizeAttr(False)
        emitter.CreateColorAttr({'Pan':(1.,.29,.09),'Align':(1.,.60,.17),'Load':(.19,.87,.56)}[name])
        emitter.GetPrim().CreateAttribute('visibleInPrimaryRay',Sdf.ValueTypeNames.Bool).Set(True)

    # Screen-right and screen-up axes as seen from the front of the appliance.
    lens('Pan',-.039,[[(-16,3),(-12,-5),(-9,-7),(3,-7),(6,-5),(10,3),(16,7)],
                       [(-16,3),(10,3)], [(-8,-12),(8,12)]])
    a=np.linspace(0,2*pi,45)
    # Broken coil footprint and a smaller, displaced solid outline. Leave
    # open gaps between the four sectors so the two centres can be read.
    target=[]
    for quadrant in range(4):
        arc=np.deg2rad(quadrant*90+np.linspace(10,80,13))
        target.append(np.c_[10.2*np.cos(arc)-3.5,10.2*np.sin(arc)-1.5].tolist())
    target.append(np.c_[5.7*np.cos(a)+6,5.7*np.sin(a)+3].tolist())
    lens('Align',0,target)
    wave=np.linspace(-9,9,18)
    lens('Load',.039,[np.c_[c+2*np.sin(wave*.30),wave].tolist() for c in (-7,0,7)])
    cap=polygon_box(x-.0595,y-.0225,x+.0595,y+.0225).difference(unary_union(apertures))
    triangles=constrained_delaunay_triangles(cap)
    vertices=[]
    for tri in triangles.geoms:
        vertices.extend((px,py,.9402) for px,py in list(tri.exterior.coords)[:3])
    g=mesh(s,path+'/Status',vertices,np.arange(len(vertices)).reshape(-1,3),'Smoke')
    g.CreateDoubleSidedAttr(True)

def vessel(s,k):
    path=PATHS[k];body=s.GetPrimAtPath(path)
    for ch in body.GetChildren():ch.SetActive(False)
    body.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,START[k])))
    a=P.MassAPI.Apply(body)
    a.CreateMassAttr().Set(MASS[k]);a.CreateCenterOfMassAttr().Set(Gf.Vec3f(*COM[k]))
    a.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*I[k]));a.CreatePrincipalAxesAttr().Set(Gf.Quatf(1))
    path+='/'
    r,b,h,m,L,z=DATA[k]
    w=[.100,.109,.095][V.index(k)]
    # Swaged heel, machined sole and continuous hollow presswork.
    sole='Cu' if k==V[0] else 'Ferrite'
    outer=['Copper','Ocean','Inox'][V.index(k)]
    # Recessed centre, turned seating land and rolled transition to sidewall.
    land=[(.000001,.00032),(.032,.00032),(.033,.00052),(.034,.00032)]
    for d in (.046,.061,b-.012):
        land.extend([(d,.00032),(d+.00043,.00058),(d+.00086,.00032)])
    land.extend([(b-.008,.00032),(b-.007,0),(b-.002,0),(b-.001,.00007),
                 (b,.0011),(b,.00255),(b-.00035,.00275),(b,.003)])
    lathe(s,path+'Sole',land,sole,grain=.006)
    lathe(s,path+'Heel',[(b,.003),(b+.00042,.00328),(b+.00064,.0038),
                          (b+.00064,.0046),(b+.00045,.00495),(b+.00035,.005)],'Chrome',grain=.003)
    lathe(s,path+'Shell',[(b+.00035,.005),(b+.00062,.0052),(b+.001,.006),(b+.001,.018),
         (w-.003,h-.016),(w-.002,h-.009),(w-.0002,h-.004),(w,h-.003)],outer,grain=.004)
    lathe(s,path+'Lip',[(w,h-.003),(w+.0004,h-.002),(w,h-.00065),(w-.001,h),(w-.002,h),
         (w-.0032,h-.0006),(w-.0038,h-.0017),(w-.004,h-.003)],'Chrome')
    lathe(s,path+'Bowl',[(w-.004,h-.003),(w-.005,h-.008),(w-.006,h-.015),(r,.032),(r,.006)],'Satin',grain=.004)
    # Shallow turning marks on the wet interior catch and refract the strip light.
    radius=np.linspace(r,.000001,92)
    phase=V.index(k)*.72
    machining=.000011*np.sin(radius*2500+phase+.3*np.sin(radius*108))
    lathe(s,path+'Floor',list(zip(radius,floor_height(radius,r)+machining)),'TurnedSteel',grain=.003)
    # Thin annular seating land follows the actual turned footprint.
    g=G.Cylinder.Define(s,path+'ContactDisk')
    g.CreateRadiusAttr(b-.001);g.CreateHeightAttr(.006);g.CreateAxisAttr('Z');g.AddTranslateOp().Set((0,0,.003));invisible(g)
    for j,t in enumerate(np.arange(32)*np.pi/16):
        for l,(low,high,rad) in enumerate([(.006,.018,(b+r)/2),(.018,h,(w+r+b+w)/4-.0015)]):
            box(s,path+f'Guard{l}_{j}',(rad*np.cos(t),rad*np.sin(t),(high+low)/2),(.0045,2*rad*np.tan(np.pi/32),high-low),t)
    # Solid forged tang, double rivets and contoured insulated handle with ferrule.
    root=w-.004
    sweep(s,path+'Yoke',[(root-.001,z,.020,.009),(root+.002,z,.021,.010),(root+.012,z,.018,.009),
                          (root+.025,z+.004,.011,.006),(root+.046,z+.010,.011,.007)],'Inox')
    for j,x in enumerate([-.012,.012]):
        sweep(s,path+'Stud'+str(j),[(root-.012,z,.00001,.00001),(root-.0114,z,.003,.003),
              (root-.010,z,.0045,.0045),(root+.004,z,.0045,.0045)],'Chrome',x,1.)
    sweep(s,path+'Band',[(root+.046,z+.010,.011,.007),(root+.048,z+.011,.014,.009),
         (root+.057,z+.012,.014,.009)],'Chrome')
    sweep(s,path+'Grip',[(root+.057,z+.012,.014,.009),(root+.061,z+.012,.015,.010),
          (root+.078,z+.013,.014,.010),(L-.039,z+.019,.013,.009),(L-.021,z+.021,.016,.010),
          (L-.01,z+.022,.016,.0095),(L-.004,z+.022,.014,.008),(L-.001,z+.022,.009,.005),
          (L,z+.022,.00001,.00001)],'Phenolic' if k!=V[1] else 'Slate')
    box(s,path+'HandleContact',(0,-(L+root+.046)/2,z+.016),(.028,L-root-.046,.019))
    box(s,path+'TangContact',(0,-root-.023,z+.005),(.028,.046,.016))
    points,normals=water_volume(k)
    columns=surface_basis(k)[0].shape[1]
    rings=np.arange(len(points)).reshape(-1,columns)
    clockwise=np.roll(rings,-1,axis=1)
    sides=np.stack((rings[:-1],clockwise[:-1],clockwise[1:],rings[1:]),axis=-1).reshape(-1,4)
    water=mesh(s,path+'Water',points,sides,'Water',normals)
    counts=np.r_[np.full(len(sides),4),columns,columns].astype(np.int32)
    indices=np.r_[sides.ravel(),rings[0,::-1],rings[-1]].astype(np.int32)
    water.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts))
    water.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
    water.CreateDoubleSidedAttr(True)
def build(file,refs):
    out=Path(file).resolve();rt=Path(refs).resolve()/'runtime'
    s=Usd.Stage.CreateNew(str(out))
    rel=lambda f:os.path.relpath(rt/f,out.parent)
    s.GetRootLayer().subLayerPaths=[rel('scenes/kitchen_07/scene.usda')]
    G.SetStageMetersPerUnit(s,1.);G.SetStageUpAxis(s,'Z')
    # Warm reflected work light facing the cooktop, below the eye line.
    light=UsdLux.RectLight.Define(s,'/World/UnderShelfFill')
    light.CreateWidthAttr(1.45);light.CreateHeightAttr(.34)
    light.CreateIntensityAttr(520.);light.CreateColorAttr((1.,.94,.87))
    light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(-.58,1.42,1.38),Gf.Vec3d(-.58,.32,.94),Gf.Vec3d(0,0,1)).GetInverse())
    scene=P.Scene.Define(s,'/World/Gravity');scene.CreateGravityMagnitudeAttr(9.81);scene.CreateGravityDirectionAttr((0,0,-1))
    for k,f in [(V[0],'alloy_pan'),(RACK,'twin_drainer')]:
        obj=G.Xform.Define(s,PATHS[k]).GetPrim()
        obj.GetReferences().AddReference(rel('assets/en_07m_'+f+'/model.usdc'),'/Asset/'+k)
        assert obj.HasAPI(P.RigidBodyAPI)
    for key,col,metal,rough in [
        ('Cu',(.81,.34,.13),.96,.32),('Copper',(.83,.297,.11),.96,.23),
        ('Inox',(.54,.57,.59),1,.23),('Satin',(.58,.615,.64),.95,.315),
        ('Ferrite',(.32,.34,.36),.98,.285),('Chrome',(.74,.77,.80),1,.135),
        ('Ocean',(.014,.083,.096),.32,.22),('Phenolic',(.023,.018,.016),.03,.345),
        ('Slate',(.025,.038,.041),.08,.4),('Elastomer',(.017,.017,.018),0,.59)]:
        material(s,key,col,metal,rough)
    material(s,'Water',(.15,.23,.24),0.,.021,.15)
    material(s,'TurnedSteel',(.56,.59,.61),1.,.19)
    for finish,module in (('Water','test_water'),('TurnedSteel','turned_steel')):
        mtl=S.Material.Get(s,'/World/Finish/'+finish)
        interface=S.Shader.Define(s,mtl.GetPath().AppendChild('Interface'))
        mdl=Path(__file__).with_name(module+'.mdl').resolve()
        interface.SetSourceAsset(Sdf.AssetPath(os.path.relpath(mdl,out.parent)),'mdl')
        interface.SetSourceAssetSubIdentifier(module,'mdl')
        interface.CreateOutput('out',Sdf.ValueTypeNames.Token)
        mtl.CreateSurfaceOutput('mdl').ConnectToSource(interface.ConnectableAPI(),'out')
    material(s,'Smoke',(.011,.014,.016),.11,.25)
    # Flush-mounted opal faces provide long, bounded reflection edges across
    # the surface. Mount one beneath the actual soffit and one on the ceiling.
    material(s,'Opal',(.79,.83,.86),.02,.22)
    s.GetAttributeAtPath('/World/Finish/Opal/Surface.inputs:emissiveColor').Set((19.,20.,21.))
    for j,(x,y,z,width,depth_) in enumerate(((-.63,-.843,2.831,3.22,.126),
                                             (-.63,-.544,2.831,3.22,.098),
                                             (-.79,-1.66,2.567,.98,.080))):
        stem='/World/CounterLight'+str(j)
        rounded(s,stem+'Trim',(x,y,z-.002),(width+.011,depth_+.017,.006),'Inox',.002)
        rounded(s,stem+'Diffuser',(x,y,z-.006),(width,depth_,.004),'Opal',.0018)
        strip=UsdLux.RectLight.Define(s,stem+'Source')
        strip.CreateWidthAttr(width);strip.CreateHeightAttr(depth_)
        strip.CreateIntensityAttr(450.*.052/depth_*(.5 if j<2 else 1.));strip.CreateColorAttr((.94,.97,1.))
        strip.AddTranslateOp().Set((x,y,z-.0082))
    rack=s.GetPrimAtPath(PATHS[RACK])
    rack.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*BARS))
    for ch in list(rack.GetChildren()):
        G.Imageable(ch).MakeInvisible()
        xy=ch.GetAttribute('xformOp:translate').Get()
        dims=ch.GetAttribute('xformOp:scale').Get()
        bar=ch.GetName().startswith('bar')
        rounded(s,PATHS[RACK]+'/Skin_'+ch.GetName(),xy,dims,'Inox' if bar else 'Elastomer',.003 if bar else .002)
    for k in V:vessel(s,k)
    for j,x in enumerate(AX):
        # Stock joint and grippable collider retained. Turned knurling follows actual spindle angle.
        dial=PATHS[D[j]]
        G.Imageable(s.GetPrimAtPath(dial+'/Dial')).MakeInvisible()
        a=np.arange(256)*2*pi/256
        profile=[(.024,-.0155),(.025,-.014),(.025,-.011),(.02485,-.0106),(.025,-.0102),
                 (.025,.0095),(.02485,.0099),(.025,.0103),(.025,.013),(.024,.0155),(.021,.0155),(.000001,.0155)]
        vs=[]
        for ix,(rad,zz) in enumerate(profile):
            radius=rad+.00023*np.sin(64*a) if ix in (4,5) else rad
            vs.append(np.stack((radius*np.cos(a),radius*np.sin(a),np.full_like(a,zz)),axis=1))
        grid(s,dial+'/Knurl',vs,'Slate')
        indicator(s,j)
        path='/World/Indicator'+str(j)
        # Socket supporting the stock revolute spindle.
        lathe(s,path+'/Socket',[(.021,.937),(.024,.9374),(.024,.941),(.022,.9425)],'Ferrite',(AX[j],.556,0))
    s.GetRootLayer().Save()
    return s
