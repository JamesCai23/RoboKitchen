"""Build the kitchen override layer from the local originals. All dimensions in m."""
import os,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from pxr import UsdLux, Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S, Gf, Sdf, Vt
from .spec import V
T=Sdf.ValueTypeNames

def array(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))

def paint(s,key,col,rough=.32,metal=0.,glow=None,opacity=1.,ior=1.5):
    path='/World/Looks/Cal_'+key
    mat=S.Material.Define(s,path)
    shader=S.Shader.Define(s,path+'/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    for name,x in [('diffuseColor',col),('metallic',metal),('roughness',rough),('opacity',opacity),('ior',ior),('emissiveColor',glow)]:
        if x is None: continue
        shader.CreateInput(name,T.Color3f if isinstance(x,tuple) else T.Float).Set(x)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat

def bind(p,m):
    S.MaterialBindingAPI.Apply(p).Bind(m)

def surface(s,path,pts,tri,mat,normals=None):
    m=G.Mesh.Define(s,path)
    m.CreateSubdivisionSchemeAttr('none')
    m.CreatePointsAttr(array(pts))
    f=np.asarray(tri,np.int32).reshape(-1,3)
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
    if normals is not None:
        m.CreateNormalsAttr(array(normals))
        m.SetNormalsInterpolation('vertex')
    m.CreateDoubleSidedAttr(True)
    bind(m.GetPrim(),mat)
    return m

def connect(n,k):
    a=np.arange((k-1)*n)
    b=a+1-(a%n==n-1)*n
    return np.vstack([np.stack((a,b,b+n),1),np.stack((a,b+n,a+n),1)])

def turn(s,path,section,mat,origin=(0,0,0),n=144,brushed=0.):
    a=2*np.pi*np.arange(n)/n
    r,z=np.array(section,dtype=float).T
    c,sn=np.cos(a),np.sin(a)
    pts=np.stack([np.outer(r,c),np.outer(r,sn),np.outer(z,np.ones(n))],2).reshape(-1,3)+origin
    t=np.diff(np.column_stack((r,z)),axis=0)
    t/=np.linalg.norm(t,axis=1)[:,None]
    t=np.vstack((t[0],t[1:]+t[:-1],t[-1]))
    t/=np.linalg.norm(t,axis=1)[:,None]
    norm=np.stack([np.outer(t[:,1],c),np.outer(t[:,1],sn),-np.outer(t[:,0],np.ones(n))],2)
    if brushed:
        norm[:,:,2]+=brushed*np.sin(5.2*np.arange(len(r))[:,None]+.36*np.sin(a*8))
        norm/=np.linalg.norm(norm,axis=2)[:,:,None]
    return surface(s,path,pts,connect(n,len(r)),mat,norm.reshape(-1,3))

def bevel(s,path,pos,size,mat,r=.001,be=.00028):
    # rounded moulding with radiused corners and a stepped edge roll
    x,y,z=np.asarray(size)/2
    r=min(x*.93,y*.93,r)
    be=min(be,r*.8,z*.8)
    pts=[]
    for roll,h in [(be,-z),(.28*be,-z+.28*be),(0,-z+be),(0,z-be),(.28*be,z-.28*be),(be,z)]:
        for j in range(4):
            a=np.linspace(j*np.pi/2,(j+1)*np.pi/2,7)
            for u in a:pts.append([(x-r)*(1 if j in (0,3) else -1)+(r-roll)*np.cos(u),
                                    (y-r)*(1 if j<2 else -1)+(r-roll)*np.sin(u),h])
    tri=connect(28,6).tolist()
    for j in range(1,27):tri.extend([[0,j+1,j],[140,140+j,141+j]])
    return surface(s,path,np.array(pts)+pos,tri,mat)

DIGITS=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
def digit(s,path,x,y,z,w,mat,lit=None,flat=False):
    for i,(dx,dz,vertical) in enumerate(((0,1,0),(.5,.5,1),(.5,-.5,1),(0,-1,0),(-.5,-.5,1),(-.5,.5,1),(0,0,0))):
        code='abcdefg'[i]
        if lit is not None and code not in DIGITS[lit]:continue
        a,b=(.146*w,.80*w) if vertical else (.81*w,.15*w)
        if flat:
            a,b=(.23*w,.80*w) if vertical else (.81*w,.23*w)
        pos=(x-dx*w,y-dz*w,z) if flat else (x-dx*w,y,z+dz*w)
        size=(a,b,.00024) if flat else (a,.00035,b)
        if lit is None:
            mat=paint(s,path.split('/')[2]+path.split('/')[-1]+code,(.006,.012,.011),.42,glow=(0.,0.,0.))
        bevel(s,path+code,pos,size,mat,.0007,.00006)

@lru_cache(1000)
def segment_colors(number):
    lit=(.28,1.32,.93)
    dark=(.006,.012,.011)
    return array([lit if segment in DIGITS[int(char)] else dark
                  for char in f'{number:03d}' for segment in 'abcdefg' for _ in range(4)])

def instrument(s, root, y, z, mat):
    # Twenty-one physical, chamfered lens faces bonded into the dark aperture.
    pts, faces = [], []
    w = .018
    for center in (.053, .024, -.017):
        for dx, dz, vertical in ((0,1,0),(.5,.5,1),(.5,-.5,1),(0,-1,0),
                                  (-.5,-.5,1),(-.5,.5,1),(0,0,0)):
            outline = [(-.43,0),(-.33,-.102),(.33,-.102),(.43,0),(.33,.102),(-.33,.102)]
            first = len(pts)
            for a, b in outline:
                u, v = (-b,a) if vertical else (a,b)
                pts.append((center-(dx+u)*w,y,z+(dz+v)*w))
            faces.extend((first,first+k,first+k+1) for k in range(1,5))
    m = surface(s,root+'/Segments',pts,faces,mat)
    return G.PrimvarsAPI(m).CreatePrimvar('segmentOutput',T.Color3fArray,G.Tokens.uniform)

def face_ring(s,path,x,y,z,outer,inner,mat):
    section=[(outer,-.0002),(outer,0),(inner,0),(inner,-.0002)]
    m=turn(s,path,section,mat,n=48)
    m.AddTranslateOp().Set((x,y,z))
    m.AddRotateXOp().Set(-90.)

def probe(s,v,m):
    root=v.path+'/Probe'
    G.Xform.Define(s,root)
    z=v.height
    r=v.radius
    y=r-.027
    # spring steel saddle with contact foot, rubber boot and thin RTD tube
    bevel(s,root+'/Bridge',(0,r-.012,z+.004),(.018,.040,.0032),m['probeSteel'])
    bevel(s,root+'/Spring',(0,r+.0049,z-.008),(.018,.0024,.026),m['probeSteel'])
    bevel(s,root+'/Boot',(0,r+.002,z-.015),(.014,.004,.006),m['black'])
    f=v.floor
    turn(s,root+'/Tip',[(0,f+.0009),(.00085,f+.0011),(.00145,f+.0019),(.0018,f+.0044),(0,f+.0044)],m['probeSteel'],(0,y,0),48)
    # The sensing bead stays at the calibrated immersion coordinate.
    # Its inclined stainless tube visibly enters the socket on the rim saddle.
    foot=np.array((0.,y,f+.0041))
    socket=np.array((0.,r-.005,z+.006))
    length=np.linalg.norm(socket-foot)
    stem=turn(s,root+'/Stem',[(.0017,0),(.0021,.004),(.0021,length-.009),
                               (.0026,length-.008),(.0026,length),(.0019,length+.001)],m['probeSteel'],n=48)
    stem.AddTranslateOp().Set(Gf.Vec3d(*foot))
    stem.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*(socket-foot))).GetQuat()))
    turn(s,root+'/Ferrule',[(.0038,z+.002),(.0045,z+.003),(.0045,z+.007),
                            (.0036,z+.008),(0,z+.008)],m['probeSteel'],(0,r-.005,0),40)
    bevel(s,root+'/BootTop',(0,r,z+.006),(.023,.013,.005),m['black'])
    # The probe stays immersed at its calibrated coordinates. Mount the
    # readout outside the wall so the front lip and water remain observable.
    body_y=r+.018
    d=z-.014
    bevel(s,root+'/Hanger',(0,r+.009,z+.004),(.018,.025,.003),m['steel'])
    bevel(s,root+'/Case',(0,body_y,d),(.146,.018,.057),m['black'],.008,.0018)
    bevel(s,root+'/Bezel',(0,body_y+.0092,d),(.140,.0012,.051),m[v.rest],.00055)
    bevel(s,root+'/LCD',(0,body_y+.00988,d),(.136,.00032,.047),m['screen'])
    y=body_y+.01065
    readout=instrument(s,root,y,d,m['segments'])
    readout.Set(segment_colors(round(v.temp*10)))
    face_ring(s,root+'/Point',.0045,y,d-.015,.0035,0.,m['pixel'])
    face_ring(s,root+'/Degree',-.038,y,d+.011,.0056,.0029,m['pixel'])
    digit(s,root+'/C',-.053,y,d,.012,m['pixel'],0)
    for c in 'bc':s.GetPrimAtPath(root+'/C'+c).SetActive(False)

@lru_cache(2)
def grid_for(v):
    r=v.r-.00009
    a=2*np.pi*np.arange(112)/112
    radial=np.r_[np.linspace(r,.95*r,8,endpoint=False),np.linspace(.95*r,0.,32)]
    x,y=np.outer(radial,np.cos(a)),np.outer(radial,np.sin(a))
    wt=np.broadcast_to(radial[:,None]*abs(np.gradient(radial))[:,None],x.shape)
    edge=np.broadcast_to(.00095*np.exp((radial[:,None]-r)/.0016),x.shape)
    wave=np.sin(x*194+np.cos(123*y))*np.cos(y*137)
    return r,x,y,edge-np.average(edge,weights=wt),wave-np.average(wave,weights=wt)

def water(v,ml,slope=(0.,0.),ripple=0.):
    r,x,y,edge,wave=grid_for(v)
    h=ml*1.e-6/(np.pi*r*r)
    q=edge+ripple*wave
    wave=q+x*slope[0]+y*slope[1]
    # The mean depth stays tied to mass, even when the last film cannot
    # sustain a full meniscus. Limit the displacement before floor contact.
    z=v.floor+h+wave*min(1.,.995*h/max(1.e-12,-float(wave.min())))
    grid=np.stack((x,y,z),2)
    return np.concatenate([np.array([np.zeros(112),np.zeros(112),np.full(112,v.floor)]).T,
               np.array([x[0],y[0],np.full(112,v.floor)]).T,grid.reshape(-1,3)])

def update_water_points(points,v,ml,slope,ripple):
    # XY and the floor of this closed mesh stay fixed in the vessel frame.
    # Write the measured free surface into the existing float32 vertex buffer.
    r,x,y,edge,wave=grid_for(v)
    h=ml*1.e-6/(np.pi*r*r)
    surface=edge+ripple*wave+x*slope[0]+y*slope[1]
    limit=min(1.,.995*h/max(1.e-12,-float(surface.min())))
    points[2*x.shape[1]:,2]=(v.floor+h+limit*surface).ravel()

def vessel(s,v,m):
    p=s.GetPrimAtPath(v.path)
    mass=P.MassAPI(p)
    mass.CreateMassAttr(v.mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*v.com))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*v.inertia))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
    first=369 if v.jet else 339
    for child in p.GetChildren():
        name=child.GetName()
        if name in ('Copper','Pewter','Onyx'): child.SetActive(False)
        if name=='Silver':
            # Original grip and handle only. First 345 vertices belong to the old lip.
            h=G.Mesh(child)
            f=np.array(h.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
            f=f[f.min(axis=1)>=345]-345
            surface(s,v.path+'/Grip',np.asarray(h.GetPointsAttr().Get())[345:],f,m['steel'])
            child.SetActive(False)
        if name=='Proxy%d'%first:
            G.Cylinder(child).GetHeightAttr().Set(v.floor)
            G.Cylinder(child).GetRadiusAttr().Set(v.radius-.003)
            child.GetAttribute('xformOp:translate').Set((0,0,v.floor/2))
        if name.startswith('Proxy') and first<int(name[5:])<=first+18:
            a=(int(name[5:])-first-1)*np.pi/9
            w=v.radius-v.thickness*.5
            child.GetAttribute('xformOp:translate').Set((w*np.cos(a),w*np.sin(a),(v.height+v.floor)/2))
            child.GetAttribute('xformOp:scale').Set((v.thickness,2*w*np.tan(np.pi/18),v.height-v.floor))
    R=v.radius
    r=v.r
    f=v.floor
    z=v.height
    outer=[(0,0),(R-.012,0),(R-.006,0),(R-.003,.0006),(R-.001,.0019),(R-.00025,.003),(R,.005)]
    outer+=[(R+.000032*np.sin(t*410),t) for t in np.linspace(.0055,z-.006,52)]
    turn(s,v.path+'/Shell',outer,m['copper' if v.jet else 'alloy'],brushed=.012)
    lip=[outer[-1],(R+.0002,z-.004),(R+.0013,z-.003),(R+.002,z-.0015),(R+.0018,z-.0004),(R+.001,z+.0007),(R,z+.0012),(r+.0008,z+.0012),(r,z+.0007),(r,z-.001)]
    turn(s,v.path+'/RolledEdge',lip,m['rimCopper' if v.jet else 'steel'])
    inner=[lip[-1],(r,z-.002),(r,f+.0013),(r-.00025,f+.00035),(r-.001,f)]
    inner.extend([(k,f) for k in np.linspace(r-.0015,0,46)])
    turn(s,v.path+'/Well',inner,m['liner' if v.jet else 'slate'],brushed=.004)
    pts=water(v,v.ml)
    surface(s,v.path+'/Water',pts,connect(112,len(pts)//112),m['water'])
    probe(s,v,m)
    for j in range(4):
        bevel(s,v.path+'/Etch%d'%j,(0,-r+.0001,f+.023+.008*j),(.012 if j%2 else .007,.00022,.00062),m['steel'])
    # Exposed gas status pilot on front panel
    base='/World/Jet'+str(v.jet)
    turn(s,base+'/PilotRim',[(.014,.0245),(.014,.025),(.013,.0261),(.0114,.0261)],m['steel'],n=40)
    pilot_mat=paint(s,v.rest+'Pilot',(.07,.022,.006),.22)
    reader=S.Shader.Define(s,str(pilot_mat.GetPath())+'/indicator')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    reader.CreateInput('varname',T.Token).Set('lampRadiance')
    reader.CreateOutput('result',T.Float3)
    shader=S.Shader.Get(s,str(pilot_mat.GetPath())+'/shader')
    shader.CreateInput('emissiveColor',T.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
    pilot=turn(s,base+'/Pilot',[(.0114,.0261),(.0109,.0271),(.0097,.0276),(0,.0278)],pilot_mat,n=40)
    G.PrimvarsAPI(pilot).CreatePrimvar('lampRadiance',T.Color3f,G.Tokens.constant).Set((0.,0.,0.))
    bevel(s,base+'/Index',(0.,.0158,.0258),(.0034,.009,.0011),m['cream'],.00065,.00020)
    bevel(s,base+'/IndexSkirt',(0.,.02045,.0208),(.0034,.0015,.009),m['cream'],.00065,.00018)

def pad(s,v,m,refs,out):
    src=refs/'runtime/assets'/('en_06m_'+v.rest.lower())/'model.usdc'
    p=G.Xform.Define(s,v.mat).GetPrim()
    p.GetReferences().AddReference(os.path.relpath(src,out.parent),'/Asset/'+v.rest)
    p.GetAttribute('xformOp:translate').Set((*v.pad,.932))
    for child in list(p.GetChildren()):
        name=child.GetName()
        G.Imageable(child).MakeInvisible()
        if name.startswith('ridge'):
            a=tuple(child.GetAttribute('xformOp:translate').Get())
            b=tuple(child.GetAttribute('xformOp:scale').Get())
            bevel(s,v.mat+'/Tread'+name[5:],a,b,m[v.rest],.005,.0008)
    turn(s,v.mat+'/Insulator',[(0,0),(.143,0),(.145,.00045),(.1466,.0015),(.147,.003),(.147,.009),(.146,.011),(.144,.012),(0,.012)],m[v.rest])
    turn(s,v.mat+'/Trim',[(.14695,.004),(.1472,.0043),(.1472,.0057),(.14695,.006)],m['grey'])
    # Moulded front pull tab sits on the counter outside both vessel footprints.
    # A sloping name field faces the aisle and is visible beneath the loaded pot.
    tab=G.Xform.Define(s,v.mat+'/Badge')
    tab.AddTranslateOp().Set((-.120 if v.jet else .120,.132,.0116))
    tab.AddRotateXOp().Set(-17.)
    base=v.mat+'/Badge'
    tongue=bevel(s,base+'/Tongue',(0,0,-.006),(.088,.046,.012),m[v.rest],.009,.0013)
    pts=np.array(tongue.GetPointsAttr().Get())
    phi=np.deg2rad(-17.)
    bottom=(-.0116-pts[:,1]*np.sin(phi))/np.cos(phi)
    # Preserve top roll and map the underside onto the real counter plane.
    pts[:,2]=(-pts[:,2]/.012)*bottom
    tongue.GetPointsAttr().Set(array(pts))
    bevel(s,base+'/Inlay',(0,0,.00018),(.075,.039,.0004),m['screen'],.006,.00012)
    for i,d in enumerate(str(int(v.target))):
        digit(s,base+'/Mark%d'%i,.012-.024*i,0,.00053,.016,m['cream'],int(d),True)

def burner_jet(s,v):
    """Place the blue reaction fronts on the twenty-one supplied burner ports."""
    mesh=G.Mesh.Get(s,v.crown+'/Flame')
    original=np.asarray(mesh.GetPointsAttr().Get()).reshape(21,45,3)
    roots=original[:,0].astype(np.float64)
    axes=original[:,-1]-roots
    unit=axes/np.linalg.norm(axes,axis=1)[:,None]
    tangent=np.cross(unit,[0.,0.,1.])
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    other=np.cross(unit,tangent)
    azimuth=2*np.pi*np.arange(16)/16
    radial=tangent[:,None]*np.cos(azimuth)[None,:,None]+other[:,None]*np.sin(azimuth)[None,:,None]
    # Fractional height, radius in metres, RGB radiance and sheet opacity.
    # The faint outer mantle surrounds a shorter premixed blue reaction cone.
    profiles=[
        [(0.,.00125,(.007,.040,.24),.20),(.14,.00245,(.013,.11,.78),.29),
         (.45,.00198,(.020,.13,.89),.23),(.75,.00116,(.023,.11,.66),.16),
         (1.,0.,(.020,.055,.24),.045)],
        [(0.,.00120,(.014,.13,.83),.43),(.13,.00156,(.035,.45,2.45),.65),
         (.30,.00105,(.049,.37,2.03),.59),(.46,.00055,(.065,.29,1.57),.44),
         (.56,0.,(.040,.20,.98),.28)],
    ]
    sections=[];colours=[];opacity=[];triangles=[]
    for profile in profiles:
        offset=sum(q.shape[1] for q in sections)*len(azimuth)
        rings=[roots[:,None]+h*axes[:,None]+r*radial for h,r,_,_ in profile]
        sections.append(np.stack(rings,axis=1))
        triangles.append(connect(len(azimuth),len(profile))+offset)
        for _,_,c,a in profile:
            colours.extend([c]*len(azimuth))
            opacity.extend([a]*len(azimuth))
    pts=np.concatenate(sections,axis=1).reshape(21,-1,3)
    per_port=np.concatenate(triangles)
    tris=np.concatenate([per_port+j*pts.shape[1] for j in range(21)])
    mat=paint(s,'GasMantle',(.003,.012,.034),.96,ior=1.0003)
    mesh=surface(s,v.crown+'/Flame',pts.reshape(-1,3),tris,mat)
    # The authored source had smooth ellipsoid normals. Derive the normals
    # from the actual reaction sheets as the port's axial length changes.
    mesh.GetNormalsAttr().Block()
    mesh.CreateExtentAttr().Set(array([np.minimum(pts.min(axis=(0,1)),roots.min(axis=0)-.0025),
                                     np.maximum(pts.max(axis=(0,1)),roots.max(axis=0)+.0025)]))
    prim=mesh.GetPrim()
    prim.CreateAttribute('fuel:origins',T.Point3fArray,custom=True).Set(array(roots))
    prim.CreateAttribute('fuel:axes',T.Vector3fArray,custom=True).Set(array(unit))
    variables=G.PrimvarsAPI(prim)
    sh=S.Shader.Get(s,str(mat.GetPath())+'/shader')
    for key,port,scalar,vector,values in [
        ('jetRadiance','emissiveColor',T.Color3f,T.Color3fArray,array(np.tile(colours,(21,1)))),
        ('jetOpacity','opacity',T.Float,T.FloatArray,Vt.FloatArray.FromNumpy(np.tile(opacity,21).astype(np.float32)))]:
        variables.CreatePrimvar(key,vector,G.Tokens.vertex).Set(values)
        reader=S.Shader.Define(s,str(mat.GetPath())+'/'+key)
        reader.CreateIdAttr('UsdPrimvarReader_'+('float' if scalar==T.Float else 'float3'))
        reader.CreateInput('varname',T.Token).Set(key)
        reader.CreateOutput('result',T.Float if scalar==T.Float else T.Float3)
        sh.CreateInput(port,scalar).ConnectToSource(reader.ConnectableAPI(),'result')

def build(refs,out):
    out=Path(out).resolve()
    refs=Path(refs).resolve()
    stage=Usd.Stage.CreateNew(str(out))
    stage.GetRootLayer().subLayerPaths=[os.path.relpath(refs/'runtime/scenes/kitchen_06/scene.usda',out.parent)]
    G.SetStageMetersPerUnit(stage,1.)
    G.SetStageUpAxis(stage,G.Tokens.z)
    P.SetStageKilogramsPerUnit(stage,1.)
    scene=P.Scene.Define(stage,'/World/Gravity')
    scene.CreateGravityDirectionAttr((0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    # Broad task light over the aisle. Native reflection on the metal sidewalls.
    soft=UsdLux.RectLight.Define(stage,'/World/AisleSoftbox')
    soft.CreateWidthAttr(2.45)
    soft.CreateHeightAttr(1.36)
    soft.CreateIntensityAttr(3680.)
    soft.CreateColorAttr((.98,.99,1.))
    soft.AddTranslateOp().Set((.40,.42,1.72))
    soft.AddRotateXOp().Set(-69.)
    reflection=UsdLux.RectLight.Define(stage,'/World/RearCounterLight')
    reflection.CreateWidthAttr(2.15)
    reflection.CreateHeightAttr(.32)
    reflection.CreateIntensityAttr(1450.)
    reflection.CreateColorAttr((1.,.97,.94))
    reflection.AddTranslateOp().Set((.32,-2.84,1.97))
    reflection.AddRotateXOp().Set(56.)
    # A fixed worktop light reaches the bottom of the deep vessel and gives
    # the shallow interface a kitchen-light reflection during both transfers.
    ceiling=UsdLux.RectLight.Define(stage,'/World/CounterCeilingLight')
    ceiling.CreateWidthAttr(2.06)
    ceiling.CreateHeightAttr(.58)
    ceiling.CreateIntensityAttr(820.)
    ceiling.CreateColorAttr((1.,.984,.954))
    ceiling.AddTranslateOp().Set((.34,-1.30,2.24))
    specs=dict(copper=((.69,.245,.098),.36,.76),alloy=((.46,.53,.62),.39,.78),
        rimCopper=((.76,.39,.20),.24,.9),steel=((.64,.68,.72),.19,.98),probeSteel=((.69,.72,.73),.26,.68),liner=((.52,.54,.56),.30,.92),
        slate=((.14,.155,.16),.32,.62),water=((.70,.83,.85),.014,0.,None,.075,1.333),
        Jade52=((.018,.241,.169),.5),Rust80=((.46,.079,.028),.47),
        grey=((.065,.058,.05),.46),black=((.019,.019,.025),.39),
        screen=((.004,.009,.011),.55),cream=((.89,.77,.56),.45),
        segments=((.012,.018,.016),.46),pixel=((.32,.82,.69),.29,0.,(.21,1.4,.8)),off=((.045,.011,.005),.25),
        on=((.8,.1,.01),.23,0.,(7.,.32,.05)))
    m={name:paint(stage,name,*args) for name,args in specs.items()}
    # The closed liquid mesh has an air/water interface, a meniscus and a
    # finite optical path to the pan floor. The stock MDL uses glass_color
    # as interface transmission tint and depth as the volume absorption coefficient.
    liquid=m['water']
    glass=S.Shader.Define(stage,str(liquid.GetPath())+'/dielectric')
    # All warm resets in a release resolve one immutable shader library.
    # Only the stage and its live material instances belong to each case.
    library=Path(__file__).resolve().parent/'water_mdl'
    modules=('OmniGlass.mdl','OmniGlass_Opacity.mdl','OmniPBRBase.mdl')
    glass.SetSourceAsset(Sdf.AssetPath(os.path.relpath(library/modules[0],out.parent)),'mdl')
    glass.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    glass.CreateInput('glass_ior',T.Float).Set(1.333)
    glass.CreateInput('frosting_roughness',T.Float).Set(.014)
    glass.CreateInput('glass_color',T.Color3f).Set((.92,.983,.992))
    glass.CreateInput('depth',T.Float).Set(.50)
    glass.CreateInput('thin_walled',T.Bool).Set(False)
    glass.CreateOutput('out',T.Token)
    liquid.CreateSurfaceOutput('mdl').ConnectToSource(glass.ConnectableAPI(),'out')
    lamps=m['segments']
    reader=S.Shader.Define(stage,str(lamps.GetPath())+'/segmentReader')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    reader.CreateInput('varname',T.Token).Set('segmentOutput')
    reader.CreateOutput('result',T.Float3)
    sh=S.Shader.Get(stage,str(lamps.GetPath())+'/shader')
    sh.CreateInput('emissiveColor',T.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
    for v in V:
        vessel(stage,v,m)
        burner_jet(stage,v)
        pad(stage,v,m,refs,out)
    stage.GetRootLayer().Save()
    return out
