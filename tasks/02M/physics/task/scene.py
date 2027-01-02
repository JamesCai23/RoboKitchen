"""Generate the sink assembly in the assigned stage. Dimensions in metres."""
from pathlib import Path
import os,json
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Vt,UsdLux
from .spec import *
from math import pi,cos,sin
def quads(m,n,closed=False):
    a=np.arange((m-1+int(closed))*n).reshape(-1,n)
    b=np.roll(a,-1,axis=1)
    return np.stack([a,b,(b+n)%(m*n),(a+n)%(m*n)],2).reshape(-1,4)
def lathe(profile,n=96,shift=(0,0,0)):
    r,z=np.array(profile).T
    a=np.arange(n)*2*pi/n
    v=np.stack([np.outer(r,np.cos(a)),np.outer(r,np.sin(a)),np.outer(z,np.ones(n))],2).reshape(-1,3)
    return v+shift,quads(len(r),n,True)
def pipe(path,r,n=10):
    p=np.array(path,dtype=float)
    d=np.gradient(p,axis=0)
    d/=np.linalg.norm(d,axis=1)[:,None]
    t=np.eye(3)[np.argmin(abs(d[0]))]
    U=[]
    for w in d:
        t=t-np.dot(w,t)*w;t/=np.linalg.norm(t);U.append(t)
    a=np.arange(n)*2*pi/n
    v=p[:,None]+r*(np.cos(a)[:,None]*np.array(U)[:,None]+np.sin(a)[:,None]*np.cross(d,U)[:,None])
    return v.reshape(-1,3),quads(len(path),n)
def merge(parts):
    v=[];f=[];k=0
    for pts,idx in parts:
        v.append(pts);f.append(idx+k);k+=len(pts)
    return np.vstack(v),np.vstack(f)
def points(m,v):
    m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f')))
def mesh(path,data,mat,dynamic=False):
    v,f=data
    m=UsdGeom.Mesh.Define(stage,path)
    points(m,v)
    m.CreateFaceVertexCountsAttr([4]*len(f));m.CreateFaceVertexIndicesAttr(f.flatten().tolist())
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateDoubleSidedAttr(mat not in ('glass','water'))
    if not dynamic:
        a,b,c,d=v[f].transpose(1,0,2);normal=np.cross(c-a,d-b)
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)+1e-16
        normals=np.zeros_like(v,dtype=float)
        for j in range(4):np.add.at(normals,f[:,j],normal)
        normals/=np.linalg.norm(normals,axis=1,keepdims=True)+1e-16
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype('f')));m.SetNormalsInterpolation('vertex')
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mats[mat])
    return m
def material(name,col,rough,metal=0,alpha=1,glow=0):
    p='/World/WashFinish/'+name
    m=UsdShade.Material.Define(stage,p)
    s=UsdShade.Shader.Define(stage,p+'/PBR');s.CreateIdAttr('UsdPreviewSurface')
    from pxr import Sdf
    for key,v in [('diffuseColor',col),('roughness',rough),('metallic',metal),('opacity',alpha),('ior',1.333 if name=='water' else 1.47),('clearcoat',.3),('clearcoatRoughness',.12),('emissiveColor',tuple(glow*x for x in col))]:
        s.CreateInput(key,Sdf.ValueTypeNames.Color3f if isinstance(v,tuple) else Sdf.ValueTypeNames.Float).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    mats[name]=m
def dielectric(name, tint, roughness, ior, thin=False):
    # Use the installed RTX dielectric with the actual finite wall thickness.
    # Keep a conventional preview shader for non-RTX inspection of the USD.
    from pxr import Sdf
    material(name,tint,roughness,alpha=.16)
    mat=mats[name]
    shader=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild("Dielectric"))
    shader.SetSourceAsset(Sdf.AssetPath("./OmniGlass.mdl"),"mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass","mdl")
    for key,kind,value in [
            ("glass_color",Sdf.ValueTypeNames.Color3f,tint),
            ("depth",Sdf.ValueTypeNames.Float,.012 if name=='glass' else .001),
            ("glass_ior",Sdf.ValueTypeNames.Float,ior),
            ("frosting_roughness",Sdf.ValueTypeNames.Float,roughness),
            ("thin_walled",Sdf.ValueTypeNames.Bool,thin)]:
        shader.CreateInput(key,kind).Set(value)
    output=shader.CreateOutput("out",Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(output)
    mat.CreateVolumeOutput("mdl").ConnectToSource(output)
def xf(path,t):
    obj=UsdGeom.Xform.Define(stage,path);obj.AddTranslateOp().Set(Gf.Vec3d(*t))
    return path
def rigid(name,z):
    path=xf(PATHS[name],ORIG[name])
    a=stage.GetPrimAtPath(path)
    UsdGeom.Xformable(a).AddOrientOp().Set(Gf.Quatf(1))
    UsdPhysics.RigidBodyAPI.Apply(a)
    m=UsdPhysics.MassAPI.Apply(a)
    m.CreateMassAttr(MASS[name]);m.CreateCenterOfMassAttr(Gf.Vec3f(0))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA[name]));m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    return xf(path+'/Form',(0,0,-z))
def proxy(p,t,size,yaw=0):
    o=UsdGeom.Cube.Define(stage,p)
    o.CreateSizeAttr(1);o.AddTranslateOp().Set(Gf.Vec3d(*map(float,t)))
    if yaw:o.AddRotateZOp().Set(float(yaw*180/pi))
    o.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));o.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(o.GetPrim())
def ring(p,ri,ro,z1,z2,n=24):
    for j in range(n):
        a=j*2*pi/n;r=(ri+ro)*.5
        proxy(p+str(j),(r*cos(a),r*sin(a),(z1+z2)/2),(ro-ri,2*r*np.tan(pi/n),z2-z1),a)
def funnel_taper(root):
    # Two axial intervals follow the throat and straight conical wall.
    # The 24 convex sectors meet along radial planes inside the native
    # 96-sided visible shell. The upper flange has separate load surfaces.
    z=np.array([.025,.029,.055])
    outer=np.interp(z,[.025,.027,.054,.055],[.0118,.013,.041,.042])
    inner=np.interp(z,[.025,.029,.057],[.008,.009,.038])
    faces=[3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
    for sector in range(24):
        a=2*pi*sector/24;b=2*pi*(sector+1)/24
        direction=np.array([[cos(a),sin(a)],[cos(a),sin(a)],[cos(b),sin(b)],[cos(b),sin(b)]])
        for layer in range(2):
            levels=[]
            for h in (layer,layer+1):
                r=np.array([inner[h],outer[h],outer[h],inner[h]])
                levels.append(np.column_stack((direction*r[:,None],np.full(4,z[h]))))
            m=UsdGeom.Mesh.Define(stage,f'{root}/Taper{layer}_{sector}')
            points(m,np.vstack(levels))
            m.CreateFaceVertexCountsAttr([4]*6);m.CreateFaceVertexIndicesAttr(faces)
            m.CreateSubdivisionSchemeAttr('none');m.MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
def torus(r,z,b,n=96):
    return lathe([(r+b*cos(a),z+b*sin(a)) for a in np.arange(12)*pi/6],n)
def base_mesh(asset,child):
    s=Usd.Stage.Open(str(root/'assets'/('en_02m_'+asset)/'model.usdc'))
    m=UsdGeom.Mesh(s.GetPrimAtPath('/Asset/'+child))
    return np.array(m.GetPointsAttr().Get()),np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,4)
def foot_colliders(path,r):
    # Each sector follows the molded heel, including the lowest wearing
    # ring. A shifted cup can bear on the rack at any azimuth.
    profile=np.array([(r-.009,.0013),(r-.008,.0003),(r-.007,0.),
                      (r-.003,.0003),(r-.0005,.002),(r,.005),
                      (r,.006),(r-.009,.006)])
    n=len(profile)
    segments=6
    # Six actual 96-gon edges per convex sector keep the curved outer
    # edge while reducing the number of independent floor manifolds.
    first=list(range(n))
    faces=[first,[i+segments*n for i in reversed(first)]]
    for j in range(segments):
        faces+=[[j*n+(i+1)%n,j*n+i,(j+1)*n+i,(j+1)*n+(i+1)%n] for i in first]
    for sector in range(96//segments):
        angles=2*pi*(sector*segments+np.arange(segments+1))/96
        vertices=np.concatenate([np.column_stack((profile[:,0]*cos(a),profile[:,0]*sin(a),profile[:,1])) for a in angles])
        obj=UsdGeom.Mesh.Define(stage,f'{path}/Heel{sector}')
        points(obj,vertices)
        obj.CreateFaceVertexCountsAttr([len(face) for face in faces])
        obj.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        obj.CreateSubdivisionSchemeAttr('none')
        obj.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
def glass(p,r,h,mat):
    prof=[(.00001,.0015),(.001,.0015),(r-.012,.0015),(r-.009,.0013),(r-.008,.0003),(r-.007,0),(r-.003,.0003),(r-.0005,.002),(r,.005),(r,h-.0015),(r-.0005,h-.0002),(r-.0015,h),(r-.0027,h-.0004),(r-.003,h-.0015),(r-.003,.011),(r-.004,.008),(r-.007,.006),(r-.010,.006),(.001,.006),(.00001,.006)]
    if mat=='glass':
        # Keep the lip and heel fillets from tilting the optical normals
        # along the entire straight portion of each refracting face.
        prof[14:14]=[(r-.003,h-.0020),(r-.003,.0115)]
        prof[9:9]=[(r,.0055),(r,h-.0020)]
    mesh(p+'/Wall',lathe(prof),mat)
    ring(p+'/side',r-.003,r,.004,h,24)
    o=UsdGeom.Cylinder.Define(stage,p+'/Bottom')
    o.CreateRadiusAttr(r-.009);o.CreateHeightAttr(.0045);o.AddTranslateOp().Set((0,0,.00375));o.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(o.GetPrim())
    foot_colliders(p,r)
def close_caps(v,f,n):
    # End faces in the prototypes join groups of four consecutive rim
    # vertices. Preserve all profile loops and bridge both centres.
    count=len(v)//n
    ends=np.array([v[:n].mean(0),v[-n:].mean(0)])
    ends[:,:2]=0
    k=np.arange(0,n,2)
    cap=np.stack([k,k+1,(k+2)%n,np.full(len(k),n)],1)
    back=cap[:,::-1].copy();back[:,0]=len(v)
    top=cap+(count-1)*n;top[:,3]=len(v)+1
    return np.vstack([v,ends]),np.vstack([f[:(count-1)*n],back,top])
def grain(m,name,v):
    # Sealed beech end grain and dark turned walnut. Textures are
    # deterministic relative assets generated beside the authored layer.
    from PIL import Image
    from pxr import Sdf
    turned=name=='walnut'
    rng=np.random.default_rng(SEED+int(turned))
    y,x=np.mgrid[0:512,0:512]/512.
    y=1-y
    growth=(y+.028*np.sin(6*x+.8*np.sin(18*y))+.006*np.sin(12*x+36*y))
    annual=2*np.pi*(growth*19+np.sin(18*growth)*.38)
    pores=rng.normal(size=(512,512))
    ray=np.mean([np.roll(pores,i,axis=1) for i in range(7)],axis=0)
    grain=.94+.047*np.sin(annual)-.17*(.5+.5*np.cos(annual))**12+.052*np.sin(annual*3.87)+ray*.16+pores*.026
    swatch=np.array([138,81,49] if turned else [210,153,99])
    tex=dest.with_name(dest.stem+'_'+name+'.png')
    Image.fromarray(np.clip(swatch*grain[:,:,None],1,255).astype('u1')).save(tex)
    if turned:uv=np.stack([.5+v[:,1]*13+v[:,0]*3,.5+(v[:,2]-.048)*16+v[:,0]*3],axis=1)
    else:uv=np.stack([.5+v[:,0]*13,.5+v[:,1]*17+(v[:,2]-.021)*18],axis=1)
    bind_texture(m,name,tex,uv)
def syrup_texture(m,shape):
    from PIL import Image
    # Solids and pinholes follow the material coordinates, on both sides.
    height,pattern,u,a=shape
    x=np.arange(384)/384
    uv=np.stack(np.broadcast_arrays(x,np.clip(u*height/.051,0,1)), -1)
    uv=np.concatenate([uv,uv[::-1]]).reshape(-1,2)
    rng=np.random.default_rng(SEED+20)
    attenuation=np.clip(pattern/.00023,0,1)*.44+.22
    tone=np.array(Image.fromarray(attenuation.astype('f')).resize((1536,256),Image.Resampling.BICUBIC))
    for n,amp in [(34,.10),(99,.10),(256,.065)]:
        mat=rng.normal(0.,amp,size=(n,n*6)).astype('f')
        tone+=np.asarray(Image.fromarray(mat).resize((1536,256),Image.Resampling.BICUBIC))
    dark=np.array([112,47,9]);light=np.array([234,138,42])
    colour=light+(dark-light)*np.clip(tone[:,:,None],0,1)
    tex=dest.with_name(dest.stem+'_wash.png')
    Image.fromarray(colour[::-1].astype('u1')).save(tex)
    bind_texture(m,'syrup',tex,uv)
def bind_texture(m,name,tex,uv):
    from pxr import Sdf
    st=UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype('f')))
    base=str(mats[name].GetPath())
    rd=UsdShade.Shader.Define(stage,base+'/ReadUV');rd.CreateIdAttr('UsdPrimvarReader_float2')
    rd.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st')
    tx=UsdShade.Shader.Define(stage,base+'/AnnualRings');tx.CreateIdAttr('UsdUVTexture')
    tx.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./'+tex.name))
    tx.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    tx.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(rd.CreateOutput('result',Sdf.ValueTypeNames.Float2))
    shader=UsdShade.Shader.Get(stage,base+'/PBR')
    shader.GetInput('diffuseColor').ConnectToSource(tx.CreateOutput('rgb',Sdf.ValueTypeNames.Float3))
def ware():
    p=rigid('Jug',.044)
    glass(p,.048,.088,'glass')
    mesh(p+'/Enamel',base_mesh('rinse_jug','RinseJug/VolumePrint'),'ink')
    mesh(p+'/Foot',torus(.042,.001,.0009),'glass')
    # A formed D handle, with a radiused grip and slightly flattened section.
    v,f=pipe([(-.046,0,.072),(-.057,0,.072),(-.068,0,.071),(-.074,0,.066),(-.075,0,.059),(-.074,0,.03),(-.072,0,.023),(-.067,0,.018),(-.058,0,.017),(-.047,0,.017)],.004,20)
    v[:,1]*=1.55;mesh(p+'/Ear',(v,f),'teal')
    for i,(x,z,w,h) in enumerate([(-.061,.072,.026,.008),(-.074,.045,.008,.05),(-.061,.017,.026,.008)]):
        proxy(p+'/ear'+str(i),(x,0,z),(w,.012,h))
    p=rigid('Existing',.037)
    glass(p,.041,.078,'cream')
    mesh(p+'/Line',merge([torus(.041,z,.00038) for z in [.062,.066,.0675]]),'ink')
    p=rigid('Funnel',.05)
    profile=[(.010,0),(.011,.001),(.011,.022),(.0118,.025),(.013,.027),(.041,.054),(.042,.055),(.048,.055),(.049,.056),(.049,.069),(.0487,.070),(.047,.0705),(.045,.070),(.0448,.064),(.040,.064),(.039,.061),(.038,.057),(.009,.029),(.008,.025),(.008,.0006),(.0084,0)]
    mesh(p+'/Cone',lathe(profile),'teal')
    mesh(p+'/Bead',torus(.049,.067,.0006),'chrome')
    ring(p+'/Lip',.0448,.049,.064,.070)
    ring(p+'/Seat',.040,.049,.055,.064)
    ring(p+'/Neck',.008,.011,0,.026,12)
    funnel_taper(p)
    p=rigid('Disk',.004)
    mesh(p+'/Collar',lathe([(.043,0),(.0439,.0005),(.044,.001),(.044,.006),(.0436,.007),(.042,.0074),(.039,.0074),(.0387,.007),(.039,.005),(.040,.001),(.041,0)]),'chrome')
    ring(p+'/Band',.040,.0438,.0007,.007,24)
    for i in range(4):
        a=i*pi*.5
        o=UsdGeom.Sphere.Define(stage,p+'/Shoe'+str(i))
        o.CreateRadiusAttr(.0015);o.AddTranslateOp().Set((.042*cos(a),.042*sin(a),.0015));o.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(o.GetPrim())
    wires=[]
    for i in range(-16,17):
        x=.00232*i
        l=(.0396**2-x*x)**.5
        y=np.linspace(-l,l,1+int(l*4000))
        z=.00672+.000222*np.cos(y*pi/.00232+i*pi)
        wires.extend([pipe(np.stack([0*y+x,y,z],1),.000215,6),pipe(np.stack([y,0*y+x,.01344-z],1),.000215,6)])
    mesh(p+'/Woven',merge(wires),'steel')
    p=rigid('Brush',.033)
    for q,mat in [('Beech','beech'),('Knob','walnut')]:
        v,f=base_mesh('bristle_brush','BristleBrush/'+q)
        v[:,2]+=.0085
        if q=='Knob':
            v[:72,:2]*=.80
            v[:72,2]=.0275
        v,f=close_caps(v,f,40 if q=='Beech' else 72)
        grain(mesh(p+'/'+q,(v,f),mat),mat,v)
    mesh(p+'/Button',lathe([(.0001,.0695),(.0021,.0695),(.0023,.0696),(.0018,.06995),(.0001,.0701)]),'chrome')
    mesh(p+'/Ferrule',torus(.012,.034,.001),'chrome')
    proxy(p+'/Head',(0,0,.021),(.059,.033,.011))
    proxy(p+'/Grip',(0,0,.046),(.034,.033,.042))
    proxy(p+'/TuftStop',(0,0,.010),(.043,.024,.010))
def rack():
    rack='/World/Rack'
    xf(rack,(0,0,0))
    for j,(x,y) in enumerate([*SLOTS,STAND]):
        p=xf(rack+'/Slot'+str(j),(x,y,FLOOR))
        r=.046 if j==0 else .037 if j==1 else .0455
        mesh(p+'/Saddle',torus(r,.112,.003),'steel')
        # The swept 3 mm wire stays continuous between adjacent smooth
        # capsules. Equal radial errors at the ends and midpoint bound
        # the centreline discrepancy without faceted contact normals.
        count=24
        half=pi/count
        centre_radius=2*r/(1+cos(half))
        for i in range(count):
            a=(2*i+1)*half
            obj=UsdGeom.Capsule.Define(stage,p+'/Wire'+str(i))
            obj.CreateAxisAttr('Y');obj.CreateRadiusAttr(.003)
            obj.CreateHeightAttr(2*centre_radius*sin(half))
            obj.AddTranslateOp().Set((centre_radius*cos(half)*cos(a),centre_radius*cos(half)*sin(a),.112))
            obj.AddRotateZOp().Set(a*180/pi)
            obj.MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        tubes=[]
        for a in (.65,pi-.65,pi+.65,2*pi-.65):
            u,v=cos(a)*r,sin(a)*r
            tubes.append(pipe([(u,v,.003),(u,v,.112)],.0026))
            proxy(p+'/Leg'+str(len(tubes)),(u,v,.056),(.004,.004,.106))
        mesh(p+'/Struts',merge(tubes),'steel')
        mesh(p+'/Foot',torus(r,.003,.003),'ink')
    rods=[]
    for s in (-1,1):
        y=SLOTS[0][1]+.023*s
        rods.append(pipe([(-1.31,y,.77),(-.887,y,.77)],.0026))
        proxy(rack+'/Rail'+str(len(rods)),(-1.0985,y,.77),(.423,.005,.005))
    mesh(rack+'/Ties',merge(rods),'steel')
    p=xf('/World/Rest',(*BR,FLOOR))
    for i,x in enumerate([-.028,.028]):
        proxy(p+'/pad'+str(i),(x,0,.00775),(.004,.022,.0155))
        v,f=lathe([(.0001,0),(.003,0),(.003,.0145),(.0026,.0155),(.0001,.0155)],32)
        v[:,1]*=5
        mesh(p+'/Shoe'+str(i),(v+(x,0,0),f),'ink')
    p=xf('/World/Waste',(0,0,0))
    stage.GetPrimAtPath(p).GetReferences().AddReference(os.path.relpath(root/'assets/en_02m_waste_pot/model.usdc',dest.parent))
    stage.GetPrimAtPath(p+'/WastePot').GetAttribute('xformOp:translate').Set(Gf.Vec3d(*POT,FLOOR))
    shell=UsdGeom.Mesh.Get(stage,p+'/WastePot/shell')
    v,f=close_caps(*base_mesh('waste_pot','WastePot/shell'),72)
    points(shell,v);shell.GetFaceVertexCountsAttr().Set([4]*len(f))
    shell.GetFaceVertexIndicesAttr().Set(f.flatten().tolist())
    shell.GetNormalsAttr().Block()
    colors=shell.GetDisplayColorAttr()
    attr=np.asarray(colors.Get(),dtype='f')
    if attr.shape==(len(v)-2,3):
        ends=np.stack([attr[:72].mean(0),attr[-72:].mean(0)])
        colors.Set(Vt.Vec3fArray.FromNumpy(np.vstack([attr,ends])))
    # Inspection window on the positive Y tank wall. The front of this
    # fixture faces into the basin along -Y, 184 mm behind the measure.
    p=xf('/World/Inspection',(JUG[0]-.023,-1.3051,.75))
    UsdGeom.Xformable(stage.GetPrimAtPath(p)).AddRotateXOp().Set(90.)
    def panel(key,profile,mat):
        loops=[]
        for x,y,r,z in profile:
            corners=[]
            for j,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
                a=np.linspace(j*pi/2,(j+1)*pi/2,12)
                corners.extend(zip(sx*(x-r)+r*np.cos(a),sy*(y-r)+r*np.sin(a),np.full(12,z)))
            loops.append(corners)
        v=np.vstack(loops)
        data=close_caps(v,quads(len(loops),48),48) if key=='Lens' else (v,quads(len(loops),48,True))
        mesh(p+'/'+key,data,mat)
    panel('Frame',[(.059,.044,.004,.0003),(.064,.049,.007,.0003),(.064,.049,.007,.0048),(.0632,.0482,.0062,.0062),(.060,.045,.0048,.0062),(.059,.044,.004,.0054)],'steel')
    panel('Seal',[(.058,.043,.003,.0048),(.06,.045,.005,.0048),(.06,.045,.005,.0063),(.058,.043,.003,.0063)],'gasket')
    panel('Lens',[(.00005,.00004,.00001,.0005),(.059,.044,.004,.0005),(.059,.044,.004,.0058),(.058,.043,.003,.0065),(.00005,.00004,.00001,.0065)],'light')
    o=UsdLux.RectLight.Define(stage,p+'/Area')
    o.AddTranslateOp().Set((0,0,.0066))
    o.AddRotateXOp().Set(180.)
    o.CreateHeightAttr(.058);o.CreateWidthAttr(.080);o.CreateIntensityAttr(1850.)
    o.CreateColorAttr((.93,.96,1.))
    proxy(p+'/Enclosure',(0,0,.003),(.128,.098,.006))
    # Encapsulated waterproof diffuser below the open stand.
    p=xf('/World/Lightwell',(*STAND,FLOOR))
    mesh(p+'/Diffuser',lathe([(.0001,0),(.035,0),(.035,.003),(.034,.004),(.0001,.004)]),'light')
    mesh(p+'/Seal',torus(.035,.002,.002),'teal')
def build(file,refs):
    global stage,mats,root,dest
    root=Path(refs).absolute()/'runtime';dest=Path(file).absolute();mats={}
    import shutil
    import sysconfig
    base=Path(sysconfig.get_path("purelib"))/"isaacsim/kit/mdl/core/Base"
    for module in ("OmniGlass.mdl","OmniGlass_Opacity.mdl","OmniPBRBase.mdl"):
        shutil.copyfile(base/module,dest.with_name(module))
    stage=Usd.Stage.CreateNew(str(dest))
    stage.GetRootLayer().subLayerPaths=[os.path.relpath(root/'scenes/kitchen_02/scene.usda',dest.parent)]
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        sc=UsdPhysics.Scene.Define(stage,'/World/Gravity')
        sc.CreateGravityMagnitudeAttr(9.81);sc.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    dielectric('glass',(.968,.989,.986),.035,1.49)
    material('steel',(.48,.54,.55),.28,.85)
    material('chrome',(.71,.69,.61),.18,.94)
    material('gasket',(.030,.033,.032),.54)
    material('cream',(.81,.71,.56),.23)
    material('teal',(.022,.158,.179),.24,.08)
    material('ink',(.021,.042,.073),.36)
    material('beech',(.59,.302,.114),.42)
    material('walnut',(.224,.077,.029),.37)
    material('light',(.95,.96,.88),.45,0,1,3)
    material('glint',(.76,.89,.96),.075,.3,.55,.24)
    material('nylon',(.75,.57,.32),.47)
    material('fruit',(.79,.233,.032),.20)
    material('pith',(.84,.40,.12),.32)
    material('juice',(.73,.28,.055),.17)
    material('membrane',(.87,.65,.37),.27,0,.81)
    material('syrup',(.39,.096,.016),.12,0,.83)
    dielectric('water',(.985,.994,.998),.018,1.333)
    dielectric('waterSurface',(.985,.994,.998),.023,1.333,thin=True)
    ware();rack()
    # Brushed rings on the actual strainer at the bottom of the sink.
    drain=xf('/World/DrainFinish',(-1.110,-1.693,.6985))
    mesh(drain+'/Ring',merge([torus(.039,.0003,.00125),torus(.034,.0004,.00065),torus(.008,.0007,.001)]),'steel')
    mesh(drain+'/Flutes',merge([pipe([(.009*cos(a),.009*sin(a),.0006),(.032*cos(a+.24),.032*sin(a+.24),.0006)],.00105,8) for a in np.arange(26)*2*pi/26]),'chrome')
    from . import wet
    wet.author(stage,mesh)
    syrup_texture(UsdGeom.Mesh.Get(stage,wet.FILM),wet.shape)
    stage.GetRootLayer().Save()
    stage=None
