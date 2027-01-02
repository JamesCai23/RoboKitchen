"""Reset-time geometry in SI units. Bowl shells use rolled, closed profiles."""
import math
import numpy as np
from pxr import UsdGeom as G, UsdShade as S, UsdPhysics as P, Sdf, Gf, Vt
from PIL import Image,ImageDraw,ImageFont
from .spec import *

def xform(s,path,xyz):
    p=G.Xform.Define(s,path)
    p.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    return p.GetPrim()

def surface(s,name,col,rough=.46,metal=0.,texture=None):
    path=ROOT+'/Materials/'+name
    m=S.Material.Define(s,path);sh=S.Shader.Define(s,path+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(col)
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    if texture:
        uv=S.Shader.Define(s,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex=S.Shader.Define(s,path+'/Image');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(texture.absolute()))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        sh.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
    return m

def mesh(s,path,pts,faces,mat,uv=None):
    g=G.Mesh.Define(s,path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts,dtype=np.float32)))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    if uv is not None:
        G.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,'f')))
    return g.GetPrim()

def ring(a,b,r,n=10):
    points=[]
    for x,y,t0 in ((a-r,b-r,0),(-a+r,b-r,90),(-a+r,-b+r,180),(a-r,-b+r,270)):
        for theta in np.linspace(t0,t0+90,n):
            t=math.radians(theta);points.append((x+r*math.cos(t),y+r*math.sin(t)))
    return points
def shell(s,path,profile,mat,shift=(0,0,0)):
    pts=[];faces=[]
    for a,b,r,z in profile:
        pts.extend((x+shift[0],y+shift[1],z+shift[2]) for x,y in ring(a,b,r))
    n=len(pts)//len(profile)
    for j in range(len(profile)-1):
        for i in range(n):
            k=(i+1)%n;faces.append((j*n+i,j*n+k,(j+1)*n+k,(j+1)*n+i))
    faces.extend((tuple(range(n-1,-1,-1)),tuple(range(len(pts)-n,len(pts)))))
    a=max(layer[0] for layer in profile);b=max(layer[1] for layer in profile)
    uv=[(.5+(x-shift[0])/(2*a),.5+(y-shift[1])/(2*b)) for x,y,_ in pts]
    return mesh(s,path,pts,faces,mat,uv)

def damp_support(s,wet,material,out):
    """Refine the packet's mat and twelve original water footprints in place."""
    from scipy.ndimage import gaussian_filter
    grid_y,grid_x=np.mgrid[.087:-.087:384j,-.121:.121:512j]
    film=np.zeros_like(grid_x)
    water=S.Material.Define(s,ROOT+'/Materials/PadWater')
    water.GetPrim().GetReferences().AddInternalReference('/World/Surface/liquid')
    shader=S.Shader.Get(s,water.GetPath().AppendChild('shader'))
    for name,value in [('diffuseColor',(.036,.092,.082)),('ior',1.333),('metallic',0.),
                       ('roughness',.055),('opacity',.17)]:
        shader.GetInput(name).Set(value)
    total_volume=0.
    seeds=[]
    for p in wet.GetChildren():
        if p.GetName().startswith('drop'):
            shift=G.Xformable(p).GetLocalTransformation().ExtractTranslation()
            seeds.append((p,G.Cylinder(p).GetRadiusAttr().Get(),float(shift[0]),float(shift[1])))
    for p,reference_radius,x,y in seeds:
        # The supplied pair with touching footprints shares the surrounding
        # film. Keep its two free surfaces disjoint at their pinned centres.
        clearance=min(math.hypot(x-u,y-v)/(1.15*(reference_radius+other_r))
                      for other,other_r,u,v in seeds if other!=p)
        r=reference_radius*min(1.,clearance)
        order=int(p.GetName()[4:])
        h=.21*r
        ratio=.81+.20*np.sin(1.7*order)**2
        dx=grid_x-x;dy=grid_y-y
        film=np.maximum(film,np.exp(-.5*((dx/(r*1.65))**2+(dy/(r*2.7))**2)))
        # A shallow spherical cap with a wavy pinned contact line. The base
        # closes the optical volume on the silicone, retaining the source XY.
        n=40;pts=[];faces=[]
        radius=(r*r+h*h)/(2*h)
        for j in range(8):
            f=1.-j/8
            z=np.sqrt(radius*radius-(r*f)**2)-(radius-h)
            for i in range(n):
                t=2*np.pi*i/n
                a=r*f*(1.+.075*np.cos(3*t+order)+.048*np.sin(2*t+.8*order))
                pts.append((x+a*np.cos(t),y+ratio*a*np.sin(t),.01513+z))
                if j:
                    a0=(j-1)*n+i;b0=(j-1)*n+(i+1)%n
                    faces.append((a0,b0,b0+n,a0+n))
        apex=len(pts);pts.append((x,y,.01513+h))
        faces.extend((7*n+i,7*n+(i+1)%n,apex) for i in range(n))
        faces.append(tuple(range(n-1,-1,-1)))
        prim=mesh(s,str(p.GetPath()),pts,faces,water)
        G.Xformable(prim).ClearXformOpOrder()
        tri=np.array([(face[0],face[j],face[j+1]) for face in faces[:-1] for j in range(1,len(face)-1)])
        a,b,c=np.asarray(pts)[tri].transpose(1,0,2)
        projected=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
        total_volume+=np.sum(abs(projected)*(a[:,2]+b[:,2]+c[:,2]-3*.01513))/6
    grain=np.random.default_rng(SEED+2).normal(size=grid_x.shape)
    broad=gaussian_filter(grain,9);broad/=broad.std()
    shade=np.clip(np.array([57.,84.,78.])*(1.-.29*film[...,None])+
                  (grain*1.7+broad*.9)[...,None],0,255).astype('u1')
    colorfile=out/'damp_silicone.png';Image.fromarray(shade).save(colorfile)
    roughfile=out/'damp_roughness.png'
    Image.fromarray(np.clip(142-111*film+grain*3,12,180).astype('u1')).save(roughfile)
    mat=surface(s,'WetSilicone',(.073,.111,.102),.43,texture=colorfile)
    rough=S.Shader.Define(s,mat.GetPath().AppendChild('FilmRoughness'));rough.CreateIdAttr('UsdUVTexture')
    rough.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(roughfile))
    rough.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
    rough.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(S.Shader.Get(s,mat.GetPath().AppendChild('UV')).ConnectableAPI(),'result')
    S.Shader.Get(s,mat.GetPath().AppendChild('Surface')).GetInput('roughness').ConnectToSource(rough.ConnectableAPI(),'r')
    # Preserve the supplied flat box collider. A thin cooked convex mesh
    # became unstable under the loaded pan in the damp intervention.
    G.Imageable(wet.GetChild('mat')).CreateVisibilityAttr('invisible')
    shell(s,str(wet.GetPath())+'/SiliconeSkin',[(.119,.085,.006,.0001),(.121,.087,.007,.002),
          (.121,.087,.007,.013),(.1195,.0855,.0065,.015)],mat)
    for p in list(wet.GetChildren()):
        if not p.GetName().startswith('rib'):continue
        x=G.Xformable(p).GetLocalTransformation().ExtractTranslation()[0]
        rib=shell(s,str(p.GetPath()),[(.0025,.084,.002,.0149),(.0024,.084,.002,.01512),
                  (.00191,.0832,.0018,.01528)],material,(x,0,0))
        G.Xformable(rib).ClearXformOpOrder()
    wet.CreateAttribute('liquidBeadsKg',Sdf.ValueTypeNames.Double).Set(1000*total_volume)
    wet.CreateAttribute('liquidFilmKg',Sdf.ValueTypeNames.Double).Set(.0043-1000*total_volume)
    if not 0<1000*total_volume<.0043:raise ValueError('water volume exceeds initial damp mass')

def box(s,path,center,size,phys):
    g=G.Cube.Define(s,path);g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*center));g.AddScaleOp().Set(Gf.Vec3f(*size))
    g.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(g.GetPrim())
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(phys,materialPurpose='physics')
    return g.GetPrim()
def rigid(s,path,pos,mass):
    p=xform(s,path,pos)
    P.RigidBodyAPI.Apply(p)
    P.MassAPI.Apply(p).CreateMassAttr(mass)
    return p
def pan(s,k,pos,material,phys):
    p=PATH[k];rigid(s,p,pos,MASS[k])
    profile=[(.118,.082,.016,.0001),(.12,.084,.017,.0006),(.132,.094,.022,.027),
             (.135,.097,.022,.029),(.135,.097,.022,.032),(.133,.095,.021,.033),
             (.131,.093,.020,.030),(.117,.081,.016,.003)]
    shell(s,p+'/Shell',profile,material)
    box(s,p+'/Base',(0,0,.0015),(.235,.163,.003),phys)
    for side in (-1,1):
        label='L' if side<0 else 'R'
        shell(s,p+'/RolledEar'+label,[(.014,.052,.010,.028),(.018,.055,.011,.030),(.018,.055,.011,.034),(.015,.052,.011,.035)],material,(side*.134,0,0))
        box(s,p+'/Ear'+label,(side*.140,0,.0315),(.024,.104,.007),phys)
        box(s,p+'/Wall'+label,(side*.126,0,.017),(.009,.164,.025),phys)
        box(s,p+'/End'+label,(0,side*.088,.017),(.235,.009,.025),phys)
def gratin(s,p,out):
    """Generate one continuous baked gratin surface; its skin shares the pan transform."""
    rng=np.random.default_rng(SEED)
    from scipy.ndimage import gaussian_filter, map_coordinates
    n=512
    yy,xx=np.mgrid[-1:1:n*1j,-1:1:n*1j]
    x=xx*.126;y=yy*.089
    grain=rng.normal(size=(n,n));coarse=gaussian_filter(grain,11);coarse/=coarse.std()
    fine=gaussian_filter(grain,2);fine/=fine.std()
    base=.024+.00028*coarse+.00012*fine
    toast=np.full_like(base,-1.);layers=np.zeros_like(base)
    for row in range(5):
        for col in range(8):
            cx=-.125+col*.036+rng.normal(0,.007);cy=-.079+row*.039+rng.normal(0,.006)
            a,b=rng.uniform(.024,.037),rng.uniform(.019,.030);ang=rng.uniform(-.75,.75)
            u=(x-cx)*math.cos(ang)+(y-cy)*math.sin(ang)
            v=-(x-cx)*math.sin(ang)+(y-cy)*math.cos(ang)
            rr=np.sqrt((u/a)**2+(v/b)**2)+.025*coarse
            raised=np.clip((1.03-rr)*8,0,1)
            crown=raised*(.0025+.0026*(u/a+1)*.5+.0002*fine)
            base+=crown*.75
            layers=np.maximum(layers,raised)
            toast=np.maximum(toast,.65*np.exp(-((rr-.87)/.15)**2)+.30*u/a-.21+ .30*coarse+.22*fine-(1-raised)*2)
    freckles=np.maximum(0,gaussian_filter(rng.normal(size=(n,n)),1.8));freckles/=freckles.std()
    brown=np.clip(toast*.67+.12*coarse+.09*fine+.12*freckles-.02,0,1)
    gold=np.array([229,181,98]);cream=np.array([243,219,161]);char=np.array([81,38,15])
    rgb=cream+(gold-cream)*(layers*.62+.22)[...,None]
    rgb=rgb*(1-brown[...,None])+char*brown[...,None]+(grain*3.7+fine*4.)[...,None]
    tex=out/'gratin.png';Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(tex)
    mat=surface(s,'BakedCrust',(.72,.42,.13),.405,texture=tex)
    # Rounded-rectangle superellipse in concentric rings; no corners penetrate the pan.
    rays=180;nr=59
    ang=np.arange(rays)*2*np.pi/rays;c=np.cos(ang);d=np.sin(ang)
    radius=(abs(c)**9+abs(d)**9)**(-1/9)
    pts=[(0.,0.,float(base[n//2,n//2]))];uv=[(.5,.5)];faces=[]
    for j in range(1,nr+1):
        f=j/nr;u=f*c*radius;v=f*d*radius
        zz=map_coordinates(base,[(v+1)*(n-1)/2,(u+1)*(n-1)/2],order=1)
        for i in range(rays):
            pts.append((.126*u[i],.088*v[i],zz[i]-.007*f**16));uv.append(((u[i]+1)*.5,(1-v[i])*.5))
            a=1+(j-1)*rays+i;b=1+(j-1)*rays+(i+1)%rays
            faces.append((0,a,b) if j==1 else (a-rays,a,b,b-rays))
    crust=G.Mesh(mesh(s,p+'/BakedSurface',pts,faces,mat,uv))
    xyz=np.asarray(pts)
    norm=np.zeros_like(xyz)
    for face in faces:
        a,b,c=xyz[list(face[:3])]
        nr=np.cross(b-a,c-a)
        for idx in face:norm[idx]+=nr
    norm/=np.maximum(1e-12,np.linalg.norm(norm,axis=1,keepdims=True))
    crust.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(norm.astype('f')))
    crust.SetNormalsInterpolation('vertex')
    # The side and base meet the measured crust edge. An internal flat cap
    # would emerge through the lower parts of the browned edge.
    edge=np.asarray(pts[-rays:])
    lower=edge.copy();lower[:,:2]*=.917;lower[:,2]=.0032
    sidefaces=[(i,(i+1)%rays,rays+(i+1)%rays,rays+i) for i in range(rays)]
    sidefaces.append(tuple(range(rays-1,-1,-1)))
    mesh(s,p+'/PotatoAndCream',np.vstack((lower,edge)),sidefaces,surface(s,'PotatoCore',(.78,.57,.28),.6))

def grip(s,k,mat,phys):
    i=int(k=='right');sign=(-1,1)[i];p=PATH[k]
    rigid(s,p,PARK[i],MASS[k])
    # Molded silicone clip with a rolled exterior, tactile ribs and an under-lip shoe.
    shell(s,p+'/Insulation',[(.0055,.044,.005,-.017),(.009,.050,.008,-.011),(.009,.051,.008,.008),(.007,.048,.006,.016),(.0045,.043,.004,.019)],mat,(sign*.008,0,0))
    box(s,p+'/Backing',(sign*.008,0,0),(.016,.092,.034),phys)
    face=k+'_face'
    x,y,z=PARK[i];px=x-sign*.011
    rigid(s,PATH[face],(px,y,z),MASS[face])
    shell(s,PATH[face]+'/ContactSilicone',[(.0045,.041,.004,-.0055),(.006,.045,.005,-.004),(.006,.045,.005,.010),(.0045,.041,.004,.013)],mat)
    box(s,PATH[face]+'/Contact',(0,0,.0035),(.012,.088,.018),phys)
    spring=P.PrismaticJoint.Define(s,p+'/PressureSpring')
    spring.CreateBody0Rel().SetTargets([p]);spring.CreateBody1Rel().SetTargets([PATH[face]])
    spring.CreateAxisAttr('X');spring.CreateLocalPos0Attr(Gf.Vec3f(-sign*.011,0,0))
    spring.CreateLowerLimitAttr(-.008 if sign<0 else -.0005)
    spring.CreateUpperLimitAttr(.0005 if sign<0 else .008)
    drive=P.DriveAPI.Apply(spring.GetPrim(),'linear')
    drive.CreateStiffnessAttr(850.);drive.CreateDampingAttr(3.8);drive.CreateMaxForceAttr(28.);drive.CreateTargetPositionAttr(0.)
    # The overmold wraps continuously from the lower shoe into its backing.
    shell(s,p+'/LowerLip',[(.020,.042,.006,-.013),(.02375,.045,.007,-.011),
          (.02375,.045,.007,-.008),(.022,.044,.006,-.006)],mat,(-sign*.00975,0,0))
    box(s,p+'/Shoe',(-sign*.00975,0,-.009),(.0475,.085,.006),phys)
    bellows=surface(s,'SiliconeBladder',(.042,.052,.047),.72)
    shell(s,PATH[face]+'/PressurePiston',[(.0055,.039,.004,-.002),(.006,.041,.005,.001),
          (.006,.041,.005,.005),(.005,.039,.004,.008)],bellows,(sign*.0075,0,0))
    # Rounded diagonal traction ribs follow the outside of the tall silicone jaw.
    pts=[];faces=[]
    for j in range(10):
        for slope in (-1,1):
            cy=(j-4.5)*.008;cz=slope*.0035
            origin=len(pts)
            for m in range(9):
                theta=np.pi*(m+.01)/8.02
                t=.0046*np.cos(theta)
                for n in range(12):
                    phi=n*np.pi/6
                    h=.00105*np.sin(theta)*np.sin(phi)
                    pts.append((sign*(.0162+.00165*np.sin(theta)*np.cos(phi)),
                                cy+t*.60-h*.80,cz+slope*(t*.80+h*.60)))
                    if m:
                        a=origin+(m-1)*12+n;b=origin+(m-1)*12+(n+1)%12
                        face=(a,b,b+12,a+12)
                        faces.append(face if slope*sign>0 else face[::-1])
    mesh(s,p+'/OuterTraction',pts,faces,mat)

def marker(s,path,center,w,h,texture,out):
    x,y,z=center
    mat=surface(s,'GaugePrint',(.52,.52,.52),.52,texture=texture)
    return mesh(s,path,[(x-w/2,y,z-h/2),(x+w/2,y,z-h/2),(x+w/2,y,z+h/2),(x-w/2,y,z+h/2)],
        [(0,1,2,3)],mat,[(0,0),(1,0),(1,1),(0,1)])
def gauges(s,out):
    from PIL import ImageFont
    w,h=880,200;img=Image.new('RGB',(w,h),(26,32,35));draw=ImageDraw.Draw(img)
    px_per_m_x=w/.52;px_per_m_z=h/.095
    for i,(title,span) in enumerate((('CAVITY   % RH',100),('RACK   deg C',160))):
        cx=220+440*i;cz=150
        try:font=ImageFont.truetype('DejaVuSans.ttf',24)
        except OSError:font=ImageFont.load_default()
        draw.text((cx,174),title,font=font,fill=(235,228,209),anchor='mm')
        for j in range(11):
            a=math.radians(155-130*j/10)
            dx=px_per_m_x*math.cos(a);dy=-px_per_m_z*math.sin(a)
            draw.line((cx+.064*dx,cz+.064*dy,cx+.060*dx,cz+.060*dy),fill=(209,213,198),width=3)
            if j%2==0:
                draw.text((cx+.044*dx,cz+.044*dy),str(round(span*j/10)),font=font,fill=(208,212,207),anchor='mm')
    draw.text((440,75),'HEAT',font=font,fill=(231,220,190),anchor='mm')
    tex=out/'gauges.png';img.save(tex);marker(s,ROOT+'/Instruments',(1.44,.029,.808),.52,.095,tex,out)
    mat=surface(s,'CopperNeedle',(.96,.265,.068),.28)
    # Pointers rotate in their physical scale plane.
    needles=[]
    for j,name in enumerate(('Humidity','Thermometer')):
        p=xform(s,ROOT+'/'+name,(1.31+j*.26,.027,.78425))
        rot=G.Xformable(p).AddRotateYOp()
        mesh(s,str(p.GetPath())+'/Needle',[(0,0,-.002),(.059,0,0),(0,0,.002)],[(0,1,2)],mat)
        needles.append(rot)
    return needles
