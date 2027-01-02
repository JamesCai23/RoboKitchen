"""Compose kitchen 04, retaining the installed pull-out rack, hinge and prior load."""
from pathlib import Path
import os
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as Sh,Gf,Sdf,Vt
from .spec import *
from .finish import maps,uv,PULP
def v(a):return Gf.Vec3f(*map(float,a))
def q(mat):
    x,y,z,w=map(float,quat(mat))
    return Gf.Quatf(w,x,y,z)
def place(g,pt,mat=I):
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float,pt)))
    g.AddOrientOp(G.XformOp.PrecisionFloat).Set(q(mat))
def model(name,pt,mat=I):
    g=G.Xform.Define(s,'/World/'+name)
    place(g,pt,mat)
    return '/World/'+name
def material(name,color,rough,metal=0,coat=0):
    if name in PULP:
        coat=.76
    m=Sh.Material.Define(s,'/World/Glazes/'+name)
    shader=Sh.Shader.Define(s,m.GetPath().AppendChild('surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(v(color))
    for k,x in [('roughness',rough),('metallic',metal),('clearcoat',coat),('clearcoatRoughness',.115)]:
        shader.CreateInput(k,Sdf.ValueTypeNames.Float).Set(x)
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    maps(s,name,shader,m,color,rough)
    if name == 'liquid':
        # Native RTX dielectric. Use the free surface and jet geometry generated
        # by the same volumes and trajectories that deliver mass to the bowl.
        fluid = Sh.Shader.Define(s, m.GetPath().AppendChild('washLiquid'))
        file = Path(s.GetRootLayer().realPath).parent / 'wash_liquid.mdl'
        file.write_text("""mdl 1.7;
import ::df::*;
import ::state::*;
import ::math::*;
export material wash_liquid() = let {
    // Mean chord in metres, from the closed fluid section at this vertex.
    float chord = math::max(0.0, state::texture_coordinate(0).x);
    float haze = 1.0 - math::exp(-38.0 * chord);
    bsdf transmission = df::microfacet_ggx_smith_bsdf(
        roughness_u: 0.025, roughness_v: 0.025,
        tint: color(1.0), mode: df::scatter_transmit);
    bsdf suspension = df::diffuse_reflection_bsdf(tint: color(0.81,0.50,0.19));
} in material(
    ior: color(1.333),
    thin_walled: false,
    surface: material_surface(scattering: df::fresnel_layer(
        ior: 1.333, weight: 1.0,
        layer: df::microfacet_ggx_smith_bsdf(roughness_u: 0.027, roughness_v: 0.027,
                                             tint: color(1.0), mode: df::scatter_reflect),
        base: df::weighted_layer(weight: haze, layer: suspension, base: transmission))),
    volume: material_volume(absorption_coefficient: color(1.4, 4.3, 11.0))
);
""")
        fluid.SetSourceAsset(Sdf.AssetPath('./wash_liquid.mdl'), 'mdl')
        fluid.SetSourceAssetSubIdentifier('wash_liquid', 'mdl')
        m.CreateSurfaceOutput('mdl').ConnectToSource(fluid.ConnectableAPI(), 'out')
    mats[name]=m
def mesh(path,points,faces,mat,smooth=True):
    g=G.Mesh.Define(s,path)
    points=np.asarray(points,'f').reshape(-1,3)
    f=np.asarray(faces,np.int32)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    g.CreateFaceVertexCountsAttr([f.shape[1]]*len(f))
    g.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    if smooth:
        n=np.cross(points[f[:,1]]-points[f[:,0]],points[f[:,-1]]-points[f[:,0]])
        n/=np.maximum(1.e-12,np.linalg.norm(n,axis=1)[:,None])
        normals=np.zeros_like(points)
        for ids in f.T:np.add.at(normals,ids,n)
        normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=1)[:,None])
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        g.SetNormalsInterpolation('vertex')
    uv(g,points,f,mat)
    Sh.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[mat])
    return g
def faces(n,m):
    a=np.arange(n*(m-1)).reshape(-1,n)
    b=np.roll(a,-1,axis=1)
    return np.stack([a,b,b+n,a+n],axis=-1).reshape(-1,4)
def lathe(path,prof,mat,loc=(0,0,0),rot=I,n=96,power=1,warp=0):
    # profile dimensions in mm, order follows bottom -> outer -> upper -> interior
    t=np.arange(n)*2*pi/n
    xy=np.c_[np.cos(t),np.sin(t)]
    xy=np.sign(xy)*abs(xy)**power
    rings=[]
    for row in prof:
        x,z=row[:2];y=row[2] if len(row)>2 else x
        rings.append(np.c_[xy*[max(x,.01),max(y,.01)],z+warp*(x/70)**2*(np.sin(3*t)+.33*np.sin(7*t))])
    return mesh(path,A(rings)*.001@rot.T+loc,faces(n,len(prof)),mat)
def tor(path,r,z,w,mat,loc=(0,0,0),rot=I,warp=0):
    return lathe(path,[(r+w*cos(a),z+w*sin(a)) for a in np.linspace(0,2*pi,13)],mat,loc,rot,warp=warp)
def rod(path,a,b,r,mat):
    a=A(a);b=A(b);l=np.linalg.norm(b-a)
    z=(b-a)/l;x=np.cross(z,[0,1,0] if abs(z[1])<.9 else [1,0,0]);x/=np.linalg.norm(x)
    return lathe(path,[(0,0),(.76*r,0),(r,.24*r),(r,l*1000-.3*r),(.76*r,l*1000),(0,l*1000)],mat,a,np.c_[x,np.cross(z,x),z],24)
def proxy(g):
    g.CreateVisibilityAttr('invisible');g.CreatePurposeAttr('guide')
    P.CollisionAPI.Apply(g.GetPrim())
def box(path,pt,dims,rot=I):
    g=G.Cube.Define(s,path);g.CreateSizeAttr(1.)
    place(g,pt,rot);g.AddScaleOp().Set(v(dims));proxy(g)
def disc(path,z,r,h):
    g=G.Cylinder.Define(s,path);g.CreateRadiusAttr(r);g.CreateHeightAttr(h);place(g,[0,0,z]);proxy(g)
def sectors(path,r0,r1,z0,z1,thick,count=24):
    length=np.hypot(r1-r0,z1-z0)
    for i in range(count):
        rot=rz(i*360/count)
        box(path+'/Shell%d'%i,rot@[(r0+r1)/2,0,(z0+z1)/2],
            (thick,2*max(r0,r1)*np.tan(pi/count),length),rot@ry(np.degrees(np.arctan2(r1-r0,z1-z0))))
def rim_contacts(path):
    """Use the actual warped dish section at every azimuth, including its lip."""
    from scipy.spatial import ConvexHull
    shape=G.Mesh.Get(s,path+'/Stoneware')
    profile=np.asarray(shape.GetPointsAttr().Get()).reshape(-1,96,3)
    # Split the annulus at its seams, leaving the centre well clear.
    for i in range(24):
        points=profile[6:17,(4*i+np.arange(5))%96].reshape(-1,3)
        hull=ConvexHull(points)
        f=hull.simplices.copy()
        a,b,c=points[f].transpose(1,0,2)
        flip=np.sum(np.cross(b-a,c-a)*hull.equations[:,:3],axis=1)<0
        f[flip]=f[flip,::-1]
        g=G.Mesh.Define(s,path+'/RimContact%d'%i)
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,'f')))
        g.CreateFaceVertexCountsAttr([3]*len(f))
        g.CreateFaceVertexIndicesAttr(f.ravel().tolist())
        g.CreateSubdivisionSchemeAttr('none')
        proxy(g)
        P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')

def joint(path,axis,a,b,anchor,lo,hi,drag=0):
    j=P.RevoluteJoint.Define(s,path+'/pivot')
    if a:j.CreateBody0Rel().SetTargets([a])
    j.CreateBody1Rel().SetTargets([b]);j.CreateAxisAttr(axis)
    j.CreateLocalPos0Attr(v(anchor));j.CreateLocalPos1Attr(v([0]*3))
    if lo>-360:j.CreateLowerLimitAttr(lo);j.CreateUpperLimitAttr(hi)
    if drag:
        dr=P.DriveAPI.Apply(j.GetPrim(),'angular')
        dr.CreateDampingAttr(drag);dr.CreateMaxForceAttr(.2)
def vessels():
    p=model('stockpot',POT)
    lathe(p+'/Body',[(0,0),(68,0),(77,.25),(81,1),(84,3),(85,7),(85,12),(85,141),(85.3,144),(87,146),(88,147),(88,148),(87,149),(85,149.2),(83.6,148),(83,145),(83,12),(82.7,9),(82,7),(78,5),(70,4.9),(0,4.9)],'steel')
    tor(p+'/WireLip',87.2,148,1.5,'chrome')
    lathe(p+'/Induction',[(82,1.6),(83.1,1.85),(84.9,3.7),(85.05,6),(85.05,7.1)],'brushed')
    for j,z in enumerate([37,66,95,124]):
        tor(p+'/Graduation%d'%j,83,z,.23,'brushed')
    disc(p+'/Sole',.0025,.081,.005)
    sectors(p,.084,.084,.004,.149,.0025,32)
    for i,sign in enumerate([-1,1]):
        x=sign*.028
        rod(p+'/Clevis%d'%i,[x,-.079,.106],[x,-.118,.113],7,'brushed')
        rod(p+'/Rivet%d'%i,[x,-.076,.106],[x,-.083,.106],6,'chrome')
        box(p+'/Bracket%d'%i,[x,-.098,.11],(.013,.04,.013),rx(-10))
    lathe(p+'/Handle',[(0,-41),(9,-40,10),(12,-37,13),(12,-30,14),(10,-19,13),(9,0,12),(10,19,13),(12,30,14),(12,37,13),(9,40,10),(0,41)],'rubber',[0,-.125,.114],ry(90),56,.78)
    box(p+'/HandleShape',[0,-.125,.114],(.079,.026,.021))
    for j in range(9):rod(p+'/Rib%d'%j,[(j-4)*.004,-.132,.121],[(j-4)*.004,-.118,.121],1.15,'rubber')
    for name,pos,mat,h,r in [('receiver',BOWL,'blue',92,119),('caddy',CADDY,'sage',133,108)]:
        p=model(name,pos);k=r-18
        lathe(p+'/Basin',[(0,1),(k-9,1),(k-6,0),(k,0),(k+2,2),(k+3,6),(r-1,h-12),(r,h-4),(r+3,h-3),(r+3,h),(r+1,h+1),(r-3,h+1),(r-4,h-1),(r-5,h-10),(k-1,11),(k-4,7),(k-9,5),(0,5)],mat)
        tor(p+'/Bead',r+2,h-1,1.9,'chrome' if name=='caddy' else 'ochre')
        disc(p+'/Base',.0025,k*.001,.005);sectors(p,(k+1)*.001,(r-2)*.001,.004,h*.001,.004)
        if name=='caddy':
            for j,x in enumerate([-.11,.11]):
                rod(p+'/Ear%d'%j,[x*.945,0,.109],[x*1.1,0,.109],10,'rubber')
            # One bent steel wire from ear to ear. Use the tangent to the bend
            # for its cross-section; adjoining spans share a ring of vertices.
            angle = np.linspace(0, pi, 64)
            curve = np.stack((.117*np.cos(angle), .116*np.sin(angle), .109-.038*np.sin(angle)), axis=1)
            tangent = np.stack((-.117*np.sin(angle), .116*np.cos(angle), -.038*np.cos(angle)), axis=1)
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            across = np.cross(tangent, [0.,0.,1.])
            across /= np.linalg.norm(across, axis=1, keepdims=True)
            up = np.cross(tangent, across)
            arc = np.arange(24) * 2*pi/24
            points = curve[:,None,:] + .0022*(across[:,None,:]*np.cos(arc)[None,:,None] +
                                             up[:,None,:]*np.sin(arc)[None,:,None])
            mesh(p+'/Bail', points, faces(len(arc),len(angle)), 'chrome')
def tools():
    p=model('scraper',SCR,rx(90))
    lathe(p+'/Blade',[(0,0),(24,0,1),(26,1,1.6),(30,9,3),(42,25,4),(46,36,5),(46,46,6),(43,54,6),(0,54)],'edge',power=.35)
    lathe(p+'/Spine',[(0,44),(43,44,7),(46,47,10),(46,53,13),(44,74,14),(41,88,13),(33,95,9),(23,97,6),(0,97.5)],'rubber',power=.59)
    for j in range(8):
        x=(j-3.5)*.008;rod(p+'/Flute%d'%j,[x,-.012,.056],[x,-.012,.082],1.5,'rubber')
    box(p+'/edge',[0,0,.0015],[.048,.003,.003])
    box(p+'/blade',[0,0,.024],[.063,.006,.041])
    box(p+'/grip',[0,0,.066],[.084,.027,.045])
    for d,r in enumerate(R):
        p=model('dish%d'%(d+1),DISH[d]);a=r*1000;b=a*.68;w=[.08,.27,.13][d]
        lathe(p+'/Stoneware',[(0,1.6),(b-9,1.6),(b-7,.25),(b-6,0),(b-3,0),(b-2,1.2),(b,1.4),(b+4,2.6),(a-3,7.3),(a-1,8),(a,9),(a,10),(a-1,11),(a-2,11),(a-4,10.4),(b+4,5.9),(b,5),(b-8,5),(0,5)],['ivory','foam','blue'][d],warp=w)
        for j in range(d+1):
            radius=a-2.6-j*1.22
            tor(p+'/Stripe%d'%j,radius,11-.30*(a-radius-2),.34,['blue','sage','ochre'][d],warp=w)
        disc(p+'/well',.0025,b*.001,.005)
        rim_contacts(p)
    for i,xy in enumerate(SCRAPS):
        p=model(soil(i),DISH[ORIGIN[i]]+xy)
        rng=np.random.default_rng(i+404)
        _,_,mass,aspect,height,heading,mat=PIECES[i]
        n,m=36,17
        u,t=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-pi/2,pi/2,m))
        phase=rng.uniform(-pi,pi,4)
        outline=1+.18*np.cos(3*u+phase[0])+.10*np.sin(5*u+phase[1])+.05*np.cos(8*u+phase[2])
        arch=np.maximum(0.,np.cos(t))
        h=(np.sin(t)+1)*.5
        lobes=arch**.77*(outline+.045*np.sin(4*u+3*t))
        # A sheared pulp foot and torn crest share a closed material boundary.
        pts=np.stack((aspect*(lobes*np.cos(u)+.22*h),lobes*np.sin(u),
                      height*.001*h*(1+.20*arch*np.cos(2*u+phase[3])
                                        +.13*arch*np.sin(7*u-2*t))),-1)
        pts[:,:,2] -= pts[:,:,2].min()
        pts[:,:,2] *= height*.001/pts[:,:,2].max()
        f=faces(n,m)
        corners=pts.reshape(-1,3)[f]
        a,b,c,d=corners.transpose(1,0,2)
        volume=np.sum(a*(np.cross(b,c)+np.cross(c,d)))/6
        # Wet pulp envelope at 0.97 g/mL. Scale only the footprint,
        # preserving the individually specified height and length/width.
        pts[:,:,:2] *= np.sqrt(mass*1.e-6/(.97*abs(volume)))
        pts=pts@rz(heading).T
        mesh(p+'/Pulp',pts,f,'crumb' if mat=='ochre' else mat)
        for j in range(2+int(round(mass*9))):
            loc=pts[rng.integers(9,15),rng.integers(n)]
            width=min(.95,height*.22)*rng.uniform(.55,1.1)
            profile=[(0,-.35),(.98,-.12,.45),(.82,.16,.36),(0,.40)]
            lathe(p+'/Pore%d'%j,[tuple(k*width for k in row) for row in profile],
                  'ochre' if j%3 else 'rust',loc,rz(heading+rng.uniform(-35,35)),12)
def washer():
    for name in ['Plate00','Plate10','Plate11']:s.GetPrimAtPath('/World/'+name).SetActive(False)
    rack=PATHS['Rack0']
    for i in [5,7,9]:
        p=s.GetPrimAtPath(PATHS[NAMES[i]])
        p.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*P0[i]))
        if i==7:p.GetAttribute('xformOp:orient').Set(q(rx(90)))
    door=P.DriveAPI.Apply(s.GetPrimAtPath('/World/WashDoor/guide'),'angular')
    door.CreateTargetPositionAttr(-5.);door.CreateStiffnessAttr(.13);door.CreateMaxForceAttr(1.);door.CreateDampingAttr(.004)
    j=s.GetPrimAtPath(rack+'/guide')
    j.GetAttribute('physics:lowerLimit').Set(-.55)
    d=P.DriveAPI.Apply(j,'linear');d.CreateDampingAttr(21);d.CreateMaxForceAttr(6)
    s.GetPrimAtPath(rack+'/Panel_874').SetActive(False)
    for i in range(875,915):
        pin=s.GetPrimAtPath(rack+'/Pin_%d'%i)
        P.CollisionAPI.Apply(pin)
    # Two bearing tracks on the tub continue across the inside face of the open door.
    # The stock prismatic joint carries the vertical reaction of the paired runners.
    for k,x in enumerate([-.257,.257]):
        rod('/World/WashDoor/Track%d'%k,[x,.032,.009],[x,.032,.64],12,'brushed')
        rod('/World/CabinetWash/Track%d'%k,[x-.115,.074,.157],[x-.115,.58,.157],8,'brushed')
        for j,y in enumerate([-.184,.168]):
            path=rack+'/Runner%d%d'%(k,j)
            lathe(path,[(0,-63),(7,-63,22),(9,-61,24),(9,-56,25),(7,-51,24),(4,-48,14),(4,-5,13),(6,-3,14),(6,1,14),(0,2)],'wire',[x,y,0],power=.47)
            rod(path+'Pin',[x-.009,y,-.054],[x+.009,y,-.054],3.8,'chrome')
    for i,x in enumerate(XS):
        # Rubber rim pads bonded to the crown of longitudinal wires 900,
        # 906 and 912. Taper the ends between the guide pairs to shed water.
        pad=rack+'/RimPad%d'%i
        loc=[x+.115,-.097,0]
        lathe(pad,[(0,2.8),(8.6,2.8,40),(9.5,3.0,41.6),(9.9,3.7,42),
              (10,4.3,42.2),(10,7.4,42),(9.85,8.1,41.7),(9.5,8.65,41.1),
              (9,8.95,40.6),(8.5,9,40),(7.8,9,38),(0,9)],'rubber',loc,power=.36)
        box(pad+'Shape',[loc[0],loc[1],.0059],[.018,.079,.0062])
        for k,dx in enumerate([-.014,.014]):
            for j,y in enumerate([-.129,-.065]):
                path=rack+'/Guide%d%d%d'%(i,j,k)
                a=[x+.115+dx,y,.002];b=[a[0],y,.104]
                rod(path,a,b,3.1,'wire')
                rod(path+'Cap',[*b[:2],.097],[*b[:2],.106],3.5,'sage')
                box(path+'Shape',[a[0],y,.054],[.0063,.0063,.104])
    for j,x in enumerate([-.191,-.073]):
        rod(rack+'/Cradle%d'%j,[x,-.206,.017],[x,-.02,.017],3,'wire')
        box(rack+'/Rest%d'%j,[x,-.113,.017],[.006,.186,.006])
        for k,y in enumerate([-.206,-.02]):
            rod(rack+'/Foot%d%d'%(j,k),[x,y,0],[x,y,.017],3,'wire')
    p=model('tines',P0[6])
    joint(p,'X',rack,p,PIVOT,-90,0,.00035)
    rod(p+'/Hinge',[-.098,0,0],[.098,0,0],2.7,'chrome')
    for j,x in enumerate([-.095,.095]):
        rod(rack+'/Socket%d'%j,PIVOT+[x-.006,0,0],PIVOT+[x+.006,0,0],5,'rubber')
    for j,x in enumerate([-.080,-.04,0,.04,.080]):
        rod(p+'/Prong%d'%j,[x,0,0],[x,0,.107],2.6,'wire')
        rod(p+'/Tip%d'%j,[x,0,.101],[x,0,.11],3.1,'edge')
        box(p+'/Tooth%d'%j,[x,0,.055],[.0055,.0055,.11])
    p=model('arm',P0[8])
    joint(p,'Z',None,p,P0[8],-36000,36000,.000025)
    lathe(p+'/Swivel',[(0,-12),(23,-12),(25,-7),(25,9),(21,13),(16,14),(0,14)],'brushed')
    rod('/World/Spindle',P0[8]-[0,0,.033],P0[8]-[0,0,.012],16,'rubber')
    disc(p+'/Hub',0,.024,.026)
    for i in range(2):
        rot=rz(180*i)
        lathe(p+'/Flute%d'%i,[(0,16),(9,20,20),(10,48,20),(8,170,14),(6,213,12),(4,221,9),(0,223)],'wire',rot=rot@ry(90),power=.57)
        box(p+'/Wing%d'%i,rot@[.12,0,0],[.205,.028,.017],rot)
        for j in range(6):
            lathe(p+'/Jet%d%d'%(i,j),[(4,0),(4,3),(3,4),(1.6,4),(1.5,0)],'brushed',rot@[.043+j*.031,(-1)**j*.006,.008-.0006*j],n=24)
def build(file,refs):
    global s,mats
    mats={}
    s=Usd.Stage.CreateNew(str(Path(file).absolute()))
    base=Path(refs).resolve()/'runtime/scenes/kitchen_04/scene.usda'
    s.GetRootLayer().subLayerPaths=[os.path.relpath(base,Path(file).absolute().parent)]
    G.SetStageUpAxis(s,G.Tokens.z);G.SetStageMetersPerUnit(s,1)
    s.SetDefaultPrim(s.GetPrimAtPath('/World'))
    sc=P.Scene.Define(s,'/World/Gravity')
    sc.CreateGravityMagnitudeAttr(9.81);sc.CreateGravityDirectionAttr(v([0,0,-1]))
    for args in [('steel',(.59,.61,.62),.24,1),('brushed',(.29,.31,.32),.39,.93),('chrome',(.7,.73,.76),.135,1),('ivory',(.84,.77,.62),.19,0,.44),('blue',(.072,.19,.25),.21,0,.46),('foam',(.55,.72,.68),.23,0,.3),('sage',(.14,.34,.25),.345,0,.14),('wire',(.17,.19,.22),.29,.29),('rubber',(.028,.04,.048),.5),('edge',(.71,.16,.045),.39),('rust',(.34,.052,.013),.36,0,.3),('toast',(.48,.21,.044),.31,0,.36),('ochre',(.85,.48,.14),.26,0,.41),('liquid',(.28,.094,.019),.085,0,.95)]:
        material(*args)
    material('crumb',(.85,.48,.14),.32)
    washer();vessels();tools()
    from pxr import UsdLux
    for name,pos,width,height,intensity,rot in [
        ('Lintel',[-.115,.095,.536],.45,.054,6100,rx(25)),
        ('Back',[-.115,.57,.47],.42,.064,4750,rx(-51)),
        ('Side',[.157,.283,.47],.041,.29,4100,ry(50)),
        ('ArmLight',[-.373,.305,.209],.028,.245,2600,ry(-84)),
        ('WasteLight',[-.544,.197,1.39],.29,.24,1170,rx(-8)),
        ('CounterStrip',[-1.25,.36,1.63],.46,.095,2260,rx(-13))]:
        light=UsdLux.RectLight.Define(s,'/World/Inspection'+name)
        light.CreateWidthAttr(width);light.CreateHeightAttr(height);light.CreateIntensityAttr(intensity)
        light.CreateColorAttr(v([1.,.958,.89] if name == 'CounterStrip' else [.94,.96,1.]))
        place(light,pos,rot)
    # Grazing illumination from the worktop strip reaches the trough of
    # the pour and its shallow waves. The strip is fixed in the kitchen.
    strip=UsdLux.RectLight.Define(s,'/World/ReceiverWorkLight')
    strip.CreateWidthAttr(.34);strip.CreateHeightAttr(.065);strip.CreateIntensityAttr(3300.)
    strip.CreateColorAttr(v([1.,.96,.88]))
    origin=BOWL+np.array([.41,-.15,.43])
    up=(origin-(BOWL+[0,0,.065]));up/=np.linalg.norm(up)
    right=np.cross([0.,0.,1.],up);right/=np.linalg.norm(right)
    place(strip,origin,np.column_stack((right,np.cross(up,right),up)))
    shaping=UsdLux.ShapingAPI.Apply(strip.GetPrim())
    shaping.CreateShapingConeAngleAttr(37.);shaping.CreateShapingConeSoftnessAttr(.65)
    for path in ['pool','jet','recovered']:
        fluid_mesh = mesh('/World/'+path,[[0,0,0]]*4,[[0,1,2,3]],'liquid',False)
        G.PrimvarsAPI(fluid_mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, G.Tokens.vertex)
        if path == 'jet':
            fluid_mesh.SetNormalsInterpolation('vertex')
    for i,name in enumerate(NAMES):
        p=s.GetPrimAtPath(PATHS[name])
        P.RigidBodyAPI.Apply(p)
        mass=P.MassAPI.Apply(p);mass.CreateMassAttr(float(M[i]));mass.CreateCenterOfMassAttr(v(COM[i]))
        mass.CreateDiagonalInertiaAttr(v(J[i]));mass.CreatePrincipalAxesAttr(q(I))
    s.GetRootLayer().Save()
    s=None
