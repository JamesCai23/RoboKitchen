"""Native authored geometry. Only fluid mesh points change after attachment."""
from pathlib import Path
from .plant import *
from .wet import FreeSurface,Caps,PinchOff
from .linen import Cotton
from pxr import Usd,UsdPhysics,UsdGeom,UsdLux,UsdShade,Sdf,Gf,Vt
from math import cos,sin,pi
from scipy.interpolate import CubicSpline
DATA=Path('../references/runtime').resolve()
SCENE=DATA/'scenes/kitchen_08/scene.usda'
TAU=2*pi

def material(s,name,rgb,rough,metal=0.,alpha=1.,ior=1.5):
    m=UsdShade.Material.Define(s,'/Top/Materials/'+name)
    shader=UsdShade.Shader.Define(s,m.GetPath().AppendChild('Preview'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    for n,v in [('metallic',metal),('roughness',rough),('opacity',alpha),('ior',ior)]:
        shader.CreateInput(n,Sdf.ValueTypeNames.Float).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return m
def wet_bead(s):
    # Tiny, closed caps. A surface cutout underestimates the amount of
    # substrate visible through the centre. Use the clear dielectric BSDF
    # bundled with Kit and an actual water-to-counter exit face. The
    # Preview shader remains for USD readers without an MDL backend.
    m=material(s,'SessileWater',(.996,.999,.999),.014,0.,.012,1.333)
    glass=UsdShade.Shader.Define(s,m.GetPath().AppendChild('Liquid'))
    glass.CreateImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    glass.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
    glass.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    glass.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.996,.999,.999))
    glass.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(1.333)
    glass.CreateInput('frosting_roughness',Sdf.ValueTypeNames.Float).Set(.014)
    glass.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False)
    glass.CreateInput('enable_opacity',Sdf.ValueTypeNames.Bool).Set(False)
    output=glass.CreateOutput('out',Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput('mdl').ConnectToSource(output)
    return m

def bead_reflection(s, mesh):
    # A narrow overhead strip reflected by the real dielectric. Link the
    # specular light just to the water caps, with no diffuse contribution.
    strip=UsdLux.RectLight.Define(s,'/Top/BeadStrip')
    strip.CreateWidthAttr(.38)
    strip.CreateHeightAttr(.085)
    strip.AddTranslateOp().Set(Gf.Vec3d(-.22,-1.83,1.99))
    light=UsdLux.LightAPI(strip.GetPrim())
    light.CreateColorAttr(Gf.Vec3f(.93,.97,1.))
    light.CreateIntensityAttr(12500.)
    light.CreateDiffuseAttr(0.)
    link=light.GetLightLinkCollectionAPI()
    link.CreateIncludeRootAttr(False)
    link.CreateIncludesRel().SetTargets([mesh.GetPath()])

def bind(p,m):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(m)

def mesh(s,path,m,points,faces,smooth=False):
    g=UsdGeom.Mesh.Define(s,path)
    g.CreateDoubleSidedAttr(True)
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    setpoints(g,points)
    if smooth:
        p=np.asarray(points)
        f=np.asarray(faces)
        n=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
        normals=np.zeros_like(p,dtype=float)
        for i in range(f.shape[1]):np.add.at(normals,f[:,i],n)
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype('f')))
        g.SetNormalsInterpolation('vertex')
    bind(g.GetPrim(),m)
    return g
def setpoints(g,points):
    a=np.ascontiguousarray(points,dtype=np.float32)
    g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(a))
    g.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([a.min(0),a.max(0)])))
def rings(n,q,closed=False):
    return [[i*n+j,i*n+(j+1)%n,((i+1)%q)*n+(j+1)%n,((i+1)%q)*n+j] for i in range(q if closed else q-1) for j in range(n)]
def lathe(s,path,m,profile,n=96):
    points=[(r*cos(i*TAU/n),r*sin(i*TAU/n),z) for r,z in profile for i in range(n)]
    return mesh(s,path,m,points,rings(n,len(profile),True),True)
def handle(s,path,m,r,h,side,scale=1.):
    p=[]
    for a in np.linspace(0,pi,36):
        x=side*(r-.001+scale*.04*sin(a))
        z=.55*h+.022*cos(a)
        dx=side*scale*.04*cos(a);dz=-.022*sin(a);d=hypot(dx,dz)
        for u in np.arange(16)*TAU/16:
            p.append((x-.0065*cos(u)*dz/d,.009*sin(u),z+.0065*cos(u)*dx/d))
    return mesh(s,path,m,p,rings(16,36),True)
# Engraved stroke glyphs in millimetre space. Numeric heights derive from cavity area.
# Each point is (x,z) on a 6 by 10 type grid.
GLYPHS={'0':[(1,0),(0,2),(0,8),(1,10),(5,10),(6,8),(6,2),(5,0),(1,0)],
        '1':[(0,8),(3,10),(3,0)],'2':[(0,8),(1,10),(5,10),(6,8),(6,6),(0,0),(6,0)],
        '3':[(0,10),(6,10),(3,6),(6,5),(6,2),(5,0),(0,0)],
        '4':[(5,0),(5,10),(0,3),(7,3)],'5':[(6,10),(0,10),(0,5),(5,5),(6,4),(6,1),(5,0),(0,0)],
        '6':[(6,10),(2,10),(0,7),(0,1),(1,0),(5,0),(6,1),(6,4),(5,5),(0,5)],
        '7':[(0,10),(6,10),(1,0)],'8':[(1,5),(0,6),(0,9),(1,10),(5,10),(6,9),(6,6),(5,5),(1,5),(0,4),(0,1),(1,0),(5,0),(6,1),(6,4),(5,5)],
        '9':[(6,5),(1,5),(0,6),(0,9),(1,10),(5,10),(6,9),(6,1),(5,0),(0,0)]}

def printmarks(s,k,looks):
    r=R[k]+.0033
    for red in (False,True):
        points=[];faces=[]
        def line(x,z,x2,z2,width):
            d=hypot(x2-x,z2-z)
            dx=-(z2-z)*width/2/d;dz=(x2-x)*width/2/d
            base=len(points)
            for u,v in ((x-dx,z-dz),(x2-dx,z2-dz),(x2+dx,z2+dz),(x+dx,z+dz)):
                points.append((-r*sin(u/r),r*cos(u/r),v))
            faces.append([base,base+1,base+2,base+3])
        def stroke(x,z,x2,z2,width):
            n=max(1,int(abs(x2-x)/.003))
            for j in range(n):line(x+(x2-x)*j/n,z+(z2-z)*j/n,x+(x2-x)*(j+1)/n,z+(z2-z)*(j+1)/n,width)
        target=TARGET.get(k, TARGET[ASSIGN[k]]-INITIAL[ASSIGN[k]] if k in ASSIGN else 0)
        ticks=set(range(25,int((H[k]-.012)*pi*R[k]**2*1e6),25))|{int(target)}
        for v in sorted(ticks):
            if (v==target)!=red:continue
            z=level(R[k],v)
            if not red and abs(v-target)<15:continue
            major=v%100==0 or red
            middle=k in POTS and not major and v%50==0
            stroke(-.014 if major else -.005,z,.012 if red else .008 if middle else .003,z,.00145 if red else .00068)
            if not major and not middle or not red and abs(v-target)<65:continue
            size=.00065 if red else .00040 if middle else .00048
            for i,ch in enumerate(str(v)):
                # Alternate labels across the column every 50 mL on
                # the large bores. The 25 mL minor ticks stay unnumbered.
                a=GLYPHS[ch];x=.010+i*size*8 if middle else -.016-(3-i)*size*8
                for p,q in zip(a[:-1],a[1:]):stroke(x+p[0]*size,z+(p[1]-5)*size,x+q[0]*size,z+(q[1]-5)*size,size*1.25)
        mesh(s,PATHS[k]+('/Target' if red else '/Scale'),looks['red' if red else 'ink'],points,faces)
def fixture(s,k,looks):
    path=PATHS[k]
    r=R[k];h=H[k];b=r+.003
    p=UsdGeom.Xform.Define(s,path).GetPrim()
    x=UsdGeom.Xformable(p)
    x.AddTranslateOp().Set(Gf.Vec3d(*HOME[k])+Gf.Vec3d(0,0,.0001))
    x.AddOrientOp().Set(Gf.Quatf(1))
    UsdPhysics.RigidBodyAPI.Apply(p)
    # Keep bevel normals localized to the rolled edges. On the long
    # cylindrical walls the normals of the two interfaces must be parallel.
    lathe(s,path+'/Glass',looks['glass'],[(.0001,0),(b-.004,0),(b-.001,.001),
        (b,.003),(b,.0038),(b,h-.0018),(b,h-.001),(b-.0008,h),(r+.0008,h),
        (r,h-.001),(r,h-.0018),(r,.0098),(r,.009),(r-.001,.007),(r-.003,.006),(.0001,.006)],144)
    lathe(s,path+'/Foot',looks['steel'],[(b-.005,0),(b,0),(b+.0005,.001),(b+.0005,.004),(b,.005),(b-.005,.005)])
    lathe(s,path+'/Rim',looks['steel'],[(r-.0006,h-.002),(b+.00035,h-.002),(b+.001,h),(b,h+.001),(r+.0001,h+.001),(r-.0006,h)])
    for side in (-1,1):handle(s,path+('/Left' if side<0 else '/Right'),looks['steel'],b,h,side,.84)
    c=UsdGeom.Cylinder.Define(s,path+'/BaseCollider')
    c.CreateRadiusAttr(b);c.CreateHeightAttr(.006)
    c.AddTranslateOp().Set((0,0,.003));c.CreateVisibilityAttr('invisible')
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    for i in range(24):
        a=i*TAU/24
        c=UsdGeom.Cube.Define(s,path+'/Wall%02d'%i)
        c.CreateSizeAttr(1);c.CreateVisibilityAttr('invisible')
        c.AddTranslateOp().Set(((r+.0015)*cos(a),(r+.0015)*sin(a),.5*(h+.006)))
        c.AddRotateZOp().Set(i*15)
        c.AddScaleOp().Set((.003,2*pi*(r+.0015)/24,h-.006))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())

def prepare(s):
    from pxr import PhysxSchema
    if not any(p.IsA(UsdPhysics.Scene) for p in s.Traverse()):
        scene=UsdPhysics.Scene.Define(s,'/World/TopUpGravity')
        settings=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        settings.CreateEnableGPUDynamicsAttr(False)
        settings.CreateBroadphaseTypeAttr('MBP')
        scene.CreateGravityMagnitudeAttr(G);scene.CreateGravityDirectionAttr((0,0,-1))
    UsdGeom.Xform.Define(s,'/Top')
    looks={'glass':material(s,'Borosilicate',(.86,.912,.925),.005,0.,.014,1.035),
        'steel':material(s,'Nickel',(.56,.59,.6),.216,.92),
        'ink':material(s,'Print',(.018,.035,.049),.29),
        'red':material(s,'Enamel',(.62,.035,.009),.28),
        'water':material(s,'Water',(.69,.83,.882),.018,0.,.118,1.333),
        'bead':wet_bead(s),
        'jet':material(s,'RunningWater',(.83,.925,.965),.013,0.,.087,1.333),
        'pour':material(s,'PouredWater',(.88,.954,.984),.043,0.,.055,1.333),
        # The sub-millimetre curved edge uses the dark grazing reflection
        # approximation. The rest of the free surface stays transmissive.
        'edge':material(s,'Meniscus',(.073,.137,.165),.068,.17,1.,1.333)}
    for k,v in zip(TOOLS,('glass_jug','graduate','dry_pad')):
        parent=PATHS[k].rsplit('/',1)[0]
        prim=UsdGeom.Xform.Define(s,parent).GetPrim()
        prim.GetReferences().AddReference(str(DATA/('assets/en_08m_'+v+'/model.usdc')))
        body=s.GetPrimAtPath(PATHS[k])
        body.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*HOME[k])+Gf.Vec3d(0,0,.00015))
        if k!='pad':
            # The source VolumePrint is a generic reverse-facing plate. Our curved,
            # area-calibrated scale replaces that artwork before physical attachment.
            s.GetPrimAtPath(PATHS[k]+'/VolumePrint').SetActive(False)
            bind(s.GetPrimAtPath(PATHS[k]+'/shell'),looks['glass'])
        if k=='jug':handle(s,PATHS[k]+'/Grip',looks['glass'],R[k]+.003,H[k],-1,.77)
    for k in POTS:fixture(s,k,looks)
    for k in R:printmarks(s,k,looks)
    # The stock worktop has a 20 mm contact margin which flags every vertical wall
    # even when it is 6 mm clear. Reduce prediction margin only, preserving the rest plane.
    for prim in Usd.PrimRange(s.GetPrimAtPath('/World/Rinse')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.00070)
    for k in M:
        body=s.GetPrimAtPath(PATHS[k])
        api=UsdPhysics.MassAPI.Apply(body)
        api.CreateCenterOfMassAttr((0.,0.,C[k]))
        api.CreateMassAttr(M[k])
        if k=='pad':inertia=(.00007,.00008,.000144)
        else:
            r=R[k]+.0015
            I=M[k]*(r*r*.5+H[k]**2/12)
            inertia=(I,I,M[k]*r*r*.89)
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        for prim in Usd.PrimRange(body):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                col=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                col.CreateRestOffsetAttr(0.);col.CreateContactOffsetAttr(.00055)
    return looks

def change(g,points,faces):
    if not points:
        if g.GetVisibilityAttr().Get()!='invisible':g.GetVisibilityAttr().Set('invisible')
        return
    if g.GetVisibilityAttr().Get()=='invisible':g.GetVisibilityAttr().Set('inherited')
    g.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
    g.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    setpoints(g,points)
def blank(s,path,m):
    g=mesh(s,path,m,[(0.,0.,0.)]*3,[[0,1,2]])
    g.GetVisibilityAttr().Set('invisible')
    return g
def ellipsoid(pts,faces,pos,r,ratio=1.,n=9,j=6):
    off=len(pts)
    x,y,z=pos
    for i in range(j):
        a=(i/(j-1)-.5)*pi
        for q in range(n):
            b=TAU*q/n
            b+=.12*sin(3*b+x*177.)
            pts.append((x+r*cos(a)*cos(b),y+r*cos(a)*sin(b),z+r*ratio*sin(a)))
    faces.extend([[v+off for v in face] for face in rings(n,j)])
class Surfaces:
    def __init__(self,s,looks):
        self.body={}
        self.free={}
        self.n=72
        self.sections={k:FreeSurface(k,self.n)for k in R}
        for k in R:
            self.body[k]=blank(s,PATHS[k]+'/Water',looks['water'])
            self.free[k]=blank(s,PATHS[k]+'/ContactLine',looks['edge'])
            if k in POTS:
                self.body[k].CreateNormalsAttr()
                self.body[k].SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        self.streams={k:blank(s,'/Top/Flow_'+k,looks['pour' if k in ASSIGN else 'jet']) for k in ('tap','jug','cup','jug_film','cup_film','tap_b')}
        self.pools=blank(s,'/Top/Beads',looks['bead'])
        bead_reflection(s,self.pools)
        # Direct-light visibility in glass is a binary blocker in this
        # real-time path. Millimetres of uncoloured water transmit almost
        # all direct illumination. Approximate that one segment with
        # straight, unattenuated shadow rays for free droplets and the
        # two short pouring arcs only. Keep both visible refractive
        # interfaces, depth tests and all shadows from the surroundings.
        for g in (self.pools,self.streams['jug'],self.streams['cup']):
            v=UsdGeom.PrimvarsAPI(g.GetPrim()).CreatePrimvar(
                'doNotCastShadows',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant)
            v.Set(True)
        self.cloth=Cotton(s,PATHS['pad'])
        self.fixed={}
        self.active=set()
        self.at_rest={}
        self.jet_grid={'tap':(24,28),'tap_b':(24,28),'jug':(56,84),'cup':(56,84)}
        self.jet_phi={k:(TAU/n)*np.arange(n)[None,:] for k,(n,_) in self.jet_grid.items()}
        self.contacts={}
        self.breakup=PinchOff()
        self.separate=set()
        self.ends={}
        self.caps=Caps()
        size=self.caps.n*self.caps.q
        self.pool_xyz=np.zeros((80*size,3),dtype=np.float32)
        self.pool_normals=self.pool_xyz.copy()
        self.pool_normals[:,2]=1.
        faces=rings(self.caps.n,self.caps.q)
        # Do not connect the two coincident rim rings. One belongs to the
        # liquid-stone underside and the other to the curved free boundary.
        del faces[self.caps.n:2*self.caps.n]
        change(self.pools,self.pool_xyz.tolist(),[[i*size+v for v in f]for i in range(80)for f in faces])
        self.pools.CreateNormalsAttr()
        self.pools.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self.pools.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(self.pool_normals))
        for src,g in self.streams.items():
            if src.endswith('film'):
                n=35*9
                faces=[[q+i*35 for q in f] for i in range(9) for f in rings(7,5)]
            else:
                angles,stations=self.jet_grid[src]
                n=angles*stations
                faces=rings(angles,stations)
                g.CreateNormalsAttr()
                g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            self.fixed[src]=np.zeros((n,3),dtype=np.float32)
            change(g,self.fixed[src].tolist(),faces)
    def jet(self,src,g,ds,receiver):
        # Keep the particle transport causal. Interpolate only inside this
        # exposure, through the actual parcel positions between lip and catch.
        if len(ds)==1:
            p,u,m,T,name=ds[0]
            ds=ds+[[p+.002*u/max(1.e-6,np.linalg.norm(u)),u,m,T,name]]
        p=np.array([d[0] for d in ds])
        v=np.array([d[1] for d in ds])
        flux=np.array([d[2]*1.e-6/DT for d in ds])
        speed=np.maximum(.3,np.linalg.norm(v,axis=1))
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        if s[-1]<1.e-6:
            self.fixed[src].fill(0.)
            setpoints(g,self.fixed[src])
            return
        arc=np.linspace(0.,s[-1],self.jet_grid[src][1])
        if src in INLETS:
            centers=np.column_stack([np.interp(arc,s,x) for x in p.T])
            area=np.interp(arc,s,flux/speed)[:,None]
            phase=3.5*np.interp(arc,s,speed)[:,None]
        else:
            # Curvature changes at packet boundaries can refract the same
            # wall into a false shoulder. Interpolate the measured states
            # with continuous second derivatives. Log area stays positive
            # and the area at each station remains precisely Q/speed.
            keep=np.r_[True,np.diff(s)>0.]
            samples=np.column_stack((p,np.log(flux/speed),speed))
            curve=CubicSpline(s[keep],samples[keep],axis=0,bc_type='natural')
            profile=curve(arc)
            centers=profile[:,:3]
            area=np.exp(profile[:,3:4])
            phase=3.5*profile[:,4:5]
        # Right-handed frame along the jet. The arm of the vessel and the
        # actual flight path control the bend. Normals point into the air.
        tangent=np.gradient(centers,axis=0) if src in INLETS else curve(arc,1)[:,:3]
        def normalise(x):return x/np.maximum(1.e-10,np.linalg.norm(x,axis=-1,keepdims=True))
        tangent=normalise(tangent)
        side=normalise(np.cross(tangent,np.array([0.,1.,0.])))
        across=np.cross(tangent,side)
        theta=self.jet_phi[src]
        a=arc[:,None]
        # A lip sheet rounds out as it falls. Surface fluting responds to
        # the measured acceleration; normalize every section to Q/|v|.
        # A wetted arc leaves the rolled edge as a sheet. Its major
        # diameter cannot exceed the wet mouth, even at peak discharge.
        oval=1.
        if src not in INLETS:
            lip=1.+.51*np.exp(-a/.021)+.55*np.exp(-a/.095)
            limit=np.maximum(1.,.80*R[src]/np.sqrt(np.maximum(1.e-12,area)/pi))
            oval=np.maximum(1.,.5*(lip+limit-np.hypot(lip-limit,.055)))
        c,d,e=(.061,.032,.021) if src in INLETS else (.032,.014,.007)
        flute=1.+c*np.sin(3*theta+phase)+d*np.cos(5*theta-phase*.7)+e*np.sin(7*theta+2*phase)
        x=flute*np.cos(theta)/oval
        y=flute*np.sin(theta)*oval
        polygon=.5*np.sum(x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1),axis=1,keepdims=True)
        factor=np.sqrt(area/polygon)
        rings3=centers[:,None,:]+(factor*x)[:,:,None]*side[:,None,:]+(factor*y)[:,:,None]*across[:,None,:]
        if receiver is not None:
            dst,base,A=receiver
            pool=self.sections[dst]
            local=(rings3[-1]-base)@A
            xyz=local.copy()
            xyz[:,2]=pool.height(local[:,:2])
            offset=xyz@A.T+base-rings3[-1]
            # Blend over the last few diameters rather than folding the
            # final strip when the impact hollow is deeper than one strip.
            span=max(.019,2.5*np.max(abs(offset[:,2])))
            u=np.clip(1.-(s[-1]-arc)/span,0.,1.)
            rings3+=((3.-2.*u)*u**2)[:,None,None]*offset[None,:,:]
            hit=(rings3[-1].astype('f').astype(float)-base)@A
            residual=hit[:,2]-pool.height(hit[:,:2])
            self.contacts[src]=dict(receiver=dst,edge_gap_mm=float(1000*np.max(abs(residual))),
                terminal_min_z_mm=float(1000*hit[:,2].min()),terminal_max_z_mm=float(1000*hit[:,2].max()))
        elif src in INLETS and len(ds)>2 and ds[-1][1][2]<0.:
            rings3[-1,:,2]=centers[-1,2]
        around=np.roll(rings3,-1,axis=1)-np.roll(rings3,1,axis=1)
        normals=normalise(np.cross(around,np.gradient(rings3,axis=0)))
        self.fixed[src][:]=rings3.reshape(-1,3)
        setpoints(g,self.fixed[src])
        g.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals.reshape(-1,3),dtype='f')))
    def set_pool_normals(self,k,a):
        # Smooth the disturbed top only. The wall and floor meet at a
        # right angle and must not inherit the slope of the adjacent face.
        n=self.n
        points=a.reshape(-1,n,3)
        top=points[3:]
        around=np.roll(top,-1,axis=1)-np.roll(top,1,axis=1)
        normals=np.cross(around,np.gradient(top,axis=0))
        normals/=np.maximum(1.e-14,np.linalg.norm(normals,axis=2,keepdims=True))
        normals[-1]=normals[-1].mean(axis=0)
        normals[-1]/=np.linalg.norm(normals[-1,0])
        wall=points[1].copy()
        wall[:,2]=0.
        wall/=np.linalg.norm(wall,axis=1,keepdims=True)
        faces=np.empty((len(points)-1,n,4,3),dtype='f')
        faces[0]=faces[-1]=(0.,0.,-1.)
        faces[1,:,0]=faces[1,:,3]=wall
        faces[1,:,1]=faces[1,:,2]=np.roll(wall,-1,axis=0)
        faces[2:-1,:,0]=normals[:-1]
        faces[2:-1,:,1]=np.roll(normals[:-1],-1,axis=1)
        faces[2:-1,:,2]=np.roll(normals[1:],-1,axis=1)
        faces[2:-1,:,3]=normals[1:]
        self.body[k].GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(faces.reshape(-1,3)))
    def water(self,k,fluid,pose):
        section=self.sections[k]
        A=pose[k][2];v=fluid.v[k]
        if v<.015:
            self.at_rest[k]=None
            section.witness=None
            for g in (self.body[k],self.free[k]):change(g,[],[])
            return
        angle=atan2(-A[2,0],A[2,2])
        quiet=not fluid.impacts[k] and (k in POTS or (abs(angle)<.008 and fluid.agitation[k]<1.e-7))
        if quiet and self.at_rest.get(k)==v:return
        self.at_rest[k]=v if quiet else None
        a,b=section.solve(fluid,angle)
        if k in POTS:self.set_pool_normals(k,a)
        for g,points,closed in ((self.body[k],a,True),(self.free[k],b,False)):
            if g.GetVisibilityAttr().Get()=='invisible':
                faces=rings(self.n,len(points)//self.n,closed)
                if closed:del faces[2*self.n:3*self.n]
                change(g,points.tolist(),faces)
            else:setpoints(g,points)
    def witness(self):
        return dict(bodies={k:v.witness for k,v in self.sections.items()},caps_xy_ml_rmm_hmm_meshml=self.caps.witness,
                    cotton=self.cloth.witness,intersections=self.contacts,free_drops=self.ends)
    def sync(self,fluid,pose):
        for k in R:self.water(k,fluid,pose)
        self.contacts={}
        self.ends={}
        for src,g in self.streams.items():
            ds=[d for d in reversed(fluid.drops) if d[4]==src]
            if not ds and src not in self.active:continue
            if ds:self.active.add(src)
            else:self.active.discard(src)
            if src in self.separate:
                # Restore the original topology when this thread clears
                # or the lip supplies a new continuous stream.
                self.separate.remove(src)
                self.fixed[src].fill(0.)
                change(g,self.fixed[src].tolist(),rings(*self.jet_grid[src]))
                n=np.zeros_like(self.fixed[src]);n[:,2]=1.
                g.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(n))
            pts=[];faces=[]
            receiver=None
            if ds and not src.endswith('film'):
                p0,u0,m0,t0,n0=ds[0]
                if src in INLETS:
                    index,tip=INLETS[src]
                    if fluid.faucet[index]>0:ds.insert(0,[tip,u0,m0,t0,n0])
                else:
                    p,q,A,_,_=pose[src]
                    mouth=p+A@np.array([R[src]+.003,0.,H[src]])
                    if np.linalg.norm(mouth-p0)<.018:ds.insert(0,[mouth,u0,m0,t0,n0])
                    elif self.breakup.unstable(ds,fluid.since_flow[src]):
                        # The last packets have detached. Do not bridge
                        # their air gaps or extend a dry lip to a future hit.
                        k=min(POTS,key=lambda key:np.linalg.norm((pose[key][0]-ds[-1][0])[:2]))
                        center,_,B,_,_=pose[k]
                        points,normals,faces,witness=self.breakup.solve(
                            ds,fluid.since_flow[src],self.sections[k],center,B)
                        change(g,points.tolist(),faces)
                        g.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype('f')))
                        self.separate.add(src)
                        self.ends[src]=witness
                        continue
                # Continue the last moving parcel to the surface currently intercepting it.
                if ds:
                    p1,u1,m1,t1,n1=ds[-1]
                    for name in (ASSIGN if src in INLETS else POTS):
                        rest=pose[name][0]
                        if hypot(*(rest-p1)[:2])<R[name]:
                            z=rest[2]+level(R[name],fluid.v[name])
                            # Clip the last fluid segment to the receiving
                            # plane only if this parcel reaches it in one substep.
                            vdown=-u1[2]
                            gap=p1[2]-z
                            if 0<gap<=(vdown+G*DT)*DT:
                                dt=(sqrt(vdown**2+2*G*gap)-vdown)/G
                                contact=p1+u1*dt
                                contact[2]=z
                                if hypot(*(rest-contact)[:2])<R[name]:
                                    ds.append([contact,u1,m1,t1,n1])
                                    if name in POTS:receiver=(name,rest,pose[name][2])
                            break
                    else:
                        # A free vertical jet continues to the mouth only when
                        # its current flight step reaches the sink plane.
                        if src in INLETS and 0 < p1[2]-TOP <= (-u1[2]+G*DT)*DT:
                            contact=p1.copy()
                            contact[2]=TOP
                            ds.append([contact,u1,m1,t1,n1])
            if src.endswith('film'):
                for j,(p,u,m,T,name) in enumerate(ds):
                    ellipsoid(pts,faces,p,(m*1e-6*.2387/1.45)**(1/3),1.45,7,5)
            elif ds:
                self.jet(src,g,ds,receiver)
                continue
            a=self.fixed[src]
            if pts:
                assert len(pts)<=len(a)
                a[:len(pts)]=pts
                if src.endswith('film'):a[len(pts):]=0.
                else:a[len(pts):]=pts[-1]
            else:a.fill(0.)
            setpoints(g,a)
        self.cloth.sync(fluid)
        caps=self.caps.solve(fluid.route)
        if caps is not None:
            pts,normals=caps
            assert len(pts)<=len(self.pool_xyz)
            self.pool_xyz[:len(pts)]=pts
            self.pool_xyz[len(pts):]=0.
            self.pool_normals[:len(pts)]=normals
            setpoints(self.pools,self.pool_xyz)
            self.pools.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(self.pool_normals))
