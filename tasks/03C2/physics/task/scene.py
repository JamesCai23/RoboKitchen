"""Native geometry, material regions and support colliders for 03C2."""
from spec import *
from pxr import Gf, Sdf, UsdGeom as U, UsdPhysics as P, UsdShade as S, Vt, UsdLux
from scipy.spatial import cKDTree
from math import pi

ROOT='/World/ToastTask'
def v(a): return Gf.Vec3f(*map(float,a))
def pts(a): return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,np.float32))
def shift(geom,pos): geom.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
def surface(stage,name,col,rough,metal=0,vertex=False):
    path=ROOT+'/Looks/'+name
    m=S.Material.Define(stage,path); s=S.Shader.Define(stage,path+'/surface')
    s.CreateIdAttr('UsdPreviewSurface')
    diffuse=s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
    diffuse.Set(v(col));s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    if vertex:
        r=S.Shader.Define(stage,path+'/grain');r.CreateIdAttr('UsdPrimvarReader_float3')
        r.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        diffuse.ConnectToSource(r.ConnectableAPI(),'result')
    if name=='grain':
        reader=S.Shader.Define(stage,path+'/rough')
        reader.CreateIdAttr('UsdPrimvarReader_float')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('crumbRoughness')
        s.GetInput('roughness').ConnectToSource(reader.ConnectableAPI(),'result')
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    return m
def bind(g,m): S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
def collision(g):
    from pxr import PhysxSchema
    P.CollisionAPI.Apply(g.GetPrim())
    a=PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
    a.CreateContactOffsetAttr(.00045);a.CreateRestOffsetAttr(0.)
def box(stage,path,pos,size,mat=None,collide=False):
    g=U.Cube.Define(stage,path);g.CreateSizeAttr(1.);shift(g,pos)
    g.AddScaleOp().Set(v(size))
    if mat: bind(g,mat)
    else: g.CreateVisibilityAttr('invisible')
    if collide: collision(g)
    return g
def mesh(stage,path,p,faces,mat):
    g=U.Mesh.Define(stage,path);g.CreatePointsAttr(pts(p))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True);bind(g,mat)
    return g
def rings(stage,path,profile,mat,n=80,pos=(0,0,0),oval=(1,1),angles=(0,2*pi)):
    a=np.linspace(*angles,n,endpoint=angles!=(0,2*pi))
    closed=angles==(0,2*pi); p=[]
    for r,z in profile:
        p.extend(np.column_stack([r*np.cos(a)*oval[0],r*np.sin(a)*oval[1],np.full(n,z)])+pos)
    f=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j)
       for i in range(len(profile)-1) for j in range(n if closed else n-1)]
    return mesh(stage,path,p,f,mat)
def polygon(stage,path,outline,z0,z1,mat):
    n=len(outline);p=[[x,y,z] for z in [z0,z1] for x,y in outline]
    return mesh(stage,path,p,[list(reversed(range(n))),list(range(n,2*n))]+[
        [i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)],mat)
def grid_faces(nx,ny):
    q=np.arange(nx*ny).reshape(ny,nx)
    return np.stack([q[:-1,:-1],q[:-1,1:],q[1:,1:],q[1:,:-1]],-1).reshape(-1,4)
def grid_patch(stage,path,size,z,mat,n=29):
    x,y=np.meshgrid(np.linspace(-size[0]/2,size[0]/2,n),np.linspace(-size[1]/2,size[1]/2,n))
    p=np.stack([x,y,np.full_like(x,z)],-1).reshape(-1,3)
    return mesh(stage,path,p,grid_faces(n,n),mat),p

class Kitchen:
    def __init__(self,stage):
        from pxr import PhysxSchema
        self.roughness={};self.paste_mesh={};self.raw_surface={};self.s=stage;self.faces={};self.fill={};self.drops={};self.stock={};self.paths={}
        self.roots={};self.static={}
        # Anchor unrelated furnishings and remove the idle duplicate turner.
        for p in list(stage.Traverse()):
            if p.HasAPI(P.RigidBodyAPI): P.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
            if p.IsA(P.Joint): P.Joint(p).CreateJointEnabledAttr(False)
        for name in ['Turner','WireTray','RiceBowl']:
            stage.GetPrimAtPath('/World/'+name).SetActive(False)
        pan=U.Xformable(stage.GetPrimAtPath('/World/FryPan'))
        pan.AddScaleOp().Set(v((1.85,1.85,1.85)))
        self.paths['/World/FryPan']='pan'
        self.paths['/World/Lab']='room'
        sc=P.Scene.Define(stage,'/World/physics');sc.CreateGravityDirectionAttr(v((0,0,-1)));sc.CreateGravityMagnitudeAttr(G)
        ps=PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim());ps.CreateEnableGPUDynamicsAttr(False)
        ps.CreateBroadphaseTypeAttr('MBP');ps.CreateSolverTypeAttr('TGS')
        U.Xform.Define(stage,ROOT)
        colors={'grain':((.85,.72,.51),.66),'crust':((.44,.193,.049),.67),
                'steel':((.59,.63,.65),.28),'walnut':((.16,.060,.021),.4),
                'enamel':((.84,.85,.80),.27),'rim':((.028,.117,.230),.27),
                'jam':((.164,.0028,.009),.20),'nut':((.456,.161,.025),.37),
                'cream':((.91,.753,.431),.18),'custard':((.92,.46,.068),.145),
                'shell':((.81,.59,.39),.52),'shell2':((.71,.44,.26),.56),
                'white':((.9,.82,.54),.24),'yolk':((1.,.27,.015),.24),
                'paper':((.9,.89,.85),.86),'milk':((.93,.91,.80),.25),
                'sugar':((.91,.87,.79),.82),'cinnamon':((.27,.09,.03),.78),
                'vanilla':((.17,.058,.023),.3),'salt':((.85,.86,.85),.70),
                'oil':((.63,.47,.088),.15),'green':((.12,.31,.14),.45)}
        self.m={k:surface(stage,k,c,r,metal=.91 if k=='steel' else 0.,vertex=k in ('grain','crust','custard')) for k,(c,r) in colors.items()}
        self.make_stations()
        for i,name in enumerate(NAMES): self.body(i,name)
        # Pore centres and shapes continue across both sides of every knife cut.
        rng=np.random.default_rng(322);self.cells=rng.uniform([-.056,-.064,-.002],[.056,.064,.058],(24500,3))
        self.radius=np.clip(rng.lognormal(-7.25,.50,len(self.cells)),.00022,.00235)
        self.tree=cKDTree(self.cells*[1,1,1.24])
        # Same irregular thermal contact and crumb grain on both cut halves.
        self.loaf_noise=[rng.normal(size=(n,n,n//2+1)) for n in (15,48,124)]
        for i in range(8): self.bread(i)
        for i in range(8,12): self.crust(i)
        for j in range(4): self.egg(j)
        for name in TOOLS: self.tool(name)
        self.cam=U.Camera.Define(stage,ROOT+'/Camera');self.op=self.cam.AddTransformOp()
        self.cam.CreateHorizontalApertureAttr(36.);self.cam.CreateVerticalApertureAttr(20.25)
        self.cam.CreateClippingRangeAttr((.008,20.));self.cam.CreateFocalLengthAttr(39.)
        light=UsdLux.RectLight.Define(stage,ROOT+'/Softbox')
        light.CreateWidthAttr(1.2);light.CreateHeightAttr(.8);light.CreateIntensityAttr(1200.)
        shift(light,(.98,-.28,2.28))
    def body(self,i,name):
        from pxr import PhysxSchema
        path=ROOT+'/Bodies/'+name
        body=U.Xform.Define(self.s,path);shift(body,START[i]);body.AddOrientOp().Set(Gf.Quatf(1.))
        P.RigidBodyAPI.Apply(body.GetPrim());m=P.MassAPI.Apply(body.GetPrim());m.CreateMassAttr(float(MASS[i]))
        m.CreateCenterOfMassAttr(v((0,0,0)));m.CreateDiagonalInertiaAttr(v(INERTIA[i]))
        m.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        p=PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim());p.CreateAngularDampingAttr(.1);p.CreateLinearDampingAttr(.03)
        p.CreateSolverPositionIterationCountAttr(12)
        if i<8 or i==TURN: PhysxSchema.PhysxContactReportAPI.Apply(body.GetPrim()).CreateThresholdAttr(0.)
        # Serrations and spread/whisk contact are resolved in the material law.
        # No hard barrier across the knife plane or liquid cavity.
        if i<16 or name=='turner':
            box(self.s,path+'/contact',(0,0,0),SIZE[i]*[.999,.999,.997],collide=True)
        self.roots[name]=path;self.paths[path]=name
    def make_stations(self):
        s=self.s;m=self.m
        # Reference the locally supplied wood mesh and normalize its true bound.
        ref=next((REF/'visual_studies').rglob('chopping_board.usda'))
        from pxr import Usd
        rs=Usd.Stage.Open(str(ref)); rp=rs.GetPrimAtPath('/root/Chopping_board')
        if not rp: rp=rs.GetDefaultPrim()
        a=U.BBoxCache(0,[U.Tokens.default_,U.Tokens.render]).ComputeLocalBound(rp).ComputeAlignedRange()
        lo,hi=np.array(a.GetMin()),np.array(a.GetMax())
        path=ROOT+'/Board';b=U.Xform.Define(s,path);shift(b,BOARD-xyz(0,0,.0075))
        scl=np.array([.397,.332,.015])/np.maximum(1.e-8,hi-lo)
        b.AddScaleOp().Set(v(scl)); art=U.Xform.Define(s,path+'/timber')
        art.GetPrim().GetReferences().AddReference(str(ref),rp.GetPath())
        # Override imported local transforms with a centred mesh-space transform.
        art.ClearXformOpOrder()
        art.AddTranslateOp(opSuffix='center').Set(Gf.Vec3d(*(-(lo+hi)/2).tolist()))
        # The referenced study contains a collider; the measured board block owns support.
        from pxr import Usd
        for child in Usd.PrimRange(art.GetPrim()):
            if child.HasAPI(P.CollisionAPI):P.CollisionAPI(child).CreateCollisionEnabledAttr(False)
            if child.IsA(U.Mesh):
                S.MaterialBindingAPI.Apply(child).Bind(S.Material.Get(s,'/World/Surfaces/baltic_ply'))
        box(s,ROOT+'/boardSupport',BOARD-xyz(0,0,.0075),(.397,.332,.015),collide=True)
        self.paths[path]='room'
        self.vessel('BathBowl',BOWL,.108,.032,m['enamel'])
        self.vessel('ServicePlate',PLATE,.161,.010,m['enamel'])
        rings(s,ROOT+'/ServicePlate/blue',[(.151,.00645),(.152,.00712),(.153,.00776)],m['rim'],pos=PLATE)
        for j,p in enumerate(POTS):
            self.vessel('Ramekin'+str(j),p,.037,.030,m['enamel'])
            self.reservoir(['jam','nut'][j],p,WELL,m[['jam','nut'][j]])
        ref=next((REF/'runtime/assets').glob('kitchenpaper*/model.usdc'))
        g=U.Xform.Define(s,ROOT+'/Towel');g.GetPrim().GetReferences().AddReference(str(ref))
        g.ClearXformOpOrder();g.AddTranslateOp(opSuffix='place').Set(Gf.Vec3d(*map(float,PAPER-xyz(0,0,.002))))
        if g.GetPrim().HasAPI(P.RigidBodyAPI): P.RigidBodyAPI(g.GetPrim()).CreateKinematicEnabledAttr(True)
        box(s,ROOT+'/towelSupport',PAPER-xyz(0,0,.002),(.22,.22,.004),collide=True)
        # A single mesh for the whites, intact domes and sheared bath.
        a,d=np.meshgrid(np.linspace(0.,2*pi,181),np.linspace(.00001,BATH_RADIUS,77))
        self.bath_xy=np.column_stack(((d*np.cos(a)).ravel(),(d*np.sin(a)).ravel()))
        self.bath=mesh(s,ROOT+'/liquid_bath',np.column_stack((self.bath_xy,np.zeros(a.size)))+BOWL,
                       grid_faces(181,77)[:,::-1],m['custard'])
        self.bath.CreateDisplayColorAttr(pts(np.ones((a.size,3))))
        self.bath.GetDisplayColorPrimvar().SetInterpolation('vertex')
        self.paths[str(self.bath.GetPath())]='room'
        self.reservoir('oil',PAN,.091,m['oil'])
        self.jets={};self.shown={}
        self.feedpos={}
        for j,k in enumerate(['whole_milk','sugar','cinnamon','vanilla_extract','salt','vegetable_oil']):
            ang=.45+j*.45
            origin=(PAN+xyz(-.046,.068,.345) if j==5 else BOWL+xyz(.087*np.cos(ang),.087*np.sin(ang),.098+(.016*(j%2))))
            self.feedpos[k]=origin
            mk={'whole_milk':'milk','vanilla_extract':'vanilla','vegetable_oil':'oil'}.get(k,k)
            rings(s,ROOT+'/Measure_'+k,[(.002,0),(.002,.005),(.015,.024),(.015,.057),(.014,.058),(.014,.024),(.001,.004)],m['steel'],pos=origin)
            self.reservoir(k,origin+xyz(0,0,.024),.0137,m[mk])
            self.jet(k,m[mk])
            # Upstream doses are at the ambient inlet temperature. Oil
            # enters the hot volume only on reaching the pan.
            self.paths[ROOT+'/Measure_'+k]='room'
            self.paths[ROOT+'/flow_'+k]='room'
        for j in range(2):
            self.jet('egg'+str(j),m['white'])
            self.paths[ROOT+'/flow_egg'+str(j)]='room'
        self.jet('drizzle',m['cream'])
        for j in range(2):
            for h in range(5):
                name='trail%d_%d'%(j,h); self.jet(name,m['cream'])
    def vessel(self,name,at,r,h,m):
        profile=[(.0001,-.004),(.72*r,-.004),(.90*r,.002),
            (r,h-.002),(.999*r,h),(.978*r,h+.0004),(.946*r,h-.003),(.82*r,.003),(.67*r,.0002),(.0001,0)]
        if name=='ServicePlate':
            # A level well out to 137 mm supports both rotated portions.
            profile=[(.0001,-.004),(.134,-.004),(.145,-.002),(.160,.007),
                     (.161,.009),(.160,.010),(.157,.010),(.145,.0022),(.137,0),(.0001,0)]
        elif name.startswith('Ramekin'):
            profile=[(.0001,-.004),(.032,-.004),(.034,-.002),(.037,.028),
                     (.0365,.030),(.035,.030),(.034,.028),(.032,.001),(WELL,0),(.0001,0)]
        g=rings(self.s,ROOT+'/'+name,profile,m,pos=at)
        self.paths[str(g.GetPath())]='room'
        col=U.Cylinder.Define(self.s,ROOT+'/'+name+'Base');col.CreateRadiusAttr(.85*r);col.CreateHeightAttr(.003)
        shift(col,at-xyz(0,0,.0015));col.CreateVisibilityAttr('invisible');collision(col)
    def reservoir(self,key,base,r,mat):
        g=rings(self.s,ROOT+'/liquid_'+key,[(.00001,0),(.985*r,0),(r,.0005)],mat,pos=(0,0,0))
        self.stock[key]=(g,g.AddTranslateOp(),g.AddScaleOp(),base.copy(),r)
        self.paths[str(g.GetPath())]='pan' if key=='oil' else 'room'
    def jet(self,key,mat):
        g=U.BasisCurves.Define(self.s,ROOT+'/flow_'+key);g.CreateTypeAttr('linear')
        g.CreateCurveVertexCountsAttr([2]);g.CreatePointsAttr(pts([[0,0,0],[0,0,0]]))
        g.CreateWidthsAttr([.001]);g.SetWidthsInterpolation('constant');bind(g,mat)
        if key.startswith('trail'):self.paths[str(g.GetPath())]='cream'+key[5]
        if key=='drizzle':self.paths[str(g.GetPath())]='room'
        self.jets[key]=g
    def line(self,key,p,width):
        g=self.jets[key]
        if len(p)<2 and self.shown.get(key) is False:return
        self.shown[key]=len(p)>=2
        if len(p)<2:
            g.GetVisibilityAttr().Set('invisible')
            return
        widths=np.asarray(width,dtype=np.float32)
        if widths.ndim==0:
            if widths<=0:
                g.GetVisibilityAttr().Set('invisible')
                return
            widths=widths.reshape(1)
            interpolation='constant'
        else:
            if widths.shape!=(len(p),):
                raise ValueError((key,'expected a width per point',len(p),widths.shape))
            interpolation='vertex'
        if not np.isfinite(widths).all() or (widths<=0).any() or not np.isfinite(p).all():
            raise ValueError((key,'invalid fluid curve geometry'))
        g.GetCurveVertexCountsAttr().Set([len(p)])
        g.GetPointsAttr().Set(pts(p))
        g.SetWidthsInterpolation(interpolation)
        g.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(widths)))
        g.GetVisibilityAttr().Set('inherited')
    def bread(self,i):
        size=SIZE[i]; path=self.roots[FOOD[i]]
        for axis in range(3):
            for sign in [-1,1]:
                uv=[a for a in range(3) if a!=axis]
                nx,ny=[max(9,int(size[a]/(.00050 if axis<2 else .00085))+1) for a in uv]
                a,b=np.meshgrid(np.linspace(-.5,.5,nx),np.linspace(-.5,.5,ny))
                p=np.ones((nx*ny,3))*.5*sign
                p[:,uv[0]]=a.ravel();p[:,uv[1]]=b.ravel();p*=size
                world=p+START[i]-BOARD
                from scipy.ndimage import map_coordinates
                noise=[map_coordinates(field,((world+[.053,.061,.0005])/[.106,.122,.057]*(np.array(field.shape)-1)).T,order=1,mode='nearest')
                       for field in self.loaf_noise]
                # Stretch and fold the common pore field in parent coordinates.
                # Both new faces therefore expose the same torn air pockets.
                grain=.48*noise[0]+.64*noise[1]+.58*noise[2]
                warped=world+np.column_stack((.00047*noise[1],.00026*noise[2]+.00052*noise[0],
                                               .00036*noise[1]-.00017*noise[2]))
                d,ind=self.tree.query(warped*[1,1,1.24],k=6)
                radius=self.radius[ind]*np.clip(1.03+.126*noise[1]+.074*noise[2],.66,1.38)[:,None]
                depth=np.maximum(0,radius**2-d**2).max(axis=1)**.5
                margin=np.minimum.reduce([size[d]/2-abs(p[:,d]) for d in uv])
                # Erode only into crumb. Keep all perimeter vertices on their shared seam.
                dimple=np.clip(.79*noise[2]+.49*noise[1]-.66,0.,1.)
                shoulder=np.clip(margin/.0011,0.,1.)
                p[:,axis]-=sign*(depth*.8+.00019*dimple+.00012*noise[2]+.00014*noise[0])*shoulder
                # Round the original outer corners without parting the knife plane.
                x,y=world[:,:2].T
                outer=np.clip((abs(x)-W*.5+.003)/.003,0.,1.)
                ends=np.clip((abs(y)-L*.5+.003)/.003,0.,1.)
                p[:,0]-=np.sign(x)*outer*ends*(.00094+.00012*noise[0])
                p[:,1]-=np.sign(y)*outer*ends*(.00094+.00012*noise[0])
                # Roll the outer silhouette slightly; the sawn meeting faces stay matched.
                face='f%d%s'%(axis,'n' if sign<0 else 'p')
                g=mesh(self.s,path+'/'+face,p,grid_faces(nx,ny),self.m['grain'])
                # Use one field through the loaf. Off-grid pinholes and the warmer
                # compressed boundary are carried into the wet and toasted stages.
                pocket=np.clip((.86*noise[2]+.42*noise[1]-.55)*.71,0.,1.)
                wall=np.clip(depth/.0011,0.,1.)
                rim=np.exp(-((depth-.00029)/.00017)**2)
                pressed=np.exp(-np.maximum(0.,H/2-np.abs(p[:,2]))/.0014) if axis<2 else 0.
                tone=np.clip(.88+.098*grain-.18*pocket-.49*wall+.083*rim-.085*pressed,.16,1.04)
                c=tone[:,None]*np.array([.865,.733,.515])
                c[:,1:]*=1.-(.15*wall+.08*pressed)[:,None]
                g.CreateDisplayColorAttr(pts(c));g.GetDisplayColorPrimvar().SetInterpolation('vertex')
                self.roughness[i,axis,sign]=U.PrimvarsAPI(g.GetPrim()).CreatePrimvar(
                    'crumbRoughness',Sdf.ValueTypeNames.FloatArray,'vertex')
                self.raw_surface[i,axis,sign]=p.copy()
                self.faces[(i,axis,sign)]=(g,c,grain,world)
                self.paths[str(g.GetPath())]='%s:%d:%d'%(FOOD[i],axis,sign)
        for label,mat,normal in [('spread','jam' if i//2!=1 else 'nut',1),('milk_top','cream',1),('milk_bottom','cream',-1)]:
            g,p=grid_patch(self.s,path+'/'+label,size,normal*size[2]/2,self.m[mat],31)
            g.CreateVisibilityAttr('invisible');self.fill[i,label]=(g,p,normal)
            self.paths[str(g.GetPath())]=('%s:2:%d'%(FOOD[i],normal) if label=='spread' else 'cream'+str(i))
    def crust(self,i):
        # Variably blistered rind from the same parent slab.
        size=SIZE[i];rng=np.random.default_rng(i+937)
        for axis in range(3):
            uv=[k for k in range(3) if k!=axis]
            for sign in [-1,1]:
                nx,ny=[max(4,int(size[k]/.0015)) for k in uv]
                a,b=np.meshgrid(np.linspace(-.5,.5,nx),np.linspace(-.5,.5,ny))
                p=np.ones((nx*ny,3))*.5*sign;p[:,uv[0]]=a.ravel();p[:,uv[1]]=b.ravel();p*=size
                n=rng.normal(0,.13,len(p))+.15*np.sin(p[:,uv[0]]*295+np.sin(p[:,uv[1]]*71))
                margin=np.minimum.reduce([size[k]/2-abs(p[:,k]) for k in uv])
                p[:,axis]+=sign*n*.0013*np.clip(margin/.002,0.,1.)
                if axis==2 and sign<0:p[:,2]=np.maximum(-size[2]/2,p[:,2])
                g=mesh(self.s,self.roots[NAMES[i]]+'/r%d%s'%(axis,'n' if sign<0 else 'p'),p,grid_faces(nx,ny),self.m['crust'])
                g.CreateDisplayColorAttr(pts(np.clip(1+n,.42,1.5)[:,None]*[.52,.247,.074]));g.GetDisplayColorPrimvar().SetInterpolation('vertex')
    def egg(self,j):
        t=np.linspace(-pi/2,pi/2,53);side=j%2
        profile=[(.0215*np.cos(a)*(1-.12*np.sin(a)),.027*np.sin(a)) for a in t]
        path=self.roots[SHELL[j]]
        angles=(-pi/2,pi/2) if side else (pi/2,3*pi/2)
        offset=xyz(-(.011 if side else -.011))
        rings(self.s,path+'/calcareous',profile,self.m['shell' if j<2 else 'shell2'],64,offset,angles=angles)
        rings(self.s,path+'/membrane',[(r*.973,z*.977) for r,z in profile],self.m['white'],64,offset,angles=angles)
    def tool(self,name):
        s=self.s;m=self.m;path=self.roots[name]
        if name=='nozzle':
            rings(s,path+'/bottle',[(.002,-.053),(.003,-.047),(.009,-.039),(.010,-.035),(.018,-.022),(.019,.045),(.014,.052),(.0001,.053)],m['cream']);return
        if name=='turner':
            # Compact bevel-edged paddle, narrow tang then raised offset to clear the pan.
            outline=[(-.023,-.034),(-.019,-.039),(.017,-.039),(.023,-.030),
                     (.023,.030),(.017,.039),(-.019,.039),(-.023,.034)]
            polygon(s,path+'/paddle',outline,-.0013,.0013,m['steel'])
            polygon(s,path+'/tang',[(.020,-.008),(.064,-.005),(.064,.005),(.020,.008)],-.00115,.00115,m['steel'])
            box(s,path+'/tangContact',(.043,0,0),(.041,.010,.0023),collide=True)
            # Raised shank and grip have their own solid contacts.
            for i,(a,b,radius,mat) in enumerate([
                    ((.063,0,0),(.107,0,.104),.004,m['steel']),
                    ((.107,0,.104),(.135,0,.115),.005,m['steel']),
                    ((.124,0,.111),(.236,0,.155),.010,m['walnut']),
                    ((.122,0,.110),(.134,0,.115),.0105,m['steel'])]):
                a,b=np.array(a),np.array(b);d=b-a
                c=U.Cylinder.Define(s,path+'/grip%d'%i)
                c.CreateRadiusAttr(radius);c.CreateHeightAttr(float(np.linalg.norm(d))+.001)
                shift(c,(a+b)/2);c.AddRotateYOp().Set(float(np.degrees(np.arctan2(d[0],d[2]))))
                bind(c,mat)
                if i<3:collision(c)
            return
        if name=='serrated':
            ys=TOOTH_Y
            shape=[(-TOOTH if j%2 else -.0066,y) for j,y in enumerate(ys)]+SPINE[:,:2].tolist()
        elif name=='fork':
            shape=[(-.011,-.004),(-.009,.02),(-.003,.038),(.003,.038),(.010,.018),(.011,-.004)]
            for j in range(4):
                x=(j-1.5)*.006
                polygon(s,path+'/tine%d'%j,[(x-.0015,.004),(x-.0006,-.038),(x+.0006,-.038),(x+.0017,.004)],-.001,.001,m['steel'])
        else:
            w,l=(.046,.054) if name=='turner' else (.013,.048)
            shape=[(-w*.84,-l),(-w,-l*.84),(-w,l*.56),(-w*.14,l*1.12),(w*.14,l*1.12),(w,l*.56),(w,-l*.84),(w*.84,-l)]
        polygon(s,path+'/working_edge',shape,-BLADE_HALF if name=='serrated' else -.0013,BLADE_HALF if name=='serrated' else .0013,m['steel'])
        if name=='spreader':
            for j,k in enumerate(('jam','nut')):
                # Bound paste under the blade tapers to a pinning line.
                g,q=grid_patch(s,path+'/load_'+k,(.0218,.066),-.0013,m[k],31)
                q[:,1]-=.013
                weight=np.sqrt(np.maximum(0.,1-(q[:,0]/.0109)**2))*np.sqrt(np.maximum(0.,1-((q[:,1]+.013)/.033)**2))
                weight/=weight.sum()*.0218*.066/900.
                g.CreateVisibilityAttr('invisible');self.paste_mesh[j]=(g,q,weight)
        y=max(q[1] for q in shape)
        shape=[(-.004,y-.008),(-.009,y+.012),(-.010,y+.093),(-.007,y+.102),(.007,y+.102),(.010,y+.093),(.009,y+.012),(.004,y-.008)]
        # Raised knife bolster keeps the grip out of the plate and stroke.
        if name=='serrated':
            polygon(s,path+'/bolster',[(0,y-.008),(.013,y+.021),(.023,y+.018),(.009,y-.008)],-.002,.002,m['steel'])
            shape=[(x+.018,b+.010) for x,b in shape]
        polygon(s,path+'/grip',shape,-.0034,.004,m['walnut'] if name!='serrated' else m['green'])
        for k in [0,1]:
            rings(s,path+'/rivet'+str(k),[(.0001,.0041),(.0022,.0041)],m['steel'],24,((.018 if name=="serrated" else 0),y+(.036 if name=="serrated" else .026)+k*.047,0))
    def aim(self,target,offset):
        eye=target+offset
        self.op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()),Gf.Vec3d(*target.tolist()),Gf.Vec3d(0,0,1)).GetInverse())
        return eye
