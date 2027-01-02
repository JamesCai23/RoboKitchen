import math
from scipy.spatial import cKDTree
from pathlib import Path
import numpy as np
from pxr import Vt, Gf, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S, PhysxSchema as X
from .spec import *
from . import kernels
from .geometry import section,support_solid

ROOT = '/World/ScallopPrep'
BODY = ROOT+'/dynamic'
V3 = lambda p:Gf.Vec3d(*map(float,p))

def vecs(points):
    return np.asarray(points,dtype='f')

def rings(rows):
    points = np.asarray(rows)
    nr,n = points.shape[:2]
    faces = [[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j]
             for i in range(nr-1) for j in range(n)]
    return points.reshape(-1,3),faces

def revolve(profile,n=64,oval=(1.,1.)):
    a = np.arange(n)*2*np.pi/n
    return rings([np.stack([r*oval[0]*np.cos(a),r*oval[1]*np.sin(a),np.full(n,z)],1)
                  for r,z in profile])

class Kitchen:
    def __init__(self,stage,restart=None):
        self.s = stage
        self.restart = restart
        self.initial = {}
        self.refs = Path.cwd().parent/'references'
        self.s.SetEditTarget(self.s.GetSessionLayer())
        for p in list(self.s.GetPrimAtPath('/World').GetChildren()):
            if p.GetName().startswith('robot_') or p.GetName() in ('robot_collisions','actuators','Turner'):
                p.SetActive(False)
        self.ps = next((p for p in stage.Traverse() if p.IsA(P.Scene)),None)
        if self.ps is None: self.ps = P.Scene.Define(stage,'/World/ScallopPhysics').GetPrim()
        P.Scene(self.ps).CreateGravityMagnitudeAttr(9.81)
        api = X.PhysxSceneAPI.Apply(self.ps)
        api.CreateEnableGPUDynamicsAttr(False)
        api.CreateBroadphaseTypeAttr('MBP')
        api.CreateSolverTypeAttr('TGS')
        self.pot = stage.GetPrimAtPath('/World/Casserole')
        P.RigidBodyAPI(self.pot).CreateKinematicEnabledAttr(True)
        self.jet = P.DriveAPI.Apply(stage.GetPrimAtPath('/World/Jet1/Link'),'angular')
        self.jet.CreateStiffnessAttr(24.)
        self.jet.CreateDampingAttr(4.)
        self.jet.CreateMaxForceAttr(5.)
        self.jet.CreateTargetPositionAttr(0.)
        if restart:
            a=restart['jet_radians']/2
            stage.GetPrimAtPath('/World/Jet1').GetAttribute('xformOp:orient').Set(
                Gf.Quatf(float(np.cos(a)),0.,0.,float(np.sin(a))))
        self.flame = G.Imageable(stage.GetPrimAtPath('/World/Crown1'))
        G.Xform.Define(stage,BODY)
        self.mats = {}
        self.mass = {}
        self.home = {}
        self.temps = {}
        self.food_shaders = []
        self.films = {}
        self.patches = {}
        self.tops = {}
        self.leaf_deform = []
        self.water_surfaces=[]
        self._build()
        self._setup_pool()
        # Stable attribute handles are resolved only on the Kit thread.
        self.dirty={}
        self.water_inputs=[m.GetPointsAttr() for m,*_ in self.water_surfaces]
        self.water_profile=[]
        for _,orig,_,r,_ in self.water_surfaces:
            radius=np.hypot(*orig[:,:2].T)
            self.water_profile.append((radius,.00075*np.exp((radius-r)/.0012)))
        self.jaw_inputs=[(op.GetAttr(),side) for op,side in self.jaw_ops]
        self.scales_inputs=[op.GetAttr() for op in self.scales]
        self.spoon_input=self.spoon_fill.GetAttr()
        self.fork_inputs={name:m.GetPointsAttr() for m,_,j,name,*_ in self.food_shaders if j==10}
        self.bowl_inputs=(self.pool_shader.GetInput('diffuseColor').GetAttr(),
                          self.pool_shader.GetInput('opacity').GetAttr(),self.scale_pool.GetAttr())
        self.beam_inputs=(self.beams.GetProtoIndicesAttr(),self.beams.GetPositionsAttr(),self.beams.GetScalesAttr())
        plate=self.plate_pool[0]
        self.pool_inputs=(plate.GetVisibilityAttr(),plate.GetPointsAttr(),
                          plate.GetFaceVertexCountsAttr(),plate.GetFaceVertexIndicesAttr())
        self.leaf_inputs=[(m.GetPointsAttr(),s.GetInput('clearcoat').GetAttr()) for m,_,_,s in self.leaf_deform]
        self.film_inputs={j:(m.GetPointsAttr(),m.GetFaceVertexCountsAttr(),m.GetFaceVertexIndicesAttr(),
                             m.GetVisibilityAttr()) for j,(m,_,_) in self.films.items()}
        self.leaf_free=[np.clip((np.linalg.norm(row[1][:,:2],axis=1)-.014)/.021,0.,1.) for row in self.leaf_deform]
        self.bands={}
        self.surface_inputs={}
        self.settled_count=0
        self.settled_runoff=np.zeros(len(self.plate_pool[1]))
        self.kdt={j:cKDTree(v[:,:2]) for j,v in self.tops.items()}
        self.d2=[]
        self.film_cache={}
        self.pepper_cache={}
        self.tones={}
        self.last_pool=None
        self.surface_groups={}
        for mesh,_,j,name,shader,rho,points in self.food_shaders:
            self.surface_inputs[j,name]=(mesh.GetDisplayColorPrimvar().GetAttr(),
                *(shader.GetInput(a).GetAttr() for a in ('roughness','clearcoat','opacity')))
            # Inward scatter from the blanched layer follows the local grain,
            # shared across the two cut planes of each parent muscle.
            x,y=points[:,:2].T/RADII[j//2]
            shift=.045*np.sin(8*x+3*y+j//2)+.021*np.sin(16*y-5*x)
            r=np.clip((rho+shift-.54)/.39,0,1)
            self.bands[j,name]=.235+.76*r*r*(3-2*r)

    def change(self,attr,value):
        # De-duplicate only identical published USD values, including array length.
        key=id(attr)
        old=self.dirty.get(key)
        if old is not None:
            if isinstance(value,np.ndarray):
                # Avoid launching and reducing a temporary boolean array for
                # every small mesh. Publish every changed bit, even -0.
                if (value.shape==old.shape and value.dtype==old.dtype
                        and value.tobytes()==old.tobytes()):return
            elif value==old:return
        # Hand USD typed buffers directly. Avoid Boost.Python element conversion.
        if isinstance(value,np.ndarray) and value.dtype==np.float32 and value.ndim==2:
            assert value.shape[1]==3
            data=Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(value))
        elif isinstance(value,np.ndarray) and value.dtype==np.int32 and value.ndim==1:
            data=Vt.IntArray.FromNumpy(np.ascontiguousarray(value))
        else:
            data=float(value) if isinstance(value,np.float32) else value
        self.batch.append((attr,data))
        self.dirty[key]=value


    def finish(self,attr,scalar):
        # UNORM16 for bounded optical coefficients only. Re-evaluate every
        # exposure, avoiding shader invalidations for sub-quantum differences.
        self.change(attr,round(float(scalar)*65535)/65535.)

    def material(self,name,color,rough,metal=0,opacity=1.,vertex=False):
        m = S.Material.Define(self.s,ROOT+'/looks/'+name)
        sh = S.Shader.Define(self.s,m.GetPath().AppendChild('pbr'))
        sh.CreateIdAttr('UsdPreviewSurface')
        col = sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
        col.Set(tuple(map(float,color)))
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
        sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
        sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.39)
        if vertex:
            read = S.Shader.Define(self.s,m.GetPath().AppendChild('albedo'))
            read.CreateIdAttr('UsdPrimvarReader_float3')
            read.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
            col.ConnectToSource(read.ConnectableAPI(),'result')
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        self.mats[name] = m
        return sh

    def xform(self,path,pos):
        x = G.Xform.Define(self.s,path)
        x.AddTranslateOp().Set(V3(pos))
        return x

    def mesh(self,path,points,faces,material,colors=None,smooth=True):
        m = G.Mesh.Define(self.s,path)
        flat=np.concatenate(faces).astype('i')
        if flat.min()<0 or flat.max()>=len(points) or not np.isfinite(points).all():
            raise ValueError('invalid mesh '+path)
        m.CreatePointsAttr(vecs(points))
        m.CreateFaceVertexCountsAttr([len(f) for f in faces])
        m.CreateFaceVertexIndicesAttr(flat)
        m.CreateSubdivisionSchemeAttr('catmullClark' if smooth else 'none')
        m.CreateDoubleSidedAttr(True)
        if colors is not None:
            m.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(vecs(colors))
        S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.mats[material])
        return m

    def lathe(self,path,profile,mat,n=64,oval=(1.,1.)):
        return self.mesh(path,*revolve(profile,n,oval),mat)

    def tube(self,path,line,r,mat,n=9):
        pts=np.array(line,float)
        tangent=np.gradient(pts,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-12)
        side=np.cross(tangent,[0,0,1])
        side[np.linalg.norm(side,axis=1)<.001]=[1,0,0]
        side/=np.linalg.norm(side,axis=1)[:,None]
        up=np.cross(tangent,side)
        a=np.arange(n)*(2*np.pi/n)
        radii=np.broadcast_to(np.asarray(r),len(pts))
        rows=pts[:,None]+radii[:,None,None]*(np.cos(a)[None,:,None]*side[:,None]+np.sin(a)[None,:,None]*up[:,None])
        return self.mesh(path,*rings(rows),mat,smooth=False)

    def proxy(self,path,shape,dim,pos=(0,0,0)):
        if shape=='cyl':
            q=G.Cylinder.Define(self.s,path)
            q.CreateRadiusAttr(dim[0]); q.CreateHeightAttr(dim[1])
        else:
            q=G.Cube.Define(self.s,path)
            q.CreateSizeAttr(1.)
        q.AddTranslateOp().Set(V3(pos))
        if shape!='cyl': q.AddScaleOp().Set(Gf.Vec3f(*map(float,dim)))
        q.CreateVisibilityAttr('invisible')
        q.CreatePurposeAttr('guide')
        P.CollisionAPI.Apply(q.GetPrim())
        x=X.PhysxCollisionAPI.Apply(q.GetPrim())
        x.CreateContactOffsetAttr(.00025); x.CreateRestOffsetAttr(0.)
        return q

    def surround(self,path,radius,width,bottom,top,count=32):
        # Open cavities. Tangential segments leave the entire bore accessible.
        for k in range(count):
            a=k*2*np.pi/count
            q=self.proxy(path+f'/wallContact_{k}','box',
                         (width,2*radius*np.tan(np.pi/count),top-bottom),
                         (radius*np.cos(a),radius*np.sin(a),(top+bottom)/2))
            q.AddRotateZOp().Set(float(np.degrees(a)))
            q.SetXformOpOrder([q.GetOrderedXformOps()[j] for j in (0,2,1)])

    def body(self,name,pos,kg,tilt=False):
        path=BODY+'/'+name
        state=self.restart
        orient=Gf.Quatf(1)
        self.initial[name]=np.array(pos)
        if state:
            j=state['body_order'].index(name)
            self.initial[name]=np.asarray(state['xyz_m'][j])
            a,b,c,d=state['quat_xyzw'][j]
            orient=Gf.Quatf(d,a,b,c)
        x=self.xform(path,self.initial[name])
        x.AddOrientOp().Set(orient)
        p=x.GetPrim()
        rb=P.RigidBodyAPI.Apply(p)
        if state:
            rb.CreateVelocityAttr(Gf.Vec3f(*state['v_m_s'][j]))
            rb.CreateAngularVelocityAttr(Gf.Vec3f(*map(float,np.rad2deg(state['angular_rad_s'][j]))))
        m=P.MassAPI.Apply(p)
        m.CreateMassAttr(float(kg))
        m.CreateCenterOfMassAttr(Gf.Vec3f(0))
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v*kg) for v in moment_factor(name)]))
        b=X.PhysxRigidBodyAPI.Apply(p)
        if name in LEAVES+NAMES+['plate','basket','fork']:
            b.CreateSolverPositionIterationCountAttr(28)
            b.CreateSolverVelocityIterationCountAttr(8)
            b.CreateSleepThresholdAttr(0.)
        # Report from the food side only. A second reporter on the plate
        # requests a triangle material for the feet against Bow/Deck/Ivory
        # even on contact points with no internal face (UINT32_MAX).
        if name in LEAVES+NAMES:
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        b.CreateLinearDampingAttr(.06)
        b.CreateAngularDampingAttr(3.2 if name in NAMES+LEAVES else .15)
        b.CreateMaxDepenetrationVelocityAttr(.22)
        self.mass[name]=kg; self.home[name]=np.array(pos)
        return path

    def scallop(self,i,side):
        n=128; a=np.arange(n)*2*np.pi/n
        r=RADII[i]; h=HEIGHT[i]/2
        xy=BOARD[:2]+RAW_OFF[i]
        p=self.body(NAMES[2*i+side],[*xy,BOARD[2]+h*(.5+side)],MASSES[i]/2000)
        # A broad cut face and a smaller, rounded crown have different
        # load-bearing surfaces. Both are free to tilt, roll and slip.
        q=self.mesh(p+'/support',*support_solid(2*i+side),'muscle',smooth=False)
        q.CreateVisibilityAttr('invisible')
        q.CreatePurposeAttr('guide')
        P.CollisionAPI.Apply(q.GetPrim())
        P.MeshCollisionAPI.Apply(q.GetPrim()).CreateApproximationAttr('convexHull')
        c=X.PhysxCollisionAPI.Apply(q.GetPrim())
        c.CreateContactOffsetAttr(.00018)
        c.CreateRestOffsetAttr(0.)
        sign=1 if side else -1
        flute=.012*np.sin(25*a+2*np.sin(3*a+i))+.009*np.sin(43*a+i)
        def ring(f,z,relief):
            xy=section(i,f,a)*(1+flute*relief)[:,None]
            x,y=xy.T/r
            # Corresponding knife troughs end at a scalloped, soft lip.
            field=.005*np.sin(22*x+3*y+i)*np.sin(29*y+i)+.003*np.cos(53*x-14*y)
            fold=sign*(.031*np.sin(6*x+i)*np.sin(4*y-i)+.018*np.cos(10*x+4*y)) if z>.25 else 0.
            crease=np.exp(-56*(1-np.cos(a-1.66*i-.54)))
            Z=sign*z+field+fold+f**2*(.039*np.sin(3*a+i)+.022*np.cos(5*a+i))
            Z+=sign*f**4*(.042*np.sin(7*a+.5*i)-.126*crease)*max(0.,z+.45)
            return np.column_stack((xy,h*Z))
        layers=[
            ('cut',[(u,-.494+.004*(u/.956)**6,(u/.956)**4) for u in np.linspace(.025,.956,31)]),
            ('rim',[(.956,-.490,1.),(.978,-.395,1),(.988,-.21,1),
                    (.987,0.,1),(.949,.25,.94),(.882,.381,.86),(.805,.464,.72)]),
            ('face',[(u,.518-.054*(u/.805)**5,.72*(u/.805)**2) for u in np.linspace(.805,.025,28)])]
        for name,sections in layers:
            points,faces=rings([ring(*q) for q in sections])
            # A single centre vertex avoids almost coincident inner rings.
            if name!='rim':
                tip=len(points)
                points=np.vstack([points, [0,0,sign*h*(-.495 if name=='cut' else .52)]])
                for a0 in range(n):
                    a1=(a0+1)%n
                    faces.append([tip,a1,a0] if name=='cut' else [tip,tip-n+a0,tip-n+a1])
            if not side: faces=[f[::-1] for f in faces]
            x,y=points[:,:2].T/r
            # Fascicle field follows a curved grain. Use material radius,
            # not world radius, so the milky band follows the cleft.
            grain=.023*np.sin(115*x+5*np.sin(7*y+i))+.012*np.sin(87*y+9*x+i)
            mott=.062*np.sin(5*x+3*y+i)*np.cos(7*y-2*x)+.037*np.sin(12*x-6*y+i)
            length=np.repeat([q[0] for q in sections],n)
            if name!='rim':length=np.r_[length,0.]
            pearl=np.array([.60,.325,.275])+[.041*np.sin(i),.050*np.cos(i),.035*np.sin(i*3)]
            base=pearl+(length[:,None]**2)*[.106,.187,.169]
            colors=np.clip(base+(grain+mott)[:,None],.015,.94)
            mat='wet_'+str(2*i+side)+'_'+name
            shader=self.material(mat,(1,1,1),.17,opacity=.92,vertex=True)
            shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.38)
            shader.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.105)
            shader.GetInput('ior').Set(1.368)
            m=self.mesh(p+'/'+name,points,faces,mat,colors)
            self.food_shaders.append((m,colors,2*i+side,name,shader,length,points))
            if name==('face' if side else 'cut'):
                self.film_mesh(2*i+side,p,points,faces)
            self.temps[p+'/'+name]=('tissue',2*i+side,0)

    def leaf(self,i):
        rng=np.random.default_rng(SEED+i)
        p=self.body(LEAVES[i],LEAF_HOME[i],LEAF_MASS[i]/1000)
        angle,length,width=blade_profile(i)
        self.proxy(p+'/support','box',LEAF_FOOT)
        rows=[]; cols=[]
        red=i%7==0
        # Curled margins, primary rib, and raised secondary veins at unequal
        # intervals. Vary naturally between broad and serrated blades.
        ribs=np.linspace(.16,.79,6)+rng.uniform(-.043,.043,6)
        curl=rng.uniform(.65,1.4)
        for t in np.linspace(0,1,39):
            span=lamina_halfwidth(i,t,width)
            for u in np.linspace(-1,1,17):
                x=(t-.43)*length; y=u*span+.002*np.sin(4*t+i)
                z=.0006+.0014*np.sin(6*t+i)+(.003+.002*np.cos(11*t+i))*abs(u)**1.7
                z+=.0017*u*np.sin(10*t+i)+(.006+.003*np.sin(i))*abs(2*t-1)**2
                z+=.0013*np.sin(32*t+5*u+i)*abs(u)**3+.00045*np.cos(15*u-16*t)
                mid=np.exp(-abs(u)*26)*(1.-.65*t)
                v=np.min(abs(t-ribs-(.16+.023*np.cos(i))*abs(u)**1.25))
                vein=.29*np.exp(-(v/.013)**2)*(1.-.65*abs(u))
                z+=.00054*mid+.0007*vein+curl*.0019*u**3*np.cos(9*t+.9*i)
                rows.append([x*np.cos(angle)-y*np.sin(angle),x*np.sin(angle)+y*np.cos(angle),z])
                col=np.array([.073,.223,.022])*(1+.26*np.cos(i)+.15*t) if not red else np.array([.094,.038,.029])
                cols.append(col*(.77+.50*rng.random()+vein)+mid*np.array([.11,.12,.036]))
        faces=[[k,k+17,k+18,k+1] for k in range(len(rows)-17) if k%17<16]
        label='bladeLeaf_'+str(i)
        shader=self.material(label,(1,1,1),float(.29+.075*rng.random()),vertex=True)
        shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.17)
        shader.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.15)
        m=self.mesh(p+'/lamina',rows,faces,label,cols)
        self.film_mesh(12+i,p,np.asarray(rows),faces)
        self.leaf_deform.append((m,np.array(rows),i,shader))
        self.tube(p+'/petiole',[[-.55*length*np.cos(angle),-.55*length*np.sin(angle),0.],rows[8],rows[17*7+8]],[.00094,.00073,.00045],'stalk')
        self.temps[p]=('room',)

    def _build(self):
        for name,color,rough,metal,op in [
            ('steel',(.49,.51,.52),.21,.94,1),('brass',(.65,.43,.17),.23,.82,1),
            ('black',(.039,.043,.038),.29,.08,1),('wood',(.36,.18,.072),.37,0,1),
            ('water',(.65,.82,.79),.105,.0,.28),('glass',(.82,.94,.91),.12,0,.26),
            ('stalk',(.23,.34,.065),.37,0,1),('amber',(.255,.118,.019),.105,0,.41),
            ('vinaigrette',(.52,.274,.043),.127,0,.29),('bowlOil',(.87,.608,.018),.084,0,.66),
            ('muscle',(1,1,1),.26,0,1),('leaf',(1,1,1),.39,0,1)]:
            self.material(name,color,rough,metal,op,name in ('leaf','muscle'))
        board=self.xform(ROOT+'/board',BOARD)
        p=str(board.GetPath())
        self.proxy(p+'/support','box',(.355,.223,.021),(0,0,-.0105))
        # Continuous rounded board, using the assigned kitchen's end-grain texture.
        a=np.arange(96)*2*np.pi/96
        outline=np.array([.18*np.sign(np.cos(a))*abs(np.cos(a))**.20,
                          .115*np.sign(np.sin(a))*abs(np.sin(a))**.20]).T
        pts,faces=rings([np.c_[outline*scale,np.full(96,z)] for scale,z in
                         [(.002,-.021),(.98,-.021),(1.,-.019),(1.,-.002),(.985,0),(.002,0)]])
        m=self.mesh(p+'/grain',pts,faces,'wood')
        wood=self.mats['wood']; tex=S.Shader.Define(self.s,wood.GetPath().AppendChild('grain'))
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(self.refs/'runtime/scenes/kitchen_06/Block.png'))
        uv=S.Shader.Define(self.s,wood.GetPath().AppendChild('uv'))
        uv.CreateIdAttr('UsdPrimvarReader_float2'); uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        S.Shader.Get(self.s,wood.GetPath().AppendChild('pbr')).GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
        G.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(vecs(pts[:,:2]*2.6+.5))
        for i in range(6):
            for j in range(2): self.scallop(i,j)
        for i in range(NLEAF): self.leaf(i)
        for name,loc,r,height,mat in [('cold',COLD,.103,.078,'glass'),('mix',MIX,.06,.042,'glass'),
                ('plate',PLATE,.143,.014,'black'),('greensTray',GREENS,.115,.009,'black')]:
            p=self.body(name,loc,DISH_KG) if name=='plate' else str(self.xform(ROOT+'/'+name,loc).GetPath())
            foot=r*(.91 if name=='cold' else .80 if name in ('plate','greensTray') else .39)
            self.lathe(p+'/wall',[(.0001,-.006),(foot*.92,-.006),(foot,-.003),
                (r,height-.002),(r,height),(r-.002,height+.001),(r-.003,height-.002),
                (foot,0),(.0001,0)],mat)
            if name=='plate':
                # Free ceramic dish. The foot bears directly on the island at 932 mm.
                self.proxy(p+'/floor','cyl',(foot,.006),(0,0,-.003))
                self.lathe(p+'/foot',[(.082,-.005),(.083,-.008),(.091,-.008),(.092,-.005)],mat)
                for leg in range(8):
                    a=leg*np.pi/4
                    self.proxy(p+f'/foot{leg}','box',(.006,.006,.002),
                               (.087*np.cos(a),.087*np.sin(a),-.007))
            else:
                self.proxy(p+'/floor','cyl',(r-.009,.006),(0,0,-.003))
            if name=='cold':
                self.surround(p,.0985,.003,0.,height)

            self.temps[p]=('room',)
        for name,loc,r,g in [('hot',HOT,.099,1000),('cold',COLD,.101,1100)]:
            p=str(self.xform(ROOT+'/'+name+'Surface',loc).GetPath())
            depth=g/1e6/(np.pi*(.1 if name=='hot' else .103)**2)
            a=np.linspace(0.,2.*np.pi,128,endpoint=False)
            water,faces=rings([np.c_[rho*np.cos(a),rho*np.sin(a),np.full(len(a),depth)]
                               for rho in np.linspace(.00001,r,48)])
            skin=self.mesh(p+'/meniscus',water,faces,'water')
            self.water_surfaces.append((skin,water,loc,r,name))
            self.temps[p]=(name,)
        rest=str(self.xform(ROOT+'/drainRest',BASKET).GetPath())
        self.lathe(rest+'/saucer',[(.001,-.013),(.083,-.013),(.088,-.009),
                    (.087,-.002),(.072,-.002),(.001,-.002)],'black')
        self.proxy(rest+'/deck','cyl',(.084,.011),(0,0,-.0075))
        p=self.body('basket',BASKET,.12)
        self.surround(p,NEST_BORE+.0015,.003,0.,.018)
        self.proxy(p+'/floor','cyl',(.081,.002),(0,0,-.001))
        # Wire grate and shallow rim use the same local frame as the load-bearing floor.
        for j,x in enumerate(np.linspace(-.078,.078,27)):
            end=np.sqrt(.081**2-x*x)
            for axis in (0,1):
                pts=[[x,-end,-.0007],[x,end,-.0007]]
                if axis: pts=[[v,u,w-.00065] for u,v,w in pts]
                self.tube(p+f'/wire_{j}_{axis}',pts,.0005,'steel',6)
        self.lathe(p+'/rim',[(.080,-.001),(.082,0),(.085,.018),(.084,.019),(.082,.018),(.079,0)],'steel')
        # Vertical neck stays inside the pan bore until above the lip.
        self.tube(p+'/handle',[[0,-.083,.014],[0,-.087,.119],[0,-.098,.129],[0,-.205,.134]],.0034,'steel')
        self.tube(p+'/grip',[[0,-.150,.131],[0,-.208,.134]],.006,'black')
        self.proxy(p+'/gripSupport','box',(.011,.055,.011),(0,-.179,.1325))
        self.proxy(p+'/riser','box',(.006,.006,.103),(0,-.085,.067))
        p=self.body('blade',BOARD+[-.135,0,.0005],.12)
        outline=[[-KNIFE_BACK,-.019],[-.009,-.031],[0,-.036],[0,.032],
                 [-.002,.035],[-.013,.035],[-KNIFE_BACK,.029]]
        pts=[(x,y,z*(.00009 if x==0 else .00045)) for z in (-1,1) for x,y in outline]; n=len(outline)
        self.mesh(p+'/forged',pts,[list(reversed(range(n))),list(range(n,2*n))]+
                  [[j,(j+1)%n,(j+1)%n+n,j+n] for j in range(n)],'steel',smooth=False)
        self.tube(p+'/tang',[[-.0075,.032,0],[-.0075,.037,.003],[-.0075,.045,.033],
                  [-.0075,.052,.041],[-.0075,.079,.041]],[.002,.003,.004,.005,.005],'steel')
        self.tube(p+'/handle',[[-.0075,.061,.041],[-.0075,.072,.041],[-.0075,.149,.041],
                  [-.0075,.16,.041]],[.006,.009,.008,.006],'wood',18)
        self.proxy(p+'/neckSupport','box',(.006,.006,.031),(-.0075,.041,.019))
        p=self.body('sticks',BOARD+[0,.155,.093],.028)
        self.jaw_ops=[]
        for j,side in enumerate((-1,1)):
            stick=self.tube(p+f'/stick{j}',[[0,side*.011,-.004],[0,side*.011,.005],
                    [-.006,side*.013,.024],[-.142,side*.019,.164]],[.0014,.0015,.0019,.004],'wood')
            self.jaw_ops.append((stick.AddTranslateOp(),side))
        p=self.body('whisk',MIX+[-.104,.122,.085],.048)
        for j in range(7):
            a=j*np.pi/7; t=np.linspace(0,np.pi,25)
            line=np.c_[.014*np.sin(2*t)*np.cos(a),.014*np.sin(2*t)*np.sin(a),.042*(1-np.sin(t))]
            self.tube(p+f'/loop{j}',line,.00065,'steel')
        self.tube(p+'/handle',[[0,0,.04],[0,0,.053],[-.02,0,.143]],[.005,.007,.007],'steel')
        p=self.body('spoon',MIX+[.120,-.128,.086],.046,True)
        self.lathe(p+'/bowl',[(.001,-.002),(.011,.001),(.018,.006),(.020,.009),(.019,.009),(.01,.002),(.001,0)],'steel',oval=(1.35,.90))
        fill=self.lathe(p+'/vinaigrette',[(.0002,.001),(.010,.0026),(.017,.007),(.016,.0074),(.0002,.0074)],'amber',oval=(1.35,.90))
        self.spoon_fill=fill.AddScaleOp()
        self.tube(p+'/handle',[[-.021,0,.008],[-.037,0,.034],[-.052,0,.051],[-.139,0,.068]],[.004,.0025,.003,.005],'steel')
        p=self.body('fork',PLATE+[.205,.024,.095],.037)
        for j in range(4):
            y=(j-1.5)*TINE_PITCH
            self.tube(p+'/tine'+str(j),[[.022,y,0],[.016,y,0],[-.016,y,0]],
                      [.00038,.00077,.00086],'brass')
            self.proxy(p+'/bearing'+str(j),'box',(.038,.00145,.0015),(.003,y,0))
        self.tube(p+'/heel',[[-.016,-1.5*TINE_PITCH,0],[-.016,0,0],[-.016,1.5*TINE_PITCH,0]],
                  [.00086,.0013,.00086],'brass')
        self.proxy(p+'/crossbar','box',(.0019,2*TINE_EDGE,.00165),(-.016,0,0))
        self.tube(p+'/handle',[[-.016,0,0],[-.021,0,.0016],[-.025,0,.005],
                  [-.039,0,.023],[-.043,0,.027],[-.050,0,.0286],[-.067,0,.032],
                  [-.126,0,.045],[-.150,0,.0505],[-.155,0,.0516],[-.157,0,.052],[-.158,0,.0522]],
                  [.0023,.0032,.0035,.0032,.0029,.0027,.0029,.0043,.0054,.0046,.0028,.00006],
                  'brass',n=24)
        dose_colors=[(.65,.48,.032),(.88,.81,.62),(.13,.048,.016),(.24,.37,.07),(.86,.85,.79),(.109,.075,.039)]
        self.dose_geo=[]
        for i,(name,pos) in enumerate(zip(CUPS,DOSE_HOME)):
            p=self.body(name,pos,.022,True)
            self.lathe(p+'/cup',[(.001,-.003),(.014,-.003),(.024,.025),(.023,.026),(.022,.024),(.013,0),(.001,0)],'glass')
            self.material(name,dose_colors[i],.2 if i<3 else .53,0,.91 if i<3 else 1)
            self.dose_geo.append(self.lathe(p+'/contents',[(.0001,0),(.012,0),(.021,.012),(.0001,.012)],name))
        self.pool=self.lathe(ROOT+'/dressing',[(.0001,0),(.016,0),(.034,.011),(.035,.0123),(.031,.012),(.0001,.012)],'bowlOil')
        self.pool_shader=S.Shader.Get(self.s,self.mats['bowlOil'].GetPath().AppendChild('pbr'))
        self.plate_pool=None
        self.pool.AddTranslateOp().Set(V3(MIX))
        self.scale_pool=self.pool.AddScaleOp()
        self.scales=[g.AddScaleOp() for g in self.dose_geo]
        self.beams=G.PointInstancer.Define(self.s,ROOT+'/droplets')
        bead=self.lathe(ROOT+'/droplets/bead',[(.01,-.45),(.85,-.3),(1,0),(.65,.4),(.01,.49)],'amber',12)
        pepper=self.lathe(ROOT+'/droplets/fleck',[(.01,-.4),(.91,-.27),(1,.1),(.58,.5),(.01,.55)],'black_pepper',7)
        parcels=[self.lathe(ROOT+'/droplets/stream_'+n,
                 [(.02,-.5),(.92,-.34),(1,0),(.92,.34),(.02,.5)],n,10) for n in CUPS]
        self.beams.CreatePrototypesRel().SetTargets([x.GetPath() for x in [bead,pepper]+parcels])
        self.beams.CreateProtoIndicesAttr().Set([])
        self.beams.CreatePositionsAttr().Set(vecs([]).reshape(-1,3))
        self.beams.CreateScalesAttr().Set(vecs([]).reshape(-1,3))
        self.temps[ROOT+'/dressing']=('room',)
        self.temps[BODY+'/basket']=('basket',)
        for n,off in {'blade':GRIP_OFFSET, 'sticks':[-.09,0,.11],
                      'whisk':[0,0,.055], 'spoon':[-.066,0,.054],
                      'fork':[-.067,0,.032]}.items():
            shape=(.014,.086,.014) if n=='blade' else (.025,.005,.005)
            self.proxy(BODY+'/'+n+'/handleSupport','box',shape,off)
        for n in CUPS:self.proxy(BODY+'/'+n+'/foot','cyl',(.012,.003),(0,0,-.0015))
        # Upright parked utensils have handle rests outside the food and the tool sweep.
        for n in ('sticks','whisk','spoon','fork'):
            off={'sticks':[-.09,0,.11],'whisk':[0,0,.055],
                 'spoon':[-.066,0,.054],'fork':[-.067,0,.032]}[n]
            foot=self.home[n]+off
            support=str(self.xform(ROOT+'/'+n+'Rest',[foot[0],foot[1],COUNTER]).GetPath())
            z=foot[2]-COUNTER-.003
            self.lathe(support+'/post',[(.012,0),(.014,.002),(.004,.005),(.003,z-.004),(.008,z-.002),(.007,z)],'steel')

    def prepare(self,*args):
        # Build typed arrays while the previous frame is rendering. No stage
        # access here. Only the next solved exposure can enter this batch.
        self.batch=[]
        self._publish(*args)
        return self.batch

    def commit(self,batch):
        with Sdf.ChangeBlock():
            for attr,value in batch:
                if not attr.Set(value):raise RuntimeError('USD material update failed')

    def publish(self,*args):
        self.commit(self.prepare(*args))

    def _publish(self,tissue,dress,pos,leaf_load,opening,fork_pos,fork_load):
        # The same finite reservoirs that heat the flesh supply the measured
        # level and drive ripples during entry, extraction and simmer.
        for b,(skin,orig,loc,r,name) in enumerate(self.water_surfaces):
            pts=orig.copy()
            grams=tissue.hot_g if b==0 else tissue.cold_g
            x,y=pts[:,:2].T
            radius,meniscus=self.water_profile[b]
            depth=grams/1e6/(np.pi*(.1 if b==0 else .103)**2)
            pts[:,2]=depth+meniscus
            coverage=tissue.cover[b].mean()
            if coverage:pts[:,2]+=.00034*coverage*np.sin(290*radius-11*dress.t)
            if not b:
                heat=np.clip((tissue.hot-88)/11,0,1)*min(1.,tissue.heat_W/230)
                if heat:pts[:,2]+=.00048*heat*np.cos(550*x+7*dress.t)*np.sin(422*y-12*dress.t)
            self.change(self.water_inputs[b],vecs(pts))
        for op,side in self.jaw_inputs:
            self.change(op,V3([0,side*(opening-.011),0]))
        outer=1-np.exp(-5.*tissue.set[:,0])
        internal=.28*tissue.set[:,1]+.59*tissue.set[:,-1]
        for mesh,col,j,name,shader,rho,orig in self.food_shaders:
            surface=tissue.set[j,0]
            subsurface=tissue.set[j,1]
            wet=min(1.,.72+.22*tissue.film[j]/.23+.08*tissue.denatured_loss[j]+
                    .20*float(NAMES[j] in dress.on))
            # The centre remains pearly beneath a shallow set film. Resolve
            # surface and deep opacity separately from the actual thermal field.
            band=self.bands[j,name]
            diffuse,rough,coat,opacity=self.surface_inputs[j,name]
            # Match the material's 16-bit coefficient resolution. Thermal
            # probes always use the unquantised solver values for this step.
            tone=(round(float(outer[j])*65535),round(float(internal[j])*65535))
            if self.tones.get((j,name))!=tone:
                self.change(diffuse,kernels.albedo(col,band,tone[0]/65535,tone[1]/65535))
                self.tones[j,name]=tone
            self.finish(rough,.209-.151*wet+.024*surface)
            self.finish(coat,.25+.48*wet)
            self.finish(opacity,min(1.,.778+(.157 if name=='rim' else 0)+.133*surface+.13*subsurface))
            pts=orig
            # The unbacked periphery sags under gravity on a narrow tine bed.
            if j==10 and fork_load>0 and np.linalg.norm(pos[j]-fork_pos)<.026:
                pts=orig.copy()
                cantilever=np.maximum(abs(pts[:,1])-TINE_EDGE,0.)
                pts[:,2]-=np.minimum(1,fork_load/.13)*7.8*cantilever**2
            if j==10:self.change(self.fork_inputs[name],vecs(pts))
            if name==('face' if j%2 else 'cut'):self.tops[j]=pts
        for mesh,orig,j,shader in self.leaf_deform:
            wet=dress.on[LEAVES[j]].sum() if LEAVES[j] in dress.on else 0.
            pts=kernels.lamina(orig,self.leaf_free[j],pos,j,wet,leaf_load[j])
            point_attr,coat_attr=self.leaf_inputs[j]
            self.change(coat_attr,np.float32(.17+.56*min(1.,wet/.32)))
            self.change(point_attr,vecs(pts))
            self.tops[j+12]=pts
        for i,op in enumerate(self.scales_inputs):
            frac=max(.0001,dress.stock[i]/DOSES[CUPS[i]])
            self.change(op,Gf.Vec3f(float(frac**.24),float(frac**.24),float(frac**.55)))
        loaded=float(max(.001,dress.spoon.sum()/8.))
        self.change(self.spoon_input,Gf.Vec3f(loaded**.22,loaded**.22,loaded**.56))
        volume=np.dot(dress.bowl,1/DENSITY)
        # Absorption from soy concentration, plus clouding from emulsification.
        soy=1-np.exp(-8*dress.bowl[2]/max(.001,volume))
        oil=dress.bowl[0]/max(.001,dress.bowl.sum())
        tint=np.array([.88,.595,.011])*(.58+.42*min(1.,2*oil))
        tint=tint*(1-soy)+np.array([.164,.036,.007])*soy+dress.mix*np.array([.035,.031,.015])
        self.change(self.bowl_inputs[0],Gf.Vec3f(*map(float,tint)))
        self.change(self.bowl_inputs[1],np.float32(.53+.27*soy))
        self.change(self.bowl_inputs[2],Gf.Vec3f(*map(float,[max(.001,min(1.,volume/8)**.5)]*2+[max(.001,(dress.level-MIX[2])/.012)])))
        points=[]; scales=[]; kinds=[]
        self.wet_faces(dress,pos,points,scales,kinds)
        # Reconstruct the in-flight column from its measured lip and the
        # gravity-integrated parcels. A detached tail renders as drops.
        parcels=sorted(dress.drops,key=lambda a:-a[0][2])
        upstream=np.array(dress.emissions[-1]['lip_m']) if dress.emissions else None
        for pt,vel,q in parcels:
            kind=0 if np.count_nonzero(q)>1 else 2+int(np.argmax(q))
            volume=float(np.dot(q,1/DENSITY))*1e-6
            if upstream is None or kind>=5:
                r=(volume*3/(4*np.pi))**(1/3)
                points.append(pt); scales.append([r,r,2.1*r]); kinds.append(kind)
            else:
                span=np.linalg.norm(pt-upstream)
                r=min(.0045,np.sqrt(volume/(np.pi*max(.001,span))))
                count=max(2,int(np.ceil(span/max(r,.0006))))
                for t in range(count):
                    points.append(upstream+(pt-upstream)*((t+.5)/count))
                    scales.append([r,r,1.8*span/count]); kinds.append(kind)
            upstream=pt
        self.change(self.beam_inputs[0],np.asarray(kinds,dtype="i"))
        self.change(self.beam_inputs[1],vecs(points).reshape(-1,3))
        self.change(self.beam_inputs[2],vecs(scales).reshape(-1,3))

    def film_mesh(self,j,parent,pts,faces):
        # Derived from precisely the same vertices as the exposed surface.
        # Integrate volume over triangles, preserving the actual impact sites.
        tri=np.array([[f[0],f[k],f[k+1]] for f in faces for k in range(1,len(f)-1)],dtype='i')
        a,b,c=pts[tri.T]
        area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
        weights=np.bincount(tri.ravel(),weights=np.repeat(area/3,3),minlength=len(pts))
        film=self.mesh(parent+'/oilFilm',pts,tri,'vinaigrette')
        film.CreateVisibilityAttr('invisible')
        self.temps[parent+'/oilFilm']=('room',)
        self.films[j]=(film,tri,weights)
        self.tops[j]=pts

    def wet_faces(self,dress,pos,points,scales,kinds):
        # This list is append-only. Index by host so the amount of work on
        # a loaded plate grows with new impacts, not all host/parcel pairs.
        for idx in range(sum(map(len,self.surface_groups.values())),len(dress.deposits)):
            q=dress.deposits[idx]
            self.surface_groups.setdefault(q[0],[]).append((idx,*q[1:]))
        for j in set(self.surface_groups):
            group=self.surface_groups[j]
            film,tri,weights=self.films[j]
            top=self.tops[j]
            # Deposits move in the host coordinates. The horizontal coordinates
            # never change with compressive strain, gravity sag or wetting.
            stable=1-np.exp(-6*(dress.t-group[-1][-1]))==1.
            cached=self.film_cache.get(j)
            if stable and cached is not None and cached[0]==len(group):
                _,depth,wet,spots=cached
                self._lift(j,top,depth,wet,spots,dress,pos,points,scales,kinds,True)
                continue
            depth=np.zeros(len(top))
            flecks=[]
            for idx,offset,ml,pepper,t in group:
                centre=top[self.kdt[j].query(offset)[1],:2]
                x,y=(top[:,:2]-centre).T
                # Wetting front grows by capillary flow. Smoothly saturate
                # inside the irregular contact line, with a raised meniscus.
                reach=(.004+.021*np.sqrt(ml))*(.40+.68*(1-np.exp(-6*(dress.t-t))))
                theta=np.arctan2(y,x)
                edge=reach*(1+.11*np.sin(4*theta+j)+.076*np.cos(7*theta-idx))
                d=(edge-np.hypot(.92*x,1.14*y))/.00135
                shape=np.clip(d+.4,0.,1.)*(.89+.18*np.exp(-(d-1)**2)+.067*np.sin(521*x)*np.cos(689*y))
                depth+=shape*(ml*1e-6/max(1e-12,shape@weights))
                if pepper>0:flecks.append((idx,centre,reach,pepper))
            # Shallow fluid relaxes over the rest of the same face.
            cap=.00084
            surplus=np.maximum(depth-cap,0)@weights
            depth=np.minimum(depth,cap)
            space=np.maximum(cap-depth,0)
            depth+=space*surplus/max(1e-12,space@weights)
            wet=tri[depth[tri].mean(axis=1)>.000036]
            if not len(wet):continue
            spots=self._spots(j,flecks)
            if stable:self.film_cache[j]=(len(group),depth,wet,spots)
            self._lift(j,top,depth,wet,spots,dress,pos,points,scales,kinds,False)
        self.collect_pool(dress)

    def _spots(self,j,flecks):
        if not flecks:return None
        indexes=[];radii=[];scales=[];kinds=[]
        for idx,centre,reach,pepper in flecks:
            prev=self.pepper_cache.get(idx)
            if prev is None or prev[0]!=reach:
                k=np.arange(min(18,2+int(pepper*5600)))
                angle=idx*2.39996+k*1.843
                a,b=np.cos(angle),np.sin(angle)
                spot=centre+(reach*np.where(k%3==0,.82+.15*b,.47+.38*a))[:,None]*np.c_[a,b]
                l=self.kdt[j].query(spot)[1]
                grain=k%3!=0
                rr=np.where(grain,.00029+.00011*a,.00060+.00023*a)
                prev=(reach,l,rr,np.c_[rr,.78*rr,rr*np.where(grain,.94,.71)].tolist(),grain.astype(int).tolist())
                self.pepper_cache[idx]=prev
            _,l,rr,scale,kind=prev
            indexes.append(l)
            radii.append(rr)
            scales.extend(scale)
            kinds.extend(kind)
        return np.concatenate(indexes),np.concatenate(radii),scales,kinds

    def _lift(self,j,top,depth,wet,spots,dress,pos,points,scales,kinds,unchanged):
        # A settled film on a rigid cut hemisphere already shares its parent
        # transform. The flexible leaves and the forked bite still deform.
        vertices,counts,indices,visible=self.film_inputs[j]
        if not unchanged or j==10 or j>=12:
            lifted=top.copy()
            lifted[:,2]+=depth+.000035
            self.change(vertices,vecs(lifted))
        if not unchanged:
            self.change(counts,np.full(len(wet),3,dtype='i'))
            self.change(indices,wet.ravel())
            self.change(visible,'inherited')
        if spots is not None:
            l,rr,scale,kind=spots
            pt=top[l]
            pt[:,2]+=depth[l]+.000035+.13*rr
            points.extend(pos[j]+pt@dress.rotation[j].T)
            scales.extend(scale)
            kinds.extend(kind)

    def collect_pool(self,dress):
        if not dress.runoff:return
        m,xy,tri=self.plate_pool
        self.change(self.pool_inputs[0],'inherited')
        self._spread(dress,m,xy,tri)

    def _setup_pool(self):
        if self.plate_pool is None:
            # Spread on the flat inner well only; retain the dark outer rim.
            line=np.linspace(-.114,.114,81)
            x,y=np.meshgrid(line,line)
            xy=np.c_[x.ravel(),y.ravel()]
            tri=np.array([[k,k+1,k+82] for k in range(80*81) if k%81<80]+
                         [[k,k+82,k+81] for k in range(80*81) if k%81<80],dtype='i')
            m=self.mesh(BODY+'/plate/runoff',np.c_[xy,np.zeros(len(xy))],tri,'amber',smooth=False)
            m.CreateVisibilityAttr('invisible')
            self.plate_pool=(m,xy,tri)
            self.pool_active=np.linalg.norm(xy,axis=1)<.112

    def _spread(self,dress,m,xy,tri):
        # Reduce the capillary width to the nearest micrometre (cell pitch
        # 2850 um). The key includes each append-only parcel, not the stage.
        widths=tuple(round(5000+15000*(1-math.exp(-.89*(dress.t-t))))
                     for _,_,t in dress.runoff)
        if widths==self.last_pool:return
        h=self.settled_runoff.copy()
        active=self.pool_active
        area=(.228/80)**2
        for i in range(self.settled_count,len(dress.runoff)):
            p,ml,t=dress.runoff[i]
            if i==len(self.d2):self.d2.append(((xy-p)**2).sum(1))
            w=np.exp(-self.d2[i]/(widths[i]*1e-6)**2)*active
            h+=w*(ml*1e-6/max(1e-12,area*w.sum()))
            if widths[i]==20000 and i==self.settled_count:
                self.settled_runoff[:]=h
                self.settled_count+=1
        # Prefer wet cells along the impact fronts. Dry cells no longer
        # receive a uniform share of every overflow. Preserve all plate mass.
        cap=.00215
        for _ in range(8):
            excess=np.maximum(h-cap,0.).sum()
            if not excess:break
            h=np.minimum(h,cap)
            space=(cap-h)*active
            free=space*h/(h+.00013)
            if free.sum()<1.e-12:free=space
            h+=free*(excess/free.sum())
        self.last_pool=widths
        actual,shown=wetted_surface(xy,tri,h,area)
        self.change(self.pool_inputs[1],vecs(actual))
        self.change(self.pool_inputs[2],np.full(len(shown),3,dtype='i'))
        self.change(self.pool_inputs[3],shown.ravel())

def wetted_surface(xy, tri, h, area):
    """Cut a continuous contact line through the plate cells. Lengths are metres."""
    # Interpolate a lightly filtered level set, only to locate the contact
    # line. Keep the conservative height field in the interior.
    field = h.reshape(81,81)
    edges = np.pad(field,1,mode="edge")
    iso = (4*field+edges[1:-1,2:]+edges[1:-1,:-2]+edges[:-2,1:-1]+edges[2:,1:-1]).ravel()/8
    signed = np.minimum(iso-0.000075,(.112-np.linalg.norm(xy,axis=1))*.12)
    side = signed[tri] > 0.
    count = side.sum(axis=1)
    xyz = np.column_stack((xy,h))
    faces = [tri[count==3]]
    # A triangle with one inside vertex becomes a triangle. Two inside
    # vertices produce a quadrilateral, split on its interior diagonal.
    for size in (1,2):
        mask = count == size
        if not np.any(mask):continue
        ids = tri[mask]
        j = np.argmax(side[mask] if size==1 else ~side[mask],axis=1)
        a,b,c = ids[np.arange(len(ids))[:,None],(j[:,None]+np.arange(3))%3].T
        ends=[]
        for other in (b,c):
            f = signed[a]/(signed[a]-signed[other])
            p = xy[a]+(xy[other]-xy[a])*f[:,None]
            ends.append(len(xyz)+np.arange(len(a)))
            xyz=np.vstack((xyz,np.column_stack((p,np.zeros(len(p))))))
        v,w=ends
        if size==1:faces.append(np.column_stack((a,v,w)))
        else:faces.extend((np.column_stack((v,b,c)),np.column_stack((v,c,w))))
    shown=np.vstack(faces).astype('i')
    if not len(shown):return xyz,shown
    # A triangle's integrated height is its area times the mean height.
    # Restore any volume removed at the sub-cell wetting front.
    u,v,w=xyz[shown].transpose((1,0,2))
    d=v-u;e=w-u
    A=.5*(d[:,0]*e[:,1]-d[:,1]*e[:,0])
    present=(A*(u[:,2]+v[:,2]+w[:,2])).sum()/3.
    if present>1e-16:xyz[:,2] *= (h.sum()*area)/present
    return xyz,shown
