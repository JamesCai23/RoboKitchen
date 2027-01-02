from pathlib import Path
import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom as G, UsdPhysics as P, PhysxSchema as X, UsdShade as S, Vt
from stations import profile,slope_boxes
from forms import Surface, food, vessel, screen, ellipsoid, smooth_normals
import plating
import name_tabs

from stations import (ROOT, B, BASE, PANS, DYNAMIC_VESSELS, DENS, ISSUE, SOLIDS, PREP,
                      TOOL_HOME, nest_xy, LOT, REGIONS, LID_BASE)

def vector(v):return Gf.Vec3f(*map(float,v))
def point(v):return Gf.Vec3d(*map(float,v))


class Kitchen:
    def __init__(self,stage,resume=None):
        self.deforming_faces={};self.wet_shells={};self.resume=resume;self.centres={};self.lengths={}
        self.s=stage; self.parts={};self.home={};self.kg={};self.sizes={};self.surfaces={};self.liquid_ops={}
        self.paths={};self.sensor_paths={};self.pose_ops={};self.mat={}
        for n in ['Steamer0','Steamer1','Lid0','Lid1','tool0','tool1','tool2','Oil0','Oil1','Trivet0','Trivet1','RibbedVase']:
            stage.GetPrimAtPath('/World/'+n).SetActive(False)
        # No active joint may link the two now fixed sides of the kitchen fittings.
        for joint in [p for p in stage.Traverse() if p.IsA(P.Joint)]:
            joint.SetActive(False)
        # Secured for the experiment. The furnished gas hobs and counter are retained.
        for p in stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                P.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
        G.Xform.Define(stage,ROOT);G.Xform.Define(stage,B.rstrip('/'))
        G.Xform.Define(stage,ROOT+'/Exposure')
        p=P.Scene.Define(stage,'/World/physics')
        p.CreateGravityDirectionAttr(vector([0,0,-1]));p.CreateGravityMagnitudeAttr(9.81)
        opts=X.PhysxSceneAPI.Apply(p.GetPrim())
        opts.CreateEnableGPUDynamicsAttr(False)
        opts.CreateBroadphaseTypeAttr('MBP')
        opts.CreateSolverTypeAttr('TGS')
        opts.CreateEnableCCDAttr(True)
        self.make_materials()
        self.box(ROOT+'/Bench',[0,-.77,.869],[1.83,.51,.05],True,'wood')
        self.box(ROOT+'/LeftWing',[-.82,-.285,.87],[.23,.55,.048],True,'wood')
        self.box(ROOT+'/RightWing',[.824,-.30,.87],[.23,.53,.048],True,'wood')
        for x in [-.80,.80]:self.box(ROOT+('/legL' if x<0 else '/legR'),[x,-.936,.424],[.044,.044,.848],True,'wood')
        # Keep the lid clear of the glass, gas controls and the hinged damper.
        lx,ly,_=TOOL_HOME['lid']
        self.box(ROOT+'/LidStand',[lx,ly,.92375],[.130,.130,.0525],True,'metal')
        for key in ['extract','fry','noodles']:
            x,y,z,r,*_=PANS[key]
            self.box(ROOT+'/rest_'+key,[x,y,z-.006],[1.36*r,1.36*r,.012],True,'metal')
        for name, (x,y,z,r,h,m,k) in PANS.items():
            path=self.root(name,(x,y,z+.001),m,name in DYNAMIC_VESSELS,(r,r,h))
            shell=self.draw(path+'/shell',vessel(r,h,k,name),'metal' if k in ['steel','ladle'] else 'glaze')
            name_tabs.install(self,name,r,h)
            if name in ("left","right"):self.wet_shells[name]=shell
            if profile(name):
                a,b,base,top=profile(name)
                self.disk(path+'/floor',a+.0017,base,base/2)
                for i,(pos,dims,az,phi) in enumerate(slope_boxes(name)):
                    g=G.Cube.Define(self.s,path+f'/skirt_{i}')
                    g.CreateSizeAttr(1);g.AddTranslateOp().Set(point(pos))
                    g.AddRotateZOp().Set(math.degrees(az));g.AddRotateYOp().Set(math.degrees(phi))
                    g.AddScaleOp().Set(vector(dims));self.collide(g.GetPrim());g.MakeInvisible()
                if name=='ladle':
                    self.box(path+'/stem',[-r,0,h+.09],[.009,.008,.18],True)
            else:self.walls(path,r,h,k in ['porcelain','ladle'])
            # Liquid height and wetted radius follow the inside wall profile.
            mesh=G.Mesh.Define(stage,self.sensor_paths[name]+'/contents')
            mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
            n=64
            mesh.CreateFaceVertexCountsAttr([3]*n)
            mesh.CreateFaceVertexIndicesAttr([v for j in range(n) for v in (0,j+1,(j+1)%n+1)])
            rim=np.arange(n)*2*math.pi/n
            mesh.CreatePointsAttr([(0.,0.,.003)]+[(float(.8*r*np.cos(a)),float(.8*r*np.sin(a)),.003) for a in rim])
            mesh.MakeInvisible()
            self.bind(mesh.GetPrim(),'stock_surface' if name in ('left','right') else
                      'broth' if name in ('clean','ladle') else 'liquid')
            self.liquid_ops[name]=mesh
        for n,p in TOOL_HOME.items():
            dims={'lid':(.105,.105,.018),'sieve':(.115,.115,.03),'knife':(.052,.028,.005),'spoon':(.025,.03,.009)}[n]
            path=self.root(n,p,{'lid':.19,'sieve':.105,'knife':.185,'spoon':.065}[n],True,dims)
            s=Surface()
            if n=='sieve':
                self.draw(path+'/weave',screen(.117),'metal')
                self.disk(path+'/filter',.114,.002,.002)
                # Stop fast solids crossing the thin screen in one solver
                # substep. Back it only below the mesh, clear of the rim.
                # The previous second disk had a coincident top with the
                # filter and could report a normal from below a thin slice.
                # A box manifold behind the screen supports its centre.
                # Tile the annular shoulders within the 93 mm backing and
                # below the actual filter. Leave the clean pot rim free.
                for j in range(-4,5):
                    y=.020*j
                    half=math.sqrt(.093**2-(abs(y)+.010)**2)
                    self.box(path+f'/seat_{j+4}',[0.,y,-.0075],
                             [2*half,.020,.017],True)
                self.walls(path,.115,.029,False,False)
            elif n=='lid':
                s.rings([.0001,.101,.106,.104,.085,.042,.012,.01,.019,.019,.013,.0001],[-.002,-.002,.001,.004,.009,.016,.019,.027,.031,.035,.038,.039],[.47,.019,.014])
                self.draw(path+'/enameled',s,'glaze');self.disk(path+'/rim',.104,.005,.0025-LID_BASE)
            elif n=='knife':
                self.box(path+'/back',[0,0,0],[.092,.042,.004],True)
                self.box(self.sensor_paths[n]+'/back',[0,0,0],[.092,.042,.004],False,'metal')
                s.tube([[.042,0,0],[.07,0,.001],[.13,0,.003]],.009,[.14,.068,.026],12,.7)
                self.draw(path+'/grip',s,'food')
            else:
                ellipsoid(s,[0,0,0],[.019,.03,.006],[.36,.19,.088],np.random.default_rng(2))
                s.tube([[0,.02,0],[0,.080,.006],[0,.16,.012]],.0058,[.42,.21,.09],12,.75)
                self.draw(path+'/maple',s,'woodgrain');self.box(path+'/contact',[0,0,0],[.028,.052,.010],True)
        self.build_food()
        from pxr import UsdLux
        fill=UsdLux.RectLight.Define(self.s,ROOT+'/ServiceLight')
        fill.AddTranslateOp().Set(point([-.44,-.83,1.61]))
        fill.CreateWidthAttr(.63);fill.CreateHeightAttr(.46);fill.CreateIntensityAttr(1110.)
        fill.CreateColorAttr(vector([1.,.93,.85]))
        # Narrow window behind the bowls gives the water film a readable
        # reflection at an oblique angle without changing the camera exposure.
        strip=UsdLux.RectLight.Define(self.s,ROOT+'/WindowStrip')
        strip.AddTranslateOp().Set(point([-.54,-.493,1.42]))
        strip.AddRotateXOp().Set(-33.)
        strip.CreateWidthAttr(.49);strip.CreateHeightAttr(.092)
        strip.CreateIntensityAttr(1360.);strip.CreateColorAttr(vector([1.,.979,.947]))


    def make_materials(self):
        for name,rough,metal in [('food',.49,0),*(('wet_'+kind,.28,0) for kind in SOLIDS if kind!='ramen'),('starch',.175,0),('broth',.085,0),('stock_surface',.135,0),('woodgrain',.42,0),('glaze',.23,.09),('metal',.23,.77),('liquid',.14,.01),('wood',.49,0)]:
            p=ROOT+'/Materials/'+name
            m=S.Material.Define(self.s,p);sh=S.Shader.Define(self.s,p+'/surface');sh.CreateIdAttr('UsdPreviewSurface')
            pv=S.Shader.Define(self.s,p+'/tint');pv.CreateIdAttr('UsdPrimvarReader_float3');pv.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
            if name.startswith('wet_'):
                # Keep an independent color lookup per ingredient. Some RTX
                # launches resolve a shared primvar reader to its fallback.
                pv.CreateInput('fallback',Sdf.ValueTypeNames.Float3)
            if name in ('starch','broth','stock_surface'):
                fallback={'starch':(.90,.76,.48),'broth':(.63,.238,.036),'stock_surface':(.81,.325,.062)}[name]
                pv.CreateInput('fallback',Sdf.ValueTypeNames.Float3).Set(vector(fallback))
            pv.CreateOutput('result',Sdf.ValueTypeNames.Float3)
            sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(pv.ConnectableAPI(),'result')
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough);sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
            if name=='starch':
                self.strand_roughness=sh.GetInput('roughness')
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.38)
                self.film=sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float)
                self.film.Set(0.)
                sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.105)
            if name in ('broth','stock_surface'):
                # A translucent thin scattering surface. Absorption beneath
                # this plane is evaluated in metres inside Process.visuals.
                sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.76 if name=='stock_surface' else .16)
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.334)
            if name=='liquid':
                opacity=S.Shader.Define(self.s,p+'/opacity');opacity.CreateIdAttr('UsdPrimvarReader_float');opacity.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayOpacity')
                opacity.CreateOutput('result',Sdf.ValueTypeNames.Float);sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(opacity.ConnectableAPI(),'result')
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');self.mat[name]=m

    def bind(self,p,mat):S.MaterialBindingAPI.Apply(p).Bind(self.mat[mat])

    def root(self,name,pos,kg,dynamic,dims):
        path=(B if dynamic else ROOT+'/Fixed/')+name
        if self.resume and dynamic:
            pos=self.resume.initial(name,pos)
        body=G.Xform.Define(self.s,path);body.AddTranslateOp().Set(point(pos));
        motion = self.resume.motion(name) if self.resume and dynamic else {}
        x,y,z,w = motion.get('orientation_xyzw',(0.,0.,0.,1.))
        body.AddOrientOp(G.XformOp.PrecisionFloat).Set(Gf.Quatf(w,x,y,z))
        self.home[name]=np.asarray(pos,dtype=float);self.kg[name]=kg;self.sizes[name]=np.asarray(dims);self.paths[name]=path
        self.sensor_paths[name]=path
        if dynamic:
            # The renderer reads only an immutable exposure of a dynamic
            # actor. The original rigid and collision hierarchy stays live.
            self.sensor_paths[name]=ROOT+'/Exposure/'+name
            optical=G.Xform.Define(self.s,self.sensor_paths[name])
            self.pose_ops[name]=optical.AddTransformOp()
            self.pose_ops[name].Set(body.GetLocalTransformation())
            p=body.GetPrim();P.RigidBodyAPI.Apply(p);ma=P.MassAPI.Apply(p);ma.CreateMassAttr(kg)
            if 'velocity_m_s' in motion:
                rigid=P.RigidBodyAPI(p)
                rigid.CreateVelocityAttr(vector(motion['velocity_m_s']))
                rigid.CreateAngularVelocityAttr(vector(np.rad2deg(motion['omega_rad_s'])))
            ma.CreateCenterOfMassAttr(vector([0,0,0]))
            x,y,z=dims;ma.CreateDiagonalInertiaAttr(vector(np.maximum(1e-8,kg*np.array([y*y+z*z,x*x+z*z,x*x+y*y])/3)))
            rb=X.PhysxRigidBodyAPI.Apply(p);rb.CreateLinearDampingAttr(.18);rb.CreateAngularDampingAttr(1.15)
            rb.CreateMaxDepenetrationVelocityAttr(.15);rb.CreateSleepThresholdAttr(.001)
            # Swept impacts on the actual upward and tilted sieve. All
            # contacts are solved by PhysX, with the same mass and loads.
            if name.startswith(('ginger_', 'garlic_clove_', 'dried_shiitake_')) and not name.startswith('ginger_stick_'):
                rb.CreateEnableCCDAttr(True)
        return path

    def collide(self,p):
        P.CollisionAPI.Apply(p);c=X.PhysxCollisionAPI.Apply(p);c.CreateContactOffsetAttr(.0004);c.CreateRestOffsetAttr(0.)

    def box(self,path,pos,size,collide,material=None,angle=0):
        g=G.Cube.Define(self.s,path);g.CreateSizeAttr(1);g.AddTranslateOp().Set(point(pos))
        if angle:g.AddRotateZOp().Set(float(angle))
        g.AddScaleOp().Set(vector(size))
        if collide:self.collide(g.GetPrim())
        if material:
            g.CreateDisplayColorAttr([vector([.30,.18,.10] if material=='wood' else [.40,.42,.43])]);self.bind(g.GetPrim(),material)
        else:g.MakeInvisible()
        return g

    def disk(self,path,r,h,zc):
        g=G.Cylinder.Define(self.s,path);g.CreateRadiusAttr(float(r));g.CreateHeightAttr(float(h));g.AddTranslateOp().Set(point([0,0,zc]))
        self.collide(g.GetPrim());g.MakeInvisible()

    def walls(self,path,r,h,bowl,floor=True):
        # Compound open vessel. Separate rings approximate the flared interior.
        base=.46 if bowl else .89
        if floor:self.disk(path+'/floor',r*base,.004,.001)
        for j in range(2):
            rad=r*(base+(1-base)*(j+.5)/2)
            for i in range(16):
                a=i*2*math.pi/16
                self.box(path+f'/wall_{j}_{i}',[rad*math.cos(a),rad*math.sin(a),(j+.5)*h/2],
                         [.004,2*rad*math.tan(math.pi/16)+.002,h/2+.001],True,angle=math.degrees(a))

    def draw(self,path,s,mat):
        if path.startswith(B):
            name,leaf=path[len(B):].split('/',1)
            path=self.sensor_paths[name]+'/'+leaf
        g=G.Mesh.Define(self.s,path);p=np.asarray(s.points,dtype=np.float32)
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p)); faces=np.asarray(s.faces,np.int32)
        g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),4,np.int32)))
        g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten()));g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
        if path.endswith('/skin'):
            g.CreateOrientationAttr(G.Tokens.rightHanded)
            g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(smooth_normals(p,faces)))
            g.SetNormalsInterpolation(G.Tokens.vertex)
            name=path.split('/')[-2]
            self.deforming_faces[name]=faces
        colors=np.asarray(s.colors,np.float32);g.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(colors));self.bind(g.GetPrim(),mat)
        return g,p,colors

    def build_food(self):
        rng=np.random.default_rng(222)
        for kind,(count,grams) in SOLIDS.items():
            weights=rng.uniform(.91,1.09,count);weights=weights/weights.sum()*grams
            for j,w in enumerate(weights):
                name=f'{kind}_{j:02d}';s=food(kind,2220+len(self.parts),w)
                if kind=='ramen':
                    # Keep the measured R57 nest envelope and all contact
                    # proxies. Resolve the same dry lot in finer strands.
                    seat=np.asarray(s.points)
                    s=Surface()
                    plating.strands(s,np.random.default_rng(2220+len(self.parts)),w)
                    fine=np.asarray(s.points)
                    scale=np.ptp(seat,axis=0)/np.ptp(fine,axis=0)
                    shift=seat.min(0)-fine.min(0)*scale
                    s.points=fine*scale+shift
                    s.spines=(s.spines*scale+shift).astype('f')
                    self.centres[name]=s.spines
                    lines=s.spines[::8].reshape(-1,65,3)
                    self.lengths[name]=float(np.linalg.norm(np.diff(lines,axis=1),axis=2).sum())
                p=np.asarray(s.points);dims=(p.max(0)-p.min(0))*.5
                if kind=='firm_tofu':
                    phi=j*2.4; rr=.013*np.sqrt(j)
                    pos=np.array(PANS['dredge'][:3])+[rr*np.cos(phi),rr*np.sin(phi),.012+.022*(j//12)]
                elif kind in ('dried_shiitake','ginger'):
                    x,y=PREP[kind]
                    dx,dy=(((j%3-1)*.048,(j//3-.5)*.050) if kind=='dried_shiitake'
                           else ((j%2-.5)*.035,(j//2-.5)*.024))
                    pos=[x+dx,y+dy,.898-p[:,2].min()+.002]
                elif kind=='garlic_clove':
                    pos=[PREP[kind][0]+.014*(2*j-1),PREP[kind][1],BASE-p[:,2].min()+.003]
                elif kind in ('ramen','pak_choi'):
                    x,y=PREP[kind];dx,dy=nest_xy(j)
                    pos=[x+dx*(1 if kind=='ramen' else 1.1),y+dy,BASE-p[:,2].min()+.003]
                else:
                    x,y=PREP[kind]
                    dx,dy={'beansprouts':(.083,.060),'carrot':(.068,.049),'ginger_stick':(.067,0.),
                           'chopped_coriander':(.047,.049),'crushed_peanuts':(.051,.042)}.get(kind,(.033,.032))
                    pos=[x+dx*(j%2-.5),y+dy*(j//2-.5),BASE-p[:,2].min()+.002]
                path=self.root(name,pos,float(w*.001),True,dims)
                # Use the same vertex-albedo binding as the working shoots
                # and greens. No edible surface inherits the grip material.
                shader='starch' if kind=='ramen' else 'wet_'+kind
                if j==0 and kind!='ramen':
                    fallback=np.mean(np.asarray(s.colors),axis=0)
                    tint=S.Shader.Get(self.s,ROOT+'/Materials/'+shader+'/tint')
                    tint.GetInput('fallback').Set(vector(fallback))
                g,vertices,colors=self.draw(path+'/skin',s,shader)
                self.surfaces[name]=(g,vertices,colors);self.parts[name]=(kind,j)
                ctr=(p.max(0)+p.min(0))*.5
                if kind=='ramen':
                    # The four nests have rounded footprints. Square corners on
                    # bounding boxes would snag the pot wall above the water.
                    self.box(path+'/core',ctr,dims*[1.84,1.20,1.82],True)
                    self.box(path+'/cross',ctr,dims*[1.14,1.84,1.82],True)
                elif kind in ('beansprouts','chopped_coriander','crushed_peanuts','carrot','ginger_stick'):
                    # A tapered heap, with the loose tips extending beyond
                    # the more densely packed middle of the material.
                    self.box(path+'/core',ctr,dims*[1.71,1.19,1.43],True)
                    self.box(path+'/cross',ctr,dims*[1.15,1.55,1.31],True)
                else:self.box(path+'/core',ctr,np.maximum(.002,dims*1.82),True)
