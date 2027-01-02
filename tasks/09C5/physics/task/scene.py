from pathlib import Path
import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom as U, UsdPhysics as P, UsdShade as S, Vt
from scipy.spatial import ConvexHull
from . import paper as sheet, ceramic, tissue as flesh
from .root import generate, albedo, BOARD, CUTS, SLOPES
from .material import BOWL, TRAY, PLATE, TOWEL, PAN, OIL, VOLUME, DENSITY

import os
BASE=Path(os.environ['EN26_TRIAL_ROOT']).parent/'references'
TOOLS=['knife','sticks','strainer','skimmer','blot','oil','sugar','soy','water','sesame']
from .reach import HOMES, Z, RADIUS
TOOL_MASS=dict(zip(TOOLS,[.22,.045,.17,.16,.035,.15375,.052,.0496,.049,.046]))
def vec(a):return Gf.Vec3f(*map(float,a))
def xyz(a):return Gf.Vec3d(*map(float,a))
def translate(shape,v):return shape.AddTranslateOp().Set(xyz(v))
def bind(prim,mat):S.MaterialBindingAPI.Apply(prim).Bind(mat)
def colour(a):return Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(a,dtype='f').ravel())

class TissueArray:
    """Initialize a fresh, private Vec3fArray before giving it to USD.

    Only the constructor allocates the destination. Never accept a destination
    argument, modify a Get() value or reuse storage once published. Check the
    packed float ABI and the SDK conversion on first use of each grid shape.
    """
    def __init__(self):
        self.checked=set()
        self.standard=False

    def allocate(self,n):
        # The native loop fills every component of these fresh, unshared
        # arrays. Only value objects are built on the worker, no stage calls.
        if not self.standard:
            out=Vt.Vec3fArray(n)
            out[0]=Gf.Vec3f(0.)
            view=np.asarray(out)
            if n not in self.checked:
                test=np.arange(3*n,dtype='f').reshape(n,3)
                if (view.shape!=(n,3) or view.dtype!=test.dtype or view.strides!=test.strides
                        or view.flags.owndata or view.ctypes.data!=np.asarray(out).ctypes.data):
                    self.standard=True
                else:
                    import ctypes
                    ctypes.memmove(view.ctypes.data,test.ctypes.data,test.nbytes)
                    if not np.array_equal(np.asarray(out),np.asarray(colour(test))):
                        self.standard=True
                    else:self.checked.add(n)
            if not self.standard:return out,view.ctypes.data
        a=np.empty((n,3),'f')
        return a,a.ctypes.data

def mesh(s,path,pts,faces,mat=None):
    m=U.Mesh.Define(s,path);m.CreatePointsAttr(colour(pts))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces]);m.CreateFaceVertexIndicesAttr(np.concatenate(faces).tolist())
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    if mat:bind(m.GetPrim(),mat)
    return m
def collision(p,hide=False):
    P.CollisionAPI.Apply(p)
    p.AddAppliedSchema('PhysxCollisionAPI')
    p.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0008)
    p.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(.00005)
    if hide:U.Imageable(p).MakeInvisible()
def box(s,path,center,size,mat=None,collide=False,hide=False,yaw=0):
    c=U.Cube.Define(s,path);c.CreateSizeAttr(1);translate(c,center)
    if yaw:c.AddRotateZOp().Set(float(yaw))
    c.AddScaleOp().Set(xyz(size))
    if mat:bind(c.GetPrim(),mat)
    if collide:collision(c.GetPrim(),hide)
    return c
def material(s,name,color,rough,metal=0,opacity=1,vertex=False):
    path='/World/TaskFinish/'+name;m=S.Material.Define(s,path)
    p=S.Shader.Define(s,path+'/surface');p.CreateIdAttr('UsdPreviewSurface')
    p.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(vec(color))
    p.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    p.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    p.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    if vertex:
        v=S.Shader.Define(s,path+'/tissue');v.CreateIdAttr('UsdPrimvarReader_float3')
        v.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        p.GetInput('diffuseColor').ConnectToSource(v.ConnectableAPI(),'result')
    m.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(),'surface')
    return m,p
def lathe(s,path,profile,mat,n=64):
    a=np.arange(n)*2*np.pi/n
    pts=np.concatenate([np.stack([r*np.cos(a),r*np.sin(a),np.full(n,z)],1) for r,z in profile])
    quads=[[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j] for i in range(len(profile)-1) for j in range(n)]
    return mesh(s,path,pts,quads,mat)
def wire(s,path,lines,diam,mat):
    c=U.BasisCurves.Define(s,path);c.CreateTypeAttr('linear');c.CreateCurveVertexCountsAttr([len(i) for i in lines])
    c.CreatePointsAttr(colour(np.concatenate(lines)));c.CreateWidthsAttr([diam]);c.SetWidthsInterpolation('constant');bind(c.GetPrim(),mat)
    return c
def disk(s,path,pos,r,h,mat,collide=False,hide=False):
    c=U.Cylinder.Define(s,path);translate(c,pos);c.CreateRadiusAttr(float(r));c.CreateHeightAttr(float(h))
    if mat:bind(c.GetPrim(),mat)
    if collide:collision(c.GetPrim(),hide)
    return c
def rigid(s,path,pos,mass,locked=False):
    root=U.Xform.Define(s,path);translate(root,pos)
    p=root.GetPrim();P.RigidBodyAPI.Apply(p)
    P.MassAPI.Apply(p).CreateMassAttr(float(mass))
    p.AddAppliedSchema('PhysxRigidBodyAPI');p.CreateAttribute('physxRigidBody:sleepThreshold',Sdf.ValueTypeNames.Float).Set(.00003)
    if locked:p.CreateAttribute('physxRigidBody:lockedRotAxis',Sdf.ValueTypeNames.Int).Set(7)
    return p
def basin(s,path,r,h,mat,wirework=False):
    angles=np.linspace(0,2*np.pi,81)
    def ring(rad,z):return np.array([rad*np.cos(angles),rad*np.sin(angles),0*angles+z]).T
    if wirework:
        lines=[ring(r*f,0.) for f in np.linspace(.08,.99,14)]
        lines.extend(ring(r,z) for z in np.linspace(.005,h,10))
        for th in np.arange(36)*np.pi/18:
            lines.append(np.array([[0,0,0],[r*np.cos(th),r*np.sin(th),0],[r*np.cos(th),r*np.sin(th),h]]))
        wire(s,path+'/Filaments',lines,.00115,mat)
        wire(s,path+'/Rim',[ring(r,h)],.003,mat)
        if path.endswith("skimmer"):
            wire(s,path+"/Riser",[np.array([[r,0,h],[r,0,.119]])],.004,mat)
            h=.119
        wire(s,path+'/Handle',[np.array([[r-.002,-.013,h],[r+.135,-.008,h+.034],[r+.15,0,h+.035],[r+.135,.008,h+.034],[r-.002,.013,h]])],.004,mat)
    else:lathe(s,path+'/Ceramic',[(.001,0),(.82*r,0),(r,h),(r+.003,h+.001),(.84*r,-.002),(.001,-.002)],mat)
    disk(s,path+'/BaseProxy',(0,0,-.001),.97*r,.002,None,True,True)
    for i in range(20):
        a=i*np.pi/10
        box(s,path+'/WallProxy'+str(i),(r*np.cos(a),r*np.sin(a),h/2),(.002,r*.324,h),None,True,True,math.degrees(a))

from .surface import Surfaces

class Scene:
    def __init__(self,s):
        self.cache=Surfaces()
        self.tissue_array=TissueArray()
        self.s=s;s.SetEditTarget(s.GetSessionLayer())
        self.pending_view=None
        self.parts,self.scale,self.root_z=generate()
        self.joints=[];self.pigment=[];self.moist=[];self.hulls=[]
        self.stockmesh={};self.stockheight={};self.taskmats={}
        # Park the supplied lid and clear three loose objects from task contacts.
        for name in ['Kettle','Canister5','Canister6','Mill0','Mill1']:
            s.GetPrimAtPath('/World/'+name).SetActive(False)
        lid=s.GetPrimAtPath('/World/CasseroleLid');lid.GetAttribute('xformOp:translate').Set(xyz((1.31,.15,.916)))
        for name in ['Stockpot','BlueSkillet']:P.RigidBodyAPI(s.GetPrimAtPath('/World/'+name)).CreateKinematicEnabledAttr(True)
        if not any(p.IsA(P.Scene) for p in s.Traverse()):
            physics=P.Scene.Define(s,'/World/TaskPhysics');physics.CreateGravityDirectionAttr(vec((0,0,-1)));physics.CreateGravityMagnitudeAttr(9.81)
        def mat(k,c,r,m=0,o=1):
            self.taskmats[k]=material(s,k,c,r,m,o)[0];return self.taskmats[k]
        steel=mat('Steel',(.57,.59,.62),.22,.88);wood=mat('Maple',(.47,.26,.105),.46)
        white=mat('Porcelain',(.87,.90,.89),.20);paper=mat('Paper',(.88,.84,.75),.85)
        glass=mat('CupGlass',(.78,.90,.95),.08,.05,.27)
        ingredients={'oil':(.70,.47,.095),'soy':(.067,.017,.004),'water':(.60,.78,.84),
                     'sugar':(.92,.89,.83),'sesame':(.02,.013,.012)}
        for k,c in ingredients.items():mat(k,c,.42 if k in ('sesame','sugar') else .1,0, .32 if k=='water' else .43 if k=='oil' else 1)
        self.syrupmat,self.syrupshader=material(s,'Amber',(.40,.18,.029),.105,0,.82)
        board=U.Xform.Define(s,'/World/TaskBoard');translate(board,BOARD-[.0075,.1678,.00784])
        ref=U.Xform.Define(s,'/World/TaskBoard/Timber')
        ref.GetPrim().GetReferences().AddReference(str(next((BASE/'visual_studies').rglob('chopping_board.usda'))))
        P.RigidBodyAPI(ref.GetPrim()).CreateRigidBodyEnabledAttr(False)
        box(s,'/World/BoardSupport',BOARD-[0,0,.004],(.342,.24,.008),None,True,True)
        for name,base,rad,h,finish in [('SoakBowl',BOWL,.119,.093,glass),('ServingPlate',PLATE,.137,.016,white)]:
            g=U.Xform.Define(s,'/World/'+name);translate(g,base)
            if name=='ServingPlate':
                v,f=ceramic.geometry()
                plate=mesh(s,str(g.GetPath())+'/Ceramic',v,f,finish)
                P.MeshCollisionAPI.Apply(plate.GetPrim()).CreateApproximationAttr('none')
                collision(plate.GetPrim())
                plate.GetPrim().GetAttribute('physxCollision:restOffset').Set(.00035)
            else:basin(s,str(g.GetPath()),rad,h,finish)
        box(s,'/World/LinedTray',TRAY-[0,0,.002],(.338,.232,.004),steel,True)
        box(s,'/World/TrayLiner',TRAY+[0,0,.001],(.33,.226,.002),paper,True)
        # Woven paper has a dry friction finish and no rebound. Attach the
        # physics material to the very same rectangle that carries the fibres.
        dry=box(s,'/World/DryTowel',TOWEL-[0,0,.001],(2*sheet.HALF[0],2*sheet.HALF[1],.002),paper,True)
        pmaterial=P.MaterialAPI.Apply(paper.GetPrim())
        pmaterial.CreateStaticFrictionAttr(.78)
        pmaterial.CreateDynamicFrictionAttr(.60)
        pmaterial.CreateRestitutionAttr(0.)
        S.MaterialBindingAPI.Apply(dry.GetPrim()).Bind(paper,materialPurpose="physics")
        # Fibre-scale embossing and wet patches share the support coordinates.
        u,v=np.mgrid[-1:1:201j,-1:1:129j]
        u,v=u.ravel(),v.ravel()
        self.paper_xy=np.column_stack((u,v))*sheet.HALF+TOWEL[:2]
        relief=.00006*(1.+np.sin(260*u)*np.sin(148*v))
        pts=np.column_stack((self.paper_xy,TOWEL[2]+relief))
        a=np.arange(len(pts)-129)
        a=a[a%129!=128]
        pm,_=material(s,'Pulp',(1,1,1),.92,vertex=True)
        tissue=mesh(s,'/World/Fibres',pts,np.column_stack((a,a+129,a+130,a+1)),pm)
        self.pulp=tissue.CreateDisplayColorPrimvar(U.Tokens.vertex)
        self.dry=np.array([.925,.899,.856])*(1.+np.random.default_rng(932).normal(0,.029,(len(pts),1)))
        self.jets={}
        for item in ['sugar','soy','water','oil']:
            self.jets[item]=wire(s,'/World/Jet_'+item,[np.array([PAN,PAN+Z*.001])],.003,self.taskmats[item])
            self.jets[item].MakeInvisible()
        self.ignition=[U.Imageable(self.s.GetPrimAtPath('/World/Ignition'+str(i))) for i in (0,1)]
        self.water= disk(s,'/World/BathSurface',BOWL+[0,0,.073],.113,.0007,self.taskmats['water'])
        self.oil=disk(s,'/World/OilSurface',OIL,.084,.0008,self.taskmats['oil'])
        self.syrup=disk(s,'/World/SyrupSurface',PAN,.101,.0004,self.syrupmat)
        self.oil.MakeInvisible();self.syrup.MakeInvisible()
        wire(s,'/World/ProbeStem',[np.array([OIL+[0,.082,.02],OIL+[0,.082,.115],OIL+[0,.089,.124]])],.003,steel)
        disk(s,'/World/ProbeDial',OIL+[0,.088,.132],.016,.006,white)
        self.needleroot=U.Xform.Define(s,'/World/NeedlePivot');translate(self.needleroot,OIL+[0,.088,.136])
        self.needle=self.needleroot.AddRotateZOp()
        wire(s,'/World/NeedlePivot/Needle',[np.array([[0,0,0],[.012,0,0]])],.0011,self.taskmats['soy'])
        for i,p in enumerate(self.parts):
            path='/World/Root_%02d'%i;body=rigid(s,path,p['start'],p['mass'])
            # Cap only penetration stabilization speed, never falling or grip
            # velocity. Actual contact impulses and friction remain in PhysX.
            body.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float).Set(.085)
            surf=[]
            finish=[]
            for k,(points,f,c,texture,film,rim,field) in enumerate(flesh.render_groups(p)):
                is_skin=k==0;name='Skin' if is_skin else 'Flesh'+str(k)
                matp,shader=material(s,'Tissue%02d_%d'%(i,k),(1,1,1),.53 if is_skin else .43,vertex=True)
                clear=shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float)
                clear.Set(0.)
                shader.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.084)
                shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.48)
                finish.append((shader.GetInput('roughness'),clear))
                m=mesh(s,path+'/'+name,points,f,matp)
                attr=m.CreateDisplayColorPrimvar(U.Tokens.vertex)
                attr.Set(colour(c))
                surf.append((attr,m.GetPointsAttr(),is_skin,points,c,texture,film,rim,field))
            self.moist.append(finish)
            self.pigment.append(surf)
            hull=ConvexHull(p['hull']);self.hulls.append(hull)
            h=mesh(s,path+'/Contact',p['hull'],hull.simplices)
            P.MeshCollisionAPI.Apply(h.GetPrim()).CreateApproximationAttr('convexHull');collision(h.GetPrim(),True)
            j=P.FixedJoint.Define(s,path+'/PrepClamp');j.CreateBody1Rel().SetTargets([path])
            j.CreateLocalPos0Attr(vec(p['start']));self.joints.append(j.CreateJointEnabledAttr(True))
        for k in TOOLS:
            path='/World/Tool_'+k;body=rigid(s,path,HOMES[k],TOOL_MASS[k],k in ['skimmer','strainer','blot','sticks'])
            if k in ['strainer','skimmer']:basin(s,path,.105 if k=='strainer' else .078,.058 if k=='strainer' else .075,steel,True)
            elif k=='knife':
                outline=[(-.128,0),(-.104,.029),(-.052,.042),(.094,.045),(.102,.009),(.07,.001)]
                pts=[(x,y,z) for y in [-.0011,.0011] for x,z in outline];n=len(outline)
                mesh(s,path+'/Blade',pts,[list(range(n)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)],steel)
                wire(s,path+'/Grip',[np.array([[.086,0,.032],[.135,0,.034],[.203,0,.038]])],.018,wood)
            elif k=='sticks':
                self.jaws=[]
                for sign in [-1,1]:
                    c=wire(s,path+'/Stick'+('L' if sign<0 else 'R'),[np.array([[0,0,0],[0,0,.088],[0,-.057,.222]])],.004,wood)
                    self.jaws.append(c.AddTranslateOp())
            elif k=='blot':
                box(s,path+'/Fold',(0,0,0),2*sheet.FOLD,paper,True)
                for j in range(4):
                    yy=np.linspace(-.0088,.0088,18)
                    xx=np.full_like(yy,(-1)**j*.010)+.00012*np.sin(850*yy+j)
                    wire(s,path+'/Ply%d'%j,[np.column_stack([xx,yy,yy*0+.0011*(j-1.5)])],.0011,paper)
            else:
                P.MassAPI(body).CreateCenterOfMassAttr(vec([0.,0.,0.]))
                r=RADIUS[k];h=(VOLUME[k]*1e-6)/(np.pi*r*r)
                lathe(s,path+'/Vessel',[(.0001,0),(r,0),(r,h+.018),(r+.002,h+.018),(r+.002,-.002),(.0001,-.002)],glass)
                self.stockmesh[k]=disk(s,path+'/Stock',(0,0,h/2),r*.99,h,self.taskmats[k])
                self.stockheight[k]=h
        # These are existing, default-time properties authored entirely in
        # this session. Cache their exact Sdf specs, never the resolved value.
        layer=s.GetSessionLayer()
        def spec(a):
            attr=a.GetAttr() if hasattr(a,'GetAttr') else a
            prop=layer.GetAttributeAtPath(attr.GetPath())
            if prop is None:raise RuntimeError(str(attr.GetPath()))
            return prop
        self.mesh_props=[[[spec(a) for a in grid[:2]] for grid in pair] for pair in self.pigment]
        self.shader_props=[[[spec(a) for a in finish] for finish in pair] for pair in self.moist]
        self.seedmat=self.taskmats['sesame']
        self.camera=U.Camera.Define(s,'/World/TaskCamera');self.camop=self.camera.AddTransformOp()
        self.camera.CreateFocalLengthAttr(32.);self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(20.25);self.camera.CreateClippingRangeAttr((.008,25))
        self.particle_attrs={}
        self.bubbles=self.instancer('OilVapour',(.00165,.00165,.00135),glass)
        self.syrupbubbles=self.instancer('SyrupVapour',(.002,.002,.0015),self.syrupmat)
        self.seeds=self.instancer('SesameGrains',(.00165,.00098,.00067),self.seedmat)
    def instancer(self,name,size,mat):
        path='/World/'+name;ins=U.PointInstancer.Define(self.s,path);proto=U.Sphere.Define(self.s,path+'/Kernel')
        proto.CreateRadiusAttr(1.);proto.AddScaleOp().Set(xyz(size));bind(proto.GetPrim(),mat)
        ins.CreatePrototypesRel().SetTargets([proto.GetPath()]);ins.CreatePositionsAttr([]);ins.CreateProtoIndicesAttr([])
        self.particle_attrs[id(ins)]=(ins.GetProtoIndicesAttr(),ins.GetPositionsAttr())
        self.cache.versions[('count',id(ins))]=0
        return ins
    def camera_at(self,look,span,offset=(.25,-.67,.91)):
        look=np.array(look);off=np.array(offset);eye=look+off/np.linalg.norm(off)*span*32/36
        if self.cache.changed('camera',(tuple(look),float(span),tuple(off))):
            value=Gf.Matrix4d().SetLookAt(xyz(eye),xyz(look),xyz(Z)).GetInverse()
            if self.pending_view is None:self.camop.Set(value)
            else:self.pending_view.append((self.camop,value))
    def update(self,mat,seeds,rng,recipe=None,prepared=None):
        cache=self.cache
        updates=self.pending_view if self.pending_view is not None else []
        self.pending_view=None
        cache.fibres(self,mat,colour,updates)
        if recipe is not None:
            for k,c in self.jets.items():
                pts=[p for name,p,_,kg in reversed(recipe.jet) if name==k]
                if not pts:
                    cache.show(c,False)
                    continue
                if recipe.dosing==k:pts.insert(0,recipe.lip)
                if len(pts)==1:pts.append(pts[0]-.001*Z)
                cache.show(c,True)
                if cache.changed(('jet-count',k),len(pts)):
                    updates.append((c.GetCurveVertexCountsAttr(),[len(pts)]))
                cache.publish(('jet',k),c.GetPointsAttr(),pts,colour,updates)
                if cache.changed(('jet-width',k),True):
                    updates.append((c.GetWidthsAttr(),[.013 if k=='oil' else .005]))

        for k,obj in self.stockmesh.items():
            if not cache.changed(k,mat.stock[k]):continue
            f=mat.stock[k]/mat.issued[k];h=self.stockheight[k]*f
            updates.append((obj.GetHeightAttr(),max(1e-6,h)))
            updates.append((obj.GetPrim().GetAttribute('xformOp:translate'),xyz([0,0,h/2])))
            cache.show(obj,f>1e-5)
        for obj,level,v,center in [(self.oil,mat.oil_level,mat.oilpot,OIL),(self.syrup,mat.syrup_level,mat.syrup,PAN)]:
            cache.show(obj,v>.0001)
            if v>.0001 and cache.changed(id(obj),level):
                updates.append((obj.GetHeightAttr(),max(.00005,level-center[2])))
                updates.append((obj.GetPrim().GetAttribute('xformOp:translate'),xyz([*center[:2],(level+center[2])*.5])))
        if cache.changed('bath',mat.bath_level):
            updates.append((self.water.GetPrim().GetAttribute('xformOp:translate'),xyz([*BOWL[:2],mat.bath_level])))
        if cache.changed('needle',mat.Toil):updates.append((self.needle,float(220-mat.Toil*1.1)))
        for obj,on in zip(self.ignition,(mat.medium,mat.oilset>0)):cache.show(obj,on)
        for ins,count,center,r,z in [(self.bubbles,min(620,int(mat.oil_steam*9e5)),OIL,.080,mat.oil_level),
                                      (self.syrupbubbles,min(350,int(mat.syrup_boil*9e5)),PAN,.087,mat.syrup_level)]:
            if count:
                a=rng.uniform(0,2*np.pi,count);rr=r*np.sqrt(rng.random(count))
                pts=np.empty((count,3),'f')
                pts[:,0]=center[0]+rr*np.cos(a)
                pts[:,1]=center[1]+rr*np.sin(a)
                pts[:,2]=z+rng.random(count)*.0015
            else:pts=()
            self.instances(ins,pts,updates)
        self.instances(self.seeds,seeds,updates)
        # Publish dose, level, particle, shader and mesh deltas in one USD
        # notification. Visibility changes above require live stage queries.
        cache.root(self,mat,recipe.w if recipe is not None else None,colour,updates,prepared)

    def instances(self,ins,pts,updates):
        indices,positions=self.particle_attrs[id(ins)]
        if self.cache.changed(('count',id(ins)),len(pts)):
            updates.append((indices,Vt.IntArray(len(pts),0)))
            if not len(pts):
                updates.append((positions,Vt.Vec3fArray()))
                self.cache.display.pop(('instances',id(ins)),None)
        if len(pts):
            self.cache.publish(('instances',id(ins)),positions,pts,colour,updates)
