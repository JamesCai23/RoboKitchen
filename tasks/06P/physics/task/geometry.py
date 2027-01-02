"""Metre-scale mesh construction for the 06P stock, utensils and pass."""
import math
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from pxr import Usd

V = lambda a: Gf.Vec3d(*map(float, a))
F = lambda a: Gf.Vec3f(*map(float, a))
Z = np.array([0., 0., 1.])
TAU = 2 * math.pi
ROOT = '/World/Orders'
ACT = ROOT + '/Actors'
from .layout import (BOARD, SURFACE, DECK, TRAY, REAR, BAYS, BOWLS, SEATS, PRIOR,
                     HANDLE_A, HANDLE_B, PARK, BOUNDS)
def trans(obj, p):
    UsdGeom.Xformable(obj).AddTranslateOp().Set(V(p))

def scaled(obj, v):
    UsdGeom.Xformable(obj).AddScaleOp().Set(F(v))

def semantics(prim, name):
    from pxr import Semantics
    tag=Semantics.SemanticsAPI.Apply(prim,'TaskClass')
    tag.CreateSemanticTypeAttr().Set('class')
    tag.CreateSemanticDataAttr().Set(name)

class Surface:
    """Face-vertex mesh builder. Tubes follow arbitrary axes."""
    def __init__(self):
        self.points, self.faces, self.indices = [], [], []

    def rings(self, rings, close=True):
        base = len(self.points)
        n = len(rings[0])
        for ring in rings:
            self.points.extend(ring)
        for k in range(len(rings)-1):
            for i in range(n):
                j = (i+1) % n
                a = base+k*n
                self.faces.append(4)
                self.indices.extend((a+i, a+j, a+n+j, a+n+i))
        if close:
            self.faces.extend((n,n))
            self.indices.extend(range(base+n-1,base-1,-1))
            last=base+n*(len(rings)-1)
            self.indices.extend(range(last,last+n))

    def twig(self, a, b, r1, r2, n=10):
        a,b=np.array(a),np.array(b)
        axis=b-a
        axis=axis/np.linalg.norm(axis)
        u=np.cross(axis, [0,1,0] if abs(axis[1])<.8 else [1,0,0])
        u/=np.linalg.norm(u)
        v=np.cross(axis,u)
        ring=np.array([math.cos(i*TAU/n)*u+math.sin(i*TAU/n)*v for i in range(n)])
        self.rings([a+r1*ring,b+r2*ring])

    def berry(self, center, radii, phase, n=8):
        ang=np.arange(n)*TAU/n+phase
        c,s=np.cos(ang),np.sin(ang)
        radii=np.array(radii)
        self.rings([center+radii*np.column_stack((c*np.cos(t),s*np.cos(t),np.full(n,np.sin(t))))
                    for t in (-1.50,-.72,.05,.76,1.50)])

CROWN={'bud0':(.013,.067,.018),'bud1':(.029,.122,.028),
       'bud2':(.066,.181,.037),'bud3':(.018,.086,.044),
       'calyx':(.016,.062,.012),'shoot':(.13,.286,.051),'cutstem':(.31,.532,.126)}

def crown_pigment(material,points):
    # Use the actual open bud's five rings and seven petals. Pigment is
    # baked once per mesh and follows the floret through every rigid motion.
    x,y,z=np.asarray(points,dtype=float).T
    tone=.94+.086*np.sin(381*x-192*y+64*z)+.039*np.cos(705*y+269*z)
    if material.startswith('bud'):
        phase=np.tile(np.repeat([.42,.70,.94,1.13,1.27],7),len(x)//35)
        tone*=phase*(.81+.29*np.clip((z-.002)/.01,0,1))
    elif material=='shoot':
        tone*=1.-.41*np.clip((z+.008)/.015,0.,1.)
    elif material=='cutstem':
        tone*=.86+.12*np.sin(945*x+160*y+.54*np.cos(338*z))
    return np.clip(tone[:,None]*CROWN[material],.002,.93).astype('f4')

class Kitchen:
    def __init__(self,stage,refs,tissues=None):
        from .tissues import maps,map_shader
        if tissues is not None:maps(tissues,BOUNDS)
        self.s,self.refs=stage,refs
        self.materials={}
        self.bodies={}
        self.pieces={}
        self.joints={}
        self.temps={}
        self.orig={}
        self.supports={}
        self.stock_envelope={}
        self.coverage={}
        self.rng=np.random.default_rng(6206)
        for name,color,rough,metal in [
            ('peel0',(.035,.178,.018),.315,0),('peel1',(.031,.164,.02),.35,0),
            ('medulla',(.705,.858,.448),.24,0),('scar',(.19,.19,.045),.62,0),
            ('pulp',(.61,.769,.377),.225,0),('pith',(.62,.806,.353),.31,0),
            ('rind',(.21,.419,.080),.30,0),('heart',(.244,.394,.094),.245,0),
            ('gel',(.50,.70,.281),.105,0),('seed',(.918,.909,.58),.158,0),
            ('stem',(.277,.481,.113),.415,0),('cutstem',(.421,.617,.232),.38,0),
            ('shoot',(.145,.340,.059),.45,0),('calyx',(.029,.116,.018),.51,0),
            ('bud0',(.017,.095,.035),.46,0),('bud1',(.053,.192,.046),.42,0),
            ('bud2',(.139,.27,.056),.39,0),('bud3',(.036,.133,.071),.43,0),
            ('steel',(.45,.49,.50),.27,.84),
            ('enamel',(.12,.24,.248),.27,.20),('grip',(.053,.070,.066),.68,0),
            ('ivory',(.80,.74,.59),.43,0),('ink',(.037,.098,.105),.46,0),
            ('stoneware',(.38,.125,.054),.35,0)]:
            p=ROOT+'/Looks/'+name
            m=UsdShade.Material.Define(stage,p)
            sh=UsdShade.Shader.Define(stage,p+'/Surface')
            sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(F(color))
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
            sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
            if name in CROWN:
                reader=UsdShade.Shader.Define(stage,p+'/BudPigment')
                reader.CreateIdAttr('UsdPrimvarReader_float3')
                reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
                reader.CreateInput('fallback',Sdf.ValueTypeNames.Float3).Set(F(color))
                sh.GetInput('diffuseColor').ConnectToSource(reader.CreateOutput('result',Sdf.ValueTypeNames.Float3))
            mapped={'peel0':'peel0','peel1':'peel1','pulp':'pulp','pith':'pulp',
                    'gel':'gel','heart':'gel','medulla':'medulla','stem':'stem'}
            if tissues is not None and name in mapped:
                map_shader(stage,sh,p,tissues/mapped[name])
            if name in ('pulp','gel','seed','medulla'):
                sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.58 if name=='gel' else .31)
                sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.08 if name=='gel' else .135)
            if name in ('pulp','gel'):
                sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.39 if name=='gel' else .78)
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.34)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            self.materials[name]=m
        self.friction=UsdShade.Material.Define(stage,ROOT+'/Looks/Contact')
        m=UsdPhysics.MaterialAPI.Apply(self.friction.GetPrim())
        m.CreateStaticFrictionAttr(.85)
        m.CreateDynamicFrictionAttr(.65)
        m.CreateRestitutionAttr(.015)

    def bind(self,obj,mat):
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(self.materials[mat])

    def collision(self,obj,rest=0.):
        p=obj.GetPrim()
        UsdPhysics.CollisionAPI.Apply(p)
        from pxr import PhysxSchema
        api=PhysxSchema.PhysxCollisionAPI.Apply(p)
        api.CreateContactOffsetAttr(.00065)
        api.CreateRestOffsetAttr(rest)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(self.friction,materialPurpose='physics')

    def mesh(self,path,surf,material):
        m=UsdGeom.Mesh.Define(self.s,path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(surf.points,dtype=np.float32)))
        m.CreateFaceVertexCountsAttr(surf.faces)
        m.CreateFaceVertexIndicesAttr(surf.indices)
        m.CreateSubdivisionSchemeAttr('none')
        m.CreateDoubleSidedAttr(True)
        if hasattr(surf,'normals'):
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(surf.normals,dtype=np.float32)))
            m.SetNormalsInterpolation('vertex')
        if hasattr(surf,'uv'):
            varying=getattr(surf,'varying',False)
            assert len(surf.uv)==len(surf.indices if varying else surf.points),path
            st=UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                                                  'faceVarying' if varying else 'vertex')
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(surf.uv,dtype=np.float32)))
        if material in CROWN:
            rgb=crown_pigment(material,surf.points)
            m.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(rgb))
        self.bind(m,material)
        return m

    def box(self,path,p,size,mat=None,coll=False):
        u=UsdGeom.Cube.Define(self.s,path)
        u.CreateSizeAttr(1.)
        trans(u,p)
        scaled(u,size)
        if mat:self.bind(u,mat)
        else:u.CreatePurposeAttr('guide')
        if coll:self.collision(u)
        return u

    def body(self,name,p,mass,inertia,temp,ref=None):
        path=ACT+'/'+name
        obj=UsdGeom.Xform.Define(self.s,path)
        prim=obj.GetPrim()
        if ref:prim.GetReferences().AddReference(str(ref))
        trans(obj,p)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        m=UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(mass)
        m.CreateCenterOfMassAttr(F([0,0,0]))
        m.CreateDiagonalInertiaAttr(F(inertia))
        m.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        from pxr import PhysxSchema
        phys=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        phys.CreateEnableCCDAttr(True)
        phys.CreateSolverPositionIterationCountAttr(12)
        phys.CreateSolverVelocityIterationCountAttr(4)
        phys.CreateSleepThresholdAttr(0.)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        semantics(prim,name)
        self.bodies[name]=(mass,np.array(inertia))
        self.orig[name]=np.array(p,dtype=float)
        self.temps[name]=temp
        return path

    def joint(self,child,parent=None):
        j=UsdPhysics.FixedJoint.Define(self.s,ROOT+'/Bonds/'+child)
        if parent:j.CreateBody0Rel().SetTargets([ACT+'/'+parent])
        j.CreateBody1Rel().SetTargets([ACT+'/'+child])
        anchor=self.orig[child]-(self.orig[parent] if parent else 0)
        j.CreateLocalPos0Attr(F(anchor))
        j.CreateLocalPos1Attr(F([0,0,0]))
        j.CreateJointEnabledAttr(True)
        self.joints[child]=j

    def veg(self):
        from .produce import grow
        grow(self)

    def sign(self,path,p,letter,scale=.024):
        self.box(path+'/Card',p,[scale*2.4,scale*1.62,.0012],'ivory')
        # Engraved ticket and bay letters, in the station plane.
        lines={'A':[((-.45,-.50),(0,.52)),((0,.52),(.45,-.50)),((-.24,-.04),(.24,-.04))],
               'B':[((-.32,-.50),(-.32,.52)),((-.32,.52),(.17,.52)),((.17,.52),(.39,.27)),((.39,.27),(.12,.02)),((.12,.02),(-.30,.02)),((.12,.02),(.40,-.20)),((.40,-.20),(.20,-.50)),((.20,-.50),(-.32,-.50))]}
        surf=Surface()
        for a,b in lines[letter]:
            surf.twig(np.r_[p[:2]+np.array(a)*scale,p[2]+.0011],np.r_[p[:2]+np.array(b)*scale,p[2]+.0011],scale*.057,scale*.057)
        self.mesh(path+'/Letter',surf,'ink')

    def equipment(self):
        # Fixed pass and prep strip lighting for grazing highlights in deep bowls.
        from pxr import UsdLux
        for i,center in enumerate((BOARD,BOWLS.mean(0),BAYS.mean(0))):
            light=UsdLux.RectLight.Define(self.s,ROOT+'/Strip'+str(i))
            light.CreateWidthAttr(.66)
            light.CreateHeightAttr(.17)
            light.CreateIntensityAttr(9400.)
            light.CreateColorAttr(F([.94,.995,1.]))
            trans(light,center+[-.12,.23,.85])
        for p in self.s.GetPrimAtPath('/World').GetChildren():
            if p.GetName() not in ('Orders','Looks','Surface') and p.GetTypeName()=='Xform':
                semantics(p,'room')
        self.temps.update(room=22.,board=21.,pass_shelf=21.8)
        board=UsdGeom.Xform.Define(self.s,ROOT+'/Board')
        board.GetPrim().GetReferences().AddReference(str(self.refs/'runtime/assets/en_06p_board/model.usdc'))
        trans(board,BOARD)
        semantics(board.GetPrim(),'board')
        for i,x in enumerate((-.18,.16)):
            self.box(ROOT+f'/BoardFoot{i}',BOARD+[x,0,-.011],[.065,.27,.022],'grip',True)
        # Supported landing extension at the named rear pass.
        shelf=ROOT+'/RearPass'
        semantics(UsdGeom.Xform.Define(self.s,shelf).GetPrim(),'pass_shelf')
        self.box(shelf+'/Top',[1.08,.108,.9335],[.536,.272,.027],'steel',True)
        self.box(shelf+'/Leaf',[1.036,-.194,.9335],[.62,.332,.027],'steel',True)
        for i,x in enumerate((.765,1.307)):
            self.box(shelf+'/Standard'+str(i),[x,-.312,.46],[.032,.046,.92],'steel',True)
        for i,b in enumerate(BAYS):
            self.sign(shelf+'/Bay'+str(i),b+[0,.117,.0006],'AB'[i],.028)
            self.sign(shelf+'/Ticket'+str(i),BOWLS[i]+[0,-.109,.0006],'AB'[i],.019)
        p=self.body('tray',TRAY,.83,[.008,.023,.028],21.4)
        self.box(p+'/Pan',[0,0,0],[.559,.264,.009],'enamel',True)
        for i,y in enumerate((-.133,.133)):
            self.box(p+'/Hem'+str(i),[0,y,.008],[.56,.007,.020],'enamel',True)
            self.box(p+'/Grip'+str(i),[0,y,.014],[.091,.013,.014],'grip',True)
        for i,x in enumerate((-.280,.280)):
            self.box(p+'/Return'+str(i),[x,0,.008],[.005,.262,.020],'enamel',True)
        load=self.body('prior',TRAY+[PRIOR,0,.0046],.34,[.00052,.00052,.00065],20.4)
        s=Surface()
        s.twig([0,0,0],[0,0,.051],.049,.056,56)
        self.mesh(load+'/Ramekin',s,'stoneware')
        lid=Surface()
        lid.twig([0,0,.051],[0,0,.056],.058,.054,56)
        self.mesh(load+'/Lid',lid,'ivory')
        # Planar polygon foot provides a persistent contact patch at rest.
        u=self.mesh(load+'/Contact',s,'stoneware')
        u.CreatePurposeAttr('guide')
        self.collision(u)
        UsdPhysics.MeshCollisionAPI.Apply(u.GetPrim()).CreateApproximationAttr('convexHull')
        bowl=next(self.refs.glob('visual_studies/objects/blenderkit/*/mixing_bowl.usda'))
        for i,p0 in enumerate(BOWLS):
            p=self.body('bowl_'+'ab'[i],p0,.235,[.00074,.00074,.0010],20.8+.25*i,bowl)
            obj=self.s.GetPrimAtPath(p)
            scaled(obj,[.725]*3)
            for c in Usd.PrimRange(obj):
                if c.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(c).GetCollisionEnabledAttr().Get():self.collision(UsdGeom.Gprim(c))
        # Vertical blade cradle on the unoccupied front strip of the board.
        for i,dx in enumerate((-.005,.005)):
            self.box(ROOT+'/Rest'+str(i),PARK+[dx,0,.0095],[.005,.038,.020],'grip',True)
        p=self.body('knife',PARK,.105,[.00033,.00015,.00024],20.2)
        blade=Surface()
        blade.rings([np.array([[x,-.026,z],[x,.022,z],[x,.022,.023],[x,-.023,.030]]) for x,z in ((-.0014,.002),(0,0),(.0014,.002))])
        self.mesh(p+'/GroundEdge',blade,'steel')
        # Forged offset tang clears the stems behind the cutting edge.
        bolster=Surface()
        bolster.twig([0,-.021,.022],HANDLE_A,.0027,.0046,16)
        self.mesh(p+'/Bolster',bolster,'steel')
        handle=Surface()
        handle.twig(HANDLE_A,HANDLE_B,.0065,.008,24)
        handle.berry(HANDLE_B,[.0079,.0045,.0079],0.,18)
        self.mesh(p+'/Handle',handle,'grip')
        rivets=Surface()
        for t in (.22,.75):
            c=HANDLE_A+t*(HANDLE_B-HANDLE_A)
            r=.00652+.0015*t
            rivets.twig(c-[r,0,0],c+[r,0,0],.0017,.0017,16)
        self.mesh(p+'/Pins',rivets,'steel')
        self.box(p+'/GripContact',(HANDLE_A+HANDLE_B)*.5,[.013,.077,.014],coll=True)
        self.box(p+'/EdgeContact',[0,-.002,.012],[.0024,.047,.024],coll=True)
