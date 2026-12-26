"""Private 07C1 B session geometry and actuator paths."""
from math import pi, ceil, sin, cos, sqrt
import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies import Part, ring, vectors, paint, spawn, saucer
from ..drive import Grip
from .batter import NAMES, TRAY, GARNISH, RACK, DOSE, DENSITY, MIX_RADIUS, BASE, pulse, name, WEDGES, GARNISH_G

# Measured source worktop is 927 mm above the floor. Keep the existing
# OffsetTurner, ParingKnife, sink, burners, and control dials unobstructed.
PARK = np.array([[-1.68,.394,.940],[-1.015,.25,.933],[-1.03,.474,.943],[-.890,.245,.931]])
BOWL = np.array([-1.36,.415,.933])
SERVE = np.array([1.59,.43,.933])
OFFSET = ring(len(GARNISH),.0855)
SIZES = [(92.,.020,.024,(.48,.50,.51)), (84.,.028,.010,(.99,.96,.86)),
         (123.,.032,.030,(.22,.46,.58)), (108.,.014,.006,(.19,.37,.39))]


def parts():
    tools=[Part(n,*params,'tool') for n,params in zip(NAMES,SIZES)]
    tools.append(Part('ENMix',390.,.102,.052,(.94,.9,.8),'vessel'))
    tools.extend(Part(n,GARNISH_G[i],.017 if i<WEDGES else .014,.017,(.97,.83,.11) if i<WEDGES else (1.,.996,.98),
                      'lemon' if i<WEDGES else 'sugar') for i,n in enumerate(GARNISH))
    return tools


def circle(r,z,n=48):
    return np.c_[ring(n,r),np.full(n,z)]


def loft(profile):
    from robokitchen.english.cook.bridge.mesh import _surface
    return _surface(np.array([circle(r,z) for r,z in profile]))


def cylinder(r,z0,z1):
    return np.vstack([circle(r,z0,24),circle(r,z1,24)])


def utensil(stage,i,p,usd_only):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body
    from robokitchen.english.cook.bridge.mesh import _surface
    profile=[
        [(.017,-.012),(.020,-.009),(.020,.010),(.017,.014),(.009,.04),
         (.008,.072),(.011,.076),(.011,.159),(.009,.162)],
        [(.026,-.005),(.028,-.003),(.028,.001),(.022,.005),(.014,.008),
         (.011,.022),(.011,.032),(.009,.035)],
        [(.028,-.015),(.032,-.012),(.032,.015),(.029,.015),(.029,-.01)],
        [(.013,-.003),(.014,-.002),(.014,.002),(.012,.003)],
    ][i]
    r,h=p.radius,p.height/2
    if i==0:
        # Six closed wire loops and a handle. The contact hull of the cage is
        # a compact cylinder. Fluid shear is integrated separately.
        arrays=[loft(profile[4:])]
        for a in np.arange(6)*pi/6:
            axis=np.array([cos(a),sin(a),0.])
            norm=np.array([-sin(a),cos(a),0.])
            wire=[]
            for t in np.linspace(0,2*pi,36):
                side = axis*cos(t)+np.array([0.,0.,sin(t)])
                center=axis*.0186*cos(t)+np.array([0.,0.,.018+.029*sin(t)])
                wire.append(center+np.array([side*cos(u)+norm*sin(u)
                                             for u in np.arange(8)*pi/4])*.001)
            arrays.append(_surface(np.array(wire)))
        v=np.vstack([a for a,b in arrays])
        f=np.vstack([b+k for (_,b),k in zip(arrays,np.cumsum([0]+[len(a) for a,b in arrays[:-1]]))])
        clouds=[cylinder(.020,-.012,.021),cylinder(.011,.021,.162)]
    else:
        v,f=loft(profile)
        clouds=[cylinder(r,-h,h)]
        if i==1:
            clouds.append(cylinder(.011,.005,.035))
        if i==2:
            # Hollow metering cup with a bottom intake and an annular lip.
            walls=np.stack([circle(a,b,16) for a,b in profile[1:]])
            clouds=[cylinder(.030,-.015,-.011)]
            clouds.extend(walls[:,[j,(j+1)%16]].reshape(-1,3) for j in range(16))
    root=body(stage,p.name,PARK[i],np.eye(3),p.grams*.001,clouds,(v,f))
    if not usd_only:
        from pxr import PhysxSchema as X, UsdPhysics as P, UsdShade
        X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        rb=X.PhysxRigidBodyAPI.Apply(root)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateSolverPositionIterationCountAttr(22)
        rb.CreateSolverVelocityIterationCountAttr(6)
        rb.CreateAngularDampingAttr(2.2)
        rb.CreateMaxDepenetrationVelocityAttr(.16)
        slide=UsdShade.Material.Define(stage, '/World/TurnFilm')
        if i==3:
            mat=P.MaterialAPI.Apply(slide.GetPrim())
            mat.CreateStaticFrictionAttr(.04)
            mat.CreateDynamicFrictionAttr(.025)
            mat.CreateRestitutionAttr(0.)
            matx=X.PhysxMaterialAPI.Apply(slide.GetPrim())
            matx.CreateFrictionCombineModeAttr('min')
        for j in range(len(clouds)):
            child=root.GetChild('shape_'+str(j))
            col=X.PhysxCollisionAPI.Apply(child)
            col.CreateContactOffsetAttr(.0003)
            col.CreateRestOffsetAttr(0.)
            if i==3:
                UsdShade.MaterialBindingAPI.Apply(child).Bind(slide,materialPurpose='physics')
    p.color=UsdGeom.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    p.xyz=v
    p.tint=np.ones(len(v))
    paint(p)


def setup(plan,stage,usd_only):
    from pxr import UsdGeom
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise RuntimeError('session layer required')
    for i,p in enumerate(plan.parts[:4]):
        utensil(stage,i,p,usd_only)
    saucer(stage,'ENMix',BOWL,.102,.052,usd_only)
    saucer(stage,'ENDish',SERVE,.135,.012,usd_only)
    saucer(stage,TRAY,RACK+[0.,0.,.006],.109,.009,usd_only)
    plan.oven.install(stage,usd_only=usd_only)
    for i,p in enumerate(plan.parts[5:]):
        # Side garnishes are staged on the opposite counter and served by tool.
        xyz=np.array([1.45+.063*i,.178,.9365])
        if p.group=='lemon':
            lemon(stage,p,xyz,usd_only)
        else:
            spawn(stage,p,xyz,i+331,usd_only)
            from .appearance import caster,update
            update(stage,p,caster())
    plan.surfaces=[]
    plan.liquid_signature=[None,None]
    for part in (plan.parts[4],plan.parts[2]):
        mesh=UsdGeom.Mesh.Define(stage,'/World/'+part.name+'/Batter')
        mesh.CreateSubdivisionSchemeAttr().Set('none')
        mesh.CreateDoubleSidedAttr().Set(True)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        plan.surfaces.append(mesh)
    plan.parts[4].xyz=np.array([[0.,0.,0.]])


def skin(plan):
    """Measure reservoir depth, ml and per-sector mixture colouring at capture."""
    from ..surface import upload
    b=plan.process.batter
    for i,(part,r,h,z,mesh) in enumerate((
            (plan.parts[4],MIX_RADIUS,b.depth(),.0001,plan.surfaces[0]),
            (plan.parts[2],.0285,b.cup.sum()*.001/(pi*.0285**2*DENSITY),-.0098,plan.surfaces[1]))):
        # All inputs to liquid_mesh are in the signature. Poses remain
        # dynamic because the mesh is authored under the measured vessel.
        sig=(b.cup.tobytes(),) if i else (b.cells.tobytes(),b.cv,b.speed,b.mix_travel)
        if sig==plan.liquid_signature[i]:
            continue
        plan.liquid_signature[i]=sig
        if h<1.e-6:
            mesh.MakeInvisible()
            if not i:
                part.xyz=np.array([[0.,0.,0.]])
            continue
        mesh.MakeVisible()
        from .reconstruction import liquid_mesh
        v,f,rgb,grams=liquid_mesh(b,bool(i))
        expected=b.cup.sum() if i else b.cells.sum()
        if abs(grams-expected)>.001:
            raise RuntimeError('visible liquid volume error')
        upload(mesh,v,f,rgb)
        if not i:
            part.xyz=v
    return dict(skin='sector liquid and dynamic deposited films',
                batter_g=float(b.cells.sum()),ladle_g=float(b.cup.sum()),
                landed=len(b.lots),spilled_g=float(b.spilled.sum()))


class Tool:
    """PD forces are applied at points on one utensil. No food target forces."""
    def __init__(self,t,i):
        assert 0<=i<4
        self.i=i
        self.g=Grip(t,[i])
        if i==0:
            # Keep the wrist near the loaded cage/handle COM. A flat grip at
            # the cage cannot stabilize the comparatively tall whisk.
            self.g.offset=np.array([[[-.009,-.009,.001],[.009,.009,.001],
                                     [-.007,.007,.108],[.007,-.007,.108]]])
            self.g.last=self.g.points(self.g.pos,self.g.rot)
            self.g.goal=self.g.last.copy()
        self.t=t
        self.xyz=self.g.pos[0].copy()
        self.r=Rotation.from_matrix(self.g.rot[0])
        self.identity=Rotation.identity()

    def tick(self,phase,pos,rot=None):
        if self.t.plan.pending is not None:
            spawn_packet(self.t,*self.t.plan.pending)
            self.t.plan.pending=None
        self.xyz=np.array(pos)
        if rot is not None:
            self.r=rot
        self.g.goal=self.g.points(self.xyz[None],self.r.as_matrix()[None])
        self.t.tick(phase,self.g)
        b=self.t.plan.process.batter
        if b.flight and abs(self.t.row['t']-b.flight['release_s']-.05)<1.e-6:
            self.t.capture('pour%02d'%(len(b.lots)+1))

    def go(self,phase,end,seconds=None,angle=None):
        start=self.xyz
        start_r=self.r
        finish=self.r if angle is None else Rotation.from_rotvec([angle,0.,0.])
        arc=(finish*start_r.inv()).as_rotvec()
        distance=np.linalg.norm(end-start)
        n=ceil(20*(seconds or max(.5,3.5*distance,1.8*sqrt(distance))))
        for j in range(1,n+1):
            u=j/n
            q=u**3*(10.+u*(-15.+6*u))
            self.tick(phase,start+(end-start)*q,Rotation.from_rotvec(q*arc)*start_r)

    def pause(self,phase,seconds=.35):
        for _ in range(ceil(20*seconds)):
            self.tick(phase,self.xyz)

    def above(self,phase,end,z=1.183,angle=0.):
        self.go(phase,np.r_[self.xyz[:2],z])
        self.go(phase,np.r_[end[:2],z],angle=angle)
        self.go(phase,np.array(end))
        self.pause(phase)

    def park(self):
        self.above('tool_return',PARK[self.i])
        self.t.wait(.25,'tool_release')

    def orbit(self,phase,radius,seconds,cycles):
        base=self.xyz.copy()
        n=round(seconds*20)
        for j in range(n):
            u=(j+1)/n
            a=2*pi*cycles*u
            self.tick(phase,base+min(1.,8*u,8*(1-u))*radius*np.array([cos(a),sin(a),0.]))


def spawn_packet(t,packet,i):
    """Convert only the mass which landed. No existing rigid body is repositioned."""
    from pxr import Usd
    xy=packet['xy']
    p=Part(name(i),float(sum(packet['g'])),.061,.004,(1.,.881,.639),'pancake')
    z=t.center()[2]+.0023
    with Usd.EditContext(t.k.stage,t.k.stage.GetSessionLayer()):
        spawn(t.k.stage,p,np.r_[xy,z],260+i)
        from ..assets import attach
        attach(t.k.stage,'07C1',p.name)
    t.plan.parts.append(p)


def seal(t,part_index,engage):
    """Bounded breakaway vacuum pad only seals at a measured face contact."""
    from pxr import Usd, UsdPhysics as P, Gf
    p=t.plan
    child=p.parts[part_index].name
    tool=NAMES[3]
    stage=t.k.stage
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        if not engage:
            if p.joint is None:
                raise ValueError('no seal to release')
            stage.RemovePrim(p.joint.GetPath())
            p.joint=None
            p.grasp=None
            return
        if pulse(t.row,child,tool)<1.e-9:
            raise ValueError('no tool contact for '+child)
        a,ra=t.k.read(tool)
        b,rb=t.k.read(child)
        rel=Rotation.from_matrix(ra.T@rb).as_quat()
        p.seq+=1
        j=P.FixedJoint.Define(stage,'/World/PadSeal'+str(p.seq))
        j.CreateBody0Rel().SetTargets(['/World/'+tool])
        j.CreateBody1Rel().SetTargets(['/World/'+child])
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ra.T@(b-a))))
        j.CreateLocalRot0Attr(Gf.Quatf(float(rel[3]),Gf.Vec3f(*map(float,rel[:3]))))
        j.CreateBreakForceAttr(6.)
        j.CreateBreakTorqueAttr(.24)
        j.CreateCollisionEnabledAttr(False)
        p.joint=j
        p.grasp=part_index


def lemon(stage,p,position,usd_only):
    """A cut lemon sector. The solid collider follows the wedge and rind."""
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    theta=np.linspace(-.644,.644,53)
    # A 34 mm section has roughly 12 ml volume for the 17 mm thickness.
    arc=np.c_[np.cos(theta),np.sin(theta)]
    contour=np.vstack([[.025,-.015],arc,[.025,.015]])
    rings=[]
    # Keep the original convex support exactly, including its local origin.
    for r,z in [(.30,-.5),(.84,-.5),(.92,-.5),(.995,-.47),
                (1.,-.44),(1.,.44),(.995,.47),(.92,.5),
                (.86,.5),(.66,.50),(.48,.50),(.26,.50),(.08,.50)]:
        edge=contour*(.034*r)-[.021,0.]
        rings.append(np.c_[edge,np.full(len(edge),z*p.height)])
    hull,_=_surface(np.array(rings))
    from .appearance import citrus
    v,f,c=citrus(GARNISH.index(p.name))
    obj=body(stage,p.name,position,np.eye(3),p.grams*.001,[hull],(v,f))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        X.PhysxRigidBodyAPI.Apply(obj).CreateSleepThresholdAttr(0.)
        X.PhysxCollisionAPI.Apply(obj.GetChild('shape_0')).CreateContactOffsetAttr(.00028)
    p.color=UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    p.color.Set(vectors(c))
    p.xyz=v
