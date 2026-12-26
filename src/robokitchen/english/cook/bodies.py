"""Session-only geometry. Metric colliders and corresponding closed, lit meshes."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Part:
    name: str
    grams: float
    radius: float
    height: float
    rgb: tuple
    group: str
    C: float = 22.
    core: float = 22.
    set_frac: float = 0.
    brown: float = 0.
    received: float = 0.
    vapor: float = 0.


def ring(n, r, a=0.):
    t = a + np.arange(n)*2*np.pi/n
    return np.c_[np.cos(t),np.sin(t)]*r


def cells(n, radius):
    if n == 1:
        return np.zeros((1,2))
    if n <= 6:
        return ring(n, .56*radius)
    if n <= 9:
        return np.vstack([np.zeros(2),ring(n-1,.69*radius)])
    inner = 3 if n == 12 else max(3, n//4)
    return np.vstack([ring(inner,.30*radius),ring(n-inner,.72*radius,np.pi/(n-inner))])


def make_mesh(part, seed):
    from robokitchen.english.cook.bridge.mesh import _surface
    # Loft closed contours. Independent irregularities at the lip and the crown.
    n = 72 if part.group=='pancake' else 44
    theta = np.arange(n)*2*np.pi/n
    rng = np.random.default_rng(seed)
    x,y = np.cos(theta),np.sin(theta)
    r,h = part.radius,part.height
    phase = rng.uniform(0,2*np.pi,4)
    crinkle = np.sin(theta*4+phase[0])*.55 + np.sin(theta*7+phase[1])*.30 + np.sin(theta*13+phase[2])*.15
    smooth = part.group in ('butter','pancake','sugar')
    rings = []
    for u,z in [(.08,-.5),(.72,-.5),(.93,-.47),(.99,-.34),(1.,.02),(.98,.36),(.91,.45)]+[(v,.48) for v in np.linspace(.84,.025,13)]:
        rad = r*u*(1+(.018 if smooth else .085)*crinkle)
        ridge = np.sin(18*u*x+phase[1]+2*np.sin(6*u*y))*.55 + np.cos(14*u*y+phase[3])*.45
        crown = 0 if z<.4 else (1-u)*(.045 if smooth else .29)*ridge
        rings.append(np.c_[x*rad,y*rad,(z+crown+0*x)*h])
    return _surface(np.array(rings))


def vectors(a):
    from pxr import Vt
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype='f'))


def spawn(stage,part,position,seed,usd_only=False):
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    v,f = make_mesh(part,seed)
    hull = np.concatenate([np.c_[ring(24,part.radius),np.full(24,z*part.height)] for z in (-.5,.5)])
    root = body(stage,part.name,position,np.eye(3),part.grams*.001,[hull],(v,f))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        rb = X.PhysxRigidBodyAPI.Apply(root)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateSolverPositionIterationCountAttr(18)
        rb.CreateSolverVelocityIterationCountAttr(4)
        rb.CreateMaxDepenetrationVelocityAttr(.13)
        rb.CreateAngularDampingAttr(1.5)
        shape = X.PhysxCollisionAPI.Apply(root.GetChild('shape_0'))
        shape.CreateContactOffsetAttr(.00028)
        shape.CreateRestOffsetAttr(0.)
    mesh = UsdGeom.Mesh(root.GetChild('surface'))
    part.color = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    part.xyz = v
    part.original = (v,f)
    x,y,z = v.T/part.radius
    part.tint = np.clip(.91+.065*np.cos(x*9+seed)*np.cos(y*10+x*3)+.045*np.sin(x*19+y*12)
                        +np.random.default_rng(seed+67).normal(0,.023,len(x)),.74,1.05)
    paint(part)


def paint(p):
    col = np.asarray(p.rgb,dtype=float)
    if p.group in ('egg','cream'):
        mixed = np.asarray([1,.78,.22])*(1-p.set_frac)+np.array([1,.86,.50])*p.set_frac
        col += (mixed-col)*getattr(p,'mix',0.)
    if p.group == 'butter':
        col += (np.array([1,.69,.11])-col)*p.set_frac
    brown = np.asarray([.46,.205,.058])
    dye = np.clip(p.brown*(1+3*(.94-p.tint)),0,1)[:,None]
    color = ((1-dye)*col+dye*brown)*p.tint[:,None]
    rgb = np.clip(color,0,1)**2.2
    if hasattr(p,'field'):
        from pxr import UsdGeom
        from .surface import upload
        p.xyz,faces = p.original
        mesh = UsdGeom.Mesh(p.color.GetAttr().GetPrim())
        upload(mesh,p.xyz,faces,rgb)
        del p.field
    else:
        p.color.Set(vectors(rgb))


def saucer(stage,name,center,radius,lip=.009,usd_only=False):
    """A dynamic, shallow porcelain tray with convex base and individual rim sectors."""
    from pxr import UsdGeom, Gf
    from robokitchen.english.cook.bridge.native import body
    from robokitchen.english.cook.bridge.mesh import _surface
    def circle(r,z,n=64):
        return np.c_[ring(n,r), np.full(n,z)]
    profile = [(radius*.74,-.005),(radius-.006,-.004),(radius,.001),
               (radius,lip),(radius-.004,lip+.001),(radius-.009,.001),(radius-.012,0.)]
    v,f = _surface(np.array([circle(r,z) for r,z in profile]))
    shapes = [np.vstack([circle(radius-.008,z,32) for z in (-.005,0.)])]
    edges = np.stack([circle(r,z,20) for r,z in profile[1:6]])
    for i in range(20):
        shapes.append(edges[:,[i,(i+1)%20]].reshape(-1,3))
    root = body(stage,name,center,np.eye(3),.39,shapes,(v,f))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        for child in root.GetChildren():
            if child.GetName().startswith('shape'):
                X.PhysxCollisionAPI.Apply(child).CreateContactOffsetAttr(.00035)
    color = UsdGeom.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    color.Set(vectors(np.tile([.78,.86,.81],(len(v),1))))


def place(stage,k,recipe,*,usd_only=False):
    from ...scenes.kitchen.live import pose
    from pxr import Gf
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise RuntimeError('fixtures require the session layer')
    if not k.independent:
        stage.GetPrimAtPath('/World/knife').GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.089,.511,.9255))
        p,r = pose(stage.GetPrimAtPath('/World/board'))
        prep = p + r@np.array([0.,-.006,.038])
        saucer(stage,'ENMix',prep,.113,.018,usd_only)
        recipe.plate = 'bowl'
    else:
        stations = k.live.fn['stations']
        prep = np.array(stations['prep']) + [0.,0.,.006]
        is_oven = recipe.spec['mode']=='oven'
        room = recipe.spec['id'][:2]
        mr = .111 if is_oven and room in ('05','08','10') else .122
        sr = (.134 if room=='05' else .154) if is_oven else .122
        saucer(stage,'ENMix',prep,mr,.014,usd_only)
        saucer(stage,'ENDish',np.array(stations['serve'])+[0.,0.,.006],sr,usd_only=usd_only)
        recipe.plate = 'ENDish'
    if getattr(recipe,'oven',None):
        recipe.oven.install(stage,usd_only=usd_only)
    for i,(p,xyz) in enumerate(zip(recipe.parts,recipe.start,strict=True)):
        getattr(recipe,'spawn',spawn)(stage,p,prep+xyz,i+77,usd_only)
