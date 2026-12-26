"""08M sensor-driven films and intercepted faucet. No phase inputs."""
import numpy as np
import math
from .common import hit
from . import finishes as f
from .soup_skin import set_mesh

PAD='DryPad'
FLOOR=.914
SPOTS=((.28,-1.604,.125),(.292,-1.622,.041),(.332,-1.617,.206),
       (.352,-1.598,.117),(.367,-1.608,.138),(.396,-1.594,.067),
       (.427,-1.622,.112),(.439,-1.619,.134))

class Wipe:
    def __init__(self):
        self.points=np.array([[x,y,FLOOR] for x,y,v in SPOTS])
        self.level=np.array([v for x,y,v in SPOTS])
        self.initial=float(sum(self.level))
        self.prev=None
        self.transforms=[]

    def step(self,row):
        p=np.asarray(row['xyz_m'][PAD])
        rot=np.asarray(row['rot'][PAD])
        support={k:hit(row,k,PAD) for k in ('Proxy_002','Rinse','Rinse_shape')}
        load=sum(support.values())/.05
        if self.prev is not None and load>.1 and abs(p[2]-FLOOR-.007)<.0025 and rot[2,2]>.965:
            active=(self.points-p)@rot
            wet=np.all(abs(active[:,:2])<np.array([.0415,.038]),axis=1)
            slip=min(.024,math.dist(p[:2],self.prev[:2]))
            self.level[wet]*=math.exp(-slip/.028)
        self.prev=p
        row['island_wipe']={'contact_N':load,'drops_ml':self.level.tolist(),
                            'cloth_ml':self.initial-float(self.level.sum())}
        return load,float(self.level.sum())

    def build(self,s,pad,material):
        from pxr import UsdGeom as G,UsdShade as U
        from .faucet import mesh
        self.columns=mesh(s,'IslandTap',material)
        for i,(x,y,z) in enumerate(self.points):
            v=G.Sphere.Define(s,'/World/ReviewFlow/RouteWater%d'%i)
            v.CreateRadiusAttr(1.)
            v.AddTranslateOp().Set((x,y,z+.00002))
            v.AddRotateZOp().Set(i*73.)
            self.transforms.append(v.AddScaleOp())
            U.MaterialBindingAPI.Apply(v.GetPrim()).Bind(material)
        f.hide(pad)
        for i,col in enumerate([(.61,.55,.44),(.76,.718,.604)]):
            f.bevel(s,pad,'Layer%d'%i,(0.,0.,(i-.5)*.007),(.083,.076,.007),.004,.0012,col,None)
        for j,x in enumerate((-.035,-.031,.031,.035)):
            f.bevel(s,pad,'Stripe%d'%j,(x,0,.00712),(.002,.071,.00028),.00055,.0001,(.42,.085,.025),None)
    def publish(self,stage,plan,flow,z):
        from pxr import Gf,UsdGeom
        from .services import liquid
        for i,(op,v) in enumerate(zip(self.transforms,self.level)):
            r=max(.000001,(1.5*v*1e-6/(math.pi*.158))**(1/3))
            op.Set(Gf.Vec3f(float(r*1.21),float(r/1.21),float(.158*r)))
        parent=UsdGeom.Imageable(stage.GetPrimAtPath(plan['visual']))
        if flow>0:
            parent.MakeInvisible()
            set_mesh(self.columns,liquid.stream(np.asarray(plan['tip']),z,flow))
        else:
            # The native visual is driven by the galley. Do not re-enable it
            # on a dry frame or leave a stale jet suspended after shutoff.
            set_mesh(self.columns,None)
