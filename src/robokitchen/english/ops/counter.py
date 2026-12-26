"""09E. Folded cloth and tracked splash footprints on the worktop.

Each spot is a lumped liquid inventory. Removal requires measured cloth travel
over that spot and a normal contact with the worktop. No free fluid solver.
"""
import math
import numpy as np
from . import finishes

# The counter lane is bounded by the serving bowls (y=.229) and
# ENRoom4Jar1 (y=.3055). Both have real contact shapes.
LANE = .2675
SIZE = (.077, .052, .014)
# x, y relative to lane, initial volume in mL
SPOTS = ((-.816,-.004,.165),(-.801,.010,.025),(-.776,.005,.095),
         (-.745,-.006,.200),(-.728,.007,.035),(-.701,.002,.161),
         (-.681,-.012,.030),(-.653,.005,.109))
CLOTH = 'CounterCloth'
PICKUP_M = .027
BASE = .915
INITIAL = sum(v for x,y,v in SPOTS)

class Film:
    def __init__(self):
        self.levels=np.array([v for x,y,v in SPOTS])
        self.points=np.array([[x,y+LANE,BASE] for x,y,v in SPOTS])
        self.prev=None

    def step(self,row):
        p=np.array(row['xyz_m'][CLOTH])
        R=np.array(row['rot'][CLOTH])
        if self.prev is not None and p[2]<=BASE+.009 and R[2,2]>.97:
            if any(set(k.split('/'))=={CLOTH,'Worktop0_shape'} and j>0 for k,j in row['contacts_Ns'].items()):
                local=(self.points-p)@R
                wet=np.all(abs(local[:,:2])<np.array(SIZE[:2])/2,axis=1)
                self.levels[wet]*=math.exp(-math.dist(p[:2],self.prev[:2])/PICKUP_M)
        self.prev=p
        row['counter_spots_ml']=self.levels.tolist()
        return float(self.levels.sum())

    def build(self,stage,towel):
        from pxr import UsdGeom, Gf
        from .shape import material
        self.transforms=[]
        for i,(x,y,_) in enumerate(self.points):
            spot=UsdGeom.Sphere.Define(stage,'/World/ReviewFlow/Drop%d'%i)
            spot.CreateRadiusAttr(1.)
            spot.AddTranslateOp().Set(Gf.Vec3d(x,y,BASE+.00004))
            spot.AddRotateZOp().Set(float(i*83))
            scaling=spot.AddScaleOp()
            material(stage,spot,'StockDrips',(.52,.234,.064),.104)
            self.transforms.append(scaling)
        self.publish()
        finishes.hide(towel)
        # Two folded layers and stitched borders. A single bounding collider
        # represents the compressed pad. No flex is implied by the render.
        for j in (0,1):
            finishes.bevel(stage,towel,'Fold%d'%j,((j-.5)*.001,0.,(j-.5)*.007),
                   (.076,.052-.0007*j,.007),.004,.0013,(.84,.754,.642) if j else (.673,.604,.511),None)
        for j,x in enumerate((-.031,-.027,.027,.031)):
            finishes.bevel(stage,towel,'Hem%d'%j,(x,0.,.00712),(.0016,.048,.0003),
                            .00055,.00009,(.042,.142,.187),None)

    def publish(self):
        from pxr import Gf
        for i,(op,level) in enumerate(zip(self.transforms,self.levels)):
            # Only the top hemisphere projects above the support.
            k=1.17+.12*math.sin(i)
            r=(1.5*level*1.e-6/(math.pi*.16))**(1./3.)
            op.Set(Gf.Vec3f(float(k*r),float(r/k),float(.16*r)))
