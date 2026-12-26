"""Intercept the native galley parcels. Do not integrate a second faucet."""
import numpy as np
import math
from .services import liquid
from .soup_skin import set_mesh

def intercept(model,now,dt):
    # The native packet timestamp is its scheduled basin arrival, sampled at
    # 20 Hz. Only the first spout is eligible. Leave the second stream alone.
    received=0.
    for i,(at,v,w) in enumerate(model.air):
        if at<=now+dt and v>0:
            model.air[i]=(at,0.,w)
            received+=v
    return received

def mesh(stage,n,mat):
    from pxr import UsdGeom,UsdShade
    prim=UsdGeom.Mesh.Define(stage,'/World/ReviewFlow/'+n)
    prim.CreateSubdivisionSchemeAttr('none')
    prim.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)
    return prim

class Rinse:
    radius=.045
    depth=.088
    def __init__(self,water):
        self.source=np.array(water['tip'])
        self.landing=water['floor_z']
        self.received=self.content=self.returned=self.counter=self.filtered=self.bypass=0.
        self.dose=self.out=self.test=self.pass_flow=0.
        self.spout=None
        self.section=liquid.vessel(self.radius,self.radius,.006,self.depth)
    def build(self,stage):
        water=liquid.material(stage,'RinseWater',(.35,.57,.62),.47)
        self.surface=mesh(stage,'RinseJug',water)
        self.return_jet=mesh(stage,'RinseJet',water)
        self.filter_jet=mesh(stage,'RinseFlow',water)
        self.fill_jet=mesh(stage,'Tap',water)
    def capture(self,m,p,R,filter_p,filter_R,seated,pulp,dt=.05):
        self.dose=self.test=self.pass_flow=0.
        mouth=p+self.depth*R[:,2]
        inlet=filter_p+.070*filter_R[:,2]
        if mouth[2]<self.source[2] and R[2,2]>.93 and math.dist(mouth[:2],self.source[:2])<.04:
            self.dose=intercept(m,m.now,dt)
            self.received+=self.dose
            self.content+=self.dose
        elif seated and filter_R[2,2]>.93 and inlet[2]<self.source[2] and math.dist(inlet[:2],self.source[:2])<.038:
            self.test=intercept(m,m.now,dt)
            self.pass_flow=self.test*max(.02,1.-pulp/.72)
            self.filtered+=self.pass_flow
            self.bypass+=self.test-self.pass_flow
            # Filtered and bypass parcels both return to the sink.
            m.volume+=self.test
    def drain(self,m,p,R,dt=.05):
        from .measure import cap
        angle=math.acos(np.clip(R[2,2],-1.,1.))
        self.out=min(max(0.,self.content-cap(angle,self.radius,self.depth)),dt*245.)
        self.content-=self.out
        self.spout=liquid.lowest(p,R,self.radius,self.depth)
        if math.dist(self.spout[:2],self.source[:2])<.15 and self.spout[2]>=self.landing:
            self.returned+=self.out
            m.volume+=self.out
        else:self.counter+=self.out
    def publish(self,t,jug,funnel):
        from pxr import UsdGeom
        p,R=t.k.read(jug)
        fp,_=t.k.read(funnel)
        data=liquid.surface(self.section,R,self.content)
        set_mesh(self.surface,None if data is None else (data[0]@R.T+p,data[1]))
        set_mesh(self.return_jet,liquid.stream(self.spout,self.landing,self.out*20) if self.out else None)
        set_mesh(self.filter_jet,liquid.stream(fp,self.landing,self.pass_flow*20))
        # Terminate the water column at the actual water line or screen. The
        # default galley jet extends all the way through an intercepted jug.
        native=t.dev.plan['water']['visual']
        intercepted=self.test>0 or self.dose>0
        if intercepted:
            prim=self.fill_jet.GetPrim().GetStage().GetPrimAtPath(native)
            if prim:UsdGeom.Imageable(prim).MakeInvisible()
        z=fp[2]+.058 if self.test else p[2]+.006+self.content*1.e-6/(math.pi*self.radius**2)
        set_mesh(self.fill_jet,liquid.stream(self.source,z,(self.test+self.dose)*20))
