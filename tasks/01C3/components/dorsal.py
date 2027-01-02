"""Couple the selected 13-node tissue solver to the tip of a *free* pick."""
from dataclasses import dataclass
import numpy as np
from _rk_selected_01C3 import IDS
from _rk_selected_01C3.cords import Dorsal,ROOT_INDEX,CUT_DISTANCE,PICK_K

@dataclass
class Hook:
    tool:str
    local_tip:np.ndarray
    start:np.ndarray
    offset:float
    traction:float=0.

class Hooks:
    def __init__(self,t):
        self.t=t
        self.cords=Dorsal(t.k)
        self.active={}
        self.touched=set()
        self.budget=np.zeros(14)
        self.extraction_N=np.zeros(14)
    def local(self,i,x):
        t=self.t
        return (x-t.xyz[i,2])@t.rot[i,2]+t.origins[i,2]
    def touch(self,tool,uid,j,x,f):
        t=self.t;i=IDS.index(uid)
        if i in self.active or tool in {h.tool for h in self.active.values()}:return
        if not t.k.has_vein[i] or f<=.001 or j!=2:return
        anchor=self.cords.position[i,ROOT_INDEX]
        if np.linalg.norm(self.local(i,x)-anchor)>.003:return
        p,r=t.at(tool);tip=(x-p)@r
        if min(abs(tip[0]),abs(tip[0]-.076))>.012:return
        self.active[i]=Hook(tool,tip,self.local(i,x),float(self.cords.pick[i]))
        self.touched.add(i)
    def location(self,i,h):
        p,r=self.t.at(h.tool)
        point=p+r@h.local_tip
        travel=self.local(i,point)-h.start
        axial=float(travel@self.cords.axis[i])
        lateral=travel-axial*self.cords.axis[i]
        return point,axial,float(np.linalg.norm(lateral))
    def passive(self,dt):
        # Internal force pair, same point, hence zero net force and moment.
        # No force on robot links. The pull comes from the real pick body.
        if not self.active:return
        import carb
        from pxr import PhysicsSchemaTools
        t=self.t
        for i,h in tuple(self.active.items()):
            x,axial,lateral=self.location(i,h)
            if lateral>.004 or axial<-.002 or axial>.090:
                self.active.pop(i);continue
            if not h.traction:continue
            d=t.rot[i,2]@self.cords.axis[i]
            force=d*h.traction
            at=carb.Float3(*map(float,x))
            for key,f in [(h.tool,-force),(IDS[i]+'_2',force)]:
                path=t.paths[t.keys[key]]
                t.h.sim.apply_force_at_pos(t.h.sid,PhysicsSchemaTools.sdfPathToInt(path),
                    carb.Float3(*map(float,f)),at,'Force')
    def integrate(self):
        if not self.active:return
        # The measured displacement drives the compliant boundary on the
        # original cord model. No target is written back to the tool.
        targets=np.full(14,-.00065)
        for i,h in self.active.items():
            _,x,lateral=self.location(i,h)
            targets[i]=h.offset+x if lateral<=.004 else -.00065
        self.extraction_N.fill(0)
        for c in self.cords.step(targets):
            i=IDS.index(c.b)
            self.extraction_N[i]=c.normal_N
        for i,h in self.active.items():
            h.traction=float(self.extraction_N[i])
        self.cords.journal.clear()
    def receive(self):
        if not self.active:return
        t=self.t
        self.cords.receive()
        for i,h in tuple(self.active.items()):
            if t.k.has_vein[i]:continue
            p,r=t.at(h.tool)
            strand=self.cords.surface(i)
            q=(strand-t.origins[i,2])@t.rot[i,2].T+t.xyz[i,2]
            t.waste[i]=(h.tool,(q[::12]-p)@r)
            self.active.pop(i)
            t.receipts.append((t.k.tick,'vein',IDS[i],h.tool,float(t.k.fracture[i])))
