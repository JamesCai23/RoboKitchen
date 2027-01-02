"""Direct PhysX tensors with a paused, fenced RTX product. Device gather adapted from 07P repair103."""
from pathlib import Path
import os,sys,time,numpy as np
from ..controller import DT,N

class Live:
    max_pending=4
    def __init__(self,app):
        self.app=app
        self.approaches=[]
        self.camera_moved=False

    def assert_state(self,s):
        current=self.body.get_transforms()[self.index,:3]
        if not np.array_equal(current,s.p):raise RuntimeError(('uncontrolled physics update',s.tick,np.max(abs(current-s.p))))
    def read(self,s):
        rows=slice(None) if getattr(self,'ordered',False) else self.index
        s.p[:]=self.body.get_transforms()[rows,:3]
        s.v[:]=self.body.get_velocities()[rows,:3]
    def integrate(self,s,f):
        if self.ordered:np.multiply(f,(s.mass/s.effective)[:,None],out=self.forces)
        else:self.forces[self.index]=f*(s.mass/s.effective)[:,None]
        self.body.apply_forces(self.forces,self.all,True)
        self.sim.simulate(DT,self.elapsed)
        self.sim.fetch_results()
        self.elapsed+=DT
        self.read(s)
