"""Force at six material sites on the vessel or implement. No targets on ingredients."""
import math
import numpy as np
from scipy.spatial.transform import Rotation


class Guide:
    ids = ()
    def __init__(self,t,name,mass,cm,radii,bound,payload=0.):
        import carb
        from pxr import PhysicsSchemaTools
        self.v = carb.Float3
        self.uid = PhysicsSchemaTools.sdfPathToInt('/World/'+name)
        self.name,self.k,self.mass,self.bound = name,t.k,mass,bound
        self.payload = payload
        # Equally weighted symmetric sites with finite leverage around all axes.
        d = np.diag(radii)
        self.cm = np.array(cm)
        self.offset = np.vstack([d,-d])+self.cm
        self.pos,self.rot = self.k.read(name)
        self.last = self.pos+self.offset@self.rot.T
        self.peak_all = 0.
        self.reset()

    def reset(self):
        self.net = np.zeros(3)
        self.torque = np.zeros(3)
        self.peak = 0.
        self.count = 0

    def __call__(self):
        p,r = self.k.read(self.name)
        sites = p+self.offset@r.T
        target = self.pos+self.offset@self.rot.T
        vel = (sites-self.last)*(60*self.k.substeps)
        self.last = sites
        correction = 665*(target-sites)-43*vel+[0,0,9.81*(1+self.payload/self.mass)]
        if getattr(self,'stiff',False):
            # Keep angular gains inertia-matched. Only stiffen translation.
            correction += 1240*(target-sites).mean(0)-22*vel.mean(0)
        forces = self.mass/len(sites)*correction
        effort = np.linalg.norm(forces,axis=1).sum()
        forces *= min(1.,self.bound/max(effort,1e-10))
        self.peak = max(self.peak,min(effort,self.bound))
        self.peak_all = max(self.peak,self.peak_all)
        self.net += forces.sum(0)
        self.torque += np.cross(sites-p-r@self.cm,forces).sum(0)
        self.count += 1
        for pt,f in zip(sites,forces):
            self.k.sim.apply_force_at_pos(self.k.sid,self.uid,self.v(*f),self.v(*pt),'Force')

    def record(self):
        return dict(body=self.name,force_N=self.net/self.count,moment_Nm=self.torque/self.count,
                    peak_N=self.peak,cap_N=self.bound,substeps=self.count)

    def go(self,t,phase,end,rot=None,duration=None,speed=.34):
        p = self.pos.copy()
        end = np.array(end,dtype=float)
        r = Rotation.from_matrix(self.rot)
        delta = (Rotation.from_matrix(rot)*r.inv()).as_rotvec() if rot is not None else np.zeros(3)
        if duration is None:
            duration = max(.55,np.linalg.norm(end-p)*1.5/speed,np.linalg.norm(delta)*.92)
        n = max(1,round(duration*20))
        for j in range(n):
            u = (j+1)/n
            u = u*u*(3-2*u)
            self.pos = p+(end-p)*u
            self.rot = (Rotation.from_rotvec(u*delta)*r).as_matrix()
            t.tick(phase,self)

    def pause(self,t,phase,seconds):
        for _ in range(round(seconds*20)):
            t.tick(phase,self)

    def tilt(self,t,phase,pivot,lip,rad,seconds,basis=None,initial=0.,after_step=None):
        basis = np.eye(3) if basis is None else basis
        n = round(seconds*20)
        for j in range(n):
            u = (j+1)/n
            a = initial+(rad-initial)*u*u*(3-2*u)
            self.rot = Rotation.from_rotvec([0.,a,0.]).as_matrix()@basis
            self.pos = np.asarray(pivot)-self.rot@np.asarray(lip)
            t.tick(phase,self)
            if after_step is not None:after_step()
