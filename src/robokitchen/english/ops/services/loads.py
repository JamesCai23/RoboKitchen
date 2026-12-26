"""Project helper extracted from services/loads.py."""
import numpy as np
import math
from scipy.spatial.transform import Rotation

def smooth(u):
    u = min(1., max(0., u))
    return u*u*(3-2*u)

def lateral_pads(x, y, z=0.):
    return np.array([[i*x, j*y, z] for i in (-1, 1) for j in (-1, 1)])

def forces(mass, delta, velocity, limit, kp=730., kd=48.):
    """Bound sum of magnitudes. A large counteracting pair cannot evade the bound."""
    f = mass/len(delta)*(kp*delta - kd*velocity + [0., 0., 9.81])
    return f*min(1., limit/max(1.e-12,np.linalg.norm(f,axis=1).sum()))

class Grip:
    def __init__(self, k, name, mass, pads, limit, kp=730., kd=48.):
        from pxr import PhysicsSchemaTools
        self.k, self.name, self.mass = k, name, mass
        self.uid = PhysicsSchemaTools.sdfPathToInt('/World/'+name)
        self.pads = np.asarray(pads)
        self.limit, self.kp, self.kd = limit, kp, kd
        self.payload_kg = 0.
        self.virtual_payload = True
        self.p, self.R = k.read(name)
        self.last = self.p + self.pads@self.R.T
        self.n = self.i = 0
        self.peak = 0.
        self.sum_load = 0.
        self.work = 0.
        self.push = np.zeros(3)
        self.p0,self.R0 = self.p.copy(),self.R.copy()
        self.pos,self.rot = self.p.copy(),self.R.copy()

    def route(self, p, ticks, R=None):
        self.p0, self.R0 = self.p.copy(),self.R.copy()
        self.p = np.array(p,dtype=float)
        self.R = self.R0 if R is None else np.asarray(R)
        self.rotvec = Rotation.from_matrix(self.R@self.R0.T).as_rotvec()
        self.i = 0
        self.n = max(1, round(ticks*6*self.k.substeps))

    def __call__(self):
        import carb
        self.i += 1
        if self.n:
            u = smooth(self.i/self.n)
            self.pos = (1-u)*self.p0 + u*self.p
            self.rot = Rotation.from_rotvec(self.rotvec*u).as_matrix()@self.R0
        p,R = self.k.read(self.name)
        pts = p+self.pads@R.T
        dx = pts-self.last
        v = dx*(60*self.k.substeps)
        self.last = pts
        f = forces(self.mass,self.pos+self.pads@self.rot.T-pts,v,self.limit,self.kp,self.kd)
        if self.payload_kg>0.:
            # The dry rigid body retains its inertia. Apply liquid weight and
            # compensate at the bounded grip. Slosh torque is not resolved.
            weight = self.payload_kg*9.81
            if self.virtual_payload:
                self.k.sim.apply_force_at_pos(self.k.sid,self.uid,carb.Float3(0.,0.,-weight),carb.Float3(*pts.mean(0).tolist()),'Force')
            f[:,2] += weight/len(f)
            f *= min(1.,self.limit/max(1.e-10,np.linalg.norm(f,axis=1).sum()))
        mag = float(np.linalg.norm(f,axis=1).sum())
        self.peak = max(self.peak,mag)
        self.sum_load += mag
        self.work += float((f*dx).sum())
        self.push += f.sum(axis=0)
        for x,y in zip(pts,f):
            self.k.sim.apply_force_at_pos(self.k.sid,self.uid,carb.Float3(*y.tolist()),carb.Float3(*x.tolist()),'Force')

    def report(self):
        n = 6*self.k.substeps
        result = dict(body=self.name,payload_kg=self.payload_kg,goal_m=self.pos.tolist(),peak_N=self.peak,cap_N=self.limit,
                      mean_N=self.sum_load/n,net_N=(self.push/n).tolist(),work_J=self.work)
        self.peak = self.sum_load = self.work = 0.
        self.push.fill(0.)
        return result
