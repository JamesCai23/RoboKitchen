"""A gravity-compensated external fixture. Targets only affect PhysX via bounded forces."""
import math
import numpy as np
from scipy.spatial.transform import Rotation as R


class Grip:
    def __init__(self, trial, ids):
        import carb
        from pxr import PhysicsSchemaTools
        self.k,self.ids = trial.k,list(ids)
        self.carb = carb
        pieces = [trial.plan.parts[i] for i in self.ids]
        self.uid = [PhysicsSchemaTools.sdfPathToInt('/World/'+p.name) for p in pieces]
        self.names = [p.name for p in pieces]
        self.kg = np.array([p.grams*.001 for p in pieces])[:,None,None]
        self.bound = np.clip(self.kg[:,0,0]*46,.65,9.)
        # Four application sites inside the projected disk. Their spacing tracks inertia.
        self.offset = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])[None]*np.array([p.radius*.485 for p in pieces])[:,None,None]
        self.pos,self.rot = self.read()
        self.last = self.points(self.pos,self.rot)
        self.goal = self.last.copy()
        self.reset()

    def read(self):
        pos,rot = zip(*(self.k.read(n) for n in self.names))
        return np.array(pos),np.array(rot)

    def points(self,p,r):
        return p[:,None]+self.offset@r.transpose(0,2,1)

    def reset(self):
        self.peak = np.zeros(len(self.ids))
        self.net = np.zeros((len(self.ids),3))
        self.torque = self.net.copy()
        self.n = 0

    def __call__(self):
        p,r = self.read()
        pts = self.points(p,r)
        vel = (pts-self.last)*(60*self.k.substeps)
        self.last = pts
        forces = .25*self.kg*(740*(self.goal-pts)-46*vel+[0.,0.,9.81])
        norms = np.linalg.norm(forces,axis=2).sum(1)
        forces *= np.minimum(1.,self.bound/np.maximum(norms,1e-9))[:,None,None]
        self.peak = np.maximum(self.peak,np.minimum(norms,self.bound))
        self.net += forces.sum(1)
        self.torque += np.cross(pts-p[:,None],forces).sum(1)
        self.n += 1
        for u,sites,loads in zip(self.uid,pts,forces):
            for q,f in zip(sites,loads):
                self.k.sim.apply_force_at_pos(self.k.sid,u,self.carb.Float3(*f),self.carb.Float3(*q),'Force')

    def move(self,trial,phase,end,turn=False,near=False):
        end = np.asarray(end,float)
        begin = self.pos.copy()
        start = R.from_matrix(self.rot)
        sign = np.where(self.rot[:,2,2]<0,-1.,1.)*(-1 if turn else 1)
        finish = R.from_matrix(np.array([np.diag([1.,s,s]) for s in sign]))
        delta = (finish*start.inv()).as_rotvec()
        if near:
            height = max(begin[:,2].max(),end[:,2].max())+(.15 if turn else .075)
            a,b = begin.copy(),end.copy()
            a[:,2] = b[:,2] = height
            route = [a,b,end,end]
        elif not self.k.independent:
            from robokitchen.english.cook.bridge.one import route as one_route
            route = one_route(begin,end)
        else:
            from robokitchen.english.cook.bridge.batch import route as station_route
            route = station_route(trial.key[:2],begin,end,max(1.19,begin[:,2].max()+.2,end[:,2].max()+.2))
        for j,b in enumerate(route):
            a = begin.copy()
            count = int(10+np.linalg.norm(b-a,axis=1).max()*38)
            if j==1 and turn:
                count = max(count,34)
            for v in np.arange(1,count+1)/count:
                u = v*v*(3-2*v)
                begin = a+(b-a)*u
                rot = (R.from_rotvec(delta*(0 if j==0 else u if j==1 else 1))*start).as_matrix()
                self.goal = self.points(begin,rot)
                trial.tick(phase,self)
        trial.wait(.8 if phase!='serve' else 1.5,'settle')


def swirl(trial,idx,center,slots,seconds,cycles,phase,fold=False):
    """Rotate parcels around the local centre. Folds lift one arc then lay it down."""
    grip = Grip(trial,idx)
    count = round(seconds*20)
    for j in range(count):
        u = (j+1)/count
        angle = 2*math.pi*cycles*u
        c,s = math.cos(angle),math.sin(angle)
        q = np.array(slots,copy=True)
        q[:,:2] = q[:,:2] @ [[c,s],[-s,c]]
        if fold:
            q[:,2] += .026*np.sin(np.pi*u)**2*(.73+.27*np.sin(2*np.pi*np.arange(len(q))/len(q)))
        elif len(q)==1:
            q[0,:2] += .011*np.array([c,s])*min(1.,8*u,8*(1-u))
        else:
            q[:,2] += .001
        begin = min(1.,(j+1)/6)
        grip.goal = grip.points(grip.pos+(center+q-grip.pos)*begin,np.repeat(np.eye(3)[None],len(idx),axis=0))
        trial.tick(phase,grip)
