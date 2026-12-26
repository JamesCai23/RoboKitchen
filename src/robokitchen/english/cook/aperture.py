"""Conservative obstruction measurement above the actual exposed cooking rim."""
import numpy as np
from scipy.spatial.transform import Rotation


def describe(stage,pan,actors):
    from pxr import UsdGeom,Usd,UsdPhysics
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['render','guide','proxy','default'])
    pot=stage.GetPrimAtPath('/World/'+pan)
    # Vertical wall boxes, excluding the base cylinder and handle meshes.
    walls=[]
    for child in pot.GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI) and child.IsA(UsdGeom.Cube):
            bound=cache.ComputeLocalBound(child).ComputeAlignedRange()
            hi=np.asarray(bound.GetMax())
            lo=np.asarray(bound.GetMin())
            walls.append((hi[2],np.linalg.norm(np.maximum(0,np.maximum(lo[:2],-hi[:2])))))
    if len(walls)<12:
        raise ValueError('unrecognized cookware wall')
    rim=float(np.median(np.array(walls)[:,0]))
    clearance=float(np.min(np.array(walls)[:,1]))
    if not (.06<rim<.13 and .07<clearance<.13):
        raise ValueError('inconsistent cooking aperture')
    boxes={}
    for actor in actors:
        if actor==pan:continue
        bound=cache.ComputeUntransformedBound(stage.GetPrimAtPath('/World/'+actor)).ComputeAlignedRange()
        boxes[actor]=[list(bound.GetMin()),list(bound.GetMax())]
    return dict(pan=pan,rim_m=rim,radius_m=clearance,local_bounds=boxes)


class Aperture:
    def __init__(self,desc):
        self.desc=desc
        q=np.linspace(-1.,1.,25)
        circle=np.stack(np.meshgrid(q,q),-1).reshape(-1,2)
        self.disk=circle[np.linalg.norm(circle,axis=1)<=1.]*desc['radius_m']
        self.boxes={k:np.asarray(v) for k,v in desc['local_bounds'].items()}
        self.max_dist={k:np.linalg.norm(np.max(abs(v),axis=0))+desc['radius_m']+.014 for k,v in self.boxes.items()}

    def sample(self,tools):
        def pose(name):
            item=tools[name]
            return np.asarray(item['xyz_m']),Rotation.from_quat(item['quat']).as_matrix()
        x,r=pose(self.desc['pan'])
        centre=x+r[:,2]*self.desc['rim_m']
        pts=centre+self.disk@r[:,:2].T
        covered=np.zeros(len(pts),bool)
        for name,(lo,hi) in self.boxes.items():
            origin=np.asarray(tools[name]['xyz_m'])
            if np.linalg.norm(centre-origin)>self.max_dist[name]:
                continue
            _,axes=pose(name)
            # Three rim-height samples. Tool bounding boxes deliberately
            # overestimate a flat lid if a tray or pouring jug crosses it.
            local=(pts-origin)@axes
            for h in (.0005,.006,.012):
                a=local+h*(r[:,2]@axes)
                covered|=np.all((a>=lo)&(a<=hi),axis=1)
        return float(covered.mean())
