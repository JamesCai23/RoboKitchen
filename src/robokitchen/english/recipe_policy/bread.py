"""Reconstruct deformation from actual tool contact in bread-local coordinates."""
import math
from .physical import local,hit
from .salad import _axis


class Bread:
    def __init__(self,key):
        self.knife=key=='06C5'
        self.tool='ENBreadLame' if self.knife else 'ENDoughTip'
        self.cuts=[[0.]*14 for _ in range(2)]
        self.centres=[]
        self.depth=[]
        self.previous=None
        self.entered=False
        self.work=0.
        self.integral=0.

    def score(self,tip,point,axis,f):
        old=self.previous
        self.previous=tip
        if old is None:
            return
        j=int(abs(axis[1])>abs(axis[0]))
        delta=abs(old[j]-tip[j])
        if (abs(axis[j])<.9 or abs(point[1-j])>.008 or not .0002<=delta<=.014
                or delta<abs(old[1-j]-tip[1-j])):
            return
        profile=[max(0.,1-abs(.01*n-.065-tip[j])/.014) for n in range(14)]
        total=sum(profile)
        if not total:
            return
        work=max(f-.12,0.)*(delta-.0002)
        self.work+=work
        for i,w in enumerate(profile):
            self.cuts[j][i]=min(.011,self.cuts[j][i]+work*w/(1.2*total))

    def press(self,tip,point,force,dt):
        if abs(point[0])>.156 or abs(point[1])>.104 or math.dist(tip[:2],point[:2])>.012:
            return
        j=max(0.,force-.12)*dt
        if not j:
            return
        xy=point[:2]
        distances=[math.dist(pt,xy) for pt in self.centres]
        if not distances or min(distances)>.021:
            self.centres.append(xy)
            self.depth.append(0.)
            index=len(self.centres)-1
        else:
            index=distances.index(min(distances))
        self.depth[index]=min(.007,self.depth[index]+j/24.)
        self.integral+=j

    def tick(self,row,name,seat,dt):
        self.entered |= seat
        force=0.
        pair='/'.join(sorted((name,self.tool)))
        j,pt=row['contacts'].get(pair,[0.,None])
        if (not self.entered and row['time_s']>0 and pt is not None and j>1e-6
                and hit(row,name,'ENMix')>1e-9):
            p=row['pieces'][0]
            tool=row['tools'][self.tool]
            q=p['quat']
            tip=local(tool['xyz_m'],p['xyz'],q)
            point=local(pt,p['xyz'],q)
            up=local(_axis(tool['quat'],2),[0,0,0],q)
            if up[2]>.85 and point[2]>.002 and math.dist(tip,point)<.019:
                force=j/dt
                if self.knife:
                    axis=local(_axis(tool['quat'],0),[0,0,0],q)
                    self.score(tip,point,axis,force)
                else:
                    self.press(tip,point,force,dt)
        if not force:
            self.previous=None
        if self.knife:
            quadrants=[line[i:i+7] for line in self.cuts for i in (0,7)]
            groove=min(max(min(x[:-1]),min(x[1:])) for x in quadrants)
            return dict(cross_depth_mm=1000*groove,score_work_J=self.work)
        return dict(dimple_count=sum(x>=.0035 for x in self.depth),tip_compression_Ns=self.integral)
