"""Jittered shower nozzles, free flight, jet breakup and impingement."""
import numpy as np
from .geometry import mesh, Gf, Vt, xyz, ROOT, DECK

class Spray:
    def __init__(self,st,idx,xy,water):
        self.xy=xy
        r=np.random.default_rng(80801+idx)
        n=63
        sites=np.indices((9,7)).reshape(2,-1).T
        self.ports=((sites+r.uniform(.13,.87,(n,2)))/[9,7]-.5)*[.218,.176]
        self.drift=self.ports*[1.88,2.64]+r.normal(0,.022,(n,2))
        self.phase=r.uniform(0,2*np.pi,(n,1))
        self.rate=r.uniform(36,79,(n,1))
        self.share=r.uniform(.67,1.25,(n,1))
        self.share/=self.share.sum()
        self.speed=r.uniform(1.02,1.67,(n,1))
        self.breakup=r.uniform(.26,.76,(n,1))
        self.arrival=self.ports
        self.ring=np.c_[np.cos(np.arange(6)*np.pi/3),np.sin(np.arange(6)*np.pi/3)]
        # Contiguous threads taper to separated, elongated drops.
        self.pieces=12
        seg=11+self.pieces*5
        faces=[]
        for j in range(n):
            for i in range(seg-1):
                if i>=10 and (i-10)%5==0:continue
                b=(seg*j+i)*6
                for k in range(6):
                    l=(k+1)%6
                    faces.append((b+k,b+l,b+l+6,b+k+6))
        self.m=mesh(st,ROOT+"/Water"+str(idx),np.zeros((n*seg*6,3)),faces,water)
        self.m.AddTranslateOp().Set(Gf.Vec3d(*xyz(xy,1.120)))
        self.m.CreateVisibilityAttr("invisible")
        self.angle=np.zeros_like(self.ports)
    def sample(self,k,s):
        # Flux footprints at the basket, including redistribution from spray
        # and splash across a projected tissue patch (sigma 21 mm).
        flow=k.jet[s]
        self.v=self.speed*np.sqrt(max(.001,flow/101.))
        self.duration=(np.sqrt(self.v**2+2*9.81*(1.120-DECK))-self.v)/9.81
        self.angle=self.drift*(.74+.26*flow/101)+.035*np.concatenate((
            np.sin(k.t*self.rate+self.phase),np.cos(k.t*self.rate*.73+self.phase)),axis=1)
        self.arrival=self.ports+self.duration*self.angle
        diff=k.pos[:k.n,None,:2]-self.xy-self.arrival
        sigma=.021
        return np.exp(-np.sum(diff**2,axis=2)/(2*sigma**2))@self.share[:,0]/(2*np.pi*sigma**2)
    def draw(self,k,s):
        flow=k.jet[s]
        self.m.GetVisibilityAttr().Set("inherited" if flow>.9 else "invisible")
        if flow<=.9:return
        # Intersect trajectories with measured oriented tissue bounds down
        # to the support plane. Jets in the gaps fall through to the mesh.
        dt=self.duration*np.linspace(.75,1.,36)
        xy=self.ports[:,None,:]+dt[:,:,None]*self.angle[:,None,:]
        z=-dt*(self.v+4.905*dt)
        pts=np.concatenate((xy,z[:,:,None]),axis=-1)
        rel=k.pos[:k.n]-xyz(self.xy,1.120)
        inside=np.zeros(z.shape,bool)
        for j,b in enumerate(k.a.food):
            if np.linalg.norm(rel[j,:2])>.23:continue
            local=(pts-rel[j])@k.R[j].as_matrix()
            inside|=(np.abs(local[:,:,0])<=b.h)&(np.sum(local[:,:,1:]**2,axis=2)<=b.r**2)
        tstop=np.min(np.where(inside,dt,self.duration),axis=1,keepdims=True)
        br=self.breakup+.067*np.sin(self.phase+k.t*self.rate)
        tb=tstop*br
        jet=tb*np.linspace(0.,1.,11)
        v=np.linspace(0.,1.,self.pieces,endpoint=False)
        alpha=(v+(self.phase+k.t/tstop*self.pieces)%1.0)/self.pieces
        spacing=(tstop-tb)/self.pieces
        drop=tb+alpha*(tstop-tb)
        width=.17+.13*(.5+.5*np.sin(57*alpha+self.phase))
        droptimes=drop[:,:,None]+(spacing*width)[:,:,None]*np.linspace(-1,1,5)
        times=np.concatenate((jet,np.minimum(tstop,droptimes.reshape(len(tb),-1))),axis=1)
        cd=self.phase+self.rate*(k.t-times)
        centres=self.ports[:,None,:]+times[:,:,None]*self.angle[:,None,:]
        centres+=.015*times[:,:,None]*np.stack([np.sin(cd),np.cos(cd*1.41)],axis=-1)
        axial=-times*(self.v+4.905*times)
        radius=np.sqrt(flow*1.e-6*self.share/(np.pi*(self.v+9.81*times)))
        radius*=1.+.14*np.sin(cd*3.4)
        radius[:,11:]*=np.tile([.04,1.5,1.87,1.5,.04],self.pieces)
        out=np.empty((*times.shape,6,3),np.float32)
        out[:,:,:,:2]=centres[:,:,None,:]+radius[:,:,None,None]*self.ring
        out[:,:,:,2]=axial[:,:,None]
        self.m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(out.reshape(-1,3)))
