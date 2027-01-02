"""Normal impulse at the counter under each rigid stoneware plate."""
from .model import *

class Supports:
    def __init__(self):
        # Estimate tare from the two-sided lathed profile and ceramic density.
        from .anatomy import vessel
        v=vessel(.142,.026,.01,[1,1,1])[0][::88]
        r,z=v[:,0],v[:,2]
        self.tare=2150*pi/3*abs(np.diff(z)@(r[1:]**2+r[1:]*r[:-1]+r[:-1]**2))
        self.speed=np.zeros(2)
        self.groups=[np.r_[9*i:9*i+9,18+5*i:23+5*i,R+i,L+i] for i in range(2)]
        self.reset()
    def reset(self):
        self.normal=np.zeros(2)
        self.food=np.zeros(2)
        self.wet=np.zeros(2)
        self.impact=np.zeros(2)
        self.recv=np.zeros(2)
    def contact(self,index,g,vz):
        self.recv[index]+=.001*g*max(0,-vz)
    def dry_steps(self,b,contacts):
        # Same contact mask and reduction per plate per 1/240 s. Only
        # independent loads are batched. Propagate plate velocity in order.
        assert not self.recv.any()
        for i,ids in enumerate(self.groups):
            batch=contacts[:,ids,:]
            touching=(abs(batch[:,:,2]-PL[i,2])<1e-6)&(np.linalg.norm(batch[:,:,:2]-PL[i,:2],axis=2)<.132)
            wet=(b.serve.landed[i]+sum(a[2] for a in b.serve.sprigs[i]))*.00981
            for row,mask in zip(batch,touching):
                self.react(i,row[:,3][mask].sum(),wet,1/240)
    def step(self,b,h):
        # A plate transmits the resolved impulses of solids touching the
        # ceramic, plus weight of adhered deposits and arriving fluid momentum.
        for i,ids in enumerate(self.groups):
            touching=(abs(b.p[ids,2]-PL[i,2])<1e-6)&(np.linalg.norm(b.p[ids,:2]-PL[i,:2],axis=1)<.132)
            rigid=b.normal[ids][touching].sum()
            wet=(b.serve.landed[i]+sum(a[2] for a in b.serve.sprigs[i]))*.00981
            self.react(i,rigid,wet,h)
        self.recv.fill(0.)
    def react(self,i,rigid,wet,h):
        load=(self.tare*9.81+rigid+wet)*h+self.recv[i]
        self.speed[i]-=load/self.tare
        # Inelastic contact, no tensile reaction at separation.
        impulse=max(0.,-self.tare*self.speed[i])
        self.speed[i]+=impulse/self.tare
        self.normal[i]+=impulse/.05
        self.food[i]+=rigid*h/.05
        self.wet[i]+=wet*h/.05
        self.impact[i]+=self.recv[i]
    def state(self):
        return dict(tare_kg=self.tare,counter_N=self.normal.copy(),solid_N=self.food.copy(),
                    liquid_and_leaf_N=self.wet.copy(),incoming_Ns=self.impact.copy(),
                    plate_vz_m_s=self.speed.copy())
