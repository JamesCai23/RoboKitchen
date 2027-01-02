"""Sub-grid splash and runoff transported in SI. The bath ledger includes these parcels."""
import numpy as np
from .geometry import D,C,J

class Parcels:
    # Exact signed volume of one 7 by 8 drop mesh in station.usdc, ml.
    unit_ml=.0003848852148911705
    gravity=9.81
    splash_fraction=.0036
    def __init__(self,h,impact):
        rng=np.random.default_rng(7003)
        self.lanes=np.arange(48)
        self.spray=self.lanes<32
        self.direction=rng.uniform(0,2*np.pi,48)
        self.spread=rng.uniform(.104,.319,48)
        self.restitution=rng.uniform(.098,.227,48)
        self.wire=rng.uniform(.021,.068,48)
        self.weight=rng.uniform(.61,1.39,48)
        self.weight[:32]*=self.splash_fraction/self.weight[:32].sum()
        self.weight[32:]/=self.weight[32:].sum()
        self.start=np.zeros((48,3))
        self.velocity=self.start.copy()
        self.size=np.zeros(48)
        self.age=np.zeros(48)
        self.emit(self.lanes,h,np.full(48,impact),0.)
        # Incoming steady faucet. Distribute the observed steady flux over
        # flight ages, with no colander release until the first wet loading.
        self.age[:]=rng.random(48)*self.flight(h)
        self.evaluate(h)
    def flight(self,h):
        # Solve intersection with the current free surface after launch.
        v=self.velocity[:,2]
        dz=self.start[:,2]-(D[2]+h)
        return (v+np.sqrt(np.maximum(0,v*v+2*self.gravity*dz)))/self.gravity
    def emit(self,idx,h,impact,return_flow):
        spray=self.spray[idx]
        x=np.where(spray,J[0],C[0])
        y=np.where(spray,J[1],C[1])
        r=np.where(spray,.0021,self.wire[idx])
        ct=np.cos(self.direction[idx]);st=np.sin(self.direction[idx])
        self.start[idx,0]=x+r*ct
        self.start[idx,1]=y+r*st
        self.start[idx,2]=np.where(spray,D[2]+h,C[2]+.0069)
        speed=np.sqrt((impact/54.35)**2+2*self.gravity*(J[2]-D[2]-h))
        self.velocity[idx,2]=np.where(spray,speed*self.restitution[idx],0.)
        self.velocity[idx,0]=np.where(spray,ct*self.spread[idx],0.)
        self.velocity[idx,1]=np.where(spray,st*self.spread[idx],0.)
        volume=np.where(spray,impact,return_flow)*self.weight[idx]*self.flight(h)[idx]
        self.size[idx]=np.cbrt(volume/self.unit_ml)
    def advance(self,dt,h,flux,return_flow):
        self.age+=dt
        residual=self.age-self.flight(h)
        idx=np.flatnonzero(residual>=0)
        if len(idx):
            self.age[idx]=residual[idx]
            # Each departing sample uses the actual inflow impact in that
            # physical substep. No emission is triggered by a camera request.
            j=np.clip(((1-self.age[idx]/dt)*len(flux)).astype(int),0,len(flux)-1)
            impact=np.array([flux[i][1] for i in j])
            self.emit(idx,h,impact,return_flow)
        self.evaluate(h)
    def evaluate(self,h):
        self.position=self.start+self.velocity*self.age[:,None]
        self.position[:,2]-=.5*self.gravity*self.age**2
        vz=self.velocity[:,2]-self.gravity*self.age
        self.stretch=1+.092*vz**2
        local=self.position.copy()
        local[:32]-=J
        local[32:]-=D+[0,0,h]
        self.binding=np.column_stack((local,self.size,self.stretch)).astype('f')
