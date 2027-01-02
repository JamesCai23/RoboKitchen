"""Finite-volume heat transport across and along the formed dish walls."""
import math
import numpy as np
from .spec import H,HEIGHT,MASS,RADIUS,ROOM,pi

class ShellHeat:
    bands=6
    sectors=8

    def __init__(self,profiles):
        n=self.bands*self.sectors
        self.C=np.full((8,2*n),ROOM)
        self.coating_nodes=[None,None]
        self.capacity=[];self.implicit=[];self.side_map=[];self.wet_centers=[]
        self.area=[];self.active=np.zeros(8,bool)
        for i,(r,z) in enumerate(profiles):
            z=np.asarray(z,dtype=float);r=np.asarray(r,dtype=float)
            glass=i<2
            cp,k,density=(830.,1.05,2870.) if glass else (840.,1.45,2155.) if i<6 else (490.,16.,7808.)
            split=int(np.argmax(z));surface=np.zeros((2,self.bands))
            centers=np.zeros((2,self.bands,2))
            u=(np.arange(24)+.5)/24.
            for j,(dr,dz) in enumerate(zip(np.diff(r),np.diff(z))):
                radius=r[j]+u*dr;height=z[j]+u*dz
                area=2*pi*radius*math.hypot(dr,dz)/len(u)
                band=self.band(i,radius,height);side=int(j>=split)
                np.add.at(surface[side],band,area)
                np.add.at(centers[side,:,0],band,radius*area)
                np.add.at(centers[side,:,1],band,height*area)
            if np.any(surface<=0):raise ValueError('Empty thermal wall band')
            centers/=surface[:,:,None]
            theta=2*pi*(np.arange(self.sectors)+.5)/self.sectors
            xyz=np.stack((centers[1,:,0,None]*np.cos(theta),centers[1,:,0,None]*np.sin(theta),
                          np.broadcast_to(centers[1,:,1,None],(self.bands,self.sectors))),axis=-1)
            self.wet_centers.append(xyz.reshape(n,3))
            face=np.repeat(surface/self.sectors,self.sectors,axis=1).ravel()
            self.area.append(face)
            cap=MASS[i]*cp*face/face.sum();self.capacity.append(cap)
            thick=2*MASS[i]/(density*face.sum())
            conduct=np.zeros((2*n,2*n))
            def connect(a,b,g):
                conduct[a,a]+=g;conduct[b,b]+=g;conduct[a,b]-=g;conduct[b,a]-=g
            for layer in range(2):
                for b in range(self.bands):
                    radial=centers[layer,b,0];width=2*pi*radial/self.sectors
                    along=surface[layer,b]/(2*pi*radial)
                    for sector in range(self.sectors):
                        node=layer*n+b*self.sectors+sector
                        connect(node,layer*n+b*self.sectors+(sector+1)%self.sectors,k*.5*thick*along/width)
                        if b:
                            span=np.linalg.norm(centers[layer,b]-centers[layer,b-1])
                            connect(node,node-self.sectors,k*.5*thick*width/span)
                        if layer:connect(node,node-n,2*k*min(face[node],face[node-n])/thick)
            # Backward Euler conserves internal exchange and permits thin steel.
            conduct[np.diag_indices_from(conduct)]+=6.*face
            self.implicit.append(np.linalg.inv(np.eye(2*n)+H*conduct/cap[:,None]))
            # Nearest profile side for each sample of the optically thin shell.
            # Use the exact segment distances inside cells that touch a boundary.
            step=.00035
            rr,zz=np.mgrid[:int(RADIUS[i]/step)+3,:int(HEIGHT[i]/step)+3]*step
            distance=[np.full(rr.shape,np.inf) for _ in range(2)]
            profile=np.column_stack((r,z))
            for j,(dr,dz) in enumerate(np.diff(profile,axis=0)):
                a=rr-r[j];b=zz-z[j];t=np.clip((a*dr+b*dz)/max(dr*dr+dz*dz,1e-16),0,1)
                side=int(j>=split)
                distance[side]=np.minimum(distance[side],np.hypot(a-dr*t,b-dz*t))
            gap=distance[0]-distance[1]
            self.side_map.append((step,gap,profile,split))

    def band(self,i,radius,z):
        coord=z/HEIGHT[i] if i<2 else radius/RADIUS[i]
        return np.clip((coord*self.bands).astype(int),0,self.bands-1)

    def nodes(self,i,xyz,side=None):
        x,y,z=xyz.T;r=np.hypot(x,y)
        sector=(np.arctan2(y,x)*self.sectors/(2*pi))%self.sectors
        index=self.band(i,r,z)*self.sectors+np.floor(sector).astype(int)%self.sectors
        if side is None:
            step,gap,profile,split=self.side_map[i]
            side_gap=gap[np.clip(np.rint(r/step).astype(int),0,gap.shape[0]-1),
                         np.clip(np.rint(z/step).astype(int),0,gap.shape[1]-1)]
            side=(side_gap>0).astype(int)
            near=np.flatnonzero(abs(side_gap)<1.42*step)
            if len(near):
                from . import _wash
                side[near]=_wash.inner_side(r[near],z[near],profile,split)
        return index+side*(self.bands*self.sectors)

    def rinse(self,i,fluid,L,mass,hit,conductance):
        water_cap=mass*4.18
        up=L.axes[i,2]
        n=self.bands*self.sectors
        weights=np.zeros(n)
        if L.water[i]>.0001:
            level=fluid.cavity.level(up,L.water[i])
            wet=np.clip(.5+(level-self.wet_centers[i]@up)/.015,0.,1.)
            weights+=wet*self.area[i][n:]
        if fluid.coating[i].sum()>.00001:
            if self.coating_nodes[i] is None:self.coating_nodes[i]=self.nodes(i,fluid.sites[i],side=0)
            nodes=self.coating_nodes[i]
            weights+=np.bincount(nodes,weights=fluid.coating[i],minlength=n)*.006
        if hit>0:
            index=self.nodes(i,fluid.impacts[i][0][None,:],side=0)[0]
            weights[index]+=.0005*min(2.,hit)
        if weights.sum()==0:return
        g=conductance*weights/weights.sum()
        cap=self.capacity[i][n:];temp=self.C[i,n:]
        heat=(fluid.cup_C[i]-temp)*g*H/(1.+H*g*(1/cap+1/water_cap))
        temp+=heat/cap;fluid.cup_C[i]-=heat.sum()/water_cap
        self.active[i]=True

    def rim_beads(self,i,fluid):
        live=np.flatnonzero(fluid.edge_ml[i]>.000001)
        if not len(live):return
        nodes=self.sectors*(2*self.bands-1)+live
        ml=fluid.edge_ml[i,live];liquid=4.18*ml;glass=self.capacity[i][nodes]
        radius=(ml*3.e-6/(4*pi))**(1/3)
        coupling=360.*pi*radius**2*H
        heat=(fluid.edge_C[i,live]-self.C[i,nodes])*coupling/(1+coupling*(1/liquid+1/glass))
        fluid.edge_C[i,live]-=heat/liquid;self.C[i,nodes]+=heat/glass
        self.active[i]=True

    def spray(self,i,local,ml,C):
        nodes=self.nodes(i,local);cap=self.capacity[i][nodes]
        _,inverse=np.unique(nodes,return_inverse=True)
        water_cap=np.bincount(inverse,weights=ml*4.18)[inverse]
        heat=.21*(C-self.C[i,nodes])*ml*4.18/(1.+.21*water_cap/cap)
        np.add.at(self.C[i],nodes,heat/cap)
        self.active[i]=True
        return C-heat/(ml*4.18)

    def step(self,means):
        for i in np.flatnonzero(self.active):
            self.C[i]=ROOM+self.implicit[i]@(self.C[i]-ROOM)
            means[i]=self.C[i]@self.capacity[i]/self.capacity[i].sum()
