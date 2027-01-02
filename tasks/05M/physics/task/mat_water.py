"""Water landing and coalescence on the actual moulded silicone channels."""
import numpy as np
from pxr import UsdGeom
from .spec import MAT,ROOM,H,pi


class MatWater:
    def __init__(self,stage):
        mesh=UsdGeom.Mesh.Get(stage,'/World/Mat/Moulding')
        grid=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)[:158*40].reshape(158,40,3)
        p=grid[:-1,:-1];right=grid[:-1,1:];corner=grid[1:,1:];top=grid[1:,:-1]
        self.tri=np.stack((np.stack((p,right,corner),2),np.stack((p,corner,top),2)),2)
        diff=self.tri[:,:,:,1:]-self.tri[:,:,:,:1]
        normal=np.cross(diff[:,:,:,0],diff[:,:,:,1])
        self.slope=-normal[:,:,:,:2]/normal[:,:,:,2:]
        self.capacity=.5*normal[:,:,:,2].sum(axis=2)*.0025*1100.*1500.
        self.C=np.full(p.shape[:2],ROOM);self.wet=False
        self.rest=None

    def address(self,xy):
        p=(xy-np.asarray(MAT[:2]))/np.array([.125,.155])
        u,v=p.T
        # The moulding is affine away from its rounded edges. Only edge
        # samples need the four coupled inverse-map iterations.
        edge=(abs(v)>.92)|(abs(u)>.91)
        if np.any(edge):
            ex,ey=p[edge].T
            vx=ex;vy=ey
            for _ in range(4):
                vx=ex/(1-.04*np.clip((abs(vy)-.92)/.08,0.,1.)**2)
                vy=ey/(1-.035*np.clip((abs(vx)-.91)/.09,0.,1.)**2)
            u=u.copy();v=v.copy();u[edge]=vx;v[edge]=vy
        col=(u+1)*19.5;row=(v+1)*78.5
        ix=np.clip(np.floor(col).astype(int),0,38);iy=np.clip(np.floor(row).astype(int),0,156)
        side=(row-iy>col-ix).astype(int)
        good=(abs(u)<=1)&(abs(v)<=1)
        return iy,ix,side,good

    def surface(self,xy):
        y,x,side,inside=self.address(xy);base=self.tri[y,x,side,0]
        slope=self.slope[y,x,side]
        z=base[:,2]+np.sum((xy-base[:,:2])*slope,axis=1)
        return z,slope,inside,y,x

    def exchange(self,F,ids,y,x,radius):
        water=4.18*F.ml[ids];solid=self.capacity[y,x]
        conduct=H*165.*pi*radius**2
        heat=(F.C[ids]-self.C[y,x])*conduct/(1+conduct*(1/water+1/solid))
        F.C[ids]-=heat/water;np.add.at(self.C,(y,x),heat/solid)
        self.C+=(ROOM-self.C)*(-np.expm1(-H/240.))

    def step(self,L,F,air,before):
        over=np.zeros(len(air),bool)
        near=np.flatnonzero((F.ml[air]>0)&(abs(F.pos[air,0]-MAT[0])<.126)&(abs(F.pos[air,1]-MAT[1])<.156))
        if len(near):
            at=air[near];surface,_,inside,_,_=self.surface(F.pos[at,:2]);over[near]=inside
            landing=inside&(F.pos[at,2]<=surface)&(before[near,2]>=surface-.002)&(F.vel[at,2]<=0)
            hits=at[landing]
            if len(hits):
                impact=before[near[landing]]
                delta=F.pos[hits]-impact
                frac=np.clip((impact[:,2]-surface[landing])/np.maximum(1e-12,-delta[:,2]),0,1)
                F.pos[hits]=impact+delta*frac[:,None]
                F.pos[hits,2]=self.surface(F.pos[hits,:2])[0]
                self.wet=True;F.on_mat[hits]=True
                for i,f in zip(hits,frac):
                    F.events.append(('mat_impact',int(F.serial[i]),F.pos[i].tolist(),F.ml[i],abs(F.vel[i,2])*F.ml[i]*.001,float(f)))
                F.vel[hits,:2]*=.24;F.vel[hits,2]=0.
        retained=np.flatnonzero(F.on_mat&(F.ml>0))
        if not len(retained):return over
        if self.rest is not None:
            old,serial,ml,y,x,radius=self.rest
            if np.array_equal(retained,old) and np.array_equal(F.serial[old],serial) and np.array_equal(F.ml[old],ml):
                self.exchange(F,old,y,x,radius)
                return over
        self.rest=None
        surface,slope,_,_,_=self.surface(F.pos[retained,:2])
        mass=F.ml[retained]*.001
        footprint=(3*F.ml[retained]*1e-6/(2*pi))**(1/3)
        # Advancing/receding contact-angle hysteresis pins small drops in a trough.
        drive=-9.81*slope/(1+(slope*slope).sum(1)[:,None])
        accel=np.linalg.norm(drive,axis=1)
        pin=.072*(2*footprint)*.26/mass
        move=drive*np.maximum(0.,1.-pin/np.maximum(accel,1e-12))[:,None]
        stopped=np.linalg.norm(F.vel[retained,:2],axis=1)+H*accel<=H*pin
        F.vel[retained,:2]=F.vel[retained,:2]*np.exp(-H/.035)+move*.035*(-np.expm1(-H/.035))
        F.vel[retained[stopped],:2]=0.
        F.pos[retained,:2]+=H*F.vel[retained,:2]
        z,_,valid,y,x=self.surface(F.pos[retained,:2])
        F.pos[retained,2]=z
        for i in retained[~valid]:
            F.on_mat[i]=False;L.spill+=F.ml[i];F.soil_waste+=F.solute[i]
            F.events.append(('mat_runoff',int(F.serial[i]),F.pos[i].tolist(),F.ml[i]))
            F.ml[i]=0.
        keep=retained[valid];y,x=y[valid],x[valid]
        self.exchange(F,keep,y,x,footprint[valid])
        if len(keep)>1:
            from scipy.spatial import cKDTree
            radii=footprint[valid]
            for a,b in sorted(cKDTree(F.pos[keep]).query_pairs(2*radii.max())):
                i,j=keep[a],keep[b]
                if min(F.ml[i],F.ml[j])<=0 or np.linalg.norm(F.pos[i]-F.pos[j])>radii[a]+radii[b]:continue
                ml=F.ml[i]+F.ml[j];fraction=F.ml[j]/ml
                F.pos[i]+=fraction*(F.pos[j]-F.pos[i]);F.vel[i]+=fraction*(F.vel[j]-F.vel[i])
                F.C[i]+=fraction*(F.C[j]-F.C[i]);F.solute[i]+=F.solute[j]
                F.events.append(('mat_merge',int(F.serial[i]),int(F.serial[j]),F.ml[i],F.ml[j]))
                F.ml[i]=ml;F.ml[j]=0.;F.on_mat[j]=False
        if len(keep) and np.all(F.ml[keep]>0) and not np.any(F.vel[keep,:2]):
            self.rest=(keep.copy(),F.serial[keep].copy(),F.ml[keep].copy(),y.copy(),x.copy(),footprint[valid].copy())
        return over
