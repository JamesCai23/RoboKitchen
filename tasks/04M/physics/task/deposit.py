"""Vertical contact with the actual pulp and raised inclusions of a wet deposit."""
import numpy as np
from pxr import UsdGeom

class Relief:
    def __init__(self,stage,path,pitch=.00010):
        self.pitch=pitch
        triangles=[]
        for prim in stage.GetPrimAtPath(path).GetChildren():
            if not prim.IsA(UsdGeom.Mesh):continue
            geo=UsdGeom.Mesh(prim)
            v=np.array(geo.GetPointsAttr().Get(),float)
            f=np.asarray(geo.GetFaceVertexIndicesAttr().Get()).reshape(-1,4)
            triangles.extend([v[f[:,[0,1,2]]],v[f[:,[0,2,3]]]])
        self.local_triangles=np.vstack(triangles)
        a,b,c=self.local_triangles.transpose(1,0,2)
        volumes=np.einsum('ij,ij->i',a,np.cross(b,c))
        if abs(volumes.sum())<1.e-15:raise ValueError('Deposit has no material volume')
        self.center=np.sum((a+b+c)*volumes[:,None],axis=0)/(4*volumes.sum())
        self.radius=float(np.linalg.norm(self.local_triangles,axis=2).max())
        self.rotation=None
        self.orient(np.eye(3))
    def orient(self,rotation):
        if np.array_equal(self.rotation,rotation):
            return
        self.rotation=np.array(rotation,copy=True)
        tri=self.local_triangles@rotation.T
        pitch=self.pitch
        # Quantize only the contact quadrature, never the rendered vertices.
        bound=tri[:,:,:2].reshape(-1,2)/pitch
        self.lo=np.floor(bound.min(0)).astype(int)
        self.hi=np.ceil(bound.max(0)).astype(int)+1
        top=np.full(tuple(self.hi-self.lo),-np.inf)
        low=-top
        a,b,c=tri.transpose(1,0,2)
        b=b-a;c=c-a
        den=b[:,0]*c[:,1]-c[:,0]*b[:,1]
        good=np.flatnonzero(abs(den)>1e-16)
        org=np.ceil(tri[good,:,:2].min(1)/pitch).astype(int)
        span=np.floor(tri[good,:,:2].max(1)/pitch).astype(int)+1-org
        # Compute barycentric heights on each triangle's own narrow bounding box.
        n=span.prod(axis=1)
        j=np.repeat(np.arange(len(n)),n)
        i=good[j]
        count=np.arange(len(i))-np.repeat(n.cumsum()-n,n)
        x=org[j,0]+count//span[j,1]
        y=org[j,1]+count%span[j,1]
        dx=x*pitch-a[i,0];dy=y*pitch-a[i,1]
        u=(dx*c[i,1]-dy*c[i,0])/den[i]
        v=(dy*b[i,0]-dx*b[i,1])/den[i]
        valid=(u>=0)&(v>=0)&(u+v<=1)
        z=a[i,2]+u*b[i,2]+v*c[i,2]
        where=(x[valid]-self.lo[0],y[valid]-self.lo[1])
        np.maximum.at(top,where,z[valid]);np.minimum.at(low,where,z[valid])
        self.top=top;self.low=low
        self.base=float(np.min(low))
        assert np.isfinite(self.base)
        self.first=(np.array(np.unravel_index(low.argmin(),low.shape))+self.lo)*pitch
    def seat(self,other,xy):
        """Lowest vertical offset for self over other at self.xy minus other.xy."""
        return self.touch(other,xy)[0]
    def touch(self,other,xy):
        delta=np.rint(xy/self.pitch).astype(int)
        begin=np.maximum(self.lo+delta,other.lo)
        end=np.minimum(self.hi+delta,other.hi)
        if (end<=begin).any():return -np.inf,None
        def subset(z,start):
            a,b=begin-start
            c,d=end-start
            return z[a:c,b:d]
        cap=subset(other.top,other.lo)
        gap=cap-subset(self.low,self.lo+delta)
        index=np.unravel_index(gap.argmax(),gap.shape)
        x,y=(begin+np.asarray(index))*self.pitch
        return float(gap[index]),np.array([x,y,cap[index]])
    def advance_gap(self,other,dx):
        """Minimum y separation from other when pushing small parcels towards -y."""
        shift=round(dx/self.pitch)
        lo=max(self.lo[0]+shift,other.lo[0])
        hi=min(self.hi[0]+shift,other.hi[0])
        if hi<=lo:return 0.
        i=lo-shift-self.lo[0]
        j=lo-other.lo[0]
        a=np.isfinite(self.top[i:i+hi-lo])
        b=np.isfinite(other.top[j:j+hi-lo])
        valid=a.any(1)&b.any(1)
        if not valid.any():return 0.
        bottom=self.lo[1]+a[valid].argmax(1)
        top=other.hi[1]-1-b[valid,::-1].argmax(1)
        return max(0.,float((top-bottom+1).max())*self.pitch)
