"""Serving spoon and dose cups. SI. Positive pitch lowers the +x edge."""
import numpy as np

# A round-backed serving spoon with a flattened pouring/scraping lip.
# Each ring runs up the bowl from the basin to the rim. For x>0
# the floor is parabolic and the straight edge extends 27 mm either way.
A=.036
B=.0355
H=.014
W=.027
CUP_R=.025
CUP_H=.026
def rings(spoon):
    theta=np.linspace(0,2*np.pi,96,endpoint=False)
    u=np.linspace(.0001,1,23)[:,None]
    if spoon:
        x=A*np.clip(np.cos(theta)*1.36,-1.36,1.)
        x=np.where(x<0,A*np.cos(theta),x)
        y=B*np.sin(theta)
        # Ease the transition from the straight scraper to the side.
        y*=1.+.24*np.maximum(0,np.cos(theta))**2
        return np.stack([u*x,u*y,H*u*u+0*x],axis=-1)
    return np.stack([u*CUP_R*np.cos(theta),u*CUP_R*np.sin(theta),
                     CUP_H*u**18+0*theta],axis=-1)

SHELL=rings(True)
CUP=rings(False)
EDGE=SHELL[-1]
OUTER=SHELL*[1.004,1.004,1.]-[0.,0.,.00036]

def quadrature(shell):
    # Oriented area vector and centre of each triangle on the displayed rings.
    a=shell[:-1];b=shell[1:];c=np.roll(b,-1,axis=1);d=np.roll(a,-1,axis=1)
    def tris(a,b,c):
        return (a+b+c).reshape(-1,3)/3.,np.cross(b-a,c-a).reshape(-1,3)*.5
    return tuple(np.vstack(pair) for pair in zip(tris(a,b,c),tris(a,c,d)))

OUTER_XYZ,OUTER_DA=quadrature(OUTER)
W=float(EDGE[EDGE[:,0]>=A-1e-7,1].max())
def contact_offset(deg):
    a=np.radians(deg)
    return -np.min(SHELL[...,2]*np.cos(a)-SHELL[...,0]*np.sin(a))

def lip(rot,spoon):
    rim=EDGE if spoon else CUP[-1]
    h=rim@rot[2]
    return rim[h<=h.min()+.000012].mean(axis=0)

def make_bowl(stage,path,mat,spoon):
    from geometry import mesh
    shell=SHELL if spoon else CUP
    outside=shell[::-1]*([1.004,1.004,1.] if spoon else [1.022,1.022,1.])
    outside[:,:,2]-=.00036 if spoon else .00048
    if spoon:outside=OUTER[::-1]
    xyz=np.concatenate([shell,outside],axis=0)
    q=np.arange(xyz.shape[0]*xyz.shape[1]).reshape(xyz.shape[:2])
    r=np.roll(q,-1,axis=1)
    faces=np.stack([q[:-1],q[1:],r[1:],r[:-1]],axis=-1)
    return mesh(stage,path,xyz.reshape(-1,3),faces.reshape(-1,4),mat)

# Integrate the actual bowl by horizontal slices. Parcel positions in
# the vessel are also used for the meniscus, including during rotation.
class Fill:
    def __init__(self,spoon):
        self.shell=SHELL if spoon else CUP
        self.sp=spoon
        self.drawn={}
        self.last_level=None
        if spoon:
            q,da=quadrature(self.shell)
            self.xy=q[:,:2];self.bot=q[:,2];self.area=da[:,2];self.zmax=H
            self.capacity=(H-self.bot)@self.area
            return
        r=self.shell[-1,:,:2]
        from scipy.spatial import ConvexHull
        hull=ConvexHull(r)
        # Midpoint quadrature of depth over the planform.
        self.zmax=H if spoon else CUP_H
        x,y=np.mgrid[-1:1:61j,-1:1:55j]
        xy=np.c_[x.ravel()*(A if spoon else CUP_R),y.ravel()*(B if spoon else CUP_R)]
        eq=hull.equations
        d=np.max((xy@eq[:,:2].T)/(-eq[:,2]),axis=1)
        self.xy=xy[d<=1]
        self.bot=self.zmax*d[d<=1]**(2 if spoon else 18)
        self.area=hull.volume/len(self.xy)
        self.capacity=(self.zmax-self.bot).sum()*self.area
    def allowance(self,rot):
        if rot[2,2]<.001:return 0.
        z=((self.shell[-1]@rot[2]).min()-self.xy@rot[2,:2])/rot[2,2]
        return np.sum(np.clip(z-self.bot,0,self.zmax-self.bot)*self.area)
    def level(self,rot,volume):
        # Gravity plane cut by the curved vessel. At supercritical tilt
        # the residual draining film occupies a wedge along the low wall.
        key=(rot[2].tobytes(),volume)
        if self.last_level is not None and self.last_level[0]==key:
            return self.last_level[1]
        normal=rot[2].copy()
        normal[2]=max(.075,normal[2])
        z0=self.xy@normal[:2]
        lo=(z0+self.bot*normal[2]).min()
        hi=(self.shell[-1]@normal).min() if self.sp else z0.max()+self.zmax*normal[2]
        for _ in range(17):
            mid=.5*(hi+lo)
            v=np.sum(np.clip((mid-z0)/normal[2]-self.bot,0,self.zmax-self.bot)*self.area)
            if v>volume:hi=mid
            else:lo=mid
        self.last_level=(key,hi)
        return hi
    def surface(self,rot,volume):
        normal=rot[2].copy()
        normal[2]=max(.075,normal[2])
        hi=self.level(rot,volume)
        xyz=self.shell.copy()
        xyz[...,2]=np.clip((hi-xyz[...,:2]@normal[:2])/normal[2],xyz[...,2],self.zmax)
        return xyz
    def build(self,stage,path,mat):
        from geometry import mesh
        q=np.arange(np.prod(self.shell.shape[:2])).reshape(self.shell.shape[:2])
        r=np.roll(q,-1,axis=1)
        faces=np.stack([q[:-1],q[1:],r[1:],r[:-1]],axis=-1)
        return mesh(stage,path,self.shell.reshape(-1,3),faces.reshape(-1,4),mat)
    def draw(self,g,rot,volume):
        from geometry import arr
        key=None if volume<1e-10 else (rot[2].tobytes(),volume)
        previous=self.drawn.get(g,False)
        if previous==key:return
        self.drawn[g]=key
        if key is None:g.MakeInvisible();return
        if not previous:g.MakeVisible()
        xyz=self.surface(rot,volume)
        # Dry cells are buried just inside the metal.
        xyz[...,2]-=.00012*(xyz[...,2]<=self.shell[...,2]+.00001)
        g.GetPointsAttr().Set(arr(xyz.reshape(-1,3)))

BOWL=Fill(True)
DOSE_CUP=Fill(False)
