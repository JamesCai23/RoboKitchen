"""Surface of connected water packets leaving an actual board edge."""
import numpy as np
from pxr import UsdGeom, UsdShade, Vt

SIDES=12
ANGLE=2*np.pi*np.arange(SIDES)/SIDES
AREA=.5*SIDES*np.sin(2*np.pi/SIDES)

def define(stage,material):
    mesh=UsdGeom.Mesh.Define(stage,'/World/Runoff')
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateVisibilityAttr('invisible')
    mesh.CreatePointsAttr([]);mesh.CreateFaceVertexIndicesAttr([]);mesh.CreateFaceVertexCountsAttr([])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

def surface(packets):
    centres=packets[:,:3]
    boundaries=np.vstack((1.5*centres[0]-.5*centres[1],
                          .5*(centres[:-1]+centres[1:]),
                          1.5*centres[-1]-.5*centres[-2]))
    left=np.linalg.norm(centres-boundaries[:-1],axis=1)
    right=np.linalg.norm(boundaries[1:]-centres,axis=1)
    length=left+right
    volume=packets[:,6]*1.e-6
    reference=np.sqrt(volume/(AREA*length))
    rim=.88*np.r_[reference[0],np.minimum(reference[:-1],reference[1:]),reference[-1]]
    # In each control volume, two frusta share a middle ring. Solve its radius
    # from the measured liquid volume and the lengths on either side.
    linear=left*rim[:-1]+right*rim[1:]
    constant=left*rim[:-1]**2+right*rim[1:]**2-3*volume/AREA
    middle=(-linear+np.sqrt(linear**2-4*length*constant))/(2*length)
    n=2*len(centres)+1
    axis=np.empty((n,3));radius=np.empty(n)
    axis[::2]=boundaries;axis[1::2]=centres
    radius[::2]=rim;radius[1::2]=middle
    tangent=np.gradient(axis,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-12)
    guide=np.tile([0.,1.,0.],(n,1));guide[np.abs(tangent[:,1])>.9]=[1.,0.,0.]
    a=np.cross(tangent,guide);a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=np.cross(tangent,a)
    contour=a[:,None,:]*np.cos(ANGLE)[None,:,None]+b[:,None,:]*np.sin(ANGLE)[None,:,None]
    return (axis[:,None,:]+radius[:,None,None]*contour).reshape(-1,3)

class Runoff:
    def __init__(self,stage):
        self.mesh=UsdGeom.Mesh.Get(stage,'/World/Runoff')
        self.shape=();self.visible=False
    def sync(self,flights,dt):
        used=np.zeros(len(flights),dtype=bool);splines=[]
        # Separate splashes and isolated low-flux drops retain their own free surfaces.
        for emitter in np.unique(flights[:,9]):
            if emitter<0:continue
            idx=np.flatnonzero((flights[:,9]==emitter)&(flights[:,6]/dt>=3.))
            if len(idx)<2:continue
            diff=np.diff(flights[idx,:3],axis=0);distance=np.linalg.norm(diff,axis=1)
            speeds=np.linalg.norm(flights[idx,3:6],axis=1)
            separated=(np.diff(flights[idx,10])>1.25*dt)|(distance<.0002)|(distance>dt*(speeds[:-1]+speeds[1:])*.5+.007)
            if len(diff)>1:
                turning=np.sum(diff[:-1]*diff[1:],axis=1)<.7*distance[:-1]*distance[1:]
                separated[1:]|=turning
            for group in np.split(idx,np.flatnonzero(separated)+1):
                if len(group)<2:continue
                used[group]=True;splines.append(surface(flights[group]))
        if not splines:
            if self.visible:self.mesh.GetVisibilityAttr().Set('invisible')
            self.visible=False
            return used
        shape=tuple(len(points)//SIDES for points in splines)
        if shape!=self.shape:
            indices=[];counts=[];offset=0
            for rings in shape:
                grid=np.arange(rings*SIDES,dtype=np.int32).reshape(rings,SIDES)+offset
                right=np.roll(grid,-1,axis=1)
                quads=np.stack([grid[:-1],right[:-1],right[1:],grid[1:]],axis=-1)
                indices.extend((quads.ravel(),grid[0,::-1],grid[-1]))
                counts.extend((np.full((rings-1)*SIDES,4,np.int32),np.array([SIDES,SIDES],np.int32)))
                offset+=rings*SIDES
            self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(counts)))
            self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(indices)))
            self.shape=shape
        points=np.ascontiguousarray(np.concatenate(splines),np.float32)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        if not self.visible:self.mesh.GetVisibilityAttr().Set('inherited')
        self.visible=True
        return used
