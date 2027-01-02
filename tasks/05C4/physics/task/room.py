"""Extract fixed room geometry from the host USD for the shared camera."""
import numpy as np
from pxr import UsdGeom,UsdPhysics,Gf
from mount import ST
def mesh(p):
 if p.IsA(UsdGeom.Mesh):
  m=UsdGeom.Mesh(p);a=np.array(m.GetPointsAttr().Get())
  c=np.array(m.GetFaceVertexCountsAttr().Get());b=np.array(m.GetFaceVertexIndicesAttr().Get())
  i=np.r_[0,c.cumsum()[:-1]]
  f=np.vstack([b[i[c>j,None]+[0,j-1,j]] for j in range(2,int(c.max()))])
 elif p.IsA(UsdGeom.Cube):
  r=UsdGeom.Cube(p).GetSizeAttr().Get()/2
  a=np.array([[x,y,z]for z in (-r,r)for y in (-r,r)for x in (-r,r)])
  f=np.array([[0,3,1],[0,2,3],[4,5,7],[4,7,6],[0,1,5],[0,5,4],[2,6,7],[2,7,3],[1,3,7],[1,7,5],[0,4,6],[0,6,2]])
 elif p.IsA(UsdGeom.Cylinder):
  m=UsdGeom.Cylinder(p);r=m.GetRadiusAttr().Get();h=m.GetHeightAttr().Get()/2
  t=np.arange(32)*np.pi/16
  a=np.array([[r*np.cos(i),r*np.sin(i),z]for z in (-h,h) for i in t]+[[0,0,-h],[0,0,h]])
  a=np.roll(a,'XYZ'.index(m.GetAxisAttr().Get())-2,axis=1)
  f=np.array([tri for i in range(32)for j in [(i+1)%32]for tri in [[i,j,j+32],[i,j+32,i+32],[i,64,j],[i+32,j+32,65]]])
 else:return None,None
 return a,f.astype('i')
def extract(stage):
 transform=UsdGeom.XformCache();s=transform.GetLocalToWorldTransform(stage.GetPrimAtPath(ST)).GetInverse()
 cache=UsdGeom.BBoxCache(0,['default','render'])
 shades={}
 for p in stage.Traverse():
  if str(p.GetPath()).startswith(ST+'/') or not p.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
  b=cache.ComputeWorldBound(p).ComputeAlignedRange()
  x,y,z=b.GetMin();X,Y,Z=b.GetMax()
  if X<-.98 or x>.78 or Y<-3.05 or y>.28 or Z<-.1 or z>1.32:continue
  body=p
  while body and not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
  if body and body.HasAPI(UsdPhysics.RigidBodyAPI) and not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get():continue
  points,faces=mesh(p)
  if points is None:continue
  mat=p.GetRelationship('material:binding').GetTargets()
  key=str(mat[0]) if mat else ''
  if key not in shades:
   clr=(.38,.35,.31)
   if key:
    shader=stage.GetPrimAtPath(key+'/surface')
    if shader:
     color=shader.GetAttribute('inputs:diffuseColor').Get()
     if color is not None:clr=color
   shades[key]=np.maximum(np.asarray(clr),0)**(1/2.2)
  M=np.array(transform.GetLocalToWorldTransform(p)*s)
  points=points@M[:3,:3]+M[3,:3]
  yield str(p.GetPath()),np.column_stack([points,np.broadcast_to(shades[key],points.shape)]).astype('f'),faces
