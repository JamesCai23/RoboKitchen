"""Thin emulsion on the flat of the ceramic. Integrate the actual meniscus
triangles so the visible field has the volume in the plate-only counter."""
from pathlib import Path
import numpy as np
from scoop import volume
from dressing import PLATES
from lens import names,B

theta=np.arange(144)*np.pi/72
unit=np.stack((np.cos(theta),np.sin(theta)),1)
radial=np.linspace(0,1,25)
rings=np.arange(len(unit)*len(radial)).reshape(len(radial),len(unit))
a=rings[:-1].ravel()
b=rings[1:].ravel()
c=np.roll(rings[1:],-1,axis=1).ravel()
d=np.roll(rings[:-1],-1,axis=1).ravel()
faces=np.vstack([np.stack((a,b,c),1),np.stack((a[len(unit):],c[len(unit):],d[len(unit):]),1)]).astype('i')

def section(xy,depth):
    u,v,w=xy[faces].transpose(1,0,2)
    area=.5*((v[:,0]-u[:,0])*(w[:,1]-u[:,1])-(v[:,1]-u[:,1])*(w[:,0]-u[:,0]))
    return area@depth[faces].mean(1)

def meniscus(mix,landing,h):
    V=volume(mix)
    total=sum(mix.values())
    oil=(mix['oil']+.81*mix['salted_butter'])/total
    # A mobile, low contact angle glaze on clean porcelain, plus pinning
    # around individual runnels. Never extend beyond the inner flat.
    R=.737*float(B[names[PLATES[h]]]['box'][1][0])
    centre=landing*min(1.,(R-.002)/max(.00001,np.linalg.norm(landing)))
    dot=unit@centre
    reach=np.sqrt(dot**2+R**2-centre@centre)-dot
    phase=np.arctan2(centre[1],centre[0])
    angle=theta-phase
    pin=1+.105*np.sin(3*angle+.6)+.065*np.sin(5*angle)+.054*np.cos(8*angle+phase)+.024*np.cos(19*angle)
    width=np.sqrt(V/(np.pi*(.00032-.00015*oil)))
    extent=np.minimum(reach,pin*width)
    xy=(centre+radial[:,None,None]*extent[None,:,None]*unit).reshape(-1,2)
    u=radial[:,None]
    taper=(1-.93*u**16)*(1.+.08*np.exp(-((u-.88)/.065)**2))
    shape=(taper*(1.+.036*u*np.sin(17*angle+u*6)+.047*u*np.cos(7*angle-u*9))).ravel()
    depth=shape*(V/section(xy,shape))
    points=np.column_stack([xy,.005+depth])
    stain=(mix['soy_sauce']+.38*mix['chuck_steak'])/total
    return points,depth,np.array([depth.max(),stain,oil])

class Finish:
    def __init__(self,stage,station):
        from pxr import UsdGeom,UsdShade,Vt,Sdf
        self.rows=[]
        self.prev=[0.,0.]
        material=UsdShade.Material.Define(stage,station+'/Looks/ServingJus')
        shader=UsdShade.Shader.Define(stage,station+'/Looks/ServingJus/Emulsion')
        shader.SetSourceAsset(Sdf.AssetPath(str(Path(__file__).with_name('ServingJus.mdl'))),'mdl')
        shader.SetSourceAssetSubIdentifier('ServingJus','mdl')
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.CreateOutput('out',Sdf.ValueTypeNames.Token))
        for p in PLATES:
            mesh=UsdGeom.Mesh.Define(stage,station+'/'+names[p]+'/Runoff')
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,'i')))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(True)
            points=mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((rings.size,3),'f')))
            visible=mesh.CreateVisibilityAttr('invisible')
            api=UsdGeom.PrimvarsAPI(mesh)
            film=api.CreatePrimvar('liquidOptics',Sdf.ValueTypeNames.Float3,'constant')
            depth=api.CreatePrimvar('meniscusDepth',Sdf.ValueTypeNames.FloatArray,'vertex')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            self.rows.append((points,visible,film,depth))

    def update(self,w):
        from pxr import Gf,Vt
        for h,p in enumerate(PLATES):
            mix=w.dressing.pinned[p]
            amount=sum(mix.values())
            if self.prev[h]==amount:continue
            self.prev[h]=amount
            points,visibility,film,depth=self.rows[h]
            if amount<=0:
                visibility.Set('invisible')
                continue
            v,d,params=meniscus(mix,w.dressing.pool_xy[h],h)
            points.Set(Vt.Vec3fArray.FromNumpy(v.astype('f')))
            film.Set(Gf.Vec3f(*params.tolist()))
            depth.Set(Vt.FloatArray.FromNumpy((d/d.max()).astype('f')))
            visibility.Set('inherited')
