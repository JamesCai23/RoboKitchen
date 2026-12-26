"""Clear water at a measured fill volume, in vessel-local coordinates.

Sampled bottom sections are in metres from each room's real cookware mesh.
The shallow-slope equilibrium surface includes a millimetre-scale contact rise.
Waves are bounded render detail coupled to temperature, heat input and gravity.
No displacement, power, spill, or thermal state is fed back from this surface.
"""
from __future__ import annotations

import math
import numpy as np

VERSION='water-rim-2'
# Each row gives (inside radius, elevation above the bottom of the vessel).
SECTIONS={'Saute':((.109,.007),(.114,.011),(.117,.018),(.117,.058)),
          'Casserole':((.093,.007),(.098,.011),(.101,.018),(.101,.108)),
          'Crepe':((.090,.006),(.097,.012),(.124,.040),(.127,.047)),
          'Saucier':((.081,.006),(.088,.012),(.109,.104)),
          'AlloyPan':((.096,.006),(.096,.046))}
# Polar tessellation concentrated near the waterline. A central fan closes
# the free surface only. The native metal remains visible through the film.
N=96
A=np.arange(N)*math.tau/N
S=np.sin(A)
C=np.cos(A)
RAD=np.r_[np.linspace(1./28,.88,26),np.linspace(.90,.97,8),.978,.985,.990,.994,.997,1.]
U=RAD[:,None]
I=1+np.arange(N*(len(RAD)-1)).reshape(-1,N)
J=np.roll(I,-1,axis=1)
FACES=np.concatenate([
    np.stack((np.zeros(N,dtype=int),I[0],J[0]),axis=-1),
    np.stack((I.ravel(),I.ravel()+N,J.ravel()+N),axis=1),
    np.stack((I.ravel(),J.ravel()+N,J.ravel()),axis=1)])


def floor_height(name,r):
    # Repeated radius at a vertical wall means the *lowest* metal height.
    dims=np.asarray(SECTIONS[name])
    radius,ix=np.unique(dims[:,0],return_index=True)
    return np.interp(r,radius,dims[ix,1])


def surface(name,water_g,normal,temp_C,watts,seconds):
    """Return local vertices, smooth normals and an integrated volume in mL.

    Unit density agrees with the room's liquid inventory. World up expressed
    in this body gives the gravity plane. No liquid at an unsupported tilt.
    """
    if water_g<.05 or normal[2]<.96:
        return None
    radii,zs=np.asarray(SECTIONS[name]).T
    floor=zs[0]
    slope=-(normal[0]*C+normal[1]*S)/normal[2]
    rise=min(.00125,.00035+water_g*7.e-6)
    amp=min(.000145,.000026+max(0.,temp_C-23.)*1.05e-6+max(0.,watts)*4.e-8)
    x,y=U*C,U*S
    # Two small capillary modes fall to zero at the pinned meniscus.
    wave=amp*(1.-U**4)*(np.sin(17.*x+11.*y-seconds*4.3)+.68*np.sin(23.*y-9.*x+seconds*3.2)
            +.42*np.sin(29.*x-14.*y+2.1*seconds))
    center_wave=amp*(math.sin(-4.3*seconds)+.68*math.sin(3.2*seconds)+.42*math.sin(2.1*seconds))
    goal=water_g*1.e-6
    h=goal/(math.pi*radii[0]**2)
    # Volume is the piecewise linear integral of depth above the sampled
    # floor, using projected triangle areas. Correct to 0.002 mL at reset.
    for _ in range(36):
        edge=np.interp(floor+h+rise+radii[0]*slope,zs,radii)
        for __ in range(3):
            edge=np.interp(floor+h+rise+edge*slope,zs,radii)
        radial=U*edge
        bottom=floor_height(name,radial)
        top=floor+h+radial*slope+rise*np.exp((radial-edge)/.00243)+wave
        depth=np.maximum(0.,top-bottom)
        depths=np.r_[max(0.,h+center_wave),depth.ravel()]
        radius_sum=edge*np.roll(edge,-1)
        # Triangle order follows FACES. Scalar projected area uses the
        # constant angular increment and the radii of adjacent rings.
        dr=np.diff(RAD)
        areas=.5*math.sin(math.tau/N)*np.r_[RAD[0]**2*radius_sum,
            ((dr*RAD[1:])[:,None]*radius_sum).ravel(),((dr*RAD[:-1])[:,None]*radius_sum).ravel()]
        volume=float((depths[FACES].sum(axis=1)*areas).sum()/3.)
        if abs(goal-volume)<2.e-9:
            break
        h+=(goal-volume)/areas.sum()
    # Only interval interiors belong to the water mesh, never a second
    # opaque bottom. Zero-depth faces are clipped to the metal contact.
    grid=np.stack([radial*C,radial*S,bottom+depth],axis=2)
    vertices=np.vstack(([0.,0.,floor+depths[0]],grid.reshape(-1,3)))
    du=np.gradient(grid,axis=0)
    da=np.roll(grid,-1,axis=1)-np.roll(grid,1,axis=1)
    normals=np.cross(du,da).reshape(-1,3)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-12)
    normals=np.vstack((normal,normals))
    return vertices,normals,volume*1.e6


class Water:
    def __init__(self,stage,names,amounts):
        from pxr import Gf,Sdf,UsdGeom as G,UsdShade as S
        material=S.Material.Define(stage,'/World/WaterInterface')
        sh=S.Shader.Define(stage,material.GetPath().AppendChild('Wet'))
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.060,.068,.070))
        for key,value in dict(roughness=.047,metallic=0.,ior=1.333,opacity=.155,clearcoat=.86,clearcoatRoughness=.033).items():
            sh.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
        material.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        self.wet={}
        self.hidden={}
        self.full={}
        for n in names:
            parent='/World/'+n
            path=parent+('/water' if n=='AlloyPan' else '/Liquid')
            if stage.GetPrimAtPath(path):
                self.hidden[n]=G.Imageable(stage.GetPrimAtPath(path))
                self.hidden[n].MakeInvisible()
            mesh=G.Mesh.Define(stage,parent+'/ClearWater')
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(False)
            # Maintain a valid topology even before the first camera sample.
            pts,ns,_=surface(n,amounts[n],(0.,0.,1.),22.,0.,0.)
            mesh.CreatePointsAttr(pts.tolist())
            mesh.CreateExtentAttr([tuple(pts.min(axis=0)),tuple(pts.max(axis=0))])
            mesh.CreateFaceVertexCountsAttr([3]*len(FACES))
            mesh.CreateFaceVertexIndicesAttr(FACES.ravel().tolist())
            mesh.CreateNormalsAttr(ns.tolist())
            mesh.SetNormalsInterpolation('vertex')
            mesh.CreateDisplayColorAttr([Gf.Vec3f(.060,.068,.070)])
            mesh.CreateDisplayOpacityAttr([.155])
            S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            self.wet[n]=mesh
            self.full[n]=True

    def publish(self,t):
        from pxr import Vt
        row=t.last
        for n,obj in self.wet.items():
            if n in self.hidden:
                # RoomDevices.publish caches its native visibility. Continue
                # computing the native cylinder height; suppress only its draw.
                self.hidden[n].MakeInvisible()
            if n in row['hob']:
                measure=row['hob'][n]
                ml,power=measure['water_g'],measure['received_W']
            else:
                ml,power=row['incompatible_water_g'],0.
            data=surface(n,ml,row['rot'][n][2],row['temperature_C'][n],power,row['time_s'])
            if data is None:
                obj.MakeInvisible()
                continue
            pts,normals,_=data
            wet=pts[:,2]-floor_height(n,np.hypot(pts[:,0],pts[:,1]))>1.e-6
            keep=np.any(wet[FACES],axis=1)
            if not keep.all() or not self.full[n]:
                faces=FACES[keep]
                obj.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,dtype=np.int32)))
                obj.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(),np.int32)))
                self.full[n]=bool(keep.all())
            obj.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts,np.float32)))
            obj.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals,np.float32)))
            obj.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([pts.min(axis=0),pts.max(axis=0)],np.float32)))
            obj.MakeVisible()
