"""Renderer geometry sampled from the live parcel and soil fields."""
from pathlib import Path
import math
import numpy as np
from pxr import Gf,UsdGeom as U,UsdShade as Sh,Vt,Sdf
from .spec import *

def stain_surface(i,pattern,fraction):
    from .cavity import Z,R
    _,mass,theta,height,angle_offsets,height_offsets=pattern
    span=np.maximum(fraction,0.)**.25
    angle=theta[i,:,None]+angle_offsets[i]*span[:,None]
    z=height[i,:,None]+height_offsets[i]*span[:,None]
    perimeter=np.interp(z,Z,R)-.000035
    x0=angle_offsets[i]*np.interp(height[i],Z,R)[:,None]
    y0=height_offsets[i]
    area=.5*abs(np.sum(x0*np.roll(y0,-1,axis=1)-y0*np.roll(x0,-1,axis=1),axis=1))
    thickness=3.*mass[i]*1.e-3/(1250.*area)
    thickness*=span**2
    centre=np.interp(height[i],Z,R)-.000035-thickness
    tips=np.column_stack((centre*np.cos(theta[i]),centre*np.sin(theta[i]),height[i]))
    border=np.stack((perimeter*np.cos(angle),perimeter*np.sin(angle),z),axis=-1)
    # The wetted tracer recedes faster through its thickness than across the
    # wall. Footprint area times height equals the remaining mass fraction.
    # Integrate transmission along the actual depth of this surface deposit.
    midz=height[i,:,None]+.5*height_offsets[i]*span[:,None]
    mida=theta[i,:,None]+.5*angle_offsets[i]*span[:,None]
    midr=np.interp(midz,Z,R)-.000035-.5*thickness[:,None]
    middle=np.stack((midr*np.cos(mida),midr*np.sin(mida),midz),axis=-1)
    points=np.concatenate((tips[:,None,:],middle,border),axis=1).reshape(-1,3).astype('f')
    depth=thickness[:,None]*np.r_[1.,np.full(24,.5),np.zeros(24)]
    opacity=-np.expm1(-5200.*depth)
    return points,opacity.ravel().astype('f')

def optical(s,name,color,ior,rough):
    from .scene import material
    m=material(s,name,color,rough,0.,.21 if ior>1.4 else .32)
    sh=Sh.Shader.Define(s,m.GetPath().AppendChild('Optical'))
    sh.SetSourceAsset(Sdf.AssetPath(str(Path(__file__).with_name('washed_glass.mdl').absolute())),'mdl');sh.SetSourceAssetSubIdentifier('washed_glass','mdl')
    sh.CreateInput('transmittance',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput('index',Sdf.ValueTypeNames.Float).Set(ior)
    sh.CreateInput('surface_roughness',Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput('mdl').ConnectToSource(sh.ConnectableAPI(),'out')
    return m

def install(s):
    from .scene import bind,material
    glass=optical(s,'TumblerGlass',(.972,.993,.99),1.51,.038)
    water=optical(s,'RinseWater',(.957,.986,.992),1.333,.042)
    from .fluid import residue_patterns
    pattern=residue_patterns()
    for i,k in enumerate(BODIES[:2]):
        bind(U.Mesh.Get(s,PATHS[k]+'/Tumbler'),glass)
        stain=material(s,'Residue'+str(i),(.27,.103,.036),.49,0,.78)
        edge=np.arange(24,dtype='i')
        fan=np.stack((np.zeros_like(edge),edge+1,(edge+1)%24+1),axis=-1)
        a,b=edge+1,(edge+1)%24+1
        skin=np.vstack((fan,np.stack((a,a+24,b+24),1),np.stack((a,b+24,b),1)))
        faces=(np.arange(21)[:,None,None]*49+skin).reshape(-1,3)
        mesh=U.Mesh.Define(s,PATHS[k]+'/Residue')
        points,opacity=stain_surface(i,pattern,np.ones(21))
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        U.PrimvarsAPI(mesh).CreatePrimvar('stainOpacity',Sdf.ValueTypeNames.FloatArray,U.Tokens.vertex).Set(Vt.FloatArray.FromNumpy(opacity))
        reader=Sh.Shader.Define(s,stain.GetPath().AppendChild('DepositTransmission'))
        reader.CreateIdAttr('UsdPrimvarReader_float');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('stainOpacity')
        reader.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(.78)
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float)
        Sh.Shader.Get(s,stain.GetPath().AppendChild('Surface')).GetInput('opacity').ConnectToSource(reader.ConnectableAPI(),'result')
        mesh.CreateFaceVertexCountsAttr([3]*len(faces));mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        mesh.CreateDoubleSidedAttr(True);mesh.CreateSubdivisionSchemeAttr('none');bind(mesh,stain)
        m=U.Mesh.Define(s,PATHS[k]+'/Water')
        m.CreatePointsAttr([]);m.CreateFaceVertexCountsAttr([]);m.CreateFaceVertexIndicesAttr([]);m.CreateSubdivisionSchemeAttr('none')
        m.CreateNormalsAttr([]);m.SetNormalsInterpolation('faceVarying');bind(m,water);m.MakeInvisible()
        # Submillimetre lens highlights carry part of the actual wall-film volume.
        inst=U.PointInstancer.Define(s,PATHS[k]+'/Film')
        bead=U.Sphere.Define(s,PATHS[k]+'/Film/Lens');bead.CreateRadiusAttr(1.);bind(bead,water)
        inst.CreatePrototypesRel().SetTargets([bead.GetPath()])
        inst.CreateProtoIndicesAttr([]);inst.CreatePositionsAttr([]);inst.CreateScalesAttr([])
        inst.CreateVisibilityAttr(U.Tokens.invisible)
        inst.CreateOrientationsAttr([])
        for sector in range(8):
            bead=U.Sphere.Define(s,PATHS[k]+'/RimWater/Bead'+str(sector))
            bead.CreateRadiusAttr(1.);bead.AddTransformOp();bead.MakeInvisible();bind(bead,water)
    for path in ['/World/WaterStream'+str(i) for i in range(3)]+['/World/MachineJets']:
        shape=U.Mesh.Define(s,path);shape.CreatePointsAttr([]);shape.CreateFaceVertexIndicesAttr([]);shape.CreateFaceVertexCountsAttr([])
        shape.CreateNormalsAttr([]);shape.SetNormalsInterpolation('vertex');shape.CreateExtentAttr()
        shape.CreateSubdivisionSchemeAttr('none');bind(shape,water)

class Wet:
    def __init__(self,stage):
        from .water_surface import LiquidSurface
        self.streams=[LiquidSurface(stage,path) for path in (['/World/WaterStream'+str(i) for i in range(3)]+['/World/MachineJets'])]
        self.film=[U.PointInstancer.Get(stage,PATHS[k]+'/Film') for k in BODIES[:2]]
        self.mesh=[U.Mesh.Get(stage,PATHS[k]+'/Water') for k in BODIES[:2]]
        from .fluid import residue_patterns
        self.pattern=residue_patterns()
        self.stains=[U.Mesh.Get(stage,PATHS[k]+'/Residue') for k in BODIES[:2]]
        self.deposits=[None,None]
        self.film_mask=[None,None]
        self.surface_edges=[0,0]
        self.surface_geometry=[(None,None,None),(None,None,None)]
        self.surface_visible=[False,False]
        self.pilot=Sh.Shader.Get(stage,'/World/WashLooks/WashPilot/Surface').GetInput('emissiveColor')
        self.pilot_lit=False
        self.settled_drops=[None]*3
        self.rim_beads=[[U.Sphere.Get(stage,PATHS[k]+'/RimWater/Bead'+str(n)) for n in range(8)] for k in BODIES[:2]]
        self.bead_state=[[None]*8 for _ in range(2)]
        self.film_attrs=[(m.GetPositionsAttr(),m.GetScalesAttr(),m.GetVisibilityAttr(),m.GetProtoIndicesAttr(),
                          m.GetOrientationsAttr()) for m in self.film]
        self.rim_attrs=[[(b.GetVisibilityAttr(),b.GetOrderedXformOps()[0].GetAttr()) for b in beads]
                        for beads in self.rim_beads]
        self.stain_attrs=[(m.GetPointsAttr(),U.PrimvarsAPI(m).GetPrimvar('stainOpacity').GetAttr()) for m in self.stains]
        self.water_attrs=[(m.GetVisibilityAttr(),m.GetFaceVertexIndicesAttr(),m.GetFaceVertexCountsAttr(),
                           m.GetPointsAttr(),m.GetExtentAttr(),m.GetNormalsAttr()) for m in self.mesh]
    def update(self,L):
        fluid=L.liquid
        edits=[]
        if self.pilot_lit!=L.machine.pilot:
            self.pilot_lit=L.machine.pilot
            edits.append((self.pilot.GetAttr(),Gf.Vec3f(.18,2.5,.33) if self.pilot_lit else Gf.Vec3f(0)))
        travelled=np.sum((fluid.pos-fluid.previous)**2,axis=1)>.001**2
        for i,stream in enumerate(self.streams):
            if i<3:
                idx=np.flatnonzero((fluid.ml>.0001)&(fluid.kind==i))
                air=~(fluid.on_floor[idx]|fluid.on_mat[idx])
                held=self.settled_drops[i]
                if len(idx) and np.all(fluid.on_mat[idx]) and not np.any(fluid.vel[idx,:2]):
                    ml=fluid.ml[idx];serial=fluid.serial[idx];position=fluid.pos[idx]
                    if held is not None and all(np.array_equal(a,b) for a,b in zip(held,(serial,position,ml))):
                        # The liquid still exchanges heat with the silicone.
                        # Its identical, already-authored points remain in USD.
                        stream.owner_temp=fluid.C[idx]
                        continue
                    self.settled_drops[i]=(serial.copy(),position.copy(),ml.copy())
                else:self.settled_drops[i]=None
                tubes=air&travelled[idx]&fluid.threaded[idx]
                front=fluid.vel[idx];back=front.copy();back[:,2]+=9.81*fluid.pulse[idx]
                taper=np.sqrt(np.maximum(.05,np.linalg.norm(back,axis=1))/np.maximum(.05,np.linalg.norm(front,axis=1)))
                stream.update(fluid.pos[idx],fluid.previous[idx],fluid.ml[idx],fluid.C[idx],fluid.serial[idx],air,tubes,taper,steel=fluid.on_floor[idx],edits=edits)
            else:
                pump=L.machine.pump;idx=np.flatnonzero(pump.ml>.0001)
                moving=np.linalg.norm(pump.pt[idx]-pump.tail[idx],axis=1)>.0001
                stream.update(pump.pt[idx],pump.tail[idx],pump.ml[idx],pump.C[idx],pump.serial[idx],pump.pan_time[idx]<0,pump.threaded[idx]&moving,
                              steel=pump.pan_time[idx]>=0,return_pan=True,edits=edits)
        for i,water_attrs in enumerate(self.water_attrs):
            volumes=fluid.coating[i]*.20
            take=volumes>.000002
            sites=fluid.sites[i,take].copy()
            # One fifth of the film beads on hydrophilic glass. The remaining
            # lamella is optically continuous with the inner interface.
            radius=(volumes[take]*3e-6/(4*pi))**(1/3)
            scale=radius[:,None]*np.array([.44,1.36,1/.44/1.36])
            azimuth=np.arctan2(sites[:,1],sites[:,0])
            sites[:,:2]-=.16*radius[:,None]*np.column_stack((np.cos(azimuth),np.sin(azimuth)))
            position,size,film_visibility,prototypes,orientation=self.film_attrs[i]
            changed=not np.array_equal(self.film_mask[i],take)
            if changed or len(sites):
                edits.append((position,Vt.Vec3fArray.FromNumpy(sites.astype('f'))))
                edits.append((size,Vt.Vec3fArray.FromNumpy(scale.astype('f'))))
            if changed:
                edits.append((film_visibility,U.Tokens.inherited if len(sites) else U.Tokens.invisible))
                edits.append((prototypes,Vt.IntArray.FromNumpy(np.zeros(len(sites),dtype='i'))))
                edits.append((orientation,[Gf.Quath(float(np.cos(a/2)),Gf.Vec3h(0,0,float(np.sin(a/2)))) for a in azimuth]))
                self.film_mask[i]=take.copy()
            up=L.axes[i,2];stretch=.95*np.eye(3)+(1/.95**2-.95)*np.outer(up,up)
            for n,(ml,(visibility,matrix)) in enumerate(zip(fluid.edge_ml[i],self.rim_attrs[i])):
                old=self.bead_state[i][n]
                if ml<=.000002:
                    if old is not None:
                        edits.append((visibility,U.Tokens.invisible))
                        self.bead_state[i][n]=None
                    continue
                radius=(ml*3.e-6/(4*pi))**(1/3)
                transform=np.eye(4);transform[:3,:3]=radius*stretch
                transform[3,:3]=fluid.rim_sites[n]-.43*radius*up
                if old is None:edits.append((visibility,U.Tokens.inherited))
                if old is None or not np.array_equal(transform,old):
                    edits.append((matrix,Gf.Matrix4d(*transform.ravel().tolist())))
                    self.bead_state[i][n]=transform
            if not np.array_equal(self.deposits[i],fluid.residue[i]):
                fraction=fluid.residue[i]/fluid.initial_soil[i]
                points,opacity=stain_surface(i,self.pattern,fraction)
                edits.append((self.stain_attrs[i][0],Vt.Vec3fArray.FromNumpy(points)))
                edits.append((self.stain_attrs[i][1],Vt.FloatArray.FromNumpy(opacity)))
                self.deposits[i]=fluid.residue[i].copy()
            v=L.water[i]
            solid=fluid.cavity.closed_water(L.axes[i,2],v) if v>=.05 else None
            visible=solid is not None
            visibility,indices,counts,vertices,extent,normal=water_attrs
            if self.surface_visible[i]!=visible:
                edits.append((visibility,U.Tokens.inherited if visible else U.Tokens.invisible))
                self.surface_visible[i]=visible
            if not visible:continue
            pts,tri,normals=solid
            old_points,old_tri,old_normals=self.surface_geometry[i]
            if not np.array_equal(tri,old_tri):
                edits.append((indices,Vt.IntArray.FromNumpy(tri.ravel())))
            if self.surface_edges[i]!=len(tri):
                edits.append((counts,Vt.IntArray.FromNumpy(np.full(len(tri),3,dtype='i'))))
                self.surface_edges[i]=len(tri)
            if not np.array_equal(pts,old_points):
                edits.append((vertices,Vt.Vec3fArray.FromNumpy(pts)))
                edits.append((extent,[Gf.Vec3f(*pts.min(0).tolist()),Gf.Vec3f(*pts.max(0).tolist())]))
            if not np.array_equal(normals,old_normals):
                edits.append((normal,Vt.Vec3fArray.FromNumpy(normals)))
            self.surface_geometry[i]=(pts,tri,normals)
        # The entire visible glass changes at one fetched state. Stage composition
        # and prim activation for the parcel emitters have already completed.
        with Sdf.ChangeBlock():
            for attribute,value in edits:attribute.Set(value)
