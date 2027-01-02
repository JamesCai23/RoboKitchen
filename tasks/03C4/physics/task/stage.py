"""Author the reset only. Body poses are authored once at initialization."""
from pathlib import Path
import json,math
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Gf,Vt,Sdf
from . import objects as o
from .anatomy import Mesh
from .physics import Kitchen
from .balance import align
ROOT=Path(__file__).parent
A=json.loads((ROOT.parent/'amounts.json').read_text())['lots']
FT=Sdf.ValueTypeNames
array=lambda a:Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,np.float32))
ints=lambda a:Vt.IntArray.FromNumpy(np.ascontiguousarray(a,np.int32).ravel())

def shader(s,key,metal):
    mat=UsdShade.Material.Define(s,'/Salmon/Looks/'+key)
    path=str(mat.GetPath())
    surf=UsdShade.Shader.Define(s,path+'/PBR')
    surf.CreateIdAttr('UsdPreviewSurface')
    for semantic,typ,attr,usd in [('displayColor',FT.Float3,'diffuseColor','float3'),('roughness',FT.Float,'roughness','float')]:
        read=UsdShade.Shader.Define(s,path+'/'+semantic)
        read.CreateIdAttr('UsdPrimvarReader_'+usd)
        read.CreateInput('varname',FT.String).Set(semantic)
        if attr=='roughness':read.CreateInput('fallback',FT.Float).Set(.142 if key=='Tissue' else .27)
        surf.CreateInput(attr,FT.Color3f if attr=='diffuseColor' else typ).ConnectToSource(read.CreateOutput('result',typ))
    surf.CreateInput('metallic',FT.Float).Set(metal)
    surf.CreateInput('ior',FT.Float).Set(1.385 if key=='Tissue' else 1.52)
    if key=='Tissue':
        surf.CreateInput('clearcoat',FT.Float).Set(.21)
        # The same spatial roughness that follows evaporation, wetting and
        # fracture broadens the upper dielectric glint after coagulation.
        surf.CreateInput('clearcoatRoughness',FT.Float).ConnectToSource(read.GetOutput('result'))
        st=UsdShade.Shader.Define(s,path+'/FibreCoordinates')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname',FT.String).Set('st')
        tex=UsdShade.Shader.Define(s,path+'/FibreRelief')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('st',FT.Float2).ConnectToSource(st.CreateOutput('result',FT.Float2))
        tex.CreateInput('file',FT.Asset).Set(Sdf.AssetPath('./muscle_fibres.png'))
        tex.CreateInput('sourceColorSpace',FT.Token).Set('raw')
        tex.CreateInput('scale',FT.Float4).Set(Gf.Vec4f(2.,2.,2.,1.))
        tex.CreateInput('bias',FT.Float4).Set(Gf.Vec4f(-1.,-1.,-1.,0.))
        surf.CreateInput('normal',FT.Normal3f).ConnectToSource(tex.CreateOutput('rgb',FT.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput('surface',FT.Token))
    return mat

def attribute(g,n,t,v):
    api=UsdGeom.PrimvarsAPI(g)
    pv=api.GetPrimvar(n)
    if not pv:pv=api.CreatePrimvar(n,t,UsdGeom.Tokens.vertex)
    pv.SetInterpolation(UsdGeom.Tokens.vertex)
    pv.Set(v)

class KnifeEdge:
    """Optical edge profile over the actual facets of the two knife faces.
    Protect sharp interiors by restricting the neighbourhood to terminal
    segments. Do not change vertex positions, contact geometry or cut area.
    """
    def __init__(self,m):
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix
        self.blend=None
        if m.uvw is None:return
        u,v,w=m.uvw.T
        # Restrict by physical distance to the knife and either adjacent skin.
        a=np.minimum(u,1.-u)*.043
        b=np.minimum(v,1.-v)*.15
        c=np.minimum(w,1.-w)*.026
        distance=np.hypot(np.minimum(a,c),b)
        ix=self.ids=np.flatnonzero(distance<.0028)
        if not len(ix):return
        shell=np.flatnonzero(distance<.0068)
        shell=shell[np.isin(shell,np.unique(m.face))]
        pts=m.xyz[shell]
        _,first=np.unique(np.rint(pts*1.e6).astype('i8'),axis=0,return_index=True)
        surface=shell[first]
        # Smooth the coarse knife-edge shading through the first millimetre.
        d,j=cKDTree(m.xyz[surface]).query(m.xyz[ix],18)
        W=np.exp(-.5*(d/.00112)**2)
        W[d>.0027]=0.
        W/=np.maximum(W.sum(axis=1)[:,None],1.e-20)
        alpha=.88*np.exp(-.5*(distance[ix]/.00109)**2)
        W*=alpha[:,None]
        self.blend=csr_matrix((W.astype('f4').ravel(),surface[j].ravel(),
            np.arange(0,W.size+1,W.shape[1])),shape=(len(ix),len(m.xyz)))
        self.rest=(1.-alpha).astype('f4')[:,None]
    def apply(self,N):
        if self.blend is not None:
            v=self.rest*N[self.ids]+self.blend@N
            N[self.ids]=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1.e-10)
        return N

def normals(m):
    # Share the shading normal at seams that occupy the same position. Split
    # material walls retain their own normals as soon as the fork opens them.
    pts=m.xyz
    a,b,c=pts[m.face].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-18)
    q=np.rint((pts+.5)*1e6).astype(np.int64)
    key=(q[:,0]<<42)+(q[:,1]<<21)+q[:,2]
    _,ids=np.unique(key,return_inverse=True)
    ids=ids.ravel()
    index=ids[m.face.ravel()]
    v=np.stack([np.bincount(index,weights=np.repeat(vec,3),minlength=ids.max()+1) for vec in n.T],1)[ids]
    lengths=np.linalg.norm(v,axis=1)
    v[lengths<1.e-10]=[0,0,1]
    v/=np.linalg.norm(v,axis=1)[:,None]
    if m.uvw is not None:return KnifeEdge(m).apply(v)
    return v

def fibre_uv(uvw,index):
    # The material coordinate is shared on all six cut directions and
    # each newly exposed fascia. There are no tiled or mirrored cells.
    u,v,w=uvw.T
    p=1.45*index
    s=.047+.674*u+.164*w+.060*v+.038*np.cos(3.5*v+2*u+p)
    t=.048+.673*v+.172*w+.052*u+.037*np.sin(3*u+2.8*v+p)
    return Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.column_stack((s,t)),np.float32))

def write_geometry(g,m,temp,*,vertex_normals=None):
    g.CreatePointsAttr().Set(array(m.xyz))
    g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(m.face),3)))
    g.CreateFaceVertexIndicesAttr().Set(ints(m.face))
    g.CreateExtentAttr().Set(array([m.xyz.min(0),m.xyz.max(0)]))
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    g.CreateNormalsAttr().Set(array(normals(m) if vertex_normals is None else vertex_normals))
    g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    attribute(g,'displayColor',FT.Color3fArray,array(np.broadcast_to(m.rgb,m.xyz.shape)))
    for name,val in [('roughness',m.rough),('temperature_C',temp)]:
        if name=='temperature_C' and np.ndim(val)==0:
            var=UsdGeom.PrimvarsAPI(g).GetPrimvar(name)
            if var and var.GetInterpolation()==UsdGeom.Tokens.constant:
                var.Set(Vt.FloatArray([float(val)]))
                continue
        attribute(g,name,FT.FloatArray,Vt.FloatArray.FromNumpy(np.ascontiguousarray(np.broadcast_to(val,len(m.xyz)),np.float32)))
    if m.uvw is not None:
        attribute(g,'materialUVW',FT.Float3Array,array(m.uvw))
        if str(g.GetPath()).endswith('/tissue'):
            idx=int(g.GetPrim().GetParent().GetName()[-2:])
            attribute(g,'st',FT.TexCoord2fArray,fibre_uv(m.uvw,idx))
        attribute(g,'tissueIndex',FT.IntArray,ints(m.region))
        attribute(g,'myotome',FT.IntArray,ints(m.block))
    return g

def convex(s,path,points):
    # Closed convex partitions, never a single hull across a hollow vessel.
    hull=ConvexHull(points)
    vertices,inv=np.unique(hull.simplices.ravel(),return_inverse=True)
    xyz=points[vertices]
    faces=inv.reshape(-1,3)
    a,b,c=xyz[faces].transpose(1,0,2)
    reverse=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    faces[reverse]=faces[reverse,::-1]
    g=UsdGeom.Mesh.Define(s,path)
    g.CreateSubdivisionSchemeAttr('none')
    g.CreatePointsAttr().Set(array(xyz))
    g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(faces),3)))
    g.CreateFaceVertexIndicesAttr().Set(ints(faces))
    g.CreatePurposeAttr('guide')
    g.CreateVisibilityAttr('invisible')
    p=g.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p)
    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')

def colliders(s,key,path,items):
    groups=[]
    if key=='dish' or 'bowl' in key or 'plate' in key:
        dish=key=='dish'
        plate='plate' in key
        points=items['ceramic'].xyz.reshape(-1,385 if plate else 145,3)
        # Join the actual foot and lower bevel into one floor. The first 0.8
        # mm ring belongs to that contact manifold, not every separate wall.
        # The same authored exterior profile and inner floor are retained.
        floor=[0,1,2,3,13,14] if dish else [0,1,2,3,4,13,14] if plate else [0,1,2,10,11]
        groups.append(points[floor].reshape(-1,3))
        profiles=points[3:14] if dish else points[4:14] if plate else points[2:11]
        step=12 if plate else (2 if dish else 6)
        for i in range(0,points.shape[1]-1,step):
            groups.append(profiles[:,i:i+step+1].reshape(-1,3))
    elif key.startswith('fillet'):
        tissue=items['tissue']
        from .anatomy import Cut
        cut=Cut(int(key[-1])-1)
        coarse=cut.xyz(*tissue.uvw.T)
        # Split the flat support from the individual dorsal partitions, with
        # a shared 3.4-mm cut. This avoids six coplanar contact manifolds per
        # piece. The flank and brush/fork regions retain their longitudinal cuts.
        z=.0034
        below=tissue.xyz[:,2]<=z
        under=[tissue.xyz[below]]
        surface=tissue.face
        mask=(below[surface].any(1)&~below[surface].all(1))
        crossed=surface[mask]
        for j in range(0,int(tissue.block.max())+1,3):
            region=(tissue.block>=j)&(tissue.block<j+3)
            tri=crossed[region[crossed[:,0]]]
            edges=np.column_stack([tri.ravel(),np.roll(tri,1,axis=1).ravel()])
            edges=edges[below[edges[:,0]]!=below[edges[:,1]]]
            a,b=tissue.xyz[edges].transpose(1,0,2)
            t=(z-a[:,2])/(b[:,2]-a[:,2])
            lower=a+(b-a)*t[:,None]
            under.append(lower)
            # The displaced knife fibres are interior to the convex
            # contact envelope. Preserve a stable vertex ordering for
            # the rigid solver only after exact support certification.
            measured=np.concatenate([tissue.xyz[region&~below],lower])
            canonical=np.concatenate([coarse[region&~below],lower])
            if not np.array_equal(measured,canonical):
                def hull_points(pts):
                    return set(map(tuple,pts[ConvexHull(pts).vertices]))
                if hull_points(measured)!=hull_points(canonical):
                    raise ArithmeticError('end fibres changed contact envelope')
            groups.append(canonical)
        groups.append(np.concatenate(under))
    elif key.startswith('herbs'):
        # The central stalk and the two open flanks have distinct pressure
        # surfaces. A single convex hull across the underside teeters on the fish.
        p=items['fronds'].xyz
        groups=[p[p[:,0]<-.0068],p[np.abs(p[:,0])<=.0068],p[p[:,0]>.0068]]
    elif key=='cloth':
        p=items['textile'].xyz
        groups=[np.concatenate([p,p+[0,0,.001]])]
    else:
        groups=[m.xyz for m in items.values()]
    for n,xyz in enumerate(groups):convex(s,path+f'/contact_{n:02}',xyz)

def image_reset(k):
    data=[]
    def add(name,xy,yaw,mass,meshes,temp=21.,style='Nonmetal'):
        align(name,meshes)
        z=.910-min(m.xyz[:,2].min() for m in meshes.values())
        data.append((name,(*xy,z),yaw,mass,meshes,temp,style))
    def weight(lot,i):
        return A[lot]['body_masses_g'][i]/1000
    add('dish',(-1.469,-1.362),-3,.86,{'ceramic':o.vessel('dish')})
    for i,(x,y,yaw) in enumerate([(-1.875,-1.368,-3),(-1.806,-1.355,2),(-1.742,-1.373,-1),(-1.671,-1.363,1)]):
        f=k.fish[i]
        m,t=f.surface()
        add(f.key,(x,y),yaw,f.mass0,{'tissue':m},t,'Tissue')
    add('oil_bowl',(-1.367,-1.564),17,.104+k.available['olive_oil'],{'ceramic':o.vessel('bowl'),'olive_oil':o.oil(k.available['olive_oil'])})
    add('seasoning_bowl',(-1.486,-1.546),-6,.1063,{'ceramic':o.vessel('bowl'),'salt':o.dry('salt',.001),'black_pepper':o.dry('black_pepper',.0003)})
    add('brush',(-1.585,-1.606),-4,.042,o.brush())
    add('fork',(-1.649,-1.610),6,.048,o.steel(),style='Steel')
    add('knife',(-1.714,-1.628),-3,.051,o.steel(True),style='Steel')
    add('cloth',(-1.849,-1.637),88,.082,{'textile':o.cloth()})
    for i,(x,y,yaw) in enumerate([(.689,-.161,4),(.988,-.182,-2),(1.305,-.17,1),(1.101,.132,6)]):
        add(f'plate_{i+1:02}',(x,y),yaw,.565,{'ceramic':o.vessel('plate')})
    for i,(x,y,yaw) in enumerate([(.602,.375,9),(.726,.406,-5),(.864,.379,15),(.991,.389,-5)]):
        add(f'broccoli_{i+1:02}',(x,y),yaw,weight('steamed_broccoli',i),{'stem_crown':o.broccoli(i)},41.-i)
        mass=weight('lemon_slice',i)
        add(f'lemon_{i+1:02}',[(1.112,.446),(1.202,.412),(1.31,.447),(1.384,.344)][i],(-32,9,48,-14)[i],mass,{'pulp_peel':o.lemon(i,mass)})
        add(f'herbs_{i+1:02}',[(1.106,.336),(1.2,.316),(1.28,.332),(1.423,.444)][i],(-19,14,-31,37)[i],weight('herbs',i),{'fronds':o.herbs(i)})
    return data

def sync_tissue(stage,kitchen,*,update_mass=False):
    """May be used only on a live stage. Update local vertices and attributes. Never write poses."""
    for f in kitchen.fish:
        m,t=f.surface()
        g=UsdGeom.Mesh.Get(stage,'/Salmon/'+f.key+'/tissue')
        write_geometry(g,m,t)
        if f.grains:
            grains,temperature=f.grains_mesh(m,t)
            bound=UsdGeom.Mesh.Define(stage,'/Salmon/'+f.key+'/deposits')
            write_geometry(bound,grains,temperature)
            material=UsdShade.Material.Get(stage,'/Salmon/Looks/Nonmetal')
            UsdShade.MaterialBindingAPI.Apply(bound.GetPrim()).Bind(material)
    for key in ('olive_oil','salt','black_pepper'):
        bowl='oil_bowl' if key=='olive_oil' else 'seasoning_bowl'
        g=UsdGeom.Mesh.Get(stage,'/Salmon/'+bowl+'/'+key)
        kg=kitchen.available[key]
        if kg<1e-10:
            g.MakeInvisible()
        else:
            g.MakeVisible()
            write_geometry(g,o.oil(kg) if key=='olive_oil' else o.dry(key,kg),21.)
    if not update_mass:return
    for bowl,lots,tare in [('oil_bowl',['olive_oil'],.104),('seasoning_bowl',['salt','black_pepper'],.105)]:
        p=stage.GetPrimAtPath('/Salmon/'+bowl)
        UsdPhysics.MassAPI(p).GetMassAttr().Set(tare+sum(kitchen.available[k] for k in lots))

class SurfaceThermometry:
    """Publish measured lumped temperatures for all non-fish actors and supports."""
    def __init__(self,stage,keys):
        self.surfaces={}
        self.last={}
        for key in keys:
            if key.startswith('fillet_'):continue
            path='/Salmon/'+key
            prim=stage.GetPrimAtPath(path)
            self.surfaces[key]=[g for g in prim.GetChildren()
                 if g.IsA(UsdGeom.Mesh) and not g.HasAPI(UsdPhysics.CollisionAPI)]
        for key,paths in [('rack',['/World/Range/grate'+str(i) for i in range(21)]),
                          ('Dial3',['/World/Dial3']),('OvenDoor',['/World/OvenDoor'])]:
            self.surfaces[key]=[stage.GetPrimAtPath(p) for p in paths]
        # Resolve actor primvars once while topology is fixed. Only T
        # changes. Batching notices preserves every measured temperature.
        self.variables={}
        for key,items in self.surfaces.items():
            self.variables[key]=[]
            for p in items:
                if not p:raise ValueError('missing thermal prim '+key)
                api=UsdGeom.PrimvarsAPI(p)
                pv=api.GetPrimvar('temperature_C')
                if not pv:pv=api.CreatePrimvar('temperature_C',FT.FloatArray,UsdGeom.Tokens.constant)
                if pv.GetInterpolation()!=UsdGeom.Tokens.constant:
                    pv.SetInterpolation(UsdGeom.Tokens.constant)
                self.variables[key].append(pv)
    def bind_native(self):
        # NativeDelivery.project samples these isothermal bodies directly
        # from h.temperature and the current physical transforms. Don't
        # invalidate Hydra meshes for a scalar unused by the RGB shader.
        # Suppress their initial USD values as well. Leave the writable
        # dose meshes alone because pouring can redefine their primvars.
        with Sdf.ChangeBlock():
            for key in list(self.variables):
                if key in ('seasoning_bowl','oil_bowl'):continue
                for pv in self.variables.pop(key):
                    pv.GetAttr().Block()
    def publish(self,h):
        with Sdf.ChangeBlock():
            for key,variables in self.variables.items():
                T=float(np.float32(h.temperature[key]))
                if self.last.get(key)==T:continue
                value=Vt.FloatArray([T])
                for pv in variables:pv.Set(value)
                self.last[key]=T
