"""Compose the assigned servery and independently identifiable cooked pieces."""
from pathlib import Path
import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

SEED = 9026
TOP = .933
POT = np.array([.71, -1.82, TOP])
BOWLS = np.array([[1.017,-1.62,TOP],[1.20,-1.75,TOP],[1.021,-1.92,TOP]])
REST = np.array([.70,-2.14,TOP])
BASIN = np.array([.167,-1.788,.730])
PAD = np.array([.47,-2.14,TOP+.0071])
TIP = np.array([.167,-1.788,1.054])
ROOM = 21.5
SUB = 3
H = .05/SUB
LADLE_SCALE = np.array([.78,.78,.78])
COM = np.array([0.,-.032,.059])*LADLE_SCALE
GRIP = np.array([0.,-.093,.206])*LADLE_SCALE
CUP_R = .0200*LADLE_SCALE[0]
CUP_Y = .0558*LADLE_SCALE[1]
CUP_Z = .0416*LADLE_SCALE[2]
# Resolve the 6.9 mm wave cells and the narrow ceramic contact line.
BOWL_RADII = np.r_[np.linspace(.003,.93,15),.967,.986,1.]
NAMES = ['ladle','pot','pad','rest','basin','a','b','c'] + [k+str(i).zfill(2) for k in ('carrot','potato') for i in range(12)]
TYPES = dict(ladle=('soup_ladle','SoupLadle'), pot=('chowder_pot','ChowderPot'), pad=('counter_cloth','CounterCloth'), rest=('spoon_rest','SpoonRest'), basin=('wash_basin','WashBasin'))
for n in 'abc': TYPES[n]=('serving0','Serving0')
for n in NAMES[8:]: TYPES[n]=('carrot01','Carrot01') if n.startswith('carrot') else ('potato00','Potato00')
PATHS = {n:'/Service/'+n+'/'+TYPES[n][1] for n in NAMES}
def vec(a): return Gf.Vec3d(*map(float,a))
def points(v): return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f'))
def ring_mesh(stage,path,n,rings,lower_rings):
    m=UsdGeom.Mesh.Define(stage,path)
    theta=np.arange(n)*2*np.pi/n
    coordinates=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    v=np.array([np.column_stack((r*coordinates,np.full(n,z))) for r,z in rings])
    top=len(v)
    positions=np.concatenate((v,np.repeat(v[-1:],lower_rings,axis=0))).reshape(-1,3)
    faces=[np.arange(n)]
    for i in range(top+lower_rings-1):
        for j in range(n):
            k=(j+1)%n
            faces.append([i*n+j,(i+1)*n+j,(i+1)*n+k,i*n+k])
    faces.append(np.arange(len(positions)-1,len(positions)-n-1,-1))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(np.concatenate(faces),dtype=np.int32)))
    m.CreatePointsAttr(points(positions));m.CreateSubdivisionSchemeAttr('none')
    m.SetNormalsInterpolation('vertex')
    return m
def shade(s,path,rgb,rough,metal=0.):
    m=UsdShade.Material.Define(s,path);sh=UsdShade.Shader.Define(s,path+'/Surface');sh.CreateIdAttr('UsdPreviewSurface')
    for n,typ,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*rgb)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal)]:
        sh.CreateInput(n,typ).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m
def build(dest,refs):
    dest=Path(dest).resolve();refs=Path(refs).resolve()
    s=Usd.Stage.CreateNew(str(dest))
    import os
    rel=lambda p:os.path.relpath(p,dest.parent)
    s.GetRootLayer().subLayerPaths.append(rel(refs/'runtime/scenes/kitchen_09/scene.usda'))
    UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    # Fixed decor stays in the authored kitchen; dormant loose objects do not participate in the meal.
    for p in list(s.Traverse()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath())!='/World/Mix':
            UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
        if p.IsA(UsdPhysics.Joint) and str(p.GetPath())!='/World/Mix/Mount':p.SetActive(False)
    for name in ['Apple','WireBasket0','WireBasket1','Mill0','Mill1','Stream']:
        s.OverridePrim('/World/'+name).SetActive(False)
    scene=UsdPhysics.Scene.Define(s,'/ServicePhysics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    rng=np.random.default_rng(SEED);xy=[]
    while len(xy)<24:
        v=rng.uniform(-.138,.138,2)
        if np.linalg.norm(v)<.144 and all(np.linalg.norm(v-q)>.030 for q in xy):xy.append(v)
    places=dict(ladle=REST+[0.,0.,.0104],pot=POT,pad=PAD,rest=REST,basin=BASIN,**dict(zip('abc',BOWLS)))
    soup=shade(s,'/Service/Materials/Broth',(.42,.206,.061),.115)
    liquid_shader=UsdShade.Shader(s.GetPrimAtPath('/Service/Materials/Broth/Surface'))
    liquid_shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.78)
    liquid_shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.344)
    import sys
    native=next(Path(sys.prefix).glob('lib/python*/site-packages/isaacsim/kit/mdl/core/Base/OmniSurface.mdl'))
    stock=UsdShade.Shader.Define(s,'/Service/Materials/Broth/Stock')
    stock.SetSourceAsset(Sdf.AssetPath(str(native)),'mdl');stock.SetSourceAssetSubIdentifier('OmniSurface','mdl')
    for key,value in [('diffuse_reflection_weight',.20),('specular_reflection_weight',1.),
                      ('specular_reflection_roughness',.082),('specular_reflection_ior',1.344),
                      ('specular_transmission_weight',.83),('specular_transmission_scattering_depth',.020)]:
        stock.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
    for key,value in [('diffuse_reflection_color',(.39,.171,.054)),('specular_transmission_color',(.75,.47,.20)),
                      ('specular_transmission_scattering_color',(.14,.08,.021))]:
        stock.CreateInput(key,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value))
    stock.CreateOutput('out',Sdf.ValueTypeNames.Token)
    soup.CreateSurfaceOutput('mdl').ConnectToSource(stock.ConnectableAPI(),'out')
    mass=[];vol=[];height=[];quadrature=[];areas=[]
    for i,n in enumerate(NAMES):
        asset,actor=TYPES[n];root=UsdGeom.Xform.Define(s,'/Service/'+n)
        root.GetPrim().GetReferences().AddReference(rel(refs/'runtime/assets'/('en_09e_'+asset)/'model.usdc'))
        body=s.GetPrimAtPath(PATHS[n])
        loc=places.get(n)
        if i>=8:
            j=i-8;geom=UsdGeom.Mesh(body.GetChild('Cut'));v=np.array(geom.GetPointsAttr().Get(),dtype=float)
            variation=rng.uniform(.91,1.09,3);v*=variation
            rad=np.hypot(v[:,0],v[:,1]);theta=np.arctan2(v[:,1],v[:,0]);phase=rng.uniform(-3,3)
            v[:,:2]*=(1+.045*np.sin(3*theta+phase)+.028*np.sin(5*theta-.7*phase))[:,None]
            geom.GetPointsAttr().Set(points(v));geom.CreateExtentAttr(points([v.min(0),v.max(0)]))
            # Native cut silhouette supplies a tight, independently measured convex food collider.
            body.GetChild('core').SetActive(False)
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr('convexHull')
            from scipy.spatial import ConvexHull
            hull=ConvexHull(v)
            # Equal-volume quadrature inside each actual convex collision hull.
            from scipy.stats import qmc
            samples=qmc.Sobol(d=4,scramble=True,seed=SEED*17+j).random_base2(6)
            origin=v.mean(0);tri=v[hull.simplices]
            tetra=np.abs(np.einsum('ni,ni->n',tri[:,0]-origin,np.cross(tri[:,1]-origin,tri[:,2]-origin)))/6.
            cumulative=np.cumsum(tetra)
            indices=np.searchsorted(cumulative,samples[:,0]*cumulative[-1])
            borders=np.sort(samples[:,1:],axis=1)
            weight=np.diff(np.column_stack((np.zeros(len(samples)),borders,np.ones(len(samples)))),axis=1)
            quadrature.append(weight[:,:1]*origin+np.einsum('ni,nij->nj',weight[:,1:],tri[indices]))
            areas.append(float(hull.area))
            volume=float(hull.volume);rho=rng.uniform(964,986) if j<12 else rng.uniform(1000,1015)
            kg=rho*volume;UsdPhysics.MassAPI.Apply(body).CreateMassAttr(kg);mass.append(kg);vol.append(volume);height.append(float(np.ptp(v[:,2])))
            a=rng.uniform(-180,180);q=Gf.Rotation(vec([0,0,1]),float(a)).GetQuat()
            body.GetAttribute('xformOp:orient').Set(Gf.Quatf(q))
            # Reset spans the equilibrium waterline and the submerged layer.
            # No piece starts in a scoop and no destination is encoded in its pose.
            loc=POT+[*xy[j],.088-.46*height[-1]+rng.uniform(-.012,.006)]
            # Rind, core and radial tissue vary continuously in cut-local space.
            core=np.exp(-(rad/.0047)**4)*(abs(v[:,2])>.0052)
            pattern=np.sin(13*theta+phase)*.035+np.sin(1700*rad+phase)*.035
            col=np.array([.83,.156,.020]) if j<12 else np.array([.88,.72,.438])
            mod=(1+pattern+rng.uniform(-.04,.04,len(v)))[:,None]
            colours=mod*col+core[:,None]*(np.array([.095,.09,.007]) if j<12 else np.array([.04,.037,.028]))
            geom.CreateDisplayColorAttr(points(np.clip(colours,0,1)));geom.GetDisplayColorPrimvar().SetInterpolation('vertex')
            from .tissue import bind_cut
            bind_cut(s,geom,v,n,dest.parent,np.random.default_rng(SEED*11+j))
        if n=='ladle':
            from .tissue import bind_ladle
            bind_ladle(s,body,native,dest.parent)
            root.AddScaleOp().Set(Gf.Vec3f(*LADLE_SCALE))
            body.GetAttribute('physics:centerOfMass').Set(Gf.Vec3f(0,-.032,.059))
        # World translation outside anisotropic scale.
        tr=root.AddTranslateOp();tr.Set(vec(loc))
        if n=='ladle':root.SetXformOpOrder([tr,root.GetOrderedXformOps()[0]])
        if n in ('a','b','c'):
            UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(.355)
            UsdPhysics.MassAPI(body).CreateCenterOfMassAttr(Gf.Vec3f(0,0,.028))
        if n=='pot':
            UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(2.38)
            UsdPhysics.MassAPI(body).CreateCenterOfMassAttr(Gf.Vec3f(0,0,.036))
        if n in ['pot','ladle','a','b','c']:
            rings=32 if n=='pot' else 6 if n=='ladle' else len(BOWL_RADII)
            m=ring_mesh(s,PATHS[n]+'/Broth',128 if n=='pot' else 72,
                        [(.001*r,0) for r in range(1,rings+1)],5 if n in ('a','b','c') else 1)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(soup)
    s.GetRootLayer().Save()
    return np.array(mass),np.array(vol),np.array(height),np.array(quadrature),np.array(areas)
