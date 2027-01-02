"""Bind the native tissue shader to the same material coordinates as the thermograph."""
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt


class Chuck:
    def __init__(self, stage, station, model, beef, names):
        root = Path(__file__).resolve().parent
        path = station+'/Looks/chuck'
        mat = UsdShade.Material(stage.GetPrimAtPath(path))
        shader = UsdShade.Shader.Define(stage, path+'/Tissue')
        shader.SetSourceAsset(Sdf.AssetPath(str(root/'ChuckSurface.mdl')), 'mdl')
        shader.SetSourceAssetSubIdentifier('ChuckSurface', 'mdl')
        mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.CreateOutput('out', Sdf.ValueTypeNames.Token))
        self.profiles = []
        self.seasoning = []
        self.splash = []
        self.previous_splash = np.full((len(beef),3),np.nan,'f')
        self.indices = np.asarray(beef)
        with np.load(root/'surface.npz') as anatomy, np.load(root/'perimeter.npz') as material:
            for j,(name,kind,gate) in enumerate(model['info']):
                if kind != 'chuck':
                    continue
                mesh = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f'{station}/{name}/{kind}_{j}'))
                p = np.ascontiguousarray(anatomy[str(j)][:,:3])
                mesh.CreatePrimvar('tissuePoint',Sdf.ValueTypeNames.Float3Array,'vertex').Set(Vt.Vec3fArray.FromNumpy(p))
                mesh.CreatePrimvar('perimeterFraction',Sdf.ValueTypeNames.FloatArray,'vertex').Set(
                    Vt.FloatArray.FromNumpy(material['w'+str(j)]))
        for i in beef:
            body = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(station+'/'+names[i]))
            body.CreatePrimvar('fibrePhase',Sdf.ValueTypeNames.Float,'constant').Set(
                0. if names[i][0]=='A' else 13.7)
            self.splash.append(body.CreatePrimvar('sauceLanding',Sdf.ValueTypeNames.Float3,'constant'))
            self.profiles.append([body.CreatePrimvar('heatPair'+str(j),Sdf.ValueTypeNames.Int3,'constant')
                                  for j in range(7)])
            self.seasoning.append([body.CreatePrimvar(k,Sdf.ValueTypeNames.Float3,'constant')
                                   for k in ('searAndPepper','seasoningFaces')])
        self.previous_heat = np.full((len(beef),7,3),-1,dtype=np.int32)
        self.previous_seasoning = np.full((len(beef),2,3),np.nan,dtype='f')

    def update(self, state, world):
        centres = (world.glaze_moment/np.maximum(world.glaze[:,None],1.e-12)).astype('f')
        for i in np.flatnonzero(np.any(centres!=self.previous_splash,axis=1)):
            self.splash[i].Set(Gf.Vec3f(*centres[i].tolist()))
        self.previous_splash = centres
        s = state[self.indices]
        # Both samples at a given material depth are used by the same MDL
        # lookup. Carry their original hundredths of a degree in one int.
        muscle = np.rint(100.*s[:,41:62]).astype(np.int32)
        edge = np.rint(100.*s[:,101:122]).astype(np.int32)
        if muscle.min()<0 or edge.min()<0 or muscle.max()>65535 or edge.max()>32767:
            raise ValueError('Chuck peak temperature outside the native material encoding')
        heat = (muscle | (edge << 16)).reshape(-1,7,3)
        row,group = np.nonzero(np.any(heat != self.previous_heat, axis=2))
        for r,j in zip(row,group):
            self.profiles[r][j].Set(Gf.Vec3i(*heat[r,j].tolist()))
        self.previous_heat = heat
        values = np.zeros_like(self.previous_seasoning)
        values[:,0,:2] = s[:,13:15]
        values[:,1,:2] = s[:,17:19]
        row,group = np.nonzero(np.any(values != self.previous_seasoning, axis=2))
        for r,j in zip(row,group):
            self.seasoning[r][j].Set(Gf.Vec3f(*values[r,j].tolist()))
        self.previous_seasoning = values


class Fungi:
    def __init__(self, stage, station, model, fungi, names):
        root=Path(__file__).resolve().parent
        for kind in ('oyster','pin'):
            base=station+'/Looks/'+kind
            mat=UsdShade.Material(stage.GetPrimAtPath(base))
            surf=UsdShade.Shader.Define(stage,base+'/Flesh')
            surf.SetSourceAsset(Sdf.AssetPath(str(root/'FungusSurface.mdl')),'mdl')
            surf.SetSourceAssetSubIdentifier('FungusSurface','mdl')
            mat.CreateSurfaceOutput('mdl').ConnectToSource(surf.CreateOutput('out',Sdf.ValueTypeNames.Token))
        with np.load(root/'surface.npz') as source:
            for i,(name,kind,_) in enumerate(model['info']):
                if kind not in ('oyster','pin'):
                    continue
                prim=stage.GetPrimAtPath(f'{station}/{name}/{kind}_{i}')
                p=np.ascontiguousarray(source[str(i)][:,:3])
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar('fungusPoint',Sdf.ValueTypeNames.Float3Array,'vertex').Set(
                    Vt.Vec3fArray.FromNumpy(p))
                crown=np.zeros(len(p),'f')
                if kind=='pin' and name.startswith('E1') and not model['info'][i][2]:
                    crown[:1932].reshape(14,138)[:,72:]=1.
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar('enokiCrown',Sdf.ValueTypeNames.FloatArray,'vertex').Set(
                    Vt.FloatArray.FromNumpy(crown))
        self.indices=np.array(fungi)
        self.rows=[]
        self.wet=[]
        self.previous_wet=np.full((len(fungi),3),np.nan,dtype=np.float32)
        for j in fungi:
            body=UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(station+'/'+names[j]))
            body.CreatePrimvar('enokiStem',Sdf.ValueTypeNames.Float,'constant').Set(float(names[j].startswith('E')))
            self.wet.append(body.CreatePrimvar('runoffContact',Sdf.ValueTypeNames.Float3,'constant'))
            self.rows.append(body.CreatePrimvar('fungusCook',Sdf.ValueTypeNames.Float3,'constant'))
        self.previous=np.full((len(fungi),3),np.nan,dtype='f')

    def update(self,state,w):
        wet=np.column_stack([w.dressing.centres[self.indices,:2],w.dressing.bound[self.indices]]).astype(np.float32)
        for i in np.flatnonzero(np.any(wet!=self.previous_wet,axis=1)):
            self.wet[i].Set(Gf.Vec3f(*wet[i].tolist()))
        self.previous_wet=wet
        values=state[self.indices[:,None],[15,16,19]]
        for j in np.flatnonzero(np.any(values!=self.previous,axis=1)):
            self.rows[j].Set(Gf.Vec3f(*values[j].tolist()))
        self.previous=values
