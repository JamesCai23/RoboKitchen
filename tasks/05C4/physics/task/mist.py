"""Native RTX participating medium for the skillet's moisture column."""
from pathlib import Path
import numpy as np

from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

class PanFilm:
    def __init__(self, stage, station, model):
        material=UsdShade.Material.Define(stage,station+'/Looks/SkilletFilm')
        shader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('Dielectric'))
        shader.SetSourceAsset(Sdf.AssetPath(str(Path(__file__).with_name('LiquidFilm.mdl').resolve())),'mdl')
        shader.SetSourceAssetSubIdentifier('LiquidFilm','mdl')
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.CreateOutput('out',Sdf.ValueTypeNames.Token))
        self.liquids={}
        self.previous={}
        import numpy as np
        from pxr import Vt
        with np.load(Path(__file__).with_name('surface.npz')) as source:
            for m,(name,kind,gate) in enumerate(model['info']):
                if gate!='pool':
                    continue
                prim=stage.GetPrimAtPath(f'{station}/{name}/{kind}_{m}')
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
                attrs=UsdGeom.PrimvarsAPI(prim)
                self.liquids[name]=attrs.CreatePrimvar('liquidOptics',Sdf.ValueTypeNames.Float3,'constant')
                rho=np.linalg.norm(source[str(m)][:,:2],axis=1)/(.103 if name=='pan' else .080)
                depth=np.ascontiguousarray(1.-.99*rho**8,'f')
                attrs.CreatePrimvar('meniscusDepth',Sdf.ValueTypeNames.FloatArray,'vertex').Set(Vt.FloatArray.FromNumpy(depth))

    def update(self,world,state,indices):
        for name,attr in self.liquids.items():
            s=state[indices[name]]
            path=float(s[46])
            mixture=world.stoves[name]['liquid']
            total=max(1.e-9,sum(mixture.values()))
            colourant=(mixture['soy_sauce']+.38*mixture['chuck_steak'])/total
            composition=Gf.Vec3f(path,colourant,mixture['salted_butter']/total)
            if composition!=self.previous.get(name):
                attr.Set(composition)
                self.previous[name]=composition

class Mist:
    def __init__(self, stage, station):
        path = station + '/condensate'
        domain = UsdGeom.Mesh.Define(stage, path)
        # These faces bound the medium for ray traversal. The material
        # transmits at the boundary and scatters only within the volume.
        points = [(x, y, z) for z in (0., .24) for y in (-.22, .22) for x in (-.22, .22)]
        domain.CreatePointsAttr(points)
        domain.CreateFaceVertexCountsAttr([4] * 6)
        domain.CreateFaceVertexIndicesAttr([0,2,3,1, 4,5,7,6, 0,1,5,4,
                                           2,6,7,3, 0,4,6,2, 1,3,7,5])
        domain.CreateSubdivisionSchemeAttr('none')
        UsdGeom.PrimvarsAPI(domain).CreatePrimvar('isVolume', Sdf.ValueTypeNames.Bool).Set(True)
        self.position = domain.AddTranslateOp()
        self.visibility = domain.CreateVisibilityAttr()
        self.densities = [None] * 12
        self.visible = None
        self.distance = None
        self.origin = None
        mat = UsdShade.Material.Define(stage, station + '/Looks/CookingMist')
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Medium'))
        self.grid = None
        mdl = Path(__file__).with_name('SkilletMist.mdl').resolve()
        module = 'SkilletMist'
        shader.SetSourceAsset(Sdf.AssetPath(str(mdl)), 'mdl')
        shader.SetSourceAssetSubIdentifier(module, 'mdl')
        out = shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput('mdl').ConnectToSource(out)
        mat.CreateVolumeOutput('mdl').ConnectToSource(out)
        UsdShade.MaterialBindingAPI.Apply(domain.GetPrim()).Bind(mat)
        # Volume scattering is evaluated between surface hits. Bind the
        # actual transported field to the medium itself.
        self.cells = [shader.CreateInput('water'+str(i), Sdf.ValueTypeNames.Float3)
                      for i in range(12)]
        self.centres = [shader.CreateInput('emitter'+str(i), Sdf.ValueTypeNames.Float3)
                        for i in range(3)]
        self.centres_old = [None]*3
        self.lift = shader.CreateInput('vapourLift', Sdf.ValueTypeNames.Float)

    def update(self, origin, grams, centres, lift, tick):
        if origin != self.origin:
            self.position.Set(Gf.Vec3d(*origin))
            self.origin = origin
        for i, (xy,attr) in enumerate(zip(centres,self.centres)):
            offset = Gf.Vec3f(float(xy[0]-origin[0]),float(xy[1]-origin[1]),0.)
            if offset != self.centres_old[i]:
                self.centres_old[i]=offset
                attr.Set(offset)
        for i, cell in enumerate(self.cells):
            # Grams in 20 mm bins to kg per metre.
            row=i//4;start=3*(i%4)
            density = Gf.Vec3f(*(float(v)*.05 for v in grams[row,start:start+3]))
            if self.densities[i] != density:
                cell.Set(density)
                self.densities[i] = density
        visible = any(any(v != 0. for v in group) for group in self.densities)
        if self.visible != visible:
            self.visibility.Set('inherited' if visible else 'invisible')
            self.visible = visible
        if self.distance != lift:
            self.lift.Set(float(lift))
            self.distance = lift
