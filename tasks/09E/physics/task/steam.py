"""A calibrated scattering volume for the condensing warm boundary layer."""
from pathlib import Path
import math
import numpy as np
from pxr import UsdVol,UsdGeom,UsdShade,Sdf,Gf
from .scene import POT,ROOM,vec
REFERENCE_MASS=.58*.03e-3*(np.pi*.182**2)*3.8e-5*(610.8*np.exp(17.27*74/(237.3+74))-1280)
EXTINCTION_M2_KG=3*2/(4*1000*5e-6)
class Vapour:
    def __init__(self,s):
        # omni.volume is an explicit part of this Kit experience.
        import openvdb
        gridfile=Path('steam_density.vdb').resolve()
        if not gridfile.exists():
            cell=.004
            i,j,k=np.mgrid[-38:39,-38:39,0:44]
            x=i*cell;y=j*cell;z=k*cell
            # Plumes merge from small convection cells and entrain cooler room air.
            d=np.zeros_like(z)
            for ax,ay in [(-.064,-.018),(.041,.027),(.009,-.077),(-.034,.067),(.088,-.018)]:
                w=.026+.17*z
                cx=ax+.24*z+.009*np.sin(48*z+ax*23);cy=ay+.011*np.sin(54*z+ay*41)
                d+=np.exp(-((x-cx)**2+(y-cy)**2)/(2*w*w))*np.exp(-z/.052)*(.026/w)**2
            d*=np.clip(z/.008,0,1)
            d/=max(d.sum()*cell**3,1e-9)
            d*=REFERENCE_MASS*EXTINCTION_M2_KG
            g=openvdb.FloatGrid();g.gridClass=openvdb.GridClass.FOG_VOLUME;g.name='density';g.transform=openvdb.createLinearTransform(cell)
            g.copyFromArray(np.ascontiguousarray(d.astype('f')),ijk=(-38,-38,0),tolerance=.000001)
            openvdb.write(str(gridfile),grids=[g])
        v=UsdVol.Volume.Define(s,'/Service/Vapour')
        field=UsdVol.OpenVDBAsset.Define(s,'/Service/Vapour/Density')
        field.CreateFilePathAttr(Sdf.AssetPath(str(gridfile)))
        field.CreateFieldNameAttr('density');v.CreateFieldRelationship('density',field.GetPath())
        mat=UsdShade.Material.Define(s,'/Service/Materials/Vapour')
        sh=UsdShade.Shader.Define(s,'/Service/Materials/Vapour/Medium')
        import sys
        mdl=next(Path(sys.prefix).glob('lib/python*/site-packages/isaacsim/kit/mdl/core/Volume/OmniVolumeDensity.mdl'))
        sh.SetSourceAsset(Sdf.AssetPath(str(mdl)),'mdl');sh.SetSourceAssetSubIdentifier('OmniVolumeDensity','mdl')
        sh.CreateInput('volume_density_texture',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(gridfile)))
        sh.CreateInput('volume_albedo',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.995,.996,.997))
        self.strength=sh.CreateInput('volume_density_scale',Sdf.ValueTypeNames.Float)
        self.strength.Set(1.)
        sh.CreateInput('directional_bias',Sdf.ValueTypeNames.Float).Set(.68)
        sh.CreateOutput('out',Sdf.ValueTypeNames.Token)
        mat.CreateVolumeOutput('mdl').ConnectToSource(sh.ConnectableAPI(),'out')
        UsdShade.MaterialBindingAPI.Apply(v.GetPrim()).Bind(mat)
        self.translate=v.AddTranslateOp();self.translate.Set(vec(POT+[0,0,.09]))
        self.scale=v.AddScaleOp();self.scale.Set(Gf.Vec3f(1))
        self.mass=REFERENCE_MASS;self.drift=np.zeros(2)
        self.dz=.019;self.heights=(np.arange(8)+.5)*self.dz
        self.temperature=ROOM+(74.-ROOM)*(.20/(.20+4.2*self.dz))**(np.arange(8)+1)
        self.bath_C=74.;self.strain=0.
    def step(self,evap_g,ambient,velocity,dt):
        # 3% of evaporated water condenses into suspended 5-micron droplets in
        # this warm mixed layer. Decay is mixing and re-evaporation in room air.
        upstream=np.r_[ambient,self.temperature[:-1]]
        self.temperature+=dt*(.20/self.dz*(upstream-self.temperature)+4.2*(ROOM-self.temperature))
        self.bath_C=ambient
        self.mass=self.mass*math.exp(-dt/.58)+evap_g*.03e-3
        self.drift+=(velocity[:2]*.11-self.drift/.50)*dt
    def publish(self,pos):
        self.translate.Set(vec(pos+[*self.drift,0.]))
        # A fixed calibrated extinction field advects with the air. Stretch the
        # buoyant layer as the bath cools; its volume integral tracks condensate.
        height=np.clip(np.sqrt(max(.001,self.bath_C-ROOM)/(74.-ROOM)),.22,1.4)
        spread=math.sqrt(max(1e-9,self.mass/REFERENCE_MASS)/height)
        self.scale.Set(Gf.Vec3f(spread,spread,height))
