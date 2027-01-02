"""09E open stockpot configuration, in the new isolated stage only."""
from task.scene import PATHS
from pxr import UsdPhysics, UsdShade

def open_pot(stage):
    pot = stage.GetPrimAtPath(PATHS['pot'])
    dividers = [p for p in pot.GetAllChildren() if p.GetName().startswith("rail")]
    assert len(dividers) == 6
    for part in dividers:
        part.SetActive(False)
    # Keep the full spun pot, lip, handles, original floor and all inner walls.
    assert len([p for p in pot.GetChildren() if p.GetName().startswith("inner")]) == 48
    material = UsdShade.Material.Define(stage, "/Service/Materials/WetContact")
    wet = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    wet.CreateStaticFrictionAttr(.17)
    wet.CreateDynamicFrictionAttr(.12)
    wet.CreateRestitutionAttr(.015)
    for name,path in PATHS.items():
        if name in ('ladle','pot') or name.startswith(('carrot','potato')):
            for part in stage.GetPrimAtPath(path).GetChildren():
                if part.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(part).Bind(material,materialPurpose='physics')
