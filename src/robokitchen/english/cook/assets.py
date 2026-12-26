"""Verified data-only prototypes. Only the USD session layer receives overrides."""
import hashlib
import json
from pathlib import Path
from ._bindings import INSTANCES,MODELS

_root=None
_checked={}
_loaded={}


def configure(root=None):
    global _root
    if root is None:
        from ...data import root as data_root
        root=data_root()
    _root=Path(root).expanduser().resolve()
    _checked.clear()
    _loaded.clear()


def used(key):
    return _loaded.get(key,{})


def model(asset_id):
    if _root is None:
        configure()
    if asset_id not in _checked:
        folder=_root/'assets'/asset_id
        meta=folder/'metadata.json'
        usd=folder/'model.usdc'
        if any(not f.resolve().is_relative_to(_root) for f in (meta,usd)):
            raise ValueError(f'Asset path escapes data root: {asset_id}')
        digest=hashlib.sha256(meta.read_bytes()).hexdigest()
        if digest!=MODELS[asset_id]:
            raise ValueError(f'Unexpected asset metadata: {asset_id}')
        info=json.loads(meta.read_bytes())
        if (info['asset_id']!=asset_id or info['default_prim']!='/Asset'
                or info['units']!=dict(length='m',mass='kg',time='s',up='Z',scale=1)
                or info['model']!=usd.name or hashlib.sha256(usd.read_bytes()).hexdigest()!=info['sha256']):
            raise ValueError(f'Invalid asset: {asset_id}')
        if 'geometry_asset' in info:
            shared=info['geometry_asset']
            if shared not in MODELS or shared == asset_id:
                raise ValueError(f'Invalid shared model for {asset_id}')
            geometry=_root/'assets'/shared/'model.usdc'
            if (not geometry.resolve().is_relative_to(_root)
                    or hashlib.sha256(geometry.read_bytes()).hexdigest()!=info['geometry_sha256']):
                raise ValueError(f'Invalid shared geometry for {asset_id}')
        _checked[asset_id]=str(usd),info
    return _checked[asset_id]


def attach(stage,key,name):
    """Reference the prototype, retain only live transforms, state and overrides.

    Match topology before dropping local mesh data. Physics settings, authored
    joints, runtime contact reports, mutable fields and instance transforms
    remain session opinions. Never touches the room or prototype on disk.
    """
    from pxr import Usd,UsdPhysics
    import numpy as np
    layer=stage.GetSessionLayer()
    if stage.GetEditTarget().GetLayer()!=layer:
        raise RuntimeError('Cook requires the session layer')
    asset_id=INSTANCES[key][name]
    file,info=model(asset_id)
    owner=stage.GetPrimAtPath('/World/'+name)
    if not owner or not owner.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f'Missing controller body {name}')
    if not np.isclose(UsdPhysics.MassAPI(owner).GetMassAttr().Get(),info['mass_kg'],rtol=1e-5) and not name.startswith('ENRound'):
        raise ValueError(f'Mass mismatch for {name}')
    before={str(p.GetPath()) for p in Usd.PrimRange(owner) if p.HasAPI(UsdPhysics.CollisionAPI)}
    expected={str(owner.GetPath())+c['path'][6:] for c in info['collision']}
    if before!=expected:
        raise ValueError(f'Collision topology mismatch for {name}')
    if not owner.GetReferences().AddReference(file, '/Asset'):
        raise RuntimeError(f'Failed to load {name}')
    # A shared mesh is authored in the referenced sublayer, below the entry point.
    geometry_file=str(_root/'assets'/info.get('geometry_asset',asset_id)/'model.usdc')
    removed=0
    # Look at the composed stack. Only remove a duplicate local opinion when
    # the next opinion comes from the verified geometry layer and is numerically identical.
    for prim in Usd.PrimRange(owner):
        for field in ('faceVertexCounts','faceVertexIndices','points','normals','extent','radius','size'):
            attr=prim.GetAttribute(field)
            if not attr:
                continue
            specs=attr.GetPropertyStack()
            if (len(specs)<2 or specs[0].layer!=layer or specs[1].layer.realPath!=geometry_file
                    or not specs[0].HasDefaultValue() or not specs[1].HasDefaultValue()):
                continue
            if np.array_equal(specs[0].default,specs[1].default):
                if not prim.RemoveProperty(field) or attr.Get() is None:
                    raise RuntimeError(f'Could not compose {name}.{field}')
                removed+=1
    if not removed:
        raise RuntimeError(f'No prototype geometry for {key}/{name}')
    _loaded.setdefault(key,{})[name]=dict(asset_id=asset_id,sha256=info['sha256'],
                                        inherited_geometry_fields=removed)


def install(stage,key):
    for name in INSTANCES[key]:
        if not (key=='07C1' and name.startswith('ENRound')):
            attach(stage,key,name)
