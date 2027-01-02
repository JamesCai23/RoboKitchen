"""OpenUSD bridge. CPU host owns the DOFs. Isaac can consume these as kinematic colliders."""
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdShade as Sh,UsdPhysics as Ph,Gf,Sdf,Vt,UsdLux
from .lens import Camera
from .host import *
from pxr import UsdGeom as G
ASSET=Path(__file__).with_name('island.usdc')
def path(o):return '/Island/'+o
def xf(P,R):
    T=np.eye(4);T[:3,:3]=R.T;T[3,:3]=P*.001
    return Gf.Matrix4d(T.tolist())
