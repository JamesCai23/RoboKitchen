from pxr import Gf,UsdGeom
from mechanics import E
BASE='/World/Prep/'
TOOLS=[BASE+'peeler',BASE+'knife']
def vec(x):
    return Gf.Vec3d(*map(float,x))
def matrix(q,x):
    m=Gf.Matrix4d(1.)
    m.SetRotate(Gf.Matrix3d(*q.T.ravel().astype(float).tolist()))
    m.SetTranslateOnly(vec(x));return m
def xf(p,x,r=E):
    b=UsdGeom.Xformable(p)
    op=b.MakeMatrixXform()
    op.Set(matrix(r,x))
    return op
