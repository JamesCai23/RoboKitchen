from pxr import UsdGeom as G, UsdPhysics as P, UsdShade as Sh
def _collision(prim,mat,physx):
    P.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    Sh.MaterialBindingAPI.Apply(prim).Bind(mat,Sh.Tokens.weakerThanDescendants,'physics')
    G.Imageable(prim).CreateVisibilityAttr(G.Tokens.invisible)
    G.Imageable(prim).CreatePurposeAttr(G.Tokens.guide)
    if physx is not None:
        x=physx.PhysxCollisionAPI.Apply(prim)
        x.CreateContactOffsetAttr(.00085);x.CreateRestOffsetAttr(0.)
