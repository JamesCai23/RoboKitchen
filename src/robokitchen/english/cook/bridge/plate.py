"""Shared collision authoring for movable kitchen detail meshes."""
from pxr import UsdGeom, UsdPhysics, UsdShade


def _collision(prim, mat, physx):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    collider = UsdGeom.Imageable(prim)
    collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    if physx is not None:
        shape = physx.PhysxCollisionAPI.Apply(prim)
        shape.CreateContactOffsetAttr(0.00085)
        shape.CreateRestOffsetAttr(0.0)
