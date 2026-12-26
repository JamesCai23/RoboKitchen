"""Session-only solids in metres. All bodies are authored before attachment."""
import math
from .services import bodies

def body(stage,name,p,mass=None):
    node=bodies.body(stage,name,p,mass)
    try:
        from pxr import PhysxSchema
    except ImportError:
        return node
    bodies.report(node)
    return node

def solid(stage,node,name,p,size,color,angle=0.,contact=True,alpha=1.):
    shape=bodies.shape(stage,node,name,p,size,color,angle,contact,alpha)
    if contact:
        try:from pxr import PhysxSchema
        except ImportError:return shape
        c=PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
        c.CreateContactOffsetAttr(.00045)
        c.CreateRestOffsetAttr(0.)
    return shape

def material(stage,item,kind,color,rough,metal=0.):
    from pxr import UsdShade as U,Sdf
    path='/World/OpsMaterials/'+kind
    mat=U.Material.Get(stage,path)
    if not mat:
        mat=U.Material.Define(stage,path)
        sh=U.Shader.Define(stage,path+'/surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(color)
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(rough))
        sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(metal))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    U.MaterialBindingAPI.Apply(item.GetPrim()).Bind(mat)

def mesh(stage,parent,name,pts,faces,colors):
    from pxr import UsdGeom as G
    m=G.Mesh.Define(stage,parent.GetPath().AppendChild(name))
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorPrimvar('vertex').Set(colors)
    return m
