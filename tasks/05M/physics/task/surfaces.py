"""Formed contact surfaces for native vessel assemblies and the channelled mat."""
import math
from pxr import Gf,UsdGeom as U,UsdPhysics as P,UsdShade as Sh,Vt
import numpy as np
from .spec import *

def solid_properties(mesh):
    """Signed tetrahedra of a closed mesh, in its body coordinates and SI units."""
    p=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    first=np.r_[0,np.cumsum(counts)[:-1]]
    triangles=[]
    for j in range(1,int(max(counts))-1):
        index=first[counts>j+1]
        triangles.append(np.stack((faces[index],faces[index+j],faces[index+j+1]),axis=1))
    xyz=p[np.vstack(triangles)]
    a,b,c=xyz.transpose(1,0,2)
    signed=np.einsum('ij,ij->i',a,np.cross(b,c))/6.
    volume=float(signed.sum())
    if volume<=0:raise ValueError('Invalid oriented solid '+str(mesh.GetPath()))
    total=xyz.sum(1)
    center=(signed@total)/(4*volume)
    second=(np.einsum('i,ij,ik->jk',signed,total,total)+np.einsum('i,ivj,ivk->jk',signed,xyz,xyz))/(20*volume)
    covariance=second-np.outer(center,center)
    return volume,center,np.trace(covariance)*np.eye(3)-covariance

def set_mass_properties(root,properties,mass):
    from scipy.spatial.transform import Rotation
    volume,center,specific_inertia=properties
    diagonal,axes=np.linalg.eigh(mass*specific_inertia)
    if np.any(diagonal<=0):raise ValueError('Nonpositive principal inertia')
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    quat=Rotation.from_matrix(axes).as_quat()
    api=P.MassAPI.Apply(root.GetPrim())
    api.CreateMassAttr(float(mass));api.CreateCenterOfMassAttr(Gf.Vec3f(*center.tolist()))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal.tolist()))
    api.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3].tolist())))

def physical_material(s,name,static,dynamic,restitution):
    m=Sh.Material.Define(s,'/World/WashLooks/'+name)
    p=P.MaterialAPI.Apply(m.GetPrim())
    p.CreateStaticFrictionAttr(static);p.CreateDynamicFrictionAttr(dynamic);p.CreateRestitutionAttr(restitution)
    return m

def wedge(s,path,theta,half,profile,mat):
    p=U.Mesh.Define(s,path)
    p.ClearXformOpOrder();p.MakeInvisible()
    pts=[(r*math.cos(a),r*math.sin(a),z) for a in [theta-half,theta+half] for r,z in profile]
    count=len(profile);faces=[list(range(count-1,-1,-1)),list(range(count,2*count))]
    faces.extend([j,(j+1)%count,(j+1)%count+count,j+count] for j in range(count))
    p.CreatePointsAttr(pts);p.CreateFaceVertexCountsAttr([len(f) for f in faces])
    p.CreateFaceVertexIndicesAttr([v for f in faces for v in f]);p.CreateSubdivisionSchemeAttr('none')
    P.CollisionAPI.Apply(p.GetPrim());P.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr('convexHull')
    Sh.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat,materialPurpose='physics')

def vessel(s,path,i,mat,porcelain=None):
    root=s.GetPrimAtPath(path)
    rims=[c for c in root.GetChildren() if c.GetName().startswith('rim') and c.HasAPI(P.CollisionAPI)]
    n=len(rims)
    if i<2:
        profile=[(.029,.001),(.032,.003),(.036,.104),(.0344,.104),(.0306,.010),(.028,.006)];foot=.031
        for j,p in enumerate(sorted(rims,key=lambda p:p.GetName())):
            wedge(s,str(p.GetPath()),j*2*pi/n,pi/n,profile,mat)
    else:
        foot=.034
        # Each convex wall section follows one flute. Use the actual vertices
        # through the rounded shoulder and both edges of the flat glazed lip.
        # The bottom disk still carries the upright vessel on the cart.
        from scipy.spatial import ConvexHull
        rings=np.asarray(porcelain.GetPointsAttr().Get()).reshape(-1,120,3)
        names=sorted(str(p.GetPath()) for p in rims)
        names.extend(path+'/rim%02d'%j for j in range(n,24))
        for j,name in enumerate(names):
            points=rings[4:15,(5*j+np.arange(6))%120].reshape(-1,3).copy()
            hull=ConvexHull(points)
            tri=hull.simplices.copy()
            a,b,c=points[tri].transpose(1,0,2)
            reverse=np.sum(np.cross(b-a,c-a)*hull.equations[:,:3],axis=1)<0
            tri[reverse]=tri[reverse,::-1]
            mesh=U.Mesh.Define(s,name)
            mesh.ClearXformOpOrder();mesh.MakeInvisible()
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexCountsAttr([3]*len(tri))
            mesh.CreateFaceVertexIndicesAttr(tri.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr('none')
            prim=mesh.GetPrim()
            P.CollisionAPI.Apply(prim)
            P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
            Sh.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose='physics')
    disk=U.Cylinder.Get(s,path+'/disk');disk.CreateRadiusAttr(foot)
    Sh.MaterialBindingAPI.Apply(disk.GetPrim()).Bind(mat,materialPurpose='physics')

def mat(s,visual,physical):
    from .scene import bind,block
    x,y,top=MAT
    # Moulded exterior has softened corners and ridges that blend into its border.
    nx,ny=40,158
    u,v=np.meshgrid(np.linspace(-1.,1.,nx),np.linspace(-1.,1.,ny))
    xx=.125*u*(1-.04*np.maximum(0.,(abs(v)-.92)/.08)**2)
    yy=.155*v*(1-.035*np.maximum(0.,(abs(u)-.91)/.09)**2)
    t=np.clip((.12-np.abs(xx))/.006,0.,1.)*np.clip((.150-np.abs(yy))/.006,0.,1.)
    ridge=(.5+.5*np.cos((yy/.0115-0.5)*2*pi))**2
    z=.916+.008*t*ridge
    pts=np.column_stack(((x+xx).ravel(),(y+yy).ravel(),z.ravel()))
    a=np.arange((ny-1)*nx,dtype='i').reshape(ny-1,nx)[:,:-1].ravel()
    quads=np.stack((a,a+1,a+1+nx,a+nx),axis=1)
    edge=np.r_[np.arange(nx),np.arange(2*nx-1,nx*ny,nx),np.arange(nx*ny-2,(ny-1)*nx-1,-1),np.arange((ny-2)*nx,0,-nx)]
    bottom=pts[edge].copy();bottom[:,2]=.910
    side=np.stack((edge,len(pts)+np.arange(len(edge)),len(pts)+(np.arange(len(edge))+1)%len(edge),np.roll(edge,-1)),1)
    faces=np.concatenate((quads,side))
    p=U.Mesh.Define(s,'/World/Mat/Moulding')
    p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate((pts,bottom)).astype('f')))
    p.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype('i')))
    p.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),4,dtype='i')))
    p.CreateSubdivisionSchemeAttr('none');bind(p,visual)
    # Static triangle contacts on the actual top avoid bridging the drainage channels.
    P.CollisionAPI.Apply(p.GetPrim())
    Sh.MaterialBindingAPI.Apply(p.GetPrim()).Bind(physical,materialPurpose='physics')

def surface_finish(s,shape,kind,variant,roughness):
    """Manufacturing-scale roughness, in the object's own physical coordinates."""
    from pathlib import Path
    from pxr import Sdf
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    mesh=U.Mesh(shape.GetPrim());points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    xy=points[:,:2];lo=xy.min(0);extent=np.maximum(1e-6,xy.max(0)-lo)
    st=(xy-lo)/extent
    U.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,U.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(st.astype('f')))
    m=Sh.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    shader=Sh.Shader.Get(s,m.GetPath().AppendChild('Surface'))
    uv=Sh.Shader.Define(s,m.GetPath().AppendChild('Coordinates'));uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    size=512
    x,y=np.meshgrid((np.arange(size)+.5)/size,(np.arange(size)+.5)/size)
    rng=np.random.default_rng(5010+variant)
    grain=rng.normal(size=(size,size))
    if kind=='spun':
        r=np.hypot((x-.5)*extent[0],(y-.5)*extent[1])
        angle=np.arctan2(y-.5,x-.5)
        # Circular draw marks at 0.62 and 1.15 mm spacing. Broken sectors model
        # polishing with a cloth, leaving anisotropic bands around the turned lip.
        scuff=.5+.5*np.cos(3*angle+4*np.sin(2*angle+variant))
        rough=roughness+scuff*(.049*np.sin(2*pi*r/.00062)+.029*np.sin(2*pi*r/.00115))+.016*grain
    elif kind=='glaze':
        rough=roughness+.014*grain+.047*gaussian_filter(grain,2)
        # Isolated firing pinholes in the fired surface.
        rough+=.15*gaussian_filter((rng.random((size,size))>.9991).astype(float),.55)
    else:
        rough=roughness+.04*grain+.055*gaussian_filter(grain,1.2)
    filename=kind+str(variant)+'_roughness.png'
    file=Path(s.GetRootLayer().realPath).parent/filename
    Image.fromarray(np.rint(255*np.clip(rough,.02,.96)).astype('uint8')).save(file)
    tex=Sh.Shader.Define(s,m.GetPath().AppendChild('MicroRoughness'))
    tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./'+filename))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    shader.GetInput('roughness').ConnectToSource(tex.ConnectableAPI(),'r')
