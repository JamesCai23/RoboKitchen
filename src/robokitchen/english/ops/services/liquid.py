"""Project helper extracted from services/liquid.py."""
import math
import numpy as np
from scipy.spatial import ConvexHull

ROOT='/World/ReviewFlow'

def vessel(r0,r1,bottom,top,n=40):
    a=np.arange(n)*2.*math.pi/n
    v=np.stack([np.cos(a),np.sin(a)],axis=1)
    base=np.column_stack([r0*v,np.full(n,bottom)])
    rim=np.column_stack([r1*v,np.full(n,top)])
    p=np.vstack([base,rim])
    i=np.arange(n)
    edges=np.vstack([np.column_stack([i,(i+1)%n]),np.column_stack([i+n,(i+1)%n+n]),np.column_stack([i,i+n])])
    return p,edges

def surface(vessel,rot,volume_ml):
    if volume_ml<.05:
        return None
    p,edges=vessel
    height=p@rot[2]
    lo,hi=height.min(),height.max()
    i,j=edges.T
    def clip(h):
        inside=height<=h
        sel=inside[i]!=inside[j]
        a,b=i[sel],j[sel]
        part=(h-height[a])/(height[b]-height[a])
        return np.vstack((p[inside],p[a]+part[:,None]*(p[b]-p[a])))
    goal=volume_ml*1.e-6
    for _ in range(18):
        mid=.5*(lo+hi)
        points=clip(mid)
        hull=ConvexHull(points)
        if hull.volume>goal:
            hi=mid
        else:
            lo=mid
    f=hull.simplices.copy()
    a,b,c=points[f].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(axis=1)<0.
    f[flip]=f[flip][:,::-1]
    return points,f,mid

def lowest(p,R,radius,height):
    down=-R[2,:2]
    lateral=down/max(1.e-7,np.linalg.norm(down))
    return p+R@np.r_[radius*lateral,height]

def stream(source,landing,flow_ml_s,direction=(0.,0.),v0=.38):
    """An incompressible free jet narrows as gravity accelerates it."""
    if flow_ml_s<.1 or landing>=source[2]-.0005:
        return None
    speed=math.sqrt(v0*v0+2.*9.81*(source[2]-landing))
    t=np.linspace(0.,(speed-v0)/9.81,20)
    z=source[2]-v0*t-4.905*t*t
    h=source[:2]+t[:,None]*np.asarray(direction)
    radius=np.sqrt(flow_ml_s*1.e-6/(math.pi*(v0+9.81*t)))
    angle=np.arange(16)*math.pi/8.
    pts=np.zeros((len(t),16,3))
    pts[:,:,:2]=h[:,None,:]+radius[:,None,None]*np.column_stack([np.cos(angle),np.sin(angle)])
    pts[:,:,2]=z[:,None]
    faces=[]
    for i in range(len(t)-1):
        for j in range(16):
            a=16*i+j
            b=16*i+(j+1)%16
            faces.extend([[a,a+16,b],[b,a+16,b+16]])
    return pts.reshape(-1,3),np.array(faces,dtype=np.int32)

def material(stage,name,colour,opacity):
    from pxr import UsdShade,Gf,Sdf
    mat=UsdShade.Material.Define(stage,ROOT+'/'+name)
    shader=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild('Preview'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.112)
    shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.334)
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat
