"""03E half fruit in a right-handed material coordinate system, SI."""
from pathlib import Path
import json,math
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Vt,Gf
WORK=Path(__file__).parent
PATH='/World/Harvest'
O=np.array([-1.604,.280,.910])
X,Y,Z=np.eye(3);I=np.eye(3);pi=np.pi
B=.022
C=np.array([0.,-.224,B+.08298])
W=np.array([-.217,-.389,B])
S={'a':np.array([0.,.115,.0]),'b':np.array([0.,.387,.0])}
NAMES=[f'wedge{i:02}' for i in range(12)]
TOOLS=['scoop','knife']
WEB=C-.019*Z
STEM=C-.078*Y-.004*Z
SEED_MASS=.0318
STEM_MASS=.00515
THETA=np.linspace(-pi/2,pi/2,13)+np.array([0,.007,.021,-.005,-.015,.024,0,-.015,.018,.002,-.018,-.006,0])
T=.5*(THETA[1:]+THETA[:-1])
def rot(v):return Rot.from_rotvec(v).as_matrix()
def direction(t):return np.array([np.sin(t),0.,-np.cos(t)])
def triangles(n,m):
    j=np.arange(n*m).reshape(n,m)[:-1,:-1].ravel()
    return np.stack((np.c_[j,j+m,j+m+1],np.c_[j,j+m+1,j+1])).reshape(-1,3).astype('i4')
def patch(v,c,rough=.33,rev=False):
    f=triangles(*v.shape[:2])
    return v.reshape(-1,3),(f[:,::-1]if rev else f),np.broadcast_to(c,v.shape).reshape(-1,3),np.broadcast_to(rough,v.shape[:-1]).ravel()
def union(items):
    ps=[];fs=[];cs=[];rs=[];n=0
    for p,f,c,r in items:
        ps.append(p);fs.append(f+n);cs.append(c);rs.append(r);n+=len(p)
    return tuple(map(np.concatenate,(ps,fs,cs,rs)))
def affine(m,A=I,v=0.):return (m[0]@A.T+v,*m[1:])
def sweep(path,rgb,rough=.3,n=56,scale=(1.,1.)):
    t=np.linspace(0,2*pi,n);r,z=np.array(path).T;r=r[:,None]
    p=np.stack((r*np.cos(t)*scale[0],r*np.sin(t)*scale[1],z[:,None]+0.*t),2)
    return patch(p,rgb,rough,True)
def vein(points,r,c,rough=.3,sides=9,flat=1.):
    v=np.asarray(points,dtype=float)
    a=np.gradient(v,axis=0);a/=np.maximum(1e-15,np.linalg.norm(a,axis=1)[:,None])
    b=np.cross(a,I[np.argmin(abs(a[0]))])
    b/=np.maximum(1e-15,np.linalg.norm(b,axis=1)[:,None]);d=np.cross(a,b)
    t=np.linspace(0,2*pi,sides)[None,:,None];r=np.broadcast_to(r,len(a))[:,None,None]
    return patch(v[:,None,:]+r*(b[:,None]*np.cos(t)+flat*d[:,None]*np.sin(t)),c,rough,True)
def fillet(length,width,corner,n=9):
    a=length*.5-corner;b=width*.5-corner
    return np.concatenate([np.array([x,y])+corner*np.stack((np.cos(t),np.sin(t)),1) for i,(x,y)in enumerate([(a,b),(-a,b),(-a,-b),(a,-b)])for t in [np.linspace(i*pi/2,(i+1)*pi/2,n)]])
def rounded(l,w,profile,c,rough=.35,r=.011):
    edge=fillet(l,w,r)
    edge=np.vstack((edge,edge[:1]))
    v=np.array([np.c_[edge*xy,edge[:,0]*0+z]for xy,z in profile])
    return patch(v,c,rough,True)
def solid(l,w,h,c,r=.004,rough=.35):
    k=min(.0011,h*.23)
    return rounded(l,w,[(.00001,0.),(.98,0.),(1.,k),(1.,h-k),(.98,h),(.00001,h)],c,rough,r)
def box(l,w,lo,hi,at=(0,0,0)):
    return np.array([[i*l*.5,j*w*.5,k]for i in [-1,1] for j in [-1,1]for k in [lo,hi]])+at
def drum(r,z0,z1,n=36):
    a=np.arange(n)*2*pi/n
    return np.vstack([np.c_[r*np.cos(a),r*np.sin(a),a*0+z]for z in (z0,z1)])
def arr(p):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p,'f4'))
def ints(p):return Vt.IntArray.FromNumpy(np.ascontiguousarray(p,'i4').ravel())
def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    n=np.cross(b-a,c-a);ids=f.ravel()
    N=np.stack([np.bincount(ids,np.repeat(ch,3),minlength=len(v))for ch in n.T],1)
    N/=np.maximum(1e-14,np.linalg.norm(N,axis=1)[:,None])
    N[(N*N).sum(1)<.01]=[0,0,1]
    return N
def shader(s,k,m):
    name=PATH+'/Looks/'+k;T=Sdf.ValueTypeNames
    mat=UsdShade.Material.Define(s,name)
    surf=UsdShade.Shader.Define(s,name+'/coat');surf.CreateIdAttr('UsdPreviewSurface')
    for field,typ,src,kind in [('diffuseColor',T.Color3f,'displayColor','float3'),('roughness',T.Float,'roughness','float')]:
        reader=UsdShade.Shader.Define(s,name+'/'+src);reader.CreateIdAttr('UsdPrimvarReader_'+kind)
        reader.CreateInput('varname',T.Token).Set(src)
        surf.CreateInput(field,typ).ConnectToSource(reader.CreateOutput('result',T.Float3 if kind=='float3'else T.Float))
    surf.CreateInput('metallic',T.Float).Set(m)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput('surface',T.Token))
def graphic(s,key,m,style='Pulp',hidden=False):
    p,f,c,r=m
    g=UsdGeom.Mesh.Define(s,key);g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    g.CreatePointsAttr().Set(arr(p));g.CreateNormalsAttr().Set(arr(normals(p,f)));g.SetNormalsInterpolation('vertex')
    g.CreateExtentAttr().Set(arr([p.min(0),p.max(0)]));g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(f),3)));g.CreateFaceVertexIndicesAttr().Set(ints(f))
    u=UsdGeom.PrimvarsAPI(g)
    u.CreatePrimvar('displayColor',Sdf.ValueTypeNames.Color3fArray,'vertex').Set(arr(c))
    u.CreatePrimvar('roughness',Sdf.ValueTypeNames.FloatArray,'vertex').Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(r,'f4')))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(UsdShade.Material.Get(s,PATH+'/Looks/'+style))
    if hidden:g.MakeInvisible()
    return g
def collider(s,key,vertices):
    hull=ConvexHull(vertices)
    ids,f=np.unique(hull.simplices.ravel(),return_inverse=True);f=f.reshape(-1,3)
    p=vertices[ids]
    a,b,c=p[f].transpose(1,0,2)
    invert=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    f[invert]=f[invert,::-1]
    g=UsdGeom.Mesh.Define(s,key)
    g.MakeInvisible();g.CreateSubdivisionSchemeAttr('none')
    g.CreatePointsAttr().Set(arr(p));g.CreateExtentAttr().Set(arr([p.min(0),p.max(0)]))
    g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(f),3)));g.CreateFaceVertexIndicesAttr().Set(ints(f))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
def surface(t,u,v):
    # t material longitude, u latitude, v passes from cut web to outer rind.
    a=11*t+.174*np.sin(4*u)+.48*np.sin(t*3+.53*u)+.039*np.cos(t*16+3*u)
    b=np.cos(u)
    rib=(1.+np.cos(a))*.5
    profile=.0772*(1.+.038*np.cos(3*t+u)*b-.062*rib**5*b+.045*np.cos(2*u-.15)*b)
    grain=(.00019*np.sin(t*91+6*np.cos(3*u))+.000081*np.sin(143*u+33*t))*(v**3)
    inside=.0451*(1+.064*np.sin(4*t+u*2)*b+.026*np.cos(13*t-u*8)*b+.021*np.cos(11*u+t*5))
    r=(v*profile+(1-v)*inside+grain)*b
    y=np.sin(u)*((1-v)*.0396+v*.0697)-.0009*b*np.sin(t+u)
    return np.stack([r*np.sin(t),y,-r*np.cos(t)],-1)
def anatomy(i):
    a,b=THETA[i:i+2]
    t=np.linspace(a,b,37)[:,None];u=np.linspace(-pi/2,pi/2,134)
    layers={}
    for q,k,rv in [(1.,'skin',False),(0.,'cavity',True)]:
        p=surface(t,u,q)
        brush=np.sin(13*t+np.sin(5*u))**6
        m=np.sin(116*t+21*u+np.sin(53*u+12*t))+.66*np.cos(39*u-91*t)+.42*np.sin(143*t+113*u)
        pat=np.sin(11*t+.15*np.sin(4*u)+.4*np.sin(t*3))
        fair=np.clip((m+2.2*pat**12+.41*np.cos(7*t)-1.22)*1.55,0,1)
        if q:
            c=np.array([.023,.074,.026])*(.85+.251*m+.47*brush)[...,None]+fair[...,None]*[.182,.218,.074]
            g=.385+.063*m-.023*fair
        else:
            c=np.array([.885,.262,.019])*(1.+.093*m+.045*pat)[...,None]
            g=.292+.054*m
        layers[k]=patch(p,np.clip(c,.006,1),g,not rv)
    v=np.r_[np.linspace(0.,.928,31),.938,.945,.956,.962,.970,.984,.994,1.][:,None]
    for k,t0 in [('left',a),('right',b)]:
        p=surface(t0,u,v)
        m=.54*np.sin(128*u+4*np.cos(12*v-3*t0))+.33*np.cos(49*u+32*v)+.18*np.sin(71*v+93*u)
        stria=.66*np.cos(51*u+6*v+np.sin(6*u+t0))+.31*np.cos(81*u-11*v+t0*5)
        taste=(.74+v*.26+.04*np.sin(7*u+t0)+.04*m)[...,None]
        c=taste*[1.,.362,.033]+stria[...,None]*[.041,.038,.011]+np.exp(-((v-.91)/.10)**2)[...,None]*[.002,.12,.078]
        skin=np.clip((v-.94)*54,0,1)[...,None]
        c=c*(1-skin)+skin*([.065,.16,.032]+.021*m[...,None])
        g=.265+.044*stria+.031*m+.159*skin[...,0]
        # Both separable sides inherit the same fibre perturbation.
        p+=np.array([np.cos(t0),0.,np.sin(t0)])*(np.sin(pi*v)*np.cos(u)*(.000089*m+.000021*stria))[...,None]
        layers[k]=patch(p,np.clip(c,.005,1),g,k=='right')
    return layers
def estimate(i):
    a,b=THETA[i:i+2];n=23
    p=surface(np.linspace(a,b,n)[:,None,None],np.linspace(-pi/2,pi/2,n*3)[None,:,None],np.linspace(0.,1.,n)[None,None,:])
    m=p[:-1,:-1,:-1]
    d0=p[1:,:-1,:-1]-m;d1=p[:-1,1:,:-1]-m;d2=p[:-1,:-1,1:]-m
    dv=abs((np.cross(d0,d1)*d2).sum(-1))
    c=m+.5*(d0+d1+d2)
    centre=(c*dv[...,None]).sum(axis=(0,1,2))/dv.sum()
    var=((c-centre)**2*dv[...,None]).sum(axis=(0,1,2))/dv.sum()
    return dv.sum(),centre,var.sum()-var
def shell(i):
    a,b=THETA[i:i+2]
    tang=np.linspace(a+.004,b-.004,6)[:,None,None]
    return [surface(tang,np.linspace(lo,hi,7)[None,:,None],np.array([.012,.993])[None,None,:]).reshape(-1,3) for lo,hi in zip(np.linspace(-1.555,1.555,7)[:-1],np.linspace(-1.555,1.555,7)[1:])]
