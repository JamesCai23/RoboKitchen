"""Metric surface geometry. All food vertices are in persistent material coordinates."""
import numpy as np
from scipy.spatial import cKDTree
from pxr import Gf, UsdGeom as G, UsdShade, Sdf, Vt

ORIGIN = np.array([-1.60, -1.42, .91])
PAN = np.array([.172, .445, .017])
BOWL = np.array([.005, -.284, .012])
CURD = np.array([.052, .035, .018])
ALLIUM = np.array([-.072, .052, .018])
ROOM = 21.
rng = np.random.default_rng(7031)


def vec(p):
    return Gf.Vec3d(*map(float, p))


def material(stage, name, color, roughness=.38, metal=0., vertex=False):
    path = '/World/DishLooks/' + name
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + '/coat')
    sh.CreateIdAttr('UsdPreviewSurface')
    tint = sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
    tint.Set(Gf.Vec3f(*color))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metal)
    sh.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.39)
    if vertex:
        read = UsdShade.Shader.Define(stage, path + '/grains')
        read.CreateIdAttr('UsdPrimvarReader_float3')
        read.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
        tint.ConnectToSource(read.ConnectableAPI(), 'result')
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return mat


def mesh(stage, path, points, faces, mat=None, colors=None):
    shape = G.Mesh.Define(stage, path)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype='f')))
    faces = np.asarray(faces, dtype=np.int32)
    shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), faces.shape[1], 'i')))
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten()))
    shape.CreateDoubleSidedAttr(True)
    shape.CreateSubdivisionSchemeAttr('none')
    if colors is not None:
        shape.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors, dtype='f')))
    if mat:
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    return shape


def grid_faces(n, m, reverse=False):
    a = np.arange(n*m).reshape(n, m)[:-1, :-1].ravel()
    q = np.column_stack((a, a+m, a+m+1, a+1))
    return q[:, ::-1] if reverse else q


def lathe(profile, n=96):
    a = np.arange(n+1)*2*np.pi/n
    p = np.array([[r*np.cos(a), r*np.sin(a), np.full(n+1, z)] for r,z in profile])
    return p.transpose(0,2,1).reshape(-1,3), grid_faces(len(p), n+1, True)


# Pores are sampled once throughout the block; matching fracture planes query the same field.
PORES = rng.uniform([-.047,-.061,-.003],[.047,.061,.038],(39000,3))
RADII = rng.uniform(.00032,.00124,len(PORES))
TREE = cKDTree(PORES)


def curd_surface(i):
    size = np.array([.085,.104,.034])
    lo = np.array([(i%2-1)*size[0]/2, (i//2-2)*size[1]/4, 0.])
    edge = size / [2,4,1]
    center = lo+edge/2
    points, faces, colors = [], [], []
    for axis in range(3):
        u,v = (axis+1)%3,(axis+2)%3
        for side in (0,1):
            n,m = int(edge[u]/.00081)+1,int(edge[v]/.00081)+1
            x,y = np.meshgrid(np.linspace(0,1,n), np.linspace(0,1,m), indexing='ij')
            p = np.tile(lo,(n*m,1))
            p[:,u] += x.ravel()*edge[u]
            p[:,v] += y.ravel()*edge[v]
            p[:,axis] += side*edge[axis]
            ds,idx = TREE.query(p)
            cavity = np.maximum(0,1-(ds/RADII[idx])**2)
            rough = .00018*np.sin(3200*p[:,u]+1.3*np.sin(2460*p[:,v]))
            outer = abs(abs(p[0,axis]-(size[2]/2 if axis==2 else 0))-size[axis]/2)<1e-7
            sign = 2*side-1
            grain = (.75 if outer else 1.0)*cavity
            p[:,axis] += rough + (-sign if outer else 1)*.00105*grain
            # Round the pressed outside of the parent, preserving common internal coordinates.
            mid = [0.,0.,size[2]/2]
            relative = p-mid
            inner = np.clip(relative,-size/2+.0028,size/2-.0028)
            rim = relative-inner
            p = np.asarray(mid)+inner+rim*np.minimum(1,.0028/np.maximum(1e-9,np.linalg.norm(rim,axis=1)))[:,None]
            noise = .019*np.sin(1801*p[:,u]+.9*np.cos(2411*p[:,v]))+.009*np.sin(5700*p[:,v])
            c = np.array([.89,.818,.635])[None,:]*(1+noise-.37*grain)[:,None]
            faces.append(grid_faces(n,m,not side)+sum(map(len,points)))
            points.append(p-center)
            colors.append(c)
    return center,edge,np.vstack(points),np.vstack(faces),np.vstack(colors)


def onion_surface(i, count=12):
    a,b=(i-count/2)*.007,(i+1-count/2)*.007
    cx=(a+b)/2
    rad=.0421
    def height(x):
        return np.sqrt(np.maximum(1e-7,1-(x/rad)**2))
    # Nested translucent scales wrap over the dome, with distinct laminae on cut ends.
    angle=np.linspace(0,np.pi,73)
    xs=np.linspace(a,b,9)
    xyz=[]; faces=[]; colors=[]
    def patch(points, pigments, rev):
        faces.append(grid_faces(*points.shape[:2],rev)+sum(map(len,xyz)))
        xyz.append(points.reshape(-1,3)); colors.append(pigments.reshape(-1,3))
    for x in (a,b):
        rr,theta=np.meshgrid(np.linspace(.001,1,73),angle,indexing='ij')
        r=height(x)*rr
        p=np.stack((np.full_like(r,x-cx),.044*r*np.cos(theta),.043*r*np.sin(theta)),axis=-1)
        band=.5+.5*np.cos(2*np.pi*8*(rr+.016*np.sin(3*theta)))
        c=np.array([.86,.84,.61])*(1-.38*band**8)[...,None]
        patch(p,c,x==a)
    x,theta=np.meshgrid(xs,angle,indexing='ij')
    r=height(x)*(1+.009*np.cos(11*theta))
    p=np.stack((x-cx,.044*r*np.cos(theta),.043*r*np.sin(theta)),axis=-1)
    c=np.array([.68,.73,.39])*(.93+.065*np.sin(40*theta+x*65))[...,None]
    patch(p,c,False)
    return cx,np.vstack(xyz),np.vstack(faces),np.vstack(colors)


def meat_surface(i):
    rand=np.random.default_rng(190+i)
    u,v=np.meshgrid(np.linspace(-1,1,62),np.linspace(-1,1,21),indexing='ij')
    phase=rand.uniform(0,6.28,5)
    length=rand.uniform(.028,.032); width=rand.uniform(.011,.015)
    edge=(.62+.4*(1-u**2))*(1+.13*np.sin(5*u+phase[0])+.06*np.sin(15*u+phase[1]))
    x=length*u+.003*np.sin(4*v+u+phase[2])
    y=width*v*edge+.005*np.sin(4*u+phase[0])
    folds=.004*np.sin(7*u+2*v+phase[1])+.0028*np.sin(11*u-4*v+phase[3])
    z=folds-folds.min()+.0014*np.cos(5*v+phase[2])
    fat=np.clip((np.sin(5*v+1.6*np.sin(3*u+phase[3])+phase[0])-.71)*5,0,1)
    fibres=.88+.095*np.sin(75*v+3*np.sin(4*u+phase[1]))+.046*np.cos(112*v+u*9)
    lean=np.array([.37,.041,.048])*fibres[...,None]
    c=lean*(1-fat[...,None])+np.array([.82,.61,.49])*fat[...,None]
    p=np.stack((x,y,z),axis=-1).reshape(-1,3)
    outline=np.r_[np.arange(0,62*21,21),np.arange(61*21+1,62*21),np.arange(61*21-1,19,-21),np.arange(19,0,-1)]
    q=grid_faces(62,21)
    shell=np.column_stack((outline,np.roll(outline,-1),np.roll(outline,-1)+len(p),outline+len(p)))
    return np.vstack((p,p-[0,0,.0022])),np.vstack((q,q[:,::-1]+len(p),shell)),np.tile(c.reshape(-1,3),(2,1)),np.tile(fat.ravel(),2)


def laminae(i):
    """Eight closed onion scales, sharing the cutting planes of the parent."""
    patches=[];pigment=[];relaxed=[];faces=[]
    rng=np.random.default_rng(594+i)
    cx=(i-5.5)*.007
    def patch(points,c,d,rev):
        faces.append(grid_faces(*points.shape[:2],rev)+sum(map(len,patches)))
        patches.append(points.reshape(-1,3));pigment.append(c.reshape(-1,3))
        relaxed.append(d.reshape(-1,3))
    for j in range(8):
        phase,lean,skew,sag=rng.uniform(0,2*np.pi,4)
        def scale(x,r,t,cut):
            ring=(j+.04+.94*r)/8
            # Scale undulation and grain live in the shared parent, so the
            # two cut faces see a matching lamina on either side of a seam.
            rho=ring+.012*np.sin(3*t+53*x)*np.sin(np.pi*ring)
            extent=np.sqrt(np.maximum(1.e-7,1-(x/.0421)**2))
            y=.044*rho*extent*np.cos(t);z=.043*rho*extent*np.sin(t)
            p=np.stack((x-cx,y,z),axis=-1)
            membrane=.5+.5*np.cos(12*t+119*x+j*2.8)
            line=.5+.5*np.sin(1700*x+3*np.cos(5*t+j))
            tint=[.875,.84,.62] if cut else [.72,.734,.43] if j==7 else [.87,.82,.58]
            c=np.array(tint)*(.925+.064*membrane+.038*line-.12*(r<.06))[...,None]
            # Thermal softening lets each curved sheet slump and peel. Ends
            # stay supported. The outer lamina keeps its strip of cut skin.
            d=p.copy()
            d[...,0]+=np.sin(t)*(.0019*np.cos(lean)+.00095*np.sin(4*t+phase))
            d[...,1]+=.0025*np.cos(skew)*np.sin(t)+.0013*np.sin(3*t+phase)
            d[...,2]*=.62+.145*np.sin(sag)+.075*np.cos(3*t+phase)
            d[...,2]+=.0005*(1+np.cos(5*t+skew))
            return p,c,d
        x=np.linspace(cx-.0035,cx+.0035,9)
        t=np.linspace(0,np.pi,53)
        r=np.linspace(0,1,6)
        for side in (0,1):
            a,b=np.meshgrid(x,t,indexing='ij')
            patch(*scale(a,np.full_like(a,side),b,False),bool(side))
            a,b=np.meshgrid(r,t,indexing='ij')
            patch(*scale(np.full_like(a,x[-1 if side else 0]),a,b,True),not side)
            a,b=np.meshgrid(x,r,indexing='ij')
            patch(*scale(a,b,np.full_like(a,side*np.pi),True),not side)
    return np.vstack(patches),np.vstack(faces),np.vstack(pigment),np.vstack(relaxed)


def braise_ribbon(i,half):
    """Tissue coordinates are stable from raw strip to contracted folds."""
    rng=np.random.default_rng(1506+i)
    a,b,c,d,e,f=rng.uniform(0,2*np.pi,6)
    u,v=np.meshgrid(np.linspace(-1,1,85),np.linspace(-1,1,55),indexing='ij')
    grain=49*v+3.1*np.sin(3*u+a)+.8*np.cos(7*u+v+b)+.9*np.sin(8*v+d)
    fibre=np.sin(grain)+.65*np.cos(1.97*grain+u*9)+.4*np.sin(3*grain+a)
    # A broken seam along the grain, a finer branching vein and variable
    # edge fat. Pigment sticks to material coordinates throughout cooking.
    seam=.44*np.sin(c)+.22*np.sin(2.6*u+d)+.08*np.cos(7*u+e)
    width=rng.uniform(.042,.148)*(.74+.28*np.cos(6*u+c)+.11*fibre)
    stripe=np.clip(.5+(width-abs(v-seam))/.065,0,1)
    branch=np.exp(-((v-seam-.43*(u+.26*np.sin(e)))**2)/.0026)
    edgefat=np.clip((v*np.sign(np.cos(b))-.87+.085*np.cos(5*u+d)+.06*fibre)*9,0,1)
    fat=np.clip(.94*stripe+.59*branch+edgefat*rng.uniform(.34,.94),0,1)
    # Taper each end separately. Warp the centreline by the actual length
    # coordinate so even very curled sections keep consistent face winding.
    x=.024*u+.0019*np.sin(3*v+b+.55*u)+.0007*np.cos(6*v+c)
    l=x/.024
    edge=(.99-.33*l**4+.14*l*np.cos(c))*(.98+.09*np.sin(7*l+a)+.07*np.cos(13*l+b))
    y=.013*v*edge+rng.uniform(.0018,.0037)*np.sin(3.6*l+c)+.0011*np.cos(6*l+b)
    z=(.0035*np.sin(rng.uniform(3.7,7.6)*u+2.5*v+a)+.0027*np.cos(7*u-3*v+d)
        +.0013*np.sin(10*v+b)+.0027*np.cos(e)*v**3+.0023*np.cos(c)*u**3)
    wrinkle=np.sin(17*u+4*v+e+.8*np.sin(7*v+b))+.52*np.cos(23*u-9*v+f)
    def shell(x,y,z):
        points=np.stack((x,y,z+.00016*fibre+.00035*fat),axis=-1).reshape(-1,3)
        q=np.vstack((points,points-[0,0,.00235]))
        q[:,2]=(q[:,2]-q[:,2].min())/np.ptp(q[:,2])*(2*half-.0005)-half+.00025
        return q
    # The support and mesh share a single local frame. Use the contact
    # footprint, excluding the original half-millimetre vertical allowance.
    def fit(field,half_extent):
        return ((field-field.min())/np.ptp(field)-.5)*(2*half_extent)
    x=fit(x,.0245);y=fit(y,.0135)
    raw=shell(x,y,z)
    xx=x*(.91+.034*np.cos(c))+.0006*np.sin(4*y/.0135+f)
    yy=y*(.94+.032*np.sin(e))+.0012*np.sin(5*x/.0245+b)
    cooked=shell(xx,yy*min(1.,.0135/np.max(np.abs(yy))),
                 .77*z+.0022*wrinkle+.003*np.sin(4*v+4*u+d)+.0017*np.cos(11*u+v+b))
    grain=.93+.109*fibre+.073*np.cos(12*v+4*u)+.043*wrinkle+.06*np.cos(f)
    def colors(lean,seam):
        color=grain[...,None]*(lean*(1-fat[...,None])+seam*fat[...,None])
        return np.tile(color.reshape(-1,3),(2,1))
    col=colors([.365+.032*np.cos(a),.037+.005*np.sin(d),.046+.005*np.cos(e)],[.84,.64,.52])
    brown=colors([.229,.109,.061],[.452,.287,.176])
    index=np.arange(u.size).reshape(u.shape)
    outside=np.r_[index[:,0],index[-1,1:],index[-2::-1,-1],index[0,-2:0:-1]]
    wall=np.c_[outside,np.roll(outside,-1),np.roll(outside,-1)+u.size,outside+u.size]
    top=grid_faces(*u.shape)
    return raw,np.vstack((top,top[:,::-1]+u.size,wall)),col,(cooked,brown)
