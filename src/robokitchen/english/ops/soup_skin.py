"""Inspection geometry driven by the measured dipper pose and fluid balance."""
import numpy as np
import math
from . import finishes as f
from .shape import solid
from .services import liquid

def vessels(stage,names,pot,wash,rest):
    for n in names:
        node=stage.GetPrimAtPath('/World/'+n)
        f.hide(node)
        f.lathe(stage,node,'Bowl',0,0,[(.038,0),(.053,0),(.058,.002),(.058,.005),(.070,.008),(.076,.013),(.078,.021),(.0795,.06),(.0798,.068),(.078,.069),(.076,.068),(.075,.027),(.074,.019),(.070,.014),(.066,.012)],(.891,.801,.631))
        for i,h in enumerate((.057,.065)):
            f.lathe(stage,node,'Paint%d'%i,0,0,[(.0795,h),(.07999,h+.00015),(.07999,h+.0019),(.0798,h+.002)],(.034,.193,.268),caps=False)
    for n,w,d,h,c,finish in [(wash,.068,.127,.095,(.184,.322,.34),'glaze'),(rest,.059,.121,.016,(.849,.774,.641),'glaze')]:
        node=stage.GetPrimAtPath('/World/'+n)
        for p in node.GetChildren():
            if p.GetName().startswith(('side','end','base','grip')):
                from pxr import UsdGeom
                UsdGeom.Imageable(p).MakeInvisible()
        loops=[]
        for delta,z in [(.013,0.),(.006,.002),(.001,.006),(.0003,h-.006),(-.0001,h-.001),(.002,h+.0002),(.004,h-.001),(.004,h-.004),(.005,.011),(.010,.009)]:
            q=f.profile(w-delta,d-delta,.018-.42*delta)
            loops.append(np.column_stack([q,np.full(len(q),z)]))
        f.skin(stage,node,'Basin',loops,c,finish)
def dynamics(stage):
    from pxr import UsdGeom,UsdShade
    mat=liquid.material(stage,'GoldStock',(.716,.303,.04),.73)
    nodes=[]
    for name in ['cup','jet']:
        obj=UsdGeom.Mesh.Define(stage,'/World/ReviewFlow/'+name)
        obj.CreateSubdivisionSchemeAttr('none')
        obj.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
        nodes.append(obj)
    return nodes

def set_mesh(obj,data):
    from pxr import Vt
    if data is None:
        obj.MakeInvisible()
        return
    pts,faces=data
    obj.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts,np.float32)))
    obj.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
    obj.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(),np.int32)))
    obj.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([pts.min(axis=0),pts.max(axis=0)],np.float32)))
    obj.MakeVisible()

def update(nodes,row):
    from . import skimmer
    flow=row['liquid_ml']
    p=np.array(row['xyz_m']['SoupLadle'])
    R=np.array(row['rot']['SoupLadle'])
    volume=flow['cup']+flow['cup_displacement_ml']
    data=liquid.surface(skimmer.POLY,R,min(volume,skimmer.CAPACITY*.9999))
    set_mesh(nodes[0],(data[0]@R.T+p,data[1]) if data else None)
    into=flow['receiver']
    stream=liquid.stream(np.array(flow['outlet_m']),flow['level_m'][into],flow['pour_ml']*20) if into else None
    set_mesh(nodes[1],stream)

def stock(stage,node,origin,r):
    import math
    from .shape import solid
    ir=(.046,.072,.085)
    bottom=solid(stage,node,'floor',(0,0,.005),(r+.004,.01),None)
    for i in range(48):
        a=math.tau*i/48
        solid(stage,node,'inner%d'%i,((r+.002)*math.cos(a),(r+.002)*math.sin(a),.057),(.004,.025,.096),None,a)
    f.lathe(stage,node,'SpunBase',0,0,[(.148,.0001),(.177,.0003),(r+.001,.003),(r+.004,.011),(r+.004,.099),(r+.006,.104),
            (r+.005,.105),(r+.0005,.106),(r-.0001,.104),(r,.096),(r,.016),(r-.006,.011),(r-.009,.01)],ir,'patina')
    f.lathe(stage,node,'Lip',0,0,[(r+.0035,.1),(r+.006,.103),(r+.0053,.1055),(r+.001,.1064),(r-.0005,.104),(r,.101)],(.54,.57,.6),'alloy',caps=False)
    for k,angle in enumerate((-.655,math.pi-.655)):
        cs,sn=np.cos(angle),np.sin(angle)
        v=np.array([cs,sn,0.]);u=np.array([-sn,cs,0.]);z=np.array([0.,0.,1.])
        q=f.circle(24)
        loops=[]
        for a in np.linspace(0,math.pi,42):
            p=(r+.002+.036*math.sin(a))*v+.044*math.cos(a)*u+(.084+.009*math.sin(a))*z
            t=v*math.sin(a)+u*math.cos(a)
            loops.append(p+.0065*(q[:,0,None]*t+q[:,1,None]*z))
        f.skin(stage,node,'Loop%d'%k,loops,(.48,.294,.135),'copper')
        for j,a in enumerate(np.linspace(.08,math.pi-.08,9)):
            p=(r+.002+.036*math.sin(a))*v+.044*math.cos(a)*u+(.084+.009*math.sin(a))*z
            solid(stage,node,'handle%d_%d'%(k,j),p,(.007,.013),None)

def broth(stage,r,center):
    from pxr import UsdGeom,UsdShade
    g=UsdGeom.Mesh.Define(stage,'/World/ReviewFlow/SoupSurface')
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    mat=liquid.material(stage,'LightStock',(.716,.303,.04),.415)
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    # Concentric vertices keep the free surface flush to the round inner
    # wall. A contact-angle meniscus is balanced by a lower central plane.
    n=192
    levels=np.r_[np.linspace(.00004,r-.005,38),r-.003,r-.0016,r-.0007,r-.0003,r]
    co=(levels[:,None,None]*f.circle(n)[None,:,:]).reshape(-1,2)
    u=np.arange(n*(len(levels)-1))
    v=np.where((u+1)%n==0,u+1-n,u+1)
    tri=np.concatenate([np.column_stack([u,u+n,v+n]),np.column_stack([u,v+n,v]),
                        np.column_stack([np.zeros(n-2,int),np.arange(1,n-1),np.arange(2,n)])])
    rng=np.random.default_rng(105)
    oils=[]
    for i in range(105):
        xy=rng.uniform(-r,r,2)
        if np.linalg.norm(xy)>r*.87:continue
        part=UsdGeom.Sphere.Define(stage,'/World/ReviewFlow/oil_%d'%i)
        size=rng.uniform(.0006,.0034)
        part.CreateRadiusAttr(size)
        f.material(stage,part,'OilBead',(.713,.40,.041),.09,.2)
        oils.append((part.AddTranslateOp(),xy))
        part.AddScaleOp().Set((1.,1.,.125))
    def animate(row,z):
        from pxr import Gf
        now=row['time_s'];pos=row['xyz_m']['SoupLadle']

        # Damped capillary-wave rendering terms driven by measured dipper motion.
        amp=row['fluid_agitation']
        def height(xy):
            d=np.linalg.norm(xy+center[:2]-pos[:2],axis=-1)
            radius=np.linalg.norm(xy,axis=-1)
            edge=.00195*(np.exp((radius-r)/.00146)-2.*.00146/r)
            wave=amp*np.sin(132*d-14*now)*np.exp(-8.*d)
            return z+edge+wave+.00018*np.cos(57*xy[...,0]+3*now)*np.sin(77*xy[...,1])
        set_mesh(g,(np.column_stack([co+center[:2],height(co)]),tri))
        from pxr import Vt
        delta=.0004
        gradient=[(height(co+axis)-height(co-axis))/(2.*delta) for axis in np.eye(2)*delta]
        normals=np.column_stack([-gradient[0],-gradient[1],np.ones(len(co))])
        normals/=np.linalg.norm(normals,axis=1,keepdims=True)
        g.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals,np.float32)))
        g.SetNormalsInterpolation('vertex')
        for tr,xy in oils:
            pt=xy+.0024*np.array([math.sin(now+22*xy[1]),math.cos(.85*now+29*xy[0])])
            tr.Set(Gf.Vec3d(float(pt[0]+center[0]),float(pt[1]+center[1]),float(height(pt)+.00008)))
    return animate
