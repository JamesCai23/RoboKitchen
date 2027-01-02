"""Local USD authoring, geometry calibration and sparse mesh publication.
Mesh updates use the active stage.
"""
from pathlib import Path
import argparse, json, os
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf,Vt
import trimesh as tm
from .anatomy import stock,SEED,TAU,IDS

ROOT='/World/Meal/'
HERE=Path(__file__).resolve().parent
STEEL=(.50,.52,.54)
GLASS=(.72,.82,.85)
WOOD=(.46,.25,.107)
TAWNY=(.72,.46,.22)

def meshdata(x,f):
    m=tm.Trimesh(x,f,process=False)
    if m.volume<0:m.invert()
    return m

def profile(rz,count=80):
    v=tm.creation.revolve(rz,sections=count)
    if v.volume<0:v.invert()
    return v

def bevel(ext,r):
    box=np.array(ext)*.5-r
    n=tm.creation.icosphere(subdivisions=2).vertices
    shell=np.vstack([n*r+box*sgn for sgn in np.array(list(np.ndindex(2,2,2)))*2-1])
    return tm.convex.convex_hull(shell)

def rod(a,b,r):
    return tm.creation.cylinder(r,segment=[a,b],sections=12)

def sector(length,inner,outer,a,b,n=38,m=20,clove=False):
    # Closed longitudinal solid with two independently visible radial
    # faces. Adjacent sectors meet along matching cut vertices.
    u=np.linspace(-.998,.998,n)
    q=np.linspace(a,b,m)
    ring=np.r_[q,q[::-1]]
    r=np.r_[np.full(m,outer),np.full(m,inner)]
    radial=(1-u[:,None]**2)**(.72 if clove else .48)*r[None,:]
    if clove:radial*=1-.48*u[:,None]
    y=radial*np.cos(ring)
    z=radial*np.sin(ring)
    x=u[:,None]*length*.5+np.zeros_like(y)
    if clove:
        z*=.8
        z+=.0023*u[:,None]**2
        y+=.0024*u[:,None]**3
    k=2*m
    i=np.arange((n-1)*k)
    j=i//k*k+(i+1)%k
    tri=np.vstack([np.c_[i,j,i+k],np.c_[i+k,j,j+k]])
    # Fan across the thin closed tip strips
    cap=[]
    for h in range(m-1):
        for face in [[h,k-h-1,h+1],[h+1,k-h-1,k-h-2]]:
            cap+=[face,[t+(n-1)*k for t in face[::-1]]]
    shell=meshdata(np.stack([x,y,z],axis=-1).reshape(-1,3),np.vstack([tri,cap]))
    if not shell.is_winding_consistent:tm.repair.fix_normals(shell)
    assert shell.is_volume
    return shell

def shader(stage):
    for name,met in [('wet',0.),('steel',.9)]:
        path=ROOT+'Materials/'+name
        mat=UsdShade.Material.Define(stage,path)
        p=UsdShade.Shader.Define(stage,path+'/surface')
        p.CreateIdAttr('UsdPreviewSurface')
        p.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(met)
        p.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.395)
        for src,dst,typ,out in [('displayColor','diffuseColor',Sdf.ValueTypeNames.Color3f,'float3'),
                ('displayOpacity','opacity',Sdf.ValueTypeNames.Float,'float'),('rough','roughness',Sdf.ValueTypeNames.Float,'float')]:
            s=UsdShade.Shader.Define(stage,path+'/'+src)
            s.CreateIdAttr('UsdPrimvarReader_'+out)
            s.CreateInput('varname',Sdf.ValueTypeNames.String).Set(src)
            p.CreateInput(dst,typ).ConnectToSource(s.CreateOutput('result',Sdf.ValueTypeNames.Float3 if out=='float3' else typ))
        mat.CreateSurfaceOutput().ConnectToSource(p.CreateOutput('surface',Sdf.ValueTypeNames.Token))

def scalars(a):
    return Vt.FloatArray.FromNumpy(np.ascontiguousarray(a,dtype='f'))

def vectors(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype='f'))

def attrib(mesh,x,c,r,o,temps):
    v=mesh.GetPrim()
    mesh.CreatePointsAttr(vectors(x))
    mesh.CreateExtentAttr(vectors(np.array([x.min(0),x.max(0)])))
    for name,val,mode in [('displayColor',c,'color'),('displayOpacity',o,'float'),('rough',r,'float'),('temperatureC',temps,'float')]:
        n=len(x)
        vals=np.broadcast_to(val,(n,3) if mode=='color' else (n,))
        pv=UsdGeom.PrimvarsAPI(v).CreatePrimvar(name,Sdf.ValueTypeNames.Color3fArray if mode=='color'
                        else Sdf.ValueTypeNames.FloatArray,'vertex')
        pv.Set(vectors(vals) if mode=='color' else scalars(vals))

def mesh(stage,path,solid,color,rough=.35,opacity=1.,temp=21.,steel=False,collide=False,proxy=False):
    m=UsdGeom.Mesh.Define(stage,path)
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(solid.faces),3,dtype='i')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(solid.faces.flatten(),dtype='i')))
    if proxy:
        m.CreatePointsAttr(vectors(solid.vertices))
        m.CreatePurposeAttr('guide')
        m.CreateVisibilityAttr('invisible')
    else:
        attrib(m,solid.vertices,color,rough,opacity,temp)
        m.CreateNormalsAttr(vectors(solid.vertex_normals))
        m.SetNormalsInterpolation('vertex')
        mat=UsdShade.Material.Get(stage,ROOT+'Materials/'+('steel' if steel else 'wet'))
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    if collide or proxy:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull' if proxy or collide=='hull' else 'none')
    return m

def place(stage,key,xyz,kg=None,angle=0):
    prim=UsdGeom.Xform.Define(stage,ROOT+key)
    prim.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if angle:prim.AddRotateZOp().Set(float(angle))
    if kg:
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(float(kg))
    return prim.GetPrim()

def body(stage,uid,spec,surfaces,properties,position,angle):
    obj=place(stage,uid,position,properties['mass_kg'],angle)
    api=UsdPhysics.MassAPI(obj)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*properties['center_m']))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*properties['diagonal_kg_m2']))
    x,y,z,w=properties['rotation_xyzw']
    api.CreatePrincipalAxesAttr(Gf.Quatf(w,x,y,z))
    for part in surfaces:
        path=ROOT+uid+'/'+part.name
        p=mesh(stage,path,part.solid(),part.rgb,part.roughness,part.opacity,6.)
        for name,arr in [('axialCell',part.station),('thermalLayer',part.layer)]:
            UsdGeom.PrimvarsAPI(p.GetPrim()).CreatePrimvar(name,Sdf.ValueTypeNames.IntArray,'vertex').Set(
                Vt.IntArray.FromNumpy(np.ascontiguousarray(arr,dtype='i')))
        if part.name=='muscle':
            for j in range(6):
                verts=part.xyz[part.station==j]
                mesh(stage,ROOT+uid+f'/hull_{j}',tm.convex.convex_hull(verts),None,proxy=True)
        elif part.kind=='tail':
            mesh(stage,path+'_hull',tm.convex.convex_hull(part.xyz),None,proxy=True)

def update(stage,model,indices=range(14)):
    """Publish the same material coordinates. No writes to rigid poses.
    Detached cords must be rebound to a physical host constraint by the
    integrator. Refuse stale attachment if that callback is absent.
    """
    for i in indices:
        for part in model.geometry(i):
            path=ROOT+IDS[i]+'/'+part.name
            if part.name=='vein' and not model.has_vein[i]:
                raise RuntimeError('host must take custody of the detached vein')
            p=UsdGeom.Mesh.Get(stage,path)
            T=model.T[i,part.station,part.layer]
            attrib(p,part.xyz,part.rgb,part.roughness,part.opacity,T)
            p.GetNormalsAttr().Set(vectors(part.solid().vertex_normals))

def container(radius,h,t=.002,oval=1.):
    m=profile([[0,0],[radius*.7,0],[radius*.8,t],[radius*.91,.31*h],[radius,h-t],[radius,h],
            [radius-.55*t,h+t*.28],[radius-t,h],[radius-t,h-2*t],
            [radius*.91-t,.31*h+t],[radius*.78,2*t],[radius*.7,t],[0,t]],96)
    m.vertices[:,1]*=oval
    return m

def add_tools(stage):
    def static(key,xyz,shape,color,rough=.4,opacity=1.,steel=False):
        place(stage,key,xyz)
        mesh(stage,ROOT+key+'/surface',shape,color,rough,opacity,steel=steel,collide=True)
    def tool(key,xyz,shape,color,kg,steel=False):
        shape.apply_translation([0,0,-shape.bounds[0,2]])
        place(stage,key,xyz,kg)
        mesh(stage,ROOT+key+'/surface',shape,color,.22 if steel else .37,steel=steel,collide='hull')
    board=bevel([.432,.276,.019],.006)
    board.apply_translation([0,0,.0095])
    x,y,z=board.vertices.T
    color=(1+.052*np.sin(286*y+.85*np.sin(33*x))+.027*np.sin(410*x-110*y))[:,None]*TAWNY
    static('light_board',(-.52,.176,.910),board,color)
    plate=container(.166,.023,.003,.754)
    x,y,z=plate.vertices.T
    color=np.array([.665,.423,.242])*(1+.051*np.sin(y*310+np.sin(24*x)+3*z))[:,None]
    static('plate',(-.965,.18,.910),plate,color,.19)
    static('mix_bowl',(1.58,.187,.910),container(.122,.093,.003),GLASS,.075,.22)
    # Wire strainer and powder screen. The openings are real gaps.
    for key,xyz,r in [('sieve',(1.647,.5,.910),.105),('sifter',(1.303,.147,.910),.042)]:
        segments=[tm.creation.torus(major_radius=r,minor_radius=.0024,major_sections=60,minor_sections=10).apply_translation((0,0,r*.6))]
        for j in range(1,13):
            segments.append(tm.creation.torus(major_radius=r*j/12,minor_radius=r*.004,major_sections=48,minor_sections=6).apply_translation((0,0,r*.6*(j/12)**3)))
        for q in np.arange(36)*TAU/36:
            def arc(v):return r*np.array([v*np.cos(q),v*np.sin(q),.6*v**3])
            for h in range(4):segments.append(rod(arc(h/4),arc((h+1)/4),r*.0038))
        m=tm.util.concatenate(segments)
        m.apply_translation([0,0,-m.bounds[0,2]])
        static(key,xyz,m,STEEL,.225,steel=True)
    paper=bevel((.153,.125,.0016),.00045)
    paper.vertices[:,2]+=.00045*np.sin(paper.vertices[:,0]*151)
    paper.apply_translation([0,0,-paper.bounds[0,2]])
    static('paper',(1.309,.309,.910),paper,[.91,.884,.847],.81)
    for j in range(2):
        chop=profile([[0,0],[.0014,0],[.003,.23],[.0033,.268],[.003,.271],[0,.271]],18)
        chop.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        tool('chopstick_'+('a' if not j else 'b'),(-1.144,.349+j*.019,.910),chop,(.099,.032,.014),.013)
    for j in range(2):
        pick=profile([[0,0],[.00084,.009],[.001,.072],[.0008,.076],[0,.076]],14)
        pick.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        tool('pick'+str(j+1),(-.237,.109+j*.014,.942100003),pick,TAWNY,.00021)
    for j,r in enumerate([.022,.015]):
        bowl=container(r,r*.61,.00085,.82)
        grip=bevel([.11,.008,.0021],.0008).apply_translation((.055+r*.92,0,r*.57))
        static(['tablespoon','teaspoon'][j],(-.703,.351+j*.04,.910),tm.util.concatenate([bowl,grip]),STEEL,.194,steel=True)
