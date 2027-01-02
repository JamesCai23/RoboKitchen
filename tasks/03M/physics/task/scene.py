"""Build the operation in the supplied, metre-scale kitchen."""
from pathlib import Path
import os
import numpy as np
from math import pi,sin,cos,sqrt
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as Sh,UsdLux,Gf,Vt,Sdf
from .spec import *
def q(axis,angle):
    return Gf.Quatf(cos(angle/2),Gf.Vec3f(*axis)*sin(angle/2))
def pose(prim,pos,rot=None):
    f=G.Xformable(prim)
    f.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot is not None:f.AddOrientOp().Set(rot)
    return prim
def xform(p,pos,rot=None):
    return pose(G.Xform.Define(st,p).GetPrim(),pos,rot)
def body(k,pos,rot=None):
    p=xform(PATH[k],pos,rot)
    P.RigidBodyAPI.Apply(p)
    mass=P.MassAPI.Apply(p);mass.CreateMassAttr(MASS[k]);mass.CreateCenterOfMassAttr(Gf.Vec3f(*COM[k]))
    if k in I:
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*I[k]));mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
    return PATH[k]
def joint(k,kind,pos,axis,upper=None):
    j=kind.Define(st,PATH[k]+'/joint')
    j.CreateBody1Rel().SetTargets([PATH[k]])
    j.CreateLocalPos0Attr(Gf.Vec3f(*pos));j.CreateAxisAttr(axis)
    if upper is not None:j.CreateLowerLimitAttr(0);j.CreateUpperLimitAttr(upper)
def mat(name,c,r,m=0,opacity=1):
    p='/Finish/'+name
    a=Sh.Material.Define(st,p);s=Sh.Shader.Define(st,p+'/PBR')
    s.CreateIdAttr('UsdPreviewSurface')
    for n,v in [('diffuseColor',c),('roughness',r),('metallic',m),('opacity',opacity),('ior',1.33 if opacity<1 else 1.49),('clearcoat',.35 if name in ('ink','cream','water','jade') else .06)]:
        s.CreateInput(n,Sdf.ValueTypeNames.Color3f if n=='diffuseColor' else Sdf.ValueTypeNames.Float).Set(v)
    a.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    mats[name]=a
def measured_finish_input(material,parameter,name,value_type,default):
    shader=Sh.Shader(st.GetPrimAtPath('/Finish/'+material+'/PBR'))
    reader=Sh.Shader.Define(st,'/Finish/'+material+'/'+name)
    reader.CreateIdAttr('UsdPrimvarReader_'+('float3' if value_type==Sdf.ValueTypeNames.Float3 else 'float'))
    reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set(name)
    reader.CreateInput('fallback',value_type).Set(default)
    reader.CreateOutput('result',value_type)
    shader.GetInput(parameter).ConnectToSource(reader.ConnectableAPI(),'result')
def finish(p,m):
    if m is None:
        P.CollisionAPI.Apply(p)
        G.Imageable(p).CreateVisibilityAttr('invisible')
    else:Sh.MaterialBindingAPI.Apply(p).Bind(mats[m])
    return p
def box(p,c,d,m=None,rot=None):
    z=G.Cube.Define(st,p);z.CreateSizeAttr(1)
    pose(z.GetPrim(),c,rot);z.AddScaleOp().Set(Gf.Vec3f(*d))
    return finish(z.GetPrim(),m)
def cyl(p,c,r,h,m=None,axis='Z'):
    a=G.Cylinder.Define(st,p);a.CreateRadiusAttr(r);a.CreateHeightAttr(h);a.CreateAxisAttr(axis)
    return finish(pose(a.GetPrim(),c),m)
def mesh(p,v,f,m,smooth=True):
    a=G.Mesh.Define(st,p);v=np.asarray(v,'f')
    a.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    a.CreateFaceVertexCountsAttr([len(x) for x in f]);a.CreateFaceVertexIndicesAttr([int(t) for x in f for t in x])
    a.CreateSubdivisionSchemeAttr('none');a.CreateDoubleSidedAttr(True)
    a.CreateExtentAttr([Gf.Vec3f(*v.min(0).tolist()),Gf.Vec3f(*v.max(0).tolist())])
    if smooth:
        n=np.zeros_like(v)
        for t in f:
            e=v[t[1]]-v[t[0]];b=v[t[-1]]-v[t[0]]
            u=(e[1]*b[2]-e[2]*b[1],e[2]*b[0]-e[0]*b[2],e[0]*b[1]-e[1]*b[0])
            for j in t:n[j]+=u
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-15)
        a.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n));a.SetNormalsInterpolation('vertex')
    finish(a.GetPrim(),m)
    if not m:P.MeshCollisionAPI.Apply(a.GetPrim()).CreateApproximationAttr('convexHull')
    return a
def lathe(p,profile,m,n=80,c=(0,0,0),arc=None):
    v=[];f=[];a,b=arc or (0,2*pi)
    for j,(r,z) in enumerate(profile):
        for i in range(n):
            t=a+(b-a)*i/(n-1 if arc else n)
            v.append((c[0]+r*cos(t),c[1]+r*sin(t),c[2]+z))
            if j and (i or not arc):
                k=(j-1)*n+i;h=k-1 if i else k+n-1
                f.append([h,k,k+n,h+n])
    return mesh(p,v,f,m)
def tube(p,route,r,m,n=12):
    v=[];f=[];a=np.asarray(route,float)
    d=np.gradient(a,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]
    B=np.eye(3)[np.argmin(abs(d[0]))]
    for j,(x,t) in enumerate(zip(a,d)):
        b=B-t*(B@t);B=b/np.linalg.norm(b);C=np.cross(t,B)
        rad=r[j] if isinstance(r,list) else r
        u,w=rad if type(rad)==tuple else (rad,rad)
        for i in range(n):
            v.append(x+B*u*cos(2*pi*i/n)+C*w*sin(2*pi*i/n))
            if j:
                k=(j-1)*n+i;h=k-1 if i else k+n-1
                f.append([h,k,k+n,h+n])
    f.extend([list(reversed(range(n))),list(range(len(v)-n,len(v)))])
    return mesh(p,v,f,m)
def tint(a,m,seed):
    # Vertex colour modulation lives on the physical surface and remains
    # fixed in its own material coordinates as it moves.
    mat=mats[m]
    s=Sh.Shader(st.GetPrimAtPath(mat.GetPath().AppendChild("PBR")))
    diffuse=s.GetInput("diffuseColor")
    base=np.array(diffuse.Get(),float)
    reader=Sh.Shader.Define(st,mat.GetPath().AppendChild("SurfaceColor"))
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname",Sdf.ValueTypeNames.String).Set("displayColor")
    reader.CreateInput("fallback",Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*base))
    reader.CreateOutput("result",Sdf.ValueTypeNames.Float3)
    diffuse.ConnectToSource(reader.ConnectableAPI(),"result")
    pts=np.asarray(a.GetPointsAttr().Get(),float)
    x,y,z=(1000*pts).T
    rng=np.random.default_rng(303+seed)
    if m.startswith('food'):
        mottling=.11*np.sin(x*1.9+y*.86+seed)*np.cos(y*2.8-z*1.1+seed)
        g=.93+mottling+rng.normal(0,.086,len(x))+.075*np.tanh(z)
        color=g[:,None]*base[None,:]+np.maximum(0.,g[:,None]-1)*[.10,.065,.029]
    else:
        wheel=.033*np.cos(1.02*z+.12*np.sin(np.arctan2(y,x)*4))
        g=1+wheel+rng.normal(0,.016,len(z))
        g-=rng.exponential(.09,len(z))*(rng.random(len(z))<.037)
        color=g[:,None]*base[None,:]
    pv=G.PrimvarsAPI(a.GetPrim()).CreatePrimvar("displayColor",Sdf.ValueTypeNames.Color3fArray,G.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(np.clip(color,.002,.99).astype('f')))

def bowl(k,pos,r,h,m,band):
    p=body(k,pos)
    # Lip at z=0, upward to exposed foot. Inside profile follows the taper.
    profile=[(.00001,h-.006),(.44*r,h-.006),(.54*r,h-.007),(.61*r,h-.010),(.69*r,h-.016),(.77*r,.61*h),(.87*r,h*.30),(r-.004,.007),(r-.004,.002),(r-.003,.00045),(r-.002,0),(r-.0004,.0009),(r,.0025),(r-.00035,.007),(.94*r,.29*h),(.85*r,.58*h),(.76*r,.79*h),(.68*r,h-.006),(.61*r,h-.003),(.55*r,h-.002),(.54*r,h-.0003),(.535*r,h),(.47*r,h),(.46*r,h-.002),(.32*r,h-.0027),(.00001,h-.003)]
    glaze=lathe(p+'/Glaze',profile,m,128)
    tint(glaze,m,73 if k=='Ramen' else 97)
    for i,(z,w) in enumerate([(.0026,.0012),(.0056,.00042)]):
        rings=[(r-.00035*(zz-.0025)/.0045+.000012,zz) for zz in (z,z+w)]
        lathe(p+'/Cobalt%d'%i,rings,band,128)
    lathe(p+'/Foot',[(r*.535,h+.00001),(r*.47,h+.00001)],'biscuit')
    cyl(p+'/base',(0,0,h-.003),r*.57,.006)
    for i in range(24):
        v=[]
        for t in [2*pi*(i+l)/24 for l in (0,1)]:
            for z,rr in [(.0001,r-.002),(.003,r),(.003,r-.004),(.6*h,.83*r),(h-.004,.62*r),(h-.007,.54*r)]:
                v.append((rr*cos(t),rr*sin(t),z))
        mesh(p+'/wall%d'%i,v,[[0,1,2],[3,4,5],[6,7,8],[9,10,11]],None,False)
def gauze(path):
    """One moving steel mesh comprising the original individual strands."""
    vertices=[]
    normals=[]
    indices=[]
    def surface(points,directions,wrap):
        rings,sides=points.shape[:2]
        base=len(vertices)
        vertices.extend(points.reshape(-1,3))
        normals.extend(directions.reshape(-1,3))
        for i in range(rings if wrap else rings-1):
            nxt=(i+1)%rings
            for j in range(sides):
                k=(j+1)%sides
                indices.extend((base+i*sides+j,base+i*sides+k,base+nxt*sides+k,base+nxt*sides+j))
    def wire(start,end,radius):
        t=np.asarray(end)-start
        t/=np.linalg.norm(t)
        b=np.eye(3)[np.argmin(abs(t))]
        c=np.cross(t,b)
        angle=np.arange(12)*2*pi/12
        normal=np.cos(angle)[:,None]*b+np.sin(angle)[:,None]*c
        points=np.asarray([start,end])[:,None,:]+radius*normal
        surface(points,np.broadcast_to(normal,points.shape),False)
    for a in np.arange(86)*2*pi/86:
        x,y=.0307*cos(a),.0307*sin(a)
        wire((x,y,.008),(x,y,.043),.00039)
    for i in range(-13,14):
        a=.002*i
        b=sqrt(.0275**2-a*a)
        wire((-b,a,.00465),(b,a,.00465),.00043)
        wire((a,-b,.0041),(a,b,.0041),.00043)
    a=np.arange(96)*2*pi/96
    radial=np.column_stack((np.cos(a),np.sin(a),np.zeros_like(a)))[:,None,:]
    # A continuous hoop around the cylinder with its circular wire cross-section.
    turn=-np.arange(8)*2*pi/8
    normal=radial*np.cos(turn)[None,:,None]+np.array([0.,0.,1.])*np.sin(turn)[None,:,None]
    for z in .009+.002*np.arange(17):
        surface(radial*.031+[0.,0.,z]+.00035*normal,normal,True)
    steel=G.Mesh.Define(st,path)
    xyz=np.asarray(vertices,'f')
    steel.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    steel.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals,'f')))
    steel.SetNormalsInterpolation('vertex')
    steel.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(indices)//4,4,'i')))
    steel.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices,'i')))
    steel.CreateSubdivisionSchemeAttr('none')
    steel.CreateExtentAttr([Gf.Vec3f(*xyz.min(0).tolist()),Gf.Vec3f(*xyz.max(0).tolist())])
    finish(steel.GetPrim(),'alloy')

def scrap_contacts(path,vertices,faces,kg):
    from scipy.spatial.transform import Rotation
    import trimesh
    tissue=trimesh.Trimesh(vertices,faces,process=False)
    inertia=tissue.moment_inertia*(kg/tissue.volume)
    principal,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    xyzw=Rotation.from_matrix(axes).as_quat()
    mass=P.MassAPI(st.GetPrimAtPath(path))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*principal))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(xyzw[3],Gf.Vec3f(*xyzw[:3])))
    from .fragments import contact_polytope
    corners,facets=contact_polytope(vertices)
    patch=mesh(path+'/hull',corners*1000,facets,None,False)
    patch.AddScaleOp().Set(Gf.Vec3f(.001))

def cooked_fragments(stage,stage_id):
    """Read the solver's convex vertices and compare them with both USD surfaces."""
    import omni.physx
    from pxr import PhysicsSchemaTools
    from scipy.spatial import ConvexHull
    cook=omni.physx.get_physx_cooking_interface()
    result={}
    for name in SCRAPS:
        path=PATH[name]+'/hull'
        collision=G.Mesh(stage.GetPrimAtPath(path))
        declared=np.asarray(collision.GetPointsAttr().Get())*.001
        tissue=np.asarray(G.Mesh(stage.GetPrimAtPath(PATH[name]+'/Tissue')).GetPointsAttr().Get())
        values=[];reported=[]
        def received(status,meshes):
            reported.append(str(status))
            for mesh_data in meshes:
                values.append((np.array([(v.x,v.y,v.z) for v in mesh_data.vertices]),
                               len(mesh_data.polygons)))
        cook.request_convex_collision_representation(stage_id=stage_id,
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),run_asynchronously=False,on_result=received)
        if len(values)!=1:
            result[name]=dict(status=reported,returned_hulls=len(values))
            continue
        points,npolys=values[0]
        scale=.001 if np.ptp(points,axis=0).max()>1. else 1.
        points=points*scale
        planes=ConvexHull(points).equations
        signed=tissue@planes[:,:3].T+planes[:,3]
        result[name]=dict(status=reported,native_vertices=len(points),native_polygons=npolys,world_points=points,
                          native_to_m=scale,max_tissue_outside_mm=1000*max(0.,float(signed.max())),
                          declared_width_mm=1000*np.ptp(declared,axis=0),native_width_mm=1000*np.ptp(points,axis=0))
    return result

def screen():
    p=body('SumpScreen',S,q((0,0,1),LOCK))
    cyl(p+'/bed',(0,0,.0025),.032,.005)
    lathe(p+'/Heel',[(.027,0),(.032,0),(.033,.001),(.033,.008),(.029,.008),(.027,.005),(.027,0)],'sieve')
    lathe(p+'/Handle',[(.029,.043),(.033,.043),(.034,.045),(.034,.052),(.033,.053),(.027,.053),(.026,.052),(.026,.045),(.029,.043)],'sieve')
    for i in range(24):
        t=2*pi*i/24
        box(p+'/wall%d'%i,(.031*cos(t),.031*sin(t),.029),(.004,.0083,.048),None,q((0,0,1),t))
        if i%3==0:box(p+'/rib%d'%i,(.031*cos(t),.031*sin(t),.0255),(.004,.003,.035),'sieve',q((0,0,1),t))
    gauze(p+'/SteelGauze')
    box(p+'/Mark',(.03,0,.05314),(.006,.003,.00028),'amber')
    u='/World/Socket';xform(u,S)
    lathe(u+'/Seat',[(.043,0),(.048,0),(.048,.028),(.046,.030),(.043,.030),(.043,0)],'alloy')
    for i in range(2):
        t=i*pi
        box(p+'/lug%d'%i,((1-2*i)*.037,0,.013),(.009,.010,.008),'graphite')
        P.CollisionAPI.Apply(st.GetPrimAtPath(p+'/lug%d'%i))
        for j in range(12):
            a=t+.335+.218*j
            box(u+'/Key%d_%d'%(i,j),(.039*cos(a),.039*sin(a),.0235),(.008,.009,.010),'graphite',q((0,0,1),a))
            P.CollisionAPI.Apply(st.GetPrimAtPath(u+'/Key%d_%d'%(i,j)))
    box(u+'/Mark',(.045*cos(LOCK),.045*sin(LOCK),.0302),(.005,.003,.0004),'amber',q((0,0,1),LOCK))
    from .fragments import portions
    for i,pos,v,f,rho in portions():
        p=body(SCRAPS[i],pos)
        mark=mesh(p+'/Tissue',v,f,'food%d'%(i%5))
        mark.GetPrim().CreateAttribute('wetDensityKgM3',Sdf.ValueTypeNames.Double,custom=True).Set(float(rho))
        tint(mark,'food%d'%(i%5),i)
        scrap_contacts(p,v,f,MASS[SCRAPS[i]])
def rack():
    p=body('Rack',R);joint('Rack',P.PrismaticJoint,R,'X',D)
    for i,y in enumerate(YS):
        cyl(p+'/strand%d'%i,(0,y-R[1],0),.003,.454,'vinyl','X');box(p+'/bed%d'%i,(0,y-R[1],0),(.454,.0045,.006))
    for i,x in enumerate(BARX):
        a=cyl(p+'/bridge%d'%i,(x-R[0],.133,0),.003,.098,'vinyl','Y');P.CollisionAPI.Apply(a)
    for i,s in enumerate([-1,1]):
        for j in range(2):
            a=cyl(p+'/rim%d%d'%(i,j),(s*.227,0,.065*j),.0035,.49,'vinyl','Y');P.CollisionAPI.Apply(a)
            a=cyl(p+'/edge%d%d'%(i,j),(0,s*.245,.065*j),.0035,.454,'vinyl','X');P.CollisionAPI.Apply(a)
        for j,y in enumerate([-.245,-.14,-.035,.07,.18,.245]):
            cyl(p+'/post%d%d'%(i,j),(s*.227,y,.032),.0028,.064,'vinyl')
        for j in range(3):
            x=.19*(j-1)
            cyl(p+'/roller%d%d'%(i,j),(x,s*.254,0),.015,.012,'graphite','Y')
            cyl(p+'/hub%d%d'%(i,j),(x,s*.254,0),.006,.019,'alloy','Y')
        for j in range(11):
            x=(j-5)*.037
            tube(p+'/pin%d%d'%(i,j),[(x,s*.24,0),(x,s*.235,.011),(x+.012,s*.232,.058),(x+.012,s*.232,.061)], [.0024,.0024,.0024,.0012],'vinyl')
        # Side channels carry the last 23 mm of the full-extension slides.
        box('/World/Rail%d'%i,(-1.625,.511+s*.266,.278),(.493,.012,.010),'alloy')
        box(p+'/Slide%d'%i,(0,s*.257,-.018),(.488,.015,.006),'alloy')
        box(p+'/Channel%d'%i,(0,s*.266,-.011),(.488,.003,.019),'graphite')
        for end in [-1,1]:
            box(p+'/End%d_%d'%(i,end+1),(end*.237,s*.257,-.013),(.01,.014,.004),'graphite')
        box('/World/Stop%d'%i,(-1.378,.511+s*.272,.288),(.012,.005,.026),'graphite')
    tube(p+'/front',[(.227,-.09,.065),(.241,-.081,.072),(.241,-.066,.073),(.241,.066,.073),(.241,.081,.072),(.227,.09,.065)],.006,'graphite')
    bowl('Ramen',B,.051,.073,'jade','cream')
    bowl('Chowder',(B[0],B[1],B[2]+.0163),.068,.063,'cream','ink')
    p=body('CrossLadle',L)
    box(p+'/shaft',(-.085,0,0),(.19,.018,.010))
    tube(p+'/Grip',[(-.182,0,0),(-.179,0,0),(-.173,0,0),(-.149,0,0),(-.101,0,0),(-.055,0,0),(-.018,0,0),(.004,0,0)],[(.005,.002),(.009,.004),(.011,.005),(.011,.005),(.009,.005),(.008,.005),(.009,.005),(.009,.005)],'ink',24)
    tube(p+'/Shank',[(.004,0,0),(.012,0,-.002),(.018,0,-.009),(.019,0,-.017),(.02,0,-.048),(.022,0,-.064),(.027,0,-.073),(.03,0,-.076)],[(.008,.003),(.008,.003),(.007,.003),(.006,.002),(.005,.002),(.005,.002),(.006,.002),(.007,.002)],'alloy',24)
    box(p+'/neck',(.019,0,-.035),(.005,.011,.068))
    c=(.051,0,0)
    outer=[(.00001,-.1),(.008,-.099),(.015,-.095),(.021,-.088),(.025,-.079),(.027,-.069),(.0275,-.066)]
    inner=[(.00001,-.098),(.007,-.097),(.014,-.093),(.019,-.087),(.023,-.078),(.025,-.068),(.026,-.065)]
    lathe(p+'/Scoop',outer+inner[::-1],'alloy',100,c)
    # Cook a thin convex sector at a time from the same turning profile.
    # Each sector spans four of the visible azimuth intervals.
    from scipy.spatial import ConvexHull
    for sector in range(25):
        angles=2*pi*(4*sector+np.arange(5))/100
        for band,start in enumerate((0,2,4)):
            layers=outer[start:start+3]+inner[start:start+3]
            vertices=np.array([(.051+radius*cos(t),radius*sin(t),z) for radius,z in layers for t in angles])
            hull=ConvexHull(vertices)
            faces=hull.simplices.copy()
            tri=vertices[faces]
            reverse=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),hull.equations[:,:3])<0
            faces[reverse]=faces[reverse,::-1]
            mesh(p+'/cup%d_%d'%(sector,band),vertices,faces,None,False)
def latch_spring(rear_face):
    # Close-wound stainless compression spring. Keep wire diameter constant as
    # the striker drives the plunger. Four active turns match the 225 N/m load.
    turns=4
    radius=.0045
    wire_radius=.5*(8*(2*radius)**3*turns*225/79e9)**.25
    anchor=-1.3845+wire_radius
    length=rear_face-wire_radius-anchor
    t=np.linspace(0.,2*pi*turns,turns*24+1)
    center=np.column_stack((anchor+length*t/t[-1],.511+radius*np.cos(t),
                            .816+radius*np.sin(t)))
    radial=np.column_stack((np.zeros_like(t),np.cos(t),np.sin(t)))
    tangent=np.column_stack((np.full_like(t,length/t[-1]),-radius*np.sin(t),radius*np.cos(t)))
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    around=np.arange(10)*2*pi/10
    normal=radial[:,None,:]*np.cos(around)[None,:,None]+np.cross(tangent,radial)[:,None,:]*np.sin(around)[None,:,None]
    return (center[:,None,:]+wire_radius*normal).reshape(-1,3).astype('f'),normal.reshape(-1,3).astype('f')

def mechanism():
    p=body('Arm',A);joint('Arm',P.RevoluteJoint,A,'Z')
    lathe('/World/Bearing',[(.001,.177),(.034,.177),(.034,.182),(.029,.186),(.021,.189),(.018,.21),(.012,.21),(.012,.177)],'graphite',80,(A[0],A[1],0))
    lathe(p+'/Rotor',[(.01,-.012),(.027,-.012),(.030,-.01),(.030,.009),(.028,.013),(.018,.015),(.016,.018),(.001,.018)],'vinyl')
    cyl(p+'/Cap',(0,0,.018),.012,.004,'alloy')
    for i,s in enumerate([-1,1]):
        route=[(.025*s,0,0),(.05*s,0,0),(.11*s,0,0),(.173*s,0,0),(.195*s,0,0),(.199*s,0,0)]
        tube(p+'/Spindle%d'%i,route,[(.022,.011),(.021,.011),(.018,.009),(.015,.008),(.012,.007),(.006,.005)],'vinyl',32)
        tube(p+'/Seam%d'%i,route,[(.023,.002),(.022,.002),(.019,.002),(.016,.002),(.013,.002),(.007,.001)],'graphite')
    for i,x in enumerate(JET):
        lathe(p+'/Jet%d'%i,[(.005,.006),(.0043,.011),(.0037,.0127),(.003,.013),(.0023,.0131),(.0016,.0125),(.00068,.0124),(.00068,.006)],'graphite',24,(x,0,0))
    for child in st.GetPrimAtPath(p).GetChildren():
        if child.IsA(G.Mesh):
            P.CollisionAPI.Apply(child)
            P.MeshCollisionAPI.Apply(child).CreateApproximationAttr('convexHull')
        elif child.IsA(G.Cylinder):
            P.CollisionAPI.Apply(child)
    # The striker projects 18 mm behind the door, the button retreats 4 mm in a sprung guide.
    box(PATH['WashDoor']+'/Tongue',(-.008,0,.664),(.018,.027,.018),'alloy')
    P.CollisionAPI.Apply(st.GetPrimAtPath(PATH['WashDoor']+'/Tongue'))
    pos=(-1.378,.511,.816)
    p=body('Latch',(-1.376,.511,.816));joint('Latch',P.PrismaticJoint,pos,'X',.006)
    # rest at +.006 m, face x -1.366, striker at -1.370
    box(p+'/contact',(0,0,0),(.012,.031,.019))
    tube(p+'/Bolt',[(-.006,0,0),(.004,0,0),(.006,0,0)],[(.016,.010),(.016,.010),(.013,.008)],'amber',24)
    box('/World/Receiver',(-1.399,.511,.820),(.029,.053,.034),'graphite')
    for i,y in enumerate([-.022,.022]):
        box('/World/CatchJaw%d'%i,(-1.372,.511+y,.816),(.025,.006,.025),'alloy')
    points,normals=latch_spring(-1.376-.006)
    faces=[[i*10+j,i*10+(j+1)%10,(i+1)*10+(j+1)%10,(i+1)*10+j]
           for i in range(len(points)//10-1) for j in range(10)]
    coil=mesh('/World/LatchSpring',points,faces,'alloy',False)
    coil.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    coil.SetNormalsInterpolation('vertex')
    cyl('/World/LockPin',(-1.372,.511,.829),.002,.049,'alloy','Y')
    mat('washLed',(.035,.064,.07),.18)
    light=st.GetPrimAtPath('/Finish/washLed/PBR')
    Sh.Shader(light).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    for i in range(3):
        cyl(PATH['WashDoor']+'/Led%d'%i,(.0479,-.041+i*.010,.675),.0025,.001,'washLed','X')
    for i in range(2):
        cyl(PATH['WashDoor']+'/Trim%d'%i,(.098,.238*(1-2*i),.579),.0146,.004,'graphite','Y')
    box('/World/Guide',(-1.284,.762,.887),(.004,.08,.017),'graphite')
    for i in range(6):
        box('/World/Notch%d'%i,(-1.281,.742+i*.008,.887),(.002,.001,.010),'alloy')
    p='/World/Catch';xform(p,WASTE)
    cyl(p+'/Base',(0,0,-.006),.117,.012,'alloy');P.CollisionAPI.Apply(st.GetPrimAtPath(p+'/Base'))
    lathe(p+'/Lip',[(.114,-.006),(.118,-.004),(.120,.052),(.119,.054),(.117,.053),(.114,.001)],'alloy')
    for i in range(32):
        t=i*pi/16
        box(p+'/fence%d'%i,(.117*cos(t),.117*sin(t),.024),(.003,.023,.054),None,q((0,0,1),t))
    for i in range(3):
        a=i*2*pi/3
        cyl(p+'/foot%d'%i,(.103*cos(a),.103*sin(a),-.015),.008,.006,'graphite')
    for i,(pos,size) in enumerate([((-1.59,.51,.532),.35),((-1.368,.54,.491),.18)]):
        l=UsdLux.RectLight.Define(st,'/World/WorkLight%d'%i)
        l.AddTranslateOp().Set(Gf.Vec3d(*pos));l.CreateWidthAttr(size);l.CreateHeightAttr(size*.5);l.CreateIntensityAttr(4800)
    l=UsdLux.SphereLight.Define(st,'/World/DoorLight')
    l.AddTranslateOp().Set(Gf.Vec3d(-1.403,.47,.763));l.CreateRadiusAttr(.008);l.CreateIntensityAttr(28000)
    l=UsdLux.RectLight.Define(st,'/World/Inspection')
    l.AddTranslateOp().Set(Gf.Vec3d(-1.449,.512,.68));l.AddRotateXOp().Set(180.)
    l.CreateWidthAttr(.20);l.CreateHeightAttr(.21);l.CreateIntensityAttr(4100)
    l=UsdLux.RectLight.Define(st,'/World/UnderRack')
    l.AddTranslateOp().Set(Gf.Vec3d(-1.61,.376,.186));l.AddRotateXOp().Set(180.)
    l.CreateWidthAttr(.26);l.CreateHeightAttr(.085);l.CreateIntensityAttr(1850)
    # JetSurface and Water are transient session prims. A root definition
    # would survive removal of the solver's session opinion at dry-out.
    # Both groups are disjoint triangles of one metric free surface. Only
    # the unobstructed, planar steel paths admit a local layered solution.
    G.Xform.Define(st,'/World/CatchWater')
    for group,material in [('Floor','wetAlloy'),('Immersion','film')]:
        front=G.Mesh.Define(st,'/World/CatchWater/'+group)
        front.CreateSubdivisionSchemeAttr('none')
        front.CreateNormalsAttr()
        front.SetNormalsInterpolation(G.Tokens.vertex)
        finish(front.GetPrim(),material)
        if group=='Floor':
            pv=G.PrimvarsAPI(front.GetPrim())
            pv.CreatePrimvar('displayColor',Sdf.ValueTypeNames.Color3fArray,G.Tokens.vertex)
            pv.CreatePrimvar('wetRoughness',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)
            pv.CreatePrimvar('waterCoat',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)
def build(file,refs):
    global st,mats
    file=Path(file).resolve();refs=Path(refs).resolve()
    st=Usd.Stage.CreateNew(str(file));mats={}
    st.GetRootLayer().subLayerPaths=[os.path.relpath(refs/'runtime/scenes/kitchen_03/scene.usda',file.parent)]
    st.SetDefaultPrim(st.GetPrimAtPath('/World'));G.SetStageUpAxis(st,'Z');G.SetStageMetersPerUnit(st,1)
    for a in (refs/'runtime/assets').glob('*/model.usdc'):
        proto=Usd.Stage.Open(str(a))
        for z in proto.Traverse():
            if z.HasAPI(P.MassAPI):assert abs(MASS[z.GetName()]-P.MassAPI(z).GetMassAttr().Get())<1e-6
    for p in st.GetPrimAtPath('/World/Dishwasher').GetChildren():
        if p.GetName().startswith(('rack0','slide0','lip0','band0')):p.SetActive(False)
    for p in list(st.Traverse()):
        if p.HasAPI(P.RigidBodyAPI) and p.GetName() not in NAMES:
            # These unrelated fixtures were immobile kinematics in the authored
            # kitchen. Static PhysX shapes retain their original geometry,
            # colliders, materials and transforms with no body to wake or sync.
            if p.GetChild('joint'):p.GetChild('joint').SetActive(False)
            p.RemoveAPI(P.RigidBodyAPI)
    gravity=P.Scene.Define(st,'/World/Gravity')
    gravity.CreateGravityMagnitudeAttr(9.81)
    gravity.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    mat('alloy',(.60,.66,.68),.245,.94);mat('vinyl',(.34,.42,.48),.28,.18)
    mat('cream',(.85,.765,.59),.19);mat('jade',(.113,.36,.315),.165)
    mat('biscuit',(.49,.42,.36),.6);mat('ink',(.018,.044,.079),.249)
    mat('sieve',(.046,.055,.068),.29,.1);mat('graphite',(.046,.055,.068),.29,.1);mat('amber',(.97,.32,.028),.26)
    mat('water',(.94,.98,.99),.025,0,.08)
    # Kit's volume transmission model keeps the wire, tub and ceramic visible
    # through thin water paths. The preview surface is for generic USD viewers.
    glass=Sh.Shader.Define(st,'/Finish/water/Transmission')
    mdl=Path(__file__).with_name('RinseWater.mdl')
    layer_dir=Path(st.GetRootLayer().realPath).parent
    glass.SetSourceAsset(Sdf.AssetPath(os.path.relpath(mdl,layer_dir)),'mdl')
    glass.SetSourceAssetSubIdentifier('RinseWater','mdl')
    glass.CreateOutput('out',Sdf.ValueTypeNames.Token)
    mats['water'].CreateSurfaceOutput('mdl').ConnectToSource(glass.ConnectableAPI(),'out')
    # Use the actual base finish as the substrate. The front interface is
    # a clear coat with water's F0 relative to Preview Surface's 4% coat.
    alloy=Sh.Shader(st.GetPrimAtPath('/Finish/alloy/PBR'))
    c,r,m=[alloy.GetInput(i).Get() for i in ('diffuseColor','roughness','metallic')]
    mat('wetAlloy',c,r,m)
    coat=Sh.Shader(st.GetPrimAtPath('/Finish/wetAlloy/PBR'))
    coat.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.041)
    measured_finish_input('wetAlloy','diffuseColor','displayColor',Sdf.ValueTypeNames.Float3,c)
    measured_finish_input('wetAlloy','roughness','wetRoughness',Sdf.ValueTypeNames.Float,r)
    measured_finish_input('wetAlloy','clearcoat','waterCoat',Sdf.ValueTypeNames.Float,.51)
    mat('film',(1.,1.,1.),.025,0,.02)
    thin=Sh.Shader.Define(st,'/Finish/film/Sheet')
    thin.SetSourceAsset(Sdf.AssetPath(os.path.relpath(mdl.with_name('CatchFilm.mdl'),layer_dir)),'mdl')
    thin.SetSourceAssetSubIdentifier('CatchFilm','mdl')
    thin.CreateInput('transmittance',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1))
    thin.CreateOutput('out',Sdf.ValueTypeNames.Token)
    mats['film'].CreateSurfaceOutput('mdl').ConnectToSource(thin.ConnectableAPI(),'out')
    for i,c in enumerate([(.43,.13,.027),(.19,.24,.036),(.71,.45,.22),(.63,.24,.031),(.28,.045,.022)]):mat('food%d'%i,c,.32-.024*i)
    rack();screen();mechanism()
    finishes={}
    for body_name,surfaces in WET_FINISHES.items():
        api=G.PrimvarsAPI(st.GetPrimAtPath(PATH[body_name]))
        for material,dry in surfaces.items():
            name='roughness_'+material
            api.CreatePrimvar(name,Sdf.ValueTypeNames.Float,G.Tokens.constant).Set(dry)
            finishes[material]=dry
    for material,dry in finishes.items():
        measured_finish_input(material,'roughness','roughness_'+material,Sdf.ValueTypeNames.Float,dry)
    G.PrimvarsAPI(st.GetPrimAtPath(PATH['WashDoor'])).CreatePrimvar(
        'washEmission',Sdf.ValueTypeNames.Float3,G.Tokens.constant).Set(Gf.Vec3f(0))
    measured_finish_input('washLed','emissiveColor','washEmission',Sdf.ValueTypeNames.Float3,Gf.Vec3f(0))
    for k in ('WashDoor','Lever1','WashSwitch'):
        a=P.MassAPI(st.GetPrimAtPath(PATH[k]));a.CreateCenterOfMassAttr(Gf.Vec3f(*COM[k]))
        if k in I:a.CreateDiagonalInertiaAttr(Gf.Vec3f(*I[k]));a.CreatePrincipalAxesAttr(Gf.Quatf(1))
    st.GetRootLayer().Save()
    st=None;mats={}
