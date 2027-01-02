"""08P assets, in metres. Food meshes and both sides of every interface exist at reset."""
from types import SimpleNamespace as NS
import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom as G, UsdPhysics as P, UsdShade as S, Vt

ROOT = "/World/Salad"
DIRTY = np.array([-1.44, -.772])
CLEAN = np.array([.859, -1.506])
BOX = np.array([[.690, -2.415], [1.026, -2.415]])
TABLE = .914
DECK = .808
BOARD = .930
from .contact import PITCH, EDGE
RIM = .060
HALF = np.array([.145, .107])
V = Gf.Vec3f

def vec(a):
    return V(*map(float, a))

def xyz(xy, z):
    return np.asarray([xy[0],xy[1],z])

def mesh(stage, path, points, faces, mat):
    m = G.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if mat:
        S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m

def collide(p):
    from pxr import PhysxSchema as X
    P.CollisionAPI.Apply(p)
    x = X.PhysxCollisionAPI.Apply(p)
    x.CreateContactOffsetAttr(.00045)
    x.CreateRestOffsetAttr(0.)

def box(st, path, pos, dim, mat=None, physical=True):
    g = G.Cube.Define(st, path)
    g.CreateSizeAttr(1)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    g.AddScaleOp().Set(vec(dim))
    if mat:
        S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    else:
        g.CreateVisibilityAttr("invisible")
    if physical:
        collide(g.GetPrim())
    return g

def material(st, name, rgb, rough, metal=0., opacity=1., field=False):
    path = ROOT + "/Looks/" + name
    mat = S.Material.Define(st, path)
    sh = S.Shader.Define(st, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    T = Sdf.ValueTypeNames
    col = sh.CreateInput("diffuseColor", T.Color3f)
    if field:
        reader = S.Shader.Define(st, path + "/Color")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", T.Token).Set("displayColor")
        col.ConnectToSource(reader.CreateOutput("result", T.Float3))
    else:
        col.Set(vec(rgb))
    for k, value in (("roughness", rough), ("metallic", metal), ("opacity", opacity), ("ior", 1.46), ("clearcoat", .16)):
        sh.CreateInput(k,T.Float).Set(value)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface",T.Token))
    return mat

def actor(st, path, pos, mass):
    g = G.Xform.Define(st, path)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    P.RigidBodyAPI.Apply(g.GetPrim())
    P.MassAPI.Apply(g.GetPrim()).CreateMassAttr(mass)
    from pxr import PhysxSchema as X
    rb = X.PhysxRigidBodyAPI.Apply(g.GetPrim())
    rb.CreateLinearDampingAttr(.12)
    rb.CreateAngularDampingAttr(.45)
    rb.CreateMaxDepenetrationVelocityAttr(.4)
    return g

def rounded(x, y, radius):
    points = []
    for i,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for a in np.linspace(i*math.pi/2,(i+1)*math.pi/2,9):
            points.append(((x-radius)*sx+radius*np.cos(a),(y-radius)*sy+radius*np.sin(a)))
    return np.array(points)

def shell(st, path, profiles, mat, caps=False):
    rings = [np.column_stack((rounded(x,y,r),np.full(36,z))) for x,y,r,z in profiles]
    faces = [(i*36+j,i*36+(j+1)%36,(i+1)*36+(j+1)%36,(i+1)*36+j)
             for i in range(len(rings)-1) for j in range(36)]
    if caps:
        faces += [tuple(reversed(range(36))),tuple(range(36*(len(rings)-1),36*len(rings)))]
    return mesh(st,path,np.vstack(rings),faces,mat)

def tube(st,path,lines,radius,mat):
    points, faces = [], []
    for line in lines:
        line = np.asarray(line)
        base = len(points)
        for i, p in enumerate(line):
            direction = line[min(i+1,len(line)-1)] - line[max(i-1,0)]
            direction /= np.linalg.norm(direction)
            ref = [0.,0.,1.] if abs(direction[2]) < .85 else [1.,0.,0.]
            u = np.cross(direction,ref); u /= np.linalg.norm(u)
            v = np.cross(direction,u)
            for a in np.arange(8)*np.pi/4:
                points.append(p+radius*(u*np.cos(a)+v*np.sin(a)))
        for i in range(len(line)-1):
            for j in range(8):
                k=base+8*i
                faces.append((k+j,k+(j+1)%8,k+8+(j+1)%8,k+8+j))
    return mesh(st,path,points,faces,mat)

def basket(st,side,xy,mats):
    path = ROOT + "/" + side + "Basket"
    floor = .703 if side=="Dirty" else .705
    actor(st,path,xyz(xy,DECK),.28)
    steel,band=mats
    lines=[]
    for axis,width,length in ((0,.141,.138),(1,.138,.141)):
        for offset in np.arange(-width,width+.001,.009):
            line=np.array([[-length-.012,offset,.064],[-length,offset,.005],[-length+.007,offset,.0],[length-.007,offset,0],[length,offset,.005],[length+.012,offset,.064]])
            lines.append(line[:,[axis,1-axis,2]] if axis else line)
    tube(st,path+"/WovenSteel",lines,.00105,steel)
    shell(st,path+"/RolledRim",[(.156,.153,.024,.061),(.160,.157,.026,.064),(.159,.156,.025,.070),(.154,.151,.022,.070)],band)
    box(st,path+"/PerforationSupport",(0,0,-.0015),(.284,.28,.003),None)
    for i,sign in enumerate((-1,1)):
        box(st,path+"/SideX"+str(i),(sign*.148,0,.032),(.004,.282,.064))
        box(st,path+"/SideY"+str(i),(0,sign*.145,.032),(.292,.004,.064))
        height=DECK-floor
        box(st,path+"/Foot"+str(i),(sign*.10,0,-height/2),(.009,.22,height),steel)
    return path

# Shared by the actual collision shapes and their measured overlap test.
GUIDE=.159
STROKE=.005
SHOULDER=(.145,.151,.024,-.004,-.0012)  # inner, outer, half-width, underside, top
TOE=(-.006,.002,.017,-.0064,-.0044)    # signed radial coordinates from slider

def latch_block(st,path,origin,side,bounds,mat):
    from pxr import PhysxSchema as X
    a,b,w,lo,hi=bounds
    g=box(st,path,np.asarray(origin)+[side*(a+b)/2,0,(lo+hi)/2],(b-a,2*w,hi-lo),mat)
    cp=X.PhysxCollisionAPI(g.GetPrim())
    cp.CreateContactOffsetAttr(.00015)
    cp.CreateRestOffsetAttr(.000020)
    return g

def slider(st,path,lid,pos,i,j,side,mat,base):
    from pxr import PhysxSchema as X
    catch=path+"/Shoulder"+str(j)
    latch_block(st,catch,(0,0,RIM),side,SHOULDER,base)
    # Each slider is a separate rigid body. It never inherits a rendered lid pose.
    body=ROOT+f"/Slide{i}_{j}"
    anchor=(side*GUIDE,0,0)
    rigid=actor(st,body,pos+anchor,.003)
    rb=X.PhysxRigidBodyAPI(rigid.GetPrim())
    rb.CreateSolverPositionIterationCountAttr(24)
    rb.CreateSolverVelocityIterationCountAttr(6)
    X.PhysxContactReportAPI.Apply(rigid.GetPrim()).CreateThresholdAttr(0.)
    latch_block(st,body+"/Hook",(0,0,0),side,TOE,mat)
    latch_block(st,body+"/Stem",(0,0,0),side,(-.002,.002,.017,TOE[4],.0015),mat)
    shell(st,body+"/Button",[(.0028,.020,.002,.0015),(.0028,.020,.002,.006),
          (.002,.019,.0018,.008)],mat,True)
    box(st,body+"/ButtonHull",(0,0,.0045),(.0056,.040,.006))
    for k,sy in enumerate((-1,1)):
        box(st,lid+f"/Guide{j}_{k}",(side*.154,sy*.022,.0035),(.018,.004,.004),base,False)
    joint=P.PrismaticJoint.Define(st,ROOT+f"/GuideJoint{i}_{j}")
    joint.CreateBody0Rel().SetTargets([lid])
    joint.CreateBody1Rel().SetTargets([body])
    joint.CreateLocalPos0Attr(vec(anchor))
    joint.CreateLocalPos1Attr(vec((0,0,0)))
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-STROKE if side>0 else 0.)
    joint.CreateUpperLimitAttr(0. if side>0 else STROKE)
    drive=P.DriveAPI.Apply(joint.GetPrim(),"linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(45.)
    drive.CreateDampingAttr(.64)
    drive.CreateMaxForceAttr(.27)
    drive.CreateTargetPositionAttr(0.)
    return NS(path=body,catch=catch,side=side,drive=drive)

def container(st, i, mats):
    glass,seal,latch,base=mats
    path=ROOT+"/Box"+str(i)
    root=G.Xform.Define(st,path)
    root.AddTranslateOp().Set(Gf.Vec3d(*xyz(BOX[i],TABLE)))
    x,y=HALF
    shell(st,path+"/Tub",[(x-.007,y-.007,.019,.002),(x,y,.020,RIM-.003),(x+.001,y+.001,.020,RIM),
                           (x-.003,y-.003,.018,RIM),(x-.010,y-.010,.017,.005)],glass)
    shell(st,path+"/Base",[(x-.007,y-.007,.017,0),(x-.007,y-.007,.017,.005)],base,True)
    box(st,path+"/BaseSupport",(0,0,.0025),(2*x-.014,2*y-.014,.005))
    box(st,path+"/Divider",(0,0,.025),(.003,2*y-.016,.044),glass)
    for j,s in enumerate((-1,1)):
        box(st,path+"/Xwall"+str(j),(s*(x-.002),0,RIM/2),(.004,2*y-.018,RIM))
        box(st,path+"/Ywall"+str(j),(0,s*(y-.002),RIM/2),(2*x-.018,.004,RIM))
    lid=ROOT+"/Lid"+str(i)
    # The open hooks extend below the gasket. Support parked covers from the middle.
    box(st,path+"/Rest",(0,.240,.004),(.260,.174,.008),base)
    pos=xyz(BOX[i]+[0,.240],TABLE+.0082)
    from pxr import PhysxSchema as X
    rigid=actor(st,lid,pos,.095)
    X.PhysxRigidBodyAPI(rigid.GetPrim()).CreateSolverPositionIterationCountAttr(24)
    X.PhysxContactReportAPI.Apply(rigid.GetPrim()).CreateThresholdAttr(0.)
    shell(st,lid+"/ClearCrown",[(x+.002,y+.002,.022,.001),(x+.001,y+.001,.021,.005),(x-.009,y-.009,.016,.009)],glass,True)
    shell(st,lid+"/Gasket",[(x-.004,y-.004,.018,.001),(x-.002,y-.002,.019,0),(x,y,.021,.001),(x,y,.021,.004)],seal)
    box(st,lid+"/Contact",(0,0,.003),(2*x+.001,2*y+.001,.006))
    clips=[slider(st,path,lid,pos,i,j,s,latch,base) for j,s in enumerate((-1,1))]
    return lid,pos,clips

def layout(idx):
    cuk=idx<2; n=10 if cuk else 2
    rad=(.0168+.0010*idx) if cuk else .0128+.0016*(.5+.5*np.sin(idx*2.43))
    length=PITCH*5 if cuk else rad*(.93+.09*np.sin(idx))
    if cuk:
        offset=np.array([.010*(-1)**idx,(-1)**idx*.097])
        workxy=[.219,-2.461+(idx-.5)*.044]
    else:
        k=idx-2
        offset=np.array([((k%6)-2.5)*.043+.0047*np.sin(4.1*k),((k//6)-.5)*.063+.012*np.cos(1.86*k)])
        workxy=[.219+EDGE[k%3],-2.315+(k//3)*.074]
    init=xyz(DIRTY+offset,DECK+rad+.002)
    board=xyz(workxy,BOARD+rad*.985)
    return n,rad,length,init,board

def food(st,mats,idx,j,count,radius,half_length,initial,board):
    cucumber = idx < 2
    # A single profile per parent in longitudinal coordinates. All cut planes
    # sample this profile from both sides, including the relief of each seed.
    seed = 1.37*idx+.27
    rng=np.random.default_rng(801170+idx)
    phase=rng.uniform(-np.pi,np.pi,10)
    ribs=int(rng.integers(9,15)) if cucumber else int(rng.integers(4,7))
    lobes=3 if cucumber else int(rng.choice([2,2,3,3,4]))
    taper=(4.55+idx*1.52) if cucumber else rng.uniform(1.85,2.28)
    bend=(.00175 if idx==0 else -.0027) if cucumber else rng.uniform(-.00062,.00062)
    elliptic=rng.uniform(.968,1.022)
    skew=rng.uniform(-.078,.078)
    shoulder=rng.uniform(.012,.046)
    lo,hi = (np.array([j,j+1])*2/count-1)*half_length
    cx=(lo+hi)/2
    path=ROOT+("/Cucumber" if cucumber else "/Tomato")+str(idx+1 if cucumber else idx-1)+"_p"+str(j)
    pos=initial+np.array([cx,0,0])
    def axis(u):
        return bend*(u*u-.32)+.0004*np.sin(3*u+phase[3])
    def ridge(u,a):
        return ribs*a+phase[0]+.67*u+.32*np.sin(3*a+u+phase[2])
    def section(x,a):
        u=x/half_length
        envelope=max(.0004,1-abs(u)**taper)**(.50 if cucumber else .51)
        flute=(.021 if cucumber else .011+shoulder*max(0,-u))*np.cos(ridge(u,a))
        uneven=.017*np.sin(3*a-1.6*u+phase[4])+.009*np.cos(2*a+phase[3]+2*u)
        swell=1+skew*u+(.025*np.cos(5*u+phase[6]) if cucumber else -.036*u)
        rad=radius*envelope*swell*(1+flute+uneven+.0035*np.sin(19*a+13*u+seed))
        return np.stack(np.broadcast_arrays(x-cx,axis(u)+rad*np.cos(a)*elliptic,rad*np.sin(a)*(.962 if cucumber else .988)),axis=-1)
    n=96
    ang=np.arange(n)*2*np.pi/n
    rings=np.linspace(lo,hi,16 if cucumber else 31)
    if not cucumber:
        rings=half_length*np.sin(np.linspace(np.arcsin(lo/half_length),np.arcsin(hi/half_length),31))
        rings[0],rings[-1]=lo,hi
    skin=np.array([section(x,ang) for x in rings])
    u=np.broadcast_to(rings[:,None]/half_length,skin.shape[:2])
    a=np.broadcast_to(ang,u.shape)
    fleck=np.sin(33*a+21*u+phase[1])*np.sin(9*a-37*u+phase[7])**3
    grain=np.sin(18*a+9*u+phase[9])*np.cos(7*a-17*u+phase[3])
    if cucumber:
        bands=(.5+.5*np.cos(ridge(u,a)))**2
        wax=np.clip(.36+.24*bands+.13*grain+.13*fleck+.16*np.sin(2*a+u+seed)+.13*idx,0,1)
        color=np.stack((.009+.052*wax**2,.037+.19*wax,.007+.027*wax),axis=-1)
        color+=(np.maximum(0,fleck-.68)**2*1.5)[...,None]
    else:
        blush=.5+.28*np.sin(3*a+1.5*u+seed)+.16*grain+.04*fleck
        gold=rng.uniform(0.,.055)
        color=np.stack((.40+2*gold+.25*blush,.009+gold*.75+.020*blush,.004+.010*blush),axis=-1)
        scar=np.clip((.024-(u+1)+.008*np.sin(ridge(u,a)))*130,0,1)
        color=color*(1-scar[...,None])+np.array([.25,.155,.035])*scar[...,None]
    soilmap=np.clip(1.6*np.sin(3*a+6*u+seed)*np.cos(7*a-4*u+phase[2])+.7*np.sin(14*a+17*u+phase[0])+.51*fleck-.19,0,1)
    widths=hi-lo
    y,z=skin[:,:,1],skin[:,:,2]
    area=.5*np.sum(y*np.roll(z,-1,axis=1)-z*np.roll(y,-1,axis=1),axis=1)
    mass=float(.5*np.dot(area[1:]+area[:-1],np.diff(rings))*(972 if cucumber else 991))
    paint=None; rind=None; sections_usd=[]; pigments=[]
    if st is not None:
        actor(st,path,pos,mass)
        faces=[(k*n+h,k*n+(h+1)%n,(k+1)*n+(h+1)%n,(k+1)*n+h) for k in range(len(rings)-1) for h in range(n)]
        rind=mesh(st,path+"/Skin",skin.reshape(-1,3),faces,mats[0])
        paint=rind.CreateDisplayColorPrimvar(G.Tokens.vertex)
        na=np.cross(np.roll(skin,-1,axis=1)-np.roll(skin,1,axis=1),np.gradient(skin,axis=0))
        na/=np.maximum(1.e-12,np.linalg.norm(na,axis=-1,keepdims=True))
        rind.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(na.reshape(-1,3).astype(np.float32)))
        rind.SetNormalsInterpolation(G.Tokens.vertex)
    count_rad=33
    f=np.linspace(.00001,1,count_rad)[:,None]
    yy=f*np.cos(ang);zz=f*np.sin(ang)
    sections=[]
    for side,x in enumerate([lo,hi]):
        q=x/half_length
        # Lobes twist with the parent axis. Paired seed counts, offsets and
        # thickness use a parent generator independent of the piece index.
        local=np.random.default_rng(1928+idx*73)
        chamber=np.zeros_like(yy); seeds=np.zeros_like(yy)
        for l in range(lobes):
            theta=2*np.pi*l/lobes+phase[1]+.49*q+local.uniform(-.18,.18)
            rr=local.uniform(.39,.50)+.036*np.sin(q*4+phase[l])
            span=local.uniform(.19,.28) if cucumber else local.uniform(.23,.32)
            width=local.uniform(.24,.32) if cucumber else local.uniform(1.03,1.46)/lobes
            def uv(an):
                return yy*np.cos(an)+zz*np.sin(an),zz*np.cos(an)-yy*np.sin(an)
            h,w=uv(theta)
            radial=h-rr+(.31 if cucumber else .92)*w*w+.016*np.sin(27*w+q)
            d=(radial/span)**2+(w/width)**2
            chamber=np.maximum(chamber,np.clip(1.27-d,0,1)**.52)
            ns=int(local.integers(4,8) if cucumber else local.integers(6,11))
            for k in range(ns):
                lateral=width*(1.60*((k+.5)/ns-.5)+local.uniform(-.066,.066))
                offset=rr+local.uniform(-.085,.09)-.5*lateral**2+.025*np.cos(q*6+k)
                a0=h-offset; a1=w-lateral
                turn=local.uniform(-.42,.42)+lateral*1.75
                dx=a0*np.cos(turn)+a1*np.sin(turn); dz=a1*np.cos(turn)-a0*np.sin(turn)
                size=local.uniform(.066,.122)
                seeds=np.maximum(seeds,np.exp(-((dx/size)**2+(dz/(size*.53))**2)*1.42))
        outer=section(x,ang)
        points=np.repeat(outer[None,:,:],count_rad,axis=0)
        points[:,:,1]=axis(q)+f*(outer[:,1]-axis(q))
        points[:,:,2]=f*outer[:,2]
        grain=np.sin(61*yy+19*zz+seed+q)*np.sin(37*zz-21*yy+q)
        points[:,:,0]+=(.00048*seeds-.00041*chamber+.000048*grain)*np.sin(f*np.pi)
        flesh=np.array([.65,.79,.41] if cucumber else [.72,.071+.4*gold,.026])
        gel=np.array([.28,.50,.16] if cucumber else [.20,.027+.18*gold,.008])
        col=flesh+(gel-flesh)*chamber[...,None]
        col+=(np.array([.94,.82,.42] if cucumber else [.95,.65,.18])-col)*seeds[...,None]
        if not cucumber:
            pith=.68*np.exp(-((f/(.19+.037*np.cos(lobes*ang+phase[4])))**2))
            col+=pith[...,None]*(np.array([.88,.41,.22])-col)
        edge=np.clip((f-.901)*10,0,1)
        col+=(np.array([.036,.145,.013] if cucumber else [.43,.012,.003])-col)*edge[...,None]
        colors=col*(.965+.062*grain[...,None])
        pigments.append(colors.reshape(-1,3).copy())
        ff=[(k*n+h,(k+1)*n+h,(k+1)*n+(h+1)%n,k*n+(h+1)%n) for k in range(count_rad-1) for h in range(n)]
        if not side: ff=[face[::-1] for face in ff]
        sections.append(points.reshape(-1,3).copy())
        if st is not None:
            # The cut plane is a material sample field at reset. Interior
            # sections acquire actual triangles only from the loaded sweep.
            exterior=(side==0 and j==0) or (side==1 and j==count-1)
            m=mesh(st,path+"/Section"+str(side),points.reshape(-1,3),ff if exterior else [],mats[1])
            sections_usd.append(m)
            m.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors.reshape(-1,3).astype(np.float32)))
    # Convex tissue proxy, with the actual cross-section and flat interface.
    hull=skin[::3,::12]
    if (len(rings)-1)%3: hull=np.concatenate((hull,skin[-1:,::12]))
    nh=len(hull); f=[(k*8+h,k*8+(h+1)%8,(k+1)*8+(h+1)%8,(k+1)*8+h) for k in range(nh-1) for h in range(8)]
    f.extend([tuple(reversed(range(8))),tuple(range((nh-1)*8,nh*8))])
    if st is not None:
        proxy=mesh(st,path+"/TissueSupport",hull.reshape(-1,3),f,None)
        proxy.CreateVisibilityAttr("invisible")
        collide(proxy.GetPrim())
        P.MeshCollisionAPI.Apply(proxy.GetPrim()).CreateApproximationAttr("convexHull")
    soil0=mass*(5.0 if cucumber else 1.3)
    body=NS(path=path,idx=idx,j=j,count=count,r=radius,h=widths/2,cx=cx,m=mass,init=pos,board=board+[cx,0,0],soil0=soil0,soil=soil0,film=0.,skin=20.1+.11*idx,core=19.4+.10*idx,paint=paint,color=color.reshape(-1,3),patch=soilmap.reshape(-1,1),lastpaint=None,kind=("heel" if j in (0,count-1) else "round") if cucumber else "half")
    body.hull=hull.reshape(-1,3)
    body.rind=skin.reshape(-1,3)
    body.faces=sections
    body.section_mesh=sections_usd
    body.pigments=pigments
    body.skin_mesh=rind
    body.exposed=np.zeros(2)
    body.rendered=body.rind
    body.rendered_ends=[None,None]
    if st is not None:
        body.normals=na.reshape(-1,3)
        body.quads=np.asarray(faces,np.int32)
        body.skin_color=body.color
        body.previous_extra=0
    body.surfaces=np.vstack([body.rind,*sections])
    body.ends=[np.vstack([skin[0],sections[0]]),np.vstack([skin[-1],sections[1]])]
    body.centroid=np.average(skin.mean(axis=1),axis=0,weights=area*np.gradient(rings))
    body.sectionT=np.full(2,body.core)
    body.opened=np.zeros(2,dtype=bool)
    body.lobes=lobes
    if st is not None:repaint(body)
    return body

def repaint(b):
    coverage=b.patch*(b.soil/b.soil0)*.95
    col=(b.color*(1-coverage)+np.array([.103,.059,.029])*coverage)*(1-.10*min(1,b.film/.07))
    b.skin_color=col
    b.paint.Set(Vt.Vec3fArray.FromNumpy(np.asarray(col,np.float32)))
