"""Build free bodies, permanent welds before fracture, elastic flaps and support surfaces."""
import math
import numpy as np
import trimesh
from pxr import Usd,UsdGeom as G,UsdPhysics as P,Gf,Vt
from scipy.spatial.transform import Rotation
from _rk04selected import model as m,surfaces as sf
from .visual import as_v,ROOT,assemble

N='/World/FoodDynamics/'
def vf(a):return Gf.Vec3f(*map(float,a))
def quat(r):
    x,y,z,w=Rotation.from_matrix(r).as_quat()
    return Gf.Quatf(float(w),vf([x,y,z]))
def xf(stage,path,point,r):
    n=G.Xform.Define(stage,path)
    n.AddTranslateOp().Set(Gf.Vec3d(*map(float,point)))
    n.AddOrientOp().Set(quat(r))
    return n.GetPrim()
def collision(e,prim,gap=.00027):
    P.CollisionAPI.Apply(prim)
    if e.X:
        cfg=e.X.PhysxCollisionAPI.Apply(prim)
        cfg.CreateContactOffsetAttr(gap);cfg.CreateRestOffsetAttr(0.)
def convex(e,path,points,visible=False):
    points=np.array(points).reshape(-1,3)
    shell=trimesh.convex.convex_hull(points)
    g=G.Mesh.Define(e.stage,path)
    g.CreateSubdivisionSchemeAttr('none')
    g.CreatePointsAttr(as_v(shell.vertices))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(shell.faces.ravel(),dtype='i')))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(shell.faces),3,dtype='i')))
    if visible:
        g.CreateDisplayColorAttr([(0.21,.105,.044)])
        e.view.kelvin[path]=294.15
    else:
        g.CreateVisibilityAttr('invisible');g.CreatePurposeAttr('guide')
    P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
    collision(e,g.GetPrim())
def box(e,path,center,half,visible=False):
    convex(e,path,np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*half+center,visible)
def vessel(e,path,base,h,r0,r1,z0=-.007,facets=24):
    phi=np.linspace(0,2*np.pi,facets+1)
    convex(e,path+'/floor',base+np.array([[r0*np.cos(a),r0*np.sin(a),z] for a in phi[:-1] for z in (z0,0.)]))
    for j in range(facets):
        convex(e,path+'/wall_'+str(j),base+np.array([[(rho+w)*np.cos(a),(rho+w)*np.sin(a),z]
            for a in phi[j:j+2] for rho,z in [(r0,-.001),(r1,h)] for w in (0.,.0017)]))
def add_body(e,name,point,rot,kg):
    i=len(e.paths)
    path=N+name
    e.paths.append(path);e.lookup[path]=i
    prim=xf(e.stage,path,point,rot)
    P.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
    e.masses[i]=P.MassAPI.Apply(prim).CreateMassAttr(float(kg))
    if e.X:
        a=e.X.PhysxRigidBodyAPI.Apply(prim)
        a.CreateSolverPositionIterationCountAttr(12)
        a.CreateSolverVelocityIterationCountAttr(4)
        a.CreateSleepThresholdAttr(0.)
        if hasattr(a,'CreateEnableSpeculativeCCDAttr'):a.CreateEnableSpeculativeCCDAttr(True)
        e.X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    return i
def ijoint(e,name,i,j,where,ri,rj,pi,pj,flap=False):
    cls=P.RevoluteJoint if flap else P.FixedJoint
    q=cls.Define(e.stage,N+name)
    q.CreateBody0Rel().SetTargets([e.paths[i]])
    q.CreateBody1Rel().SetTargets([e.paths[j]])
    q.CreateLocalPos0Attr(vf(ri.T@(where-pi)))
    q.CreateLocalPos1Attr(vf(rj.T@(where-pj)))
    q.CreateLocalRot0Attr(quat(np.eye(3)))
    q.CreateLocalRot1Attr(quat(rj.T@ri))
    q.CreateCollisionEnabledAttr(False)
    if flap:
        q.CreateAxisAttr('Y')
        q.CreateLowerLimitAttr(0.)
        q.CreateUpperLimitAttr(0.)
        a=P.DriveAPI.Apply(q.GetPrim(),'angular')
        a.CreateTypeAttr('force')
        arm=.46*m.D[i]
        a.CreateStiffnessAttr(19*arm*arm*math.pi/180.)
        a.CreateDampingAttr(.79*arm*arm*math.pi/180.)
        a.CreateMaxForceAttr(.24)
        a.CreateTargetPositionAttr(0.)
    q.CreateJointEnabledAttr(True)
    return q

def build(e):
    b=e.b;s=e.stage
    G.Xform.Define(s,N[:-1])
    for n in ['Skillet','CasseroleLid']:
        s.GetPrimAtPath('/World/'+n).SetActive(False)
    e.flame=G.Imageable(s.GetPrimAtPath('/World/Flame_0_0'))
    knob=s.GetPrimAtPath('/World/Knob0')
    P.RigidBodyAPI(knob).CreateKinematicEnabledAttr(False)
    guide=knob.GetChild('guide')
    P.Joint(guide).CreateJointEnabledAttr(True)
    e.limit=P.RevoluteJoint(guide).GetUpperLimitAttr().Get()
    drive=P.DriveAPI.Apply(guide,'angular')
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(.04)
    if e.X:e.X.PhysxContactReportAPI.Apply(knob).CreateThresholdAttr(0.)
    # Replace the scripted tool rail with three real resting supports on the same counter.
    e.mix=np.array([1.577,.102,.934])
    e.dock=np.array([1.784,-1.171,1.039])
    b.p[m.KN]=[1.796,.062,.92705]
    b.p[m.SP]=[1.784,.152,.93]
    b.p[m.SIEVE]=[1.758,.221,.931]
    b.p[m.SB]=[1.407,.062,.934]
    b.p[m.LID]=e.dock
    b.p[6:12]+=e.mix-m.M
    for q,j in enumerate(m.CUP.values()):b.p[j]=[1.018+q*.075,.245,.934]
    # The previous guide could preload an end into the cutting surface.
    # Seat each whole pair at its measured skin minimum, with the same XY.
    forms=assemble(b,True)
    for i in range(0,6,2):
        floor=min(float(v[0][:,2].min()) for n,v in forms.items() if n.startswith(('skin'+str(i)+'_','skin'+str(i+1)+'_')))
        b.p[i:i+2,2]+=m.B[2]-floor
    forms=assemble(b,True)
    e.paths=[];e.lookup={};e.masses={}
    I=np.eye(3)
    rot=[sf.rx(b.angle[i]).T if i<6 else I for i in range(27)]
    for i,name in enumerate(m.names):
        assert add_body(e,name,b.p[i],rot[i],b.mass[i]*(.8 if i<6 else 1.))==i
    e.cap_filter=[];e.caps=[];e.seams=[];e.trim_joints=[];e.flaps=[];e.hinges=[]
    for j in range(3):
        i=2*j
        e.seams.append(ijoint(e,'length'+str(j),i,i+1,b.p[i],rot[i],rot[i+1],b.p[i],b.p[i+1]))
        origin=b.p[i]+[-m.D[i]/2,0,0]
        cap=add_body(e,'cap'+str(j),origin,I,.005)
        e.caps.append(cap)
        for key in ('calyx','stem'):
            points=forms[key+str(j)][0]-(m.RAW[i]+[-m.D[i]/2,0.,0.])
            # The fibrous skin overlaps the stem by 7 mm. Its collision
            # volume must terminate at the physical trim plane.
            points[:,0]=np.minimum(points[:,0],-.00004)
            convex(e,e.paths[cap]+'/'+key,points)
        e.trim_joints.append(ijoint(e,'stemJoint'+str(j),i,cap,origin,rot[i],I,b.p[i],origin))
        rel=P.FilteredPairsAPI.Apply(s.GetPrimAtPath(e.paths[cap])).CreateFilteredPairsRel()
        rel.SetTargets([e.paths[i+1]]);e.cap_filter.append(rel)
    for i in range(6):
        # Three regions, sharing exactly the selected nonlinear outer profile.
        # The blade interacts with their flesh through the local work law.
        j=add_body(e,'flap'+str(i),b.p[i],rot[i],b.mass[i]*.2)
        e.flaps.append(j)
        e.hinges.append(ijoint(e,'hinge'+str(i),i,j,b.p[i]+rot[i]@[0.,0.,.008],
            rot[i],rot[i],b.p[i],b.p[i],True))
        for lo,hi,bottom,top,k,key in [(0.,.50,0.,.5,i,'base'),(.5,1.,0.,.008,i,'lip'),(.5,1.,.008,.5,j,'roof')]:
            x=np.linspace(lo,hi,22)
            radius=sf.profile(i//2,x);curve=(-1)**i*sf.curve(i//2,x)
            points=[]
            for xi,r,c in zip(x,radius,curve):
                for z in np.linspace(bottom,min(r,top),10):
                    y=max(0.,r*r-z*z)**.5
                    for sign in (-1,1):points.append([(xi-.5)*m.D[i],c+sign*y,z])
            convex(e,e.paths[k]+'/'+key,points)
        # Free unseasoned mince nodes share their deforming granular bulk,
        # using non-overlapping compact cores for contacts.
        cell=trimesh.creation.icosphere(subdivisions=2)
        convex(e,e.paths[i+6]+'/mince',cell.vertices*[.0138,.017,.0108])
        # Close pairs on a freshly cut plane are filtered only while joined.
    e.mask=[]
    for j in range(3):
        i=2*j
        for a in (i,e.flaps[i]):
            prim=s.GetPrimAtPath(e.paths[a])
            rel=P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            rel.SetTargets([e.paths[i+1],e.paths[e.flaps[i+1]]]);e.mask.append(rel)
    for key,parts,i in [('knife',sf.steel(),m.KN),('spoon',sf.spoon_steel(),m.SP)]:
        for k,part in parts.items():convex(e,e.paths[i]+'/'+k,part)
    # Only cutting-tool/tissue pairs use the constitutive contact instead
    # of an impenetrable second proxy. Board and robot remain collidable.
    P.FilteredPairsAPI.Apply(s.GetPrimAtPath(e.paths[m.KN])).CreateFilteredPairsRel().SetTargets(
        [e.paths[j] for j in [*range(6),*e.flaps,*e.caps,m.ON,m.SH]])
    convex(e,e.paths[m.ON]+'/stalk',forms['white'][0]-m.LEEK)
    box(e,e.paths[m.SH]+'/leaves',np.zeros(3),[.038,.025,.0019])
    e.petiole=add_body(e,'petioles',m.HERB+[.045,0.,0.],I,.00018)
    box(e,e.paths[e.petiole]+'/stems',np.zeros(3),[.008,.0018,.0012])
    e.stem=ijoint(e,'snip',m.SH,e.petiole,m.HERB+[.037,0.,0.],I,I,m.HERB,m.HERB+[.045,0,0])
    P.MassAPI(s.GetPrimAtPath(e.paths[m.SH])).CreateMassAttr(.00360)
    for j in (m.LID,m.SIEVE):
        keys=('enamel','glass','pull') if j==m.LID else ('sieveRim','sieveHandle')
        for key in keys:convex(e,e.paths[j]+'/'+key,forms[key][0]-b.p[j])
    vessel(e,e.paths[m.SB],np.zeros(3),.045,.045,.062)
    for j in m.CUP.values():vessel(e,e.paths[j],np.zeros(3),.030,.021,.0235,facets=12)
    e.sticks=[]
    for i in range(2):
        p=np.array([1.485,.318+.018*i,.931])
        j=add_body(e,'chopstick'+str(i),p,I,.012)
        e.sticks.append(j)
        convex(e,e.paths[j]+'/shaft',sf.tube([-.102,0,0],[.102,0,0],.00195,.004,n=20))
    for name,center,r0,r1,h,base in [('pan',m.PAN,.132,.148,.047,-.008),
            ('plate',m.PL,.135,.163,.017,-.007),('mix',e.mix,.063,.09,.059,-.007)]:
        path=N+name
        e.lookup[path]=name
        G.Xform.Define(s,path)
        vessel(e,path,center,h,r0,r1,base,32)
    for key in ('handle','grip'):convex(e,N+'pan/'+key,forms[key][0])
    e.lookup[N+'board']='board'
    box(e,N+'board',m.B-[0.,0.,.009],[.181,.1645,.009])
    for j in range(3):
        key='dock'+str(j)
        convex(e,N+key,forms[key][0]-m.DOCK+e.dock)
        e.lookup[N+key]=key
    # Tang of the knife and handle of the spoon have physical wooden rests.
    for name,center,top in [('bladeRest',[1.923,.102],.95992),('ladleRest',[1.894,.162],.9791),
                             ('sieveRest',[1.849,.221],.941)]:
        h=top-.927
        box(e,N+name,np.array([*center,.927+h/2]),[.006,.015,h/2],True)
    e.knob=len(e.paths);e.paths.append('/World/Knob0')
    e.lookup['/World/Knob0']=e.knob
    e.natives=len(e.paths)
    for p in s.GetPrimAtPath('/World').GetChildren():
        if p.GetName().startswith('robot_') and p.HasAPI(P.RigidBodyAPI):
            e.lookup[str(p.GetPath())]=len(e.paths)
            e.paths.append(str(p.GetPath()))
    e.pos=np.zeros((len(e.paths),3))
    e.rot=np.empty((len(e.paths),3,3))
    e.vel=np.zeros_like(e.pos)
    e.spin=np.zeros_like(e.pos)
    e.previous_mass={i:a.Get() for i,a in e.masses.items()}
