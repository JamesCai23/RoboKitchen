"""The selected mesh's material stations are free PhysX bodies. No position drives."""
from pathlib import Path
import math
from types import SimpleNamespace
import numpy as np
import trimesh
from pxr import Usd,UsdShade as Sh,UsdGeom as G,UsdPhysics as P,Gf,Vt
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from _rk_selected_01C3 import stage as mesh
from _rk_selected_01C3.garlic import Clove,CUT_WORK,GERM_WORK
M='/World/Meal/'
R='/World/PrawnRig/'
def vec(x):return Gf.Vec3f(*map(float,x))
def vectors(x):return Vt.Vec3fArray.FromNumpy(np.asarray(x,dtype='f',order='C'))
def pose(prim):
    m=G.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(m.ExtractTranslation()),np.array(m.ExtractRotationMatrix()).T
def xf(s,path,pos,z=0):
    x=G.Xform.Define(s,path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    x.AddRotateZOp().Set(float(z))
    return x.GetPrim()
def movable(t,prim,key,kg=None):
    rb=P.RigidBodyAPI.Apply(prim)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    if kg is not None:P.MassAPI.Apply(prim).CreateMassAttr(float(kg))
    path=str(prim.GetPath())
    if path in t.paths or key in t.keys:raise RuntimeError('Duplicate rigid '+key)
    t.keys[key]=len(t.paths)
    t.paths.append(path)
    t.names[path]=key
    if t.X:
        t.X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        q=t.X.PhysxRigidBodyAPI.Apply(prim)
        q.CreateSleepThresholdAttr(0.)
        q.CreateSolverPositionIterationCountAttr(12)
        q.CreateSolverVelocityIterationCountAttr(4)
        if hasattr(q,'CreateEnableSpeculativeCCDAttr'):q.CreateEnableSpeculativeCCDAttr(True)
    return prim

def collision(t,prim,gap=.0003):
    P.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    if t.X:
        api=t.X.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(gap)
        api.CreateRestOffsetAttr(0.)
def proxy(t,path,solid):
    x=mesh.mesh(t.stage,path,solid,(.4,.4,.4),proxy=True)
    collision(t,x.GetPrim())
    return x
def convex(t,path,points):
    return proxy(t,path,trimesh.convex.convex_hull(points))
def bowl(t,path,r,h,base):
    # A closed floor and open rim. No convex lid over a grippable vessel.
    phi=np.linspace(0,2*np.pi,21)
    convex(t,path+'/bottom',np.array([[base*np.cos(a),base*np.sin(a),z]
                      for a in phi[:-1] for z in (0.,.0018)]))
    for j in range(20):
        convex(t,path+'/wall_'+str(j),np.array([[(rr+off)*np.cos(a),(rr+off)*np.sin(a),z]
               for a in phi[j:j+2] for rr,z in [(base,.001),(r,h)] for off in (0.,-.00165)]))

def hinge(t,path,previous,curr,offset):
    j=P.Joint.Define(t.stage,path)
    j.CreateBody0Rel().SetTargets([previous]);j.CreateBody1Rel().SetTargets([curr])
    j.CreateLocalPos0Attr(vec(offset));j.CreateLocalPos1Attr(vec((0,0,0)))
    j.CreateCollisionEnabledAttr(False)
    for axis in ('transX','transY','transZ','rotX','rotY','rotZ'):
        limits={'rotY':(-.33,.33),'rotZ':(-.38,.81)}
        low,high=np.degrees(limits[axis]) if axis in limits else (1.,-1.)
        a=P.LimitAPI.Apply(j.GetPrim(),axis)
        a.CreateLowAttr(float(low));a.CreateHighAttr(float(high))
    # Angular drives are expressed per degree in USD, per radian in dynamics.py.
    for axis,k,d,f in [('rotY',.0024,.000044,.002),('rotZ',.0029,.000036,.002)]:
        drive=P.DriveAPI.Apply(j.GetPrim(),axis)
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(k*math.pi/180)
        drive.CreateDampingAttr(d*math.pi/180)
        drive.CreateMaxForceAttr(f)
        target=drive.CreateTargetPositionAttr(0.)
    t.targets.append(target)

def anatomies(t):
    t.links={};t.skin=[];t.origins=[];t.targets=[]
    t.planes={}
    t.complete_fans=np.zeros(14,bool); ratios=[]
    for i,uid in enumerate(t.food.IDS):
        parent=t.stage.GetPrimAtPath(M+uid)
        off,r=pose(parent)
        angle=np.degrees(np.arctan2(r[1,0],r[0,0]))
        parent.RemoveAPI(P.RigidBodyAPI)
        parent.RemoveAPI(P.MassAPI)
        G.Xformable(parent).ClearXformOpOrder()
        spec=t.food.Spec(i)
        ratios.append(spec.length/spec.width)
        parts=list(spec.surfaces())
        meat=parts[0]
        origins=meat.xyz[:-2].reshape(-1,56,3)[1::18].mean(axis=1)[:6]
        t.origins.append(origins)
        regional=[meat.xyz[meat.station==j] for j in range(6)]
        vol=np.array([ConvexHull(a).volume for a in regional])
        comps=t.records[uid]['components']
        kg=(comps['muscle']['mass_kg']+comps['vein']['mass_kg'])*vol/vol.sum()
        kg[5]+=sum(comps[b.name]['mass_kg'] for b in parts if b.kind=='tail')
        np.testing.assert_allclose(kg.sum(),t.k.mass[i],atol=1e-11,rtol=0.)
        for j in range(6):
            name=uid+'_'+str(j)
            path=R+name
            movable(t,xf(t.stage,path,off+r@origins[j],angle),name,kg[j])
            t.links[name]=(i,j)
            # Reuse selected decimated collision hull, including individual uropods.
            hulls=['hull_'+str(j)]
            if j==5:hulls+=[part.name+'_hull' for part in parts if part.kind=='tail']
            for n in hulls:
                old=G.Mesh.Get(t.stage,M+uid+'/'+n)
                pts=np.array(old.GetPointsAttr().Get(),float)-origins[j]
                if n.startswith("hull_"):
                    eq=ConvexHull(pts).equations
                    t.planes[i,j]=(eq[:,:3],eq[:,3])
                new=G.Mesh.Define(t.stage,path+'/'+n)
                new.CreatePointsAttr(vectors(pts))
                new.CreateFaceVertexIndicesAttr(old.GetFaceVertexIndicesAttr().Get())
                new.CreateFaceVertexCountsAttr(old.GetFaceVertexCountsAttr().Get())
                new.CreateSubdivisionSchemeAttr('none')
                new.CreateVisibilityAttr('invisible')
                new.CreatePurposeAttr('guide')
                P.MeshCollisionAPI.Apply(new.GetPrim()).CreateApproximationAttr('convexHull')
                collision(t,new.GetPrim(),.00018)
                old.GetPrim().SetActive(False)
            if j:
                hinge(t,path+'/elastic',R+uid+'_'+str(j-1),path,origins[j]-origins[j-1])
            if j==5:t.complete_fans[i]=len(hulls)==6
        skin=[]
        for part in parts:
            path=M+uid+'/'+part.name
            prim=t.stage.GetPrimAtPath(path)
            t.fields.add(path)
            nrm=np.array(G.Mesh(prim).GetNormalsAttr().Get(),float)
            st=part.station.astype(int)
            xyz=part.xyz-origins[st]
            if part.kind=='muscle':
                for j in range(6):
                    for face in (0,1):
                        pick=np.flatnonzero((st==j)&(part.layer==4*face)&(np.abs(nrm[:,2])>.48))
                        t.k.solids.bindings[i,j,face]=pick,xyz[pick]
            # The material hull follows its own station, not an analytic moving centre line.
            skin.append((part,xyz,nrm,prim))
        t.skin.append(skin)
        t.fields.add(M+uid)
    t.origins=np.array(t.origins)
    ratios=np.array(ratios)
    t.gain=.486*np.clip(1.+.54*(ratios/ratios.mean()-1),.93,1.07)[:,None]
    t.old_target=np.zeros(70)
    t.k.solids.host=SimpleNamespace(ids=np.arange(84).reshape(14,6),data=SimpleNamespace(
        xpos=t.xyz.reshape(-1,3),xmat=t.rot.reshape(-1,9)))
def strain(t):
    conversion=t.k.set.mean(axis=2)
    theta=np.degrees(t.gain*.5*(conversion[:,1:]+conversion[:,:-1])*np.linspace(1.2,.8,5)).ravel()
    for n in np.flatnonzero(theta!=t.old_target):
        t.targets[n].Set(float(theta[n]))
    t.old_target=theta

def garlic(t):
    # The selected clove's measured sections constitute a connected graph.
    c=t.clove=Clove()
    t.chips={};t.edges={};t.germ_removed=False;t.mince_kg=0.
    t.garlic_landed=set()
    t.stage.GetPrimAtPath(M+'garlic').SetActive(False)
    start=np.array([.007,.131,.942100003])
    def unit(name,part,mass,rgb):
        center=part.center_mass.copy()
        body=movable(t,xf(t.stage,R+name,start+center),name,mass)
        m=part.copy().apply_translation(-center)
        g=mesh.mesh(t.stage,R+name+'/clove',m,rgb,collide='hull')
        collision(t,g.GetPrim(),.0001)
        t.chips[name]=(center,mass)
        return body
    def joint(a,b,kind,xyz,joules):
        id=str(len(t.edges))
        j=P.FixedJoint.Define(t.stage,R+'bond_'+id)
        j.CreateBody0Rel().SetTargets([R+a]);j.CreateBody1Rel().SetTargets([R+b])
        j.CreateLocalPos0Attr(vec(xyz-t.chips[a][0]));j.CreateLocalPos1Attr(vec(xyz-t.chips[b][0]))
        j.CreateCollisionEnabledAttr(False)
        t.edges[a,b]=[j.CreateJointEnabledAttr(True),kind,float(joules),np.asarray(xyz),0.]
    for i in range(2):
        for j,part in enumerate(c.parts[i]):
            name=f'lobe_{i}_{j}'
            unit(name,part,c.mass[i,j],(.78,.69,.39))
            if j:
                xyz=c.rings[i][c.bounds[j]].mean(0)
                joint(f'lobe_{i}_{j-1}',name,'knife',xyz,CUT_WORK*c.widths[i,j-1]*c.limits[i,j-1])
    unit('germ',c.germ,c.germ_mass,(.51,.58,.16))
    # Adjacent faces of the intact clove cannot physically collide through
    # sealed tissue. Release these filters when the longitudinal seam tears.
    t.seam=[]
    for j in range(12):
        left=f'lobe_0_{j}';right=f'lobe_1_{j}'
        a=t.stage.GetPrimAtPath(R+left)
        rel=P.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel()
        rel.SetTargets([R+right,R+'germ'])
        rel1=P.FilteredPairsAPI.Apply(t.stage.GetPrimAtPath(R+right)).CreateFilteredPairsRel()
        rel1.SetTargets([R+'germ'])
        t.seam.append((rel,rel1,R+right))
    seam_area=float(np.dot(c.dx,c.top-c.bottom))
    joint('lobe_0_6','lobe_1_6','knife',c.germ.center_mass,CUT_WORK*seam_area)
    joint('lobe_0_6','germ','pick',c.germ.center_mass,GERM_WORK)

def install(t,X):
    t.X=X
    s=t.stage
    asset=Path(t.h.root).parent/'references/runtime/assets'
    source=Path(t.h.payload)/'task/meal.usdc'
    if not source.is_file():raise FileNotFoundError(source)
    s.OverridePrim('/World/Meal').GetReferences().AddReference(str(source),'/World/Meal')
    for name in ('wok','spatula'):
        if s.GetPrimAtPath('/World/'+name):s.GetPrimAtPath('/World/'+name).SetActive(False)
    G.Xform.Define(s,R[:-1])
    for name,proto,pos in [('fork','tastingfork_f8db62bdc4d7e64f',(-1.09,.042,.913)),
                           ('skillet','skillet',(-1.421,-.623,.976))]:
        model=asset/proto/'model.usdc'
        if not model.exists():raise FileNotFoundError(model)
        obj=G.Xform.Define(s,M+name)
        obj.GetPrim().GetReferences().AddReference(str(model))
        obj.ClearXformOpOrder()
        obj.AddTranslateOp(opSuffix='setup').Set(pos)
        if name=='fork':obj.AddRotateXYZOp(opSuffix='setup').Set((90,0,90))
        if name=='skillet':
            # Same fixed support as selected Kitchen. Thermal field lives at
            # this physical plate. No pan tracking force is applied.
            P.RigidBodyAPI(obj).CreateKinematicEnabledAttr(True)
        else:movable(t,obj.GetPrim(),name)
        t.names[M+name]=name
    t.paths_pan=M+'skillet'
    t.dials={}
    for name in ('dial_2','tap','faucet','knife'):
        prim=s.GetPrimAtPath('/World/'+name)
        movable(t,prim,name)
        if name=='knife':continue
        joint=next(x for x in prim.GetChildren() if x.IsA(P.RevoluteJoint))
        P.Joint(joint).CreateJointEnabledAttr(True)
        drive=P.DriveAPI.Apply(joint,'angular')
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(.04)
        j=P.RevoluteJoint(joint)
        t.dials[name]=(pose(prim)[1],'XYZ'.index(j.GetAxisAttr().Get()),float(j.GetUpperLimitAttr().Get()))
    t.names['/World/bowl']='wash_bowl'
    t.names['/World/board']='board'
    t.names['/World']='world'
    t.cups={};t.portions={}
    for prim in list(s.GetPrimAtPath(M[:-1]).GetChildren()):
        name=prim.GetName()
        if name.startswith('shrimp_') or name in ('Materials','garlic','skillet','fork'):continue
        if name in t.amounts and name!='lemon':continue
        t.names[M+name]=name
        if name.startswith('cup_'):
            lot=name[4:]
            stock=s.GetPrimAtPath(M+lot)
            g=G.Mesh(s.GetPrimAtPath(M+name+'/glass'))
            vertices=np.asarray(g.GetPointsAttr().Get(),float)
            radius,height=float(vertices[:,0].max()),float(vertices[:,2].max())
            glass_mass=max(.018,2490.*np.pi*.00175*radius*(radius+2*height))
            t.cups[name]=lot,radius,height,glass_mass
            movable(t,prim,name,glass_mass+t.k.ledger.initial[lot])
            g.GetPrim().RemoveAPI(P.CollisionAPI)
            bowl(t,M+name,radius,height,radius*.65)
            child=s.OverridePrim(M+name+'/contents')
            child.GetReferences().AddReference(str(source),M+lot+'/portion')
            child.RemoveAPI(P.CollisionAPI)
            Sh.MaterialBindingAPI.Apply(child).Bind(Sh.Material.Get(s,M+"Materials/wet"))
            g=G.Mesh(child)
            G.Xformable(g).AddTranslateOp(opSuffix='loaded').Set((0.,0.,.0018))
            t.portions[lot]=(g,np.asarray(g.GetPointsAttr().Get(),float))
            stock.SetActive(False)
        elif name in ('mix_bowl','sieve'):
            movable(t,prim,name,.258 if name=='mix_bowl' else .097)
            s.GetPrimAtPath(M+name+'/surface').RemoveAPI(P.CollisionAPI)
            if name=='mix_bowl':bowl(t,M+name,.122,.0938,.088)
            else:bowl(t,M+name,.107,.0657,.072)
        elif prim.HasAPI(P.RigidBodyAPI):
            movable(t,prim,name)
    anatomies(t)
    garlic(t)
    for path in ('/World/Meal','/World/bowl','/World/board','/World/knife'):
        for obj in Usd.PrimRange(s.GetPrimAtPath(path)):
            if obj.HasAPI(P.CollisionAPI):
                collision(t,obj)
                if obj.HasAPI(P.MeshCollisionAPI) and obj.GetParent().GetName() in t.keys:
                    P.MeshCollisionAPI(obj).CreateApproximationAttr('convexHull')
    for obj in Usd.PrimRange(s.GetPrimAtPath(M+'fork')):
        if obj.HasAPI(P.CollisionAPI):obj.RemoveAPI(P.CollisionAPI)
    # Explicit gaps for the four real fork tines, rotation inherited from candidate.
    _,r=pose(s.GetPrimAtPath(M+'fork'))
    for j,(y,x,ry,rx) in enumerate([(-.009,.015,.00155,.015),(-.003,.015,.00155,.015),
          (.003,.015,.00155,.015),(.009,.015,.00155,.015),(0,.052,.011,.023),(0,.123,.008,.048)]):
        rz=.0014 if j<4 else .003
        points=np.array([[x+dx,y+dy,dz] for dx in (-rx,rx) for dy in (-ry,ry) for dz in (-rz,rz)])
        convex(t,M+'fork/tine_'+str(j),points@r)
    t.asset_masses={n:P.MassAPI(s.GetPrimAtPath(path)).GetMassAttr() for n,j in t.keys.items()
                    for path in [t.paths[j]]}
