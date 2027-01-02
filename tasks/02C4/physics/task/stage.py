"""Compose the private kitchen before PhysX attaches. No runtime rigid pose edits."""
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom as G, UsdPhysics as P, PhysxSchema as X, Gf, Vt, UsdLux
from scipy.spatial.transform import Rotation
from recipe import *
from tissue import shaving
from stoneware import rim
from flow import vessel_data
import water
from shapes import nakiri,granule,garlic_cell,chopped_leaf,vessel, lathe, courgette, shimeji, ellipsoid, tube

def vec(v): return Gf.Vec3d(*map(float,v))

def mesh(stage,path,geometry):
    points,faces,colors=geometry
    m=G.Mesh.Define(stage,path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,dtype='f')))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces,np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors,dtype='f')))
    return m

def collider(p):
    P.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
    if p.IsA(G.Mesh): P.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
    a=X.PhysxCollisionAPI.Apply(p);a.CreateContactOffsetAttr(.0004);a.CreateRestOffsetAttr(0.)

def proxy(stage,path,r,offset=(0,0,0)):
    c=G.Cube.Define(stage,path);c.CreateSizeAttr(2)
    c.AddTranslateOp().Set(vec(offset));c.AddScaleOp().Set(Gf.Vec3f(*map(float,r)))
    c.CreateVisibilityAttr('invisible');collider(c.GetPrim())
    return c

def mount(stage,path,file,position=(0,0,0),scale=(1,1,1),rotation=(0,0,0),visual_only=True):
    w=G.Xform.Define(stage,path)
    w.AddTranslateOp().Set(vec(position));w.AddRotateXYZOp().Set(Gf.Vec3f(*map(float,rotation)))
    w.AddScaleOp().Set(Gf.Vec3f(*map(float,scale)))
    p=stage.DefinePrim(path+'/Asset');p.GetReferences().AddReference(str(file))
    if visual_only:
        for q in Usd.PrimRange(p):
            if q.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(q).CreateRigidBodyEnabledAttr(False)
            if q.HasAPI(P.CollisionAPI):P.CollisionAPI(q).CreateCollisionEnabledAttr(False)
    return w

def body(stage,name,pos,kg,tool=False):
    path='/World/'+('Tools/' if tool else 'Foods/')+name
    x=G.Xform.Define(stage,path);x.AddTranslateOp().Set(vec(pos));x.AddOrientOp().Set(Gf.Quatf(1))
    p=x.GetPrim();P.RigidBodyAPI.Apply(p);P.MassAPI.Apply(p).CreateMassAttr(float(kg))
    rb=X.PhysxRigidBodyAPI.Apply(p);rb.CreateLinearDampingAttr(.25);rb.CreateAngularDampingAttr(1.0)
    rb.CreateMaxDepenetrationVelocityAttr(.30);rb.CreateSolverPositionIterationCountAttr(8)
    # Assigned masses and body-frame inertia; tool origins are fixture attachment points.
    ma=P.MassAPI(p);ma.CreateCenterOfMassAttr(Gf.Vec3f(0));ma.CreateDiagonalInertiaAttr(Gf.Vec3f(max(kg*(.002 if tool else .00013),1e-8)))
    return path

def install(stage,refs):
    rng=np.random.default_rng(244)
    # Native diffuse work lights cover the board, dark skillet and service counter.
    for name,position,width,intensity in [
        ('WorkLight',[.32,-.66,1.53],.68,5200.),('ServiceLight',[-.57,-.74,1.53],.49,3600.)]:
        light=UsdLux.RectLight.Define(stage,'/World/'+name)
        light.CreateWidthAttr(width);light.CreateHeightAttr(.34);light.CreateIntensityAttr(intensity)
        light.CreateColorAttr(Gf.Vec3f(1.,.95,.87))
        light.AddTranslateOp().Set(vec(position));light.AddRotateXOp().Set(24.)
    studies=refs/'visual_studies'
    files={k:studies/v['entry'] for k,v in json.loads((studies/'index.json').read_text())['entries'].items()}
    for name in ('Steamer1','Lid1','Steamer0','Lid0'):
        stage.GetPrimAtPath('/World/'+name).SetActive(False)
    pan=mount(stage,'/World/CookingPan',refs/'runtime/assets/skillet/model.usdc',PAN,rotation=(0,0,-90),visual_only=False)
    for p in Usd.PrimRange(pan.GetPrim()):
        if p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
    mount(stage,'/World/CuttingBoard',files['chopping_board'],BOARD-[.007,.168,.008])
    proxy(stage,'/World/BoardSupport',(.17,.118,.004),BOARD-[0,0,.004])
    plates=[]
    rim_points,rim_faces=rim()
    for i,a in enumerate(PLATES):
        path='/World/Dish'+str(i)
        # Deep stoneware pasta plates. The inner profile is shared by
        # the static annulus and the flexible strand solver.
        dish=G.Xform.Define(stage,path);dish.AddTranslateOp().Set(vec(a))
        profile=DISH_PROFILE
        cream=(.88,.83,.71)
        mesh(stage,path+'/Glaze',lathe(profile,[cream if j not in (9,10) else (.16,.063,.027)
                                                 for j in range(len(profile))],96))
        c=G.Cylinder.Define(stage,path+'/Well');c.CreateRadiusAttr(.0595);c.CreateHeightAttr(.004)
        c.AddTranslateOp().Set(vec([0,0,.002]));c.CreateVisibilityAttr('invisible');collider(c.GetPrim())
        # Static concave triangle mesh, never a convex lid across the well.
        for j,pts in enumerate(rim_points):
            edge=G.Mesh.Define(stage,path+f'/Lip{j}')
            edge.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
            edge.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(rim_faces),3,np.int32)))
            edge.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(rim_faces.ravel()))
            edge.CreateSubdivisionSchemeAttr('none')
            edge.CreateVisibilityAttr('invisible')
            prim=edge.GetPrim()
            P.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
            api=X.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(.0004)
            api.CreateRestOffsetAttr(0.)
        plates.append(path)
    parts=[];tools={}; bindings=[]
    def piece(kind,index,pos,grams,geom,region='edible'):
        name=f'{kind}_{index:03d}'
        path=body(stage,name,pos,grams*.001)
        surface=mesh(stage,path+'/Tissue',geom)
        if kind in ('beef_pork_mince','grated_cheese','shimeji'):
            # Area-weighted normals keep small irregular lobes distinct
            # without specular glints on every triangle.
            v,f,_=geom
            face=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
            n=np.zeros_like(v)
            for col in f.T:np.add.at(n,col,face)
            n/=np.maximum(1.e-12,np.linalg.norm(n,axis=1,keepdims=True))
            surface.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n,dtype='f')))
            surface.SetNormalsInterpolation('vertex')
        # Keep a fixed collision hull separate from the moisture-dependent skin.
        if kind in ('shimeji','beef_pork_mince'):
            hull=mesh(stage,path+'/Envelope',geom);hull.CreateVisibilityAttr('invisible');collider(hull.GetPrim())
        else:collider(surface.GetPrim())
        parts.append(dict(path=path,kind=kind,region=region,mass=grams,pos=np.asarray(pos),mesh=surface,base=geom[2],vertices=geom[0]))
    for i in range(10):
        for j in range(2):
            v,f,c=courgette(i,j);v=v[:,[0,2,1]]
            pos=STOCK['courgette']+[(i-4.5)*.010,0,0]
            # Move mass centres apart while retaining the shared longitudinal interface.
            center=np.array([0,(1 if j==0 else -1)*.0083,0])
            piece('courgette',2*i+j,pos+center,5.75,(v-center,f,c))
    n=19
    for i in range(n):
        rad=.017*np.sqrt(i/n);ang=i*2.4
        pos=STOCK['shimeji']+[rad*np.cos(ang),rad*np.sin(ang),.009]
        vertices,faces,colors=shimeji(rng,rad*1.23*np.array([np.cos(ang),np.sin(ang)]))
        center=vertices.mean(axis=0)
        piece('shimeji',i,pos+center,44/n,(vertices-center,faces,colors))
    piece('shimeji',n,STOCK['shimeji']+[0,0,.004],6.,ellipsoid([.018,.019,.006],[.46,.38,.25],rng),'root')
    # A clove split into adjoining cells, including the narrow central germ.
    for i in range(12):
        d,geom=garlic_cell(i)
        piece('garlic',i,STOCK['garlic']+d,(.275,.44,.245)[i//4],geom)
    piece('garlic',12,STOCK['garlic'],.16,ellipsoid([.008,.001,.00094],[.4,.55,.13],rng),'germ')
    # 144 breakable parcels in one lightly packed mass, total 150 g.
    # A graded mass spectrum gives a compact but irregular raw mound.
    mass=rng.lognormal(0,.36,144);mass*=150/mass.sum()
    for i in range(144):
        row,col,layer=i%6,(i//6)%6,i//36
        d=np.array([(row-2.5)*.013,(col-2.5)*.013,.003+layer*.0122])
        d[:2]+=rng.uniform(-.0008,.0008,2)+(.0015 if layer%2 else -.0015)
        piece('beef_pork_mince',i,STOCK['beef_pork_mince']+d,mass[i],granule(rng,mass[i]))
    for kind,n in [('grated_cheese',84),('parsley',25)]:
        for i in range(n):
            if kind=='grated_cheese':
                # A loose layered pile with the same 84 parcel IDs.
                p=STOCK[kind]+[((i%5)-2)*.017,((i//5)%6-2.5)*.008,.001+(i//30)*.005]
                p+=rng.uniform(-.00055,.00055,3)
            else:p=STOCK[kind]+rng.uniform([-.019,-.018,0],[.019,.018,.008])
            piece(kind,i,p,MASS[kind]/n,chopped_leaf(rng) if kind=='parsley' else shaving(i,MASS[kind]/n))
    def tool(name,position,mass):
        path=body(stage,name,position,mass,True)
        tools[name]=dict(path=path,home=np.asarray(position),mass=mass)
        return path
    path=tool('Blade',BOARD+[.0,-.095,.093],.15)
    from sections import HALF
    knife=mesh(stage,path+'/GroundBlade',nakiri())
    collider(knife.GetPrim())
    finish(stage,knife,"KitchenSteel",.81,.31)
    # Replace only the knife/courgette and knife/clove interfaces by the
    # two-way cutting model, preserving blade/board and other contacts.
    exclude=P.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path)).CreateFilteredPairsRel()
    for part in parts:
        if part['kind'] in ('courgette','garlic'):exclude.AddTarget(part['path'])
    handle=lathe([(.006,0),(.008,.004),(.009,.013),(.010,.100),(.009,.108),(.006,.111)],
                 [(.25,.21,.18),(.15,.14,.11),(.055,.021,.008),(.144,.055,.019),(.08,.039,.016),(.07,.033,.012)],24)
    handle[0][:]=handle[0][:,[2,0,1]]*[-1.,1.,.92]+[-HALF,.0,.040]
    grip=mesh(stage,path+'/Walnut',handle);collider(grip.GetPrim())
    path=tool('Sticks',PAN+[-.15,-.065,.145],.031)
    for sign in (-1,1):
        points=np.array([[sign*.003,0,0],[sign*.005,-.027,.057],[sign*.009,-.085,.173]])
        m=mesh(stage,path+('/Left' if sign<0 else '/Right'),tube(points,.0028,[.43,.22,.077],12));collider(m.GetPrim())
    path=tool('Cover',np.array([-.24,-.337,.952]),.38)
    mount(stage,path+'/Skin',files['pot_lid'],[-.134,-.134,0],(.87,.87,.80))
    # Rim contacts only. Open underside clears the simmering food.
    for i in range(14):
        a=2*np.pi*i/14
        proxy(stage,path+f'/Rim{i}',[.006,.006,.002],[.132*np.cos(a),.132*np.sin(a),.001])
    path=tool('Fork',PLATES[0]+[.045,-.137,.082],.044)
    mount(stage,path+'/Skin',files['fork'],FORK_MOUNT)
    # Match the supplied fork's own convex tine, shoulder and handle surfaces.
    fork=stage.GetPrimAtPath(path+'/Skin/Asset')
    for item in Usd.PrimRange(fork):
        if item.GetName().startswith('COL_fork') and item.IsA(G.Mesh):
            collider(item)
    path=tool('Spoon',CUPS['ketchup']+[0,0,.095],.036)
    mount(stage,path+'/Skin',files['spoon'],[0,.052,0])
    proxy(stage,path+'/Bowl',[.011,.017,.002])
    for name,(mass,r,density) in DOSES.items():
        data=vessel_data(name)
        h=data['height']
        path=tool('Cup_'+name,CUPS[name],data['mass'])
        if name=='water':
            glass=mesh(stage,path+'/Glass',water.jug())
            handle=mesh(stage,path+'/Handle',water.handle())
            finish(stage,glass,'MeasuringGlass',roughness=.068,opacity=.16,ior=1.50)
            finish(stage,handle,'JugHandle',roughness=.085,opacity=.28,ior=1.50)
            # A narrow polished lip and hundred-millilitre graduation strokes.
            edge=lathe([(.05002,h-.0014),(.05002,h),(.049,h+.00049),(.0475,h+.00038)],
                       [[.56,.80,.84]]*4,96)
            finish(stage,mesh(stage,path+'/RolledEdge',(edge[0],edge[1][:6*96*3],edge[2])),
                   'RolledGlass',roughness=.09,opacity=.47,ior=1.50)
            for ml in range(100,601,50):
                t=np.linspace(-1.82,-1.69 if ml%100 else -1.41,12)
                tick=np.c_[.04915*np.cos(t),.04915*np.sin(t),
                           np.full(len(t),water.BOTTOM+ml*1.e-6/(np.pi*water.INNER**2))]
                mesh(stage,path+f'/Grad{ml}',tube(tick,.00027,[.065,.19,.21],8))
        else:
            mesh(stage,path+'/Ceramic',vessel(r,h,(.79,.77,.69),.88))
        proxy(stage,path+'/Foot',[.65*r,.65*r,.0015],[0,0,.0015])
        tools['Cup_'+name].update(data)
    return parts,tools

def finish(stage,m,name,metallic=0.,roughness=.27,opacity=None,ior=1.5):
    """Native preview material preserves per-vertex sauce and grain colours."""
    from pxr import UsdShade as S, Sdf
    path='/World/'+name
    mat=S.Material.Define(stage,path)
    shader=S.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    reader=S.Shader.Define(stage,path+'/Color')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
    reader.CreateInput('fallback',Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(.58,.21,.048) if not metallic else Gf.Vec3f(.63))
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float3))
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
    rough=shader.CreateInput('roughness',Sdf.ValueTypeNames.Float)
    rough.Set(roughness)
    if opacity is not None:
        shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(ior)
        m.CreateDisplayOpacityPrimvar('constant').Set([opacity])
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface',Sdf.ValueTypeNames.Token))
    S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return rough
