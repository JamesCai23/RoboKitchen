"""Scene-local, physically supported equipment. Layout resolved after task construction."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from pxr import Gf,Usd,UsdGeom as G,UsdPhysics as P,UsdShade as Sh
from robokitchen.data import asset_path
ROOT=Path(__file__).parent
IDENTIFIERS=json.loads((ROOT.parent/'bindings.json').read_bytes())['room']
heights=[.910,.890,.910,.927,.910,.932,.927,.914,.915,.915]
# x,y in world metres, near the back of a workstation. Separate homes for
# mise en place, cookware, condiments and crockery. No placements on ranges.
anchors={
'01':[(-1.03,.19),(-1.78,.38),(-.58,.19),(1.68,.4)],
'02':[(-1.19,-.82),(.71,-.108),(-.672,-.16),(-1.2,-2.54)],
'03':[(-1.83,-1.48),(-1.79,.52),(-1.79,-.12),(1.22,.18)],
'04':[(2.18,-.44),(1.35,.52),(2.16,.21),(-.74,.47)],
'05':[(-.66,-1.52),(-.56,.06),(-.61,-2.21),(.11,2.06)],
'06':[(-.85,-1.9),(1.46,-1.9),(.81,-2.02),(1.52,-1.31)],
'07':[(-1.68,-.43),(1.62,-.37),(-.64,-.43),(1.67,.4)],
'08':[(-.72,.45),(.99,-2.57),(.35,-2.57),(.16,-2.49)],
'09':[(-.56,.48),(.78,.38),(1.94,.37),(-2.15,.37)],
'10':[(.45,.46),(.13,-2.28),(.83,.47),(.34,-2.99)]}
# A composite object moves as a unit. No recipe quantities or rewards are attached.
shapes={'DutchOven':(2.6,[(.077,0,.012),(.091,.012,.087),(.06,.087,.093),(.017,.093,.113)]),
 'SidePlates':(1.48,[(.049,0,.005),(.075,.005,.013),(.097,.013,.048)]),
 'Utensils':(.84,[(.047,0,.012),(.052,.012,.136),(.041,.136,.245),(.052,.245,.30)]),
 'Jar':(.62,[(.045,0,.12),(.01,.12,.132)]),'Mill':(.23,[(.028,0,.038),(.019,.038,.12),(.026,.12,.18)])}
def scan(stage,room):
    h=heights[int(room)-1]
    cache=G.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    surfaces=[]; obstacles=[]; polygons={}
    for prim in stage.Traverse():
        if not prim.IsA(G.Gprim):continue
        coll=prim.HasAPI(P.CollisionAPI) and P.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        if not coll and (G.Imageable(prim).ComputeVisibility()=='invisible' or G.Imageable(prim).ComputePurpose() in ['guide','proxy']):continue
        b=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if b.IsEmpty():continue
        a,z=np.array(b.GetMin()),np.array(b.GetMax())
        if a[2]>h+.39 or z[2]<h-.003:continue
        path=str(prim.GetPath())
        meshtop=path in ('/World/Suite/stone','/World/Bow/Deck/Ivory')
        if prim.IsA(G.Mesh) and (meshtop or (not coll and min((z-a)[:2])>.25 and z[2]>h+.002)):
            mesh=G.Mesh(prim)
            matrix=np.array(G.Xformable(prim).ComputeLocalToWorldTransform(0))
            xyz=np.asarray(mesh.GetPointsAttr().Get(),float)@matrix[:3,:3]+matrix[3,:3]
            q=xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)]
            n=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int)
            if not len(n):continue
            begin=np.cumsum(n)-n
            lo=np.minimum.reduceat(q,begin,axis=0);hi=np.maximum.reduceat(q,begin,axis=0)
            if meshtop:
                from shapely import Polygon,union_all
                polys=[Polygon(q[i:i+j,:2]) for i,j in zip(begin,n) if np.min(q[i:i+j,2])>h-.0006]
                polygons[path]=union_all([p for p in polys if p.is_valid and p.area>1.e-10]).buffer(.00005)
            else:
                mask=(hi[:,2]>h+.002)&(lo[:,2]<h+.39)
                # Aggregate only nearby faces in small bins to preserve voids in large mesh batches.
                if mask.any():
                    box=np.c_[lo[mask],hi[mask]]
                    cells,group=np.unique(np.floor((box[:,:3]+box[:,3:])/.11).astype(int),axis=0,return_inverse=True)
                    left=np.full(cells.shape,np.inf);right=-left
                    np.minimum.at(left,group.ravel(),box[:,:3]);np.maximum.at(right,group.ravel(),box[:,3:])
                    obstacles.extend((x,y,path) for x,y in zip(left,right))
                continue
        if coll and (prim.IsA(G.Cube) or meshtop) and abs(z[2]-h)<.0012 and min((z-a)[:2])>.155 and max((z-a)[:2])>.32:
            surfaces.append((a,z,path))
        if z[2]>h+.002 and min((z-a)[:2])>.0001:obstacles.append((a,z,path))
    return surfaces,obstacles,polygons
def resolve(stage,key):
    room=key[:2];idx=int(room)
    meta=json.loads((ROOT/'layout.json').read_bytes())
    tops,obs,polygons=scan(stage,room)
    # A measured wiping stroke sweeps this area after the third serving.
    # Reserve the complete path, including the cloth half-width and travel error.
    if key=='09E':
        obs.append((np.array([-.90,.245,.915]),np.array([-.52,.369,1.02]),'CounterClothSweep'))
    # Keep jars outside the measured reach and sliding paths on the island.
    if key in ('02M','02P'):
        obs.append((np.array([-.78,-.65,.89]),np.array([-.61,-.25,1.40]),'IslandTransferSweep'))
    sites=[]
    for a,z,path in tops:
        x,y=np.meshgrid(*(np.arange(a[j]+.05,z[j]-.04,.026) for j in (0,1)))
        grid=np.stack([x.ravel(),y.ravel()],axis=1)
        if not len(grid):continue
        sites.append((grid,np.minimum(grid-a[:2],z[:2]-grid),float(z[2]),path))
    choices=[]
    for name,num,zone,dx,dy in [('Utensils',3,0,0,0),('DutchOven',3,1,0,0),('SidePlates',2,3,0,0),('Mill',2,2,0,0),('Mill',2,2,.082,.009),('Jar',3,0,.16,.02),('Jar',3,1,-.18,0),('Jar',3,2,-.11,.01)]:
        label=name+str((idx+zone+int(dx!=0))%num)
        item=meta[label]
        target=np.array(anchors[room][zone])+[dx,dy]
        half=np.maximum(-np.array(item['lo'][:2]),item['hi'][:2])
        stack=[]
        for grid,edge,h,support in sites:
            take=(edge>=half+.016).all(axis=1)&(np.linalg.norm(grid-target,axis=1)<.56)
            g=grid[take]
            if not len(g):continue
            rel=[(a[:2],z[:2]) for a,z,_ in obs if a[2]<h+item['hi'][2]+.035 and z[2]>h+.002]
            if rel:
                bounds=np.array(rel);free=np.ones(len(g),bool)
                for a,z in bounds:
                    free &= ((g+half+.025<a)|(g-half-.025>z)).any(axis=1)
                g=g[free]
            if not len(g):continue
            if support in polygons:
                import shapely
                a=g-half-.015;b=g+half+.015
                g=g[shapely.covers(polygons[support],shapely.box(a[:,0],a[:,1],b[:,0],b[:,1]))]
                if not len(g):continue
            d=np.linalg.norm(g-target,axis=1)
            j=d.argmin()
            stack.append((float(d[j]),support,*g[j].tolist(),h))
        if not stack:continue
        dist,support,x,y,h=min(stack)
        p=np.array([x,y,h+.00055])
        lo=p+item['lo'];hi=p+item['hi']
        choices.append(dict(label=label,at=p.tolist(),support=support,lo=lo.tolist(),hi=hi.tolist(),sha256=item['sha256'],mass_kg=shapes[name][0],triangles=item['triangles']))
        obs.append((lo,hi,label))
    return dict(key=key,items=choices,supports=len(tops),obstacles=len(obs)-len(choices),schema='en.room.1',mode='sealed, movable equipment groups',initial_gap_mm=.55)
def install(stage,key,testing=False):
    report=resolve(stage,key)
    if testing:physx=None
    else:from pxr import PhysxSchema as physx
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        for i,item in enumerate(report['items']):
            name=item['label']
            base=name[:-1]
            path='/World/ENRoom'+str(i)+name
            if stage.GetPrimAtPath(path):raise ValueError('duplicate detail')
            item['body']=path.split('/')[-1]
            root=G.Xform.Define(stage,path);prim=root.GetPrim()
            root.AddTranslateOp().Set(Gf.Vec3d(*item['at']))
            root.AddOrientOp().Set(Gf.Quatf(1,0,0,0))
            art=asset_path('assets/'+IDENTIFIERS[name]+'/model.usdc')
            meta=json.loads(art.with_name('metadata.json').read_bytes())
            if (hashlib.sha256(art.read_bytes()).hexdigest()!=meta['sha256']
                    or abs(meta['mass_kg']-item['mass_kg'])>1.e-6):
                raise ValueError('Room equipment differs from the bound payload')
            item['sha256']=meta['sha256']
            if not prim.GetReferences().AddReference(str(art)):
                raise ValueError(str(art))
            if not prim.HasAPI(P.RigidBodyAPI):
                raise ValueError('Missing collision owner')
            if physx:
                physx.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                physx.PhysxRigidBodyAPI.Apply(prim).CreateSolverPositionIterationCountAttr(12)
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(P.CollisionAPI):
                        shape=physx.PhysxCollisionAPI.Apply(child)
                        shape.CreateContactOffsetAttr(.00085)
                        shape.CreateRestOffsetAttr(0.)
    return report
