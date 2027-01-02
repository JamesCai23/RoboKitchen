"""Read-only mesh checks. Positive distances certify separated visible solids.
A negative convex bound only means a pair needs closer inspection.
"""
import itertools
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import UsdGeom
from .geometry import ACT

FLORET='head2_floret04'
COIN='cucumber2_coin02'

def points(stage,name,child):
    return np.asarray(UsdGeom.Mesh.Get(stage,ACT+'/'+name+'/'+child).GetPointsAttr().Get(),float)

def models(stage,pieces):
    result={}
    for name in pieces:
        meshes={c.GetName():points(stage,name,c.GetName())
                for c in stage.GetPrimAtPath(ACT+'/'+name).GetChildren() if c.IsA(UsdGeom.Mesh)}
        if 'Pedicels' in meshes:
            mid=meshes['Pedicels']
            groups={'NeckContact':np.vstack([mid[:48],meshes['Medulla']]),'ElbowContact':mid[32:],
                    'CurdContact':np.vstack([v for label,v in meshes.items()
                                            if label.startswith(('Branchlets','Calyces','Buds'))])}
        else:
            groups={'Contact':np.vstack([v for label,v in meshes.items() if label!='Contact'])}
        result[name]={'shapes':{n:(meshes[n],v[ConvexHull(v).vertices]) for n,v in groups.items()}}
        if name==FLORET:
            result[name]['stalk']=mid
        if name in (COIN,'cucumber2_coin04'):
            skin=meshes['Epidermis'].reshape(-1,64,3)
            # Skin and conservative seam planes, independent of contact guides.
            result[name]['skin']=skin
    return result

def point_clearance(p,skin):
    """Signed distance to the solid bounded by the skin and full cut planes."""
    a=skin[:-1].reshape(-1,3)
    b=np.roll(skin[:-1],-1,axis=1).reshape(-1,3)
    c=skin[1:].reshape(-1,3)
    d=np.roll(skin[1:],-1,axis=1).reshape(-1,3)
    ends=skin[[0,-1]].reshape(-1,3)
    next_ends=np.roll(skin[[0,-1]],-1,axis=1).reshape(-1,3)
    centers=np.repeat(skin[[0,-1]].mean(axis=1),64,axis=0)
    A=np.vstack([a,a,ends])
    B=np.vstack([b,d,next_ends])
    C=np.vstack([d,c,centers])
    normal=np.cross(B-A,C-A)
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    face=np.ones(len(A),bool)
    distances=[]
    for x,y in ((A,B),(B,C),(C,A)):
        v=y-x
        t=np.clip(((p-x)*v).sum(1)/(v*v).sum(1),0,1)
        distances.append(np.linalg.norm(p-x-v*t[:,None],axis=1).min())
        face&=(np.cross(v,p-x)*normal).sum(1)>=0
    distances.append(np.min(abs(((p-A)*normal).sum(1))[face],initial=np.inf))
    # Odd parity of a skew ray, avoiding repeated axial or radial edges.
    ray=np.array([1.,.3743,-.1217])
    h=np.cross(ray,C-A)
    f=1/((B-A)*h).sum(1)
    uv=f*((p-A)*h).sum(1)
    q=np.cross(p-A,B-A)
    vv=f*(q@ray)
    t=f*((C-A)*q).sum(1)
    inside=int(np.sum((t>0)&(uv>=0)&(vv>=0)&(uv+vv<=1)))%2
    return float(min(distances)*(-1 if inside else 1))

def separate(a,b):
    """Minkowski support plane of outer guides, tightened on visible vertices."""
    A,av=a
    B,bv=b
    axis=np.maximum(A.min(0)-B.max(0),B.min(0)-A.max(0)).max()
    if axis>.002:
        return float(axis),float(axis)
    planes=ConvexHull((A[:,None]-B).reshape(-1,3)).equations
    row=planes[np.argmax(planes[:,3])]
    normal=row[:3]
    return float(row[3]),float((bv@normal).min()-(av@normal).max())

def transformed(data,pose):
    R=Rotation.from_quat(pose[3:]).as_matrix()
    return {n:(a@R.T+pose[:3],v@R.T+pose[:3]) for n,(a,v) in data['shapes'].items()}

def measure(data,poses):
    shapes={n:transformed(data[n],p) for n,p in poses.items() if n in data}
    result={}
    for a,b in itertools.combinations(sorted(shapes),2):
        kind='-'.join('coin' if x.startswith('cucumber') else 'floret' for x in (a,b))
        desc=result.setdefault(kind,dict(pairs=0,minimum_mm=1e6,unresolved=[]))
        desc['pairs']+=1
        for na,A in shapes[a].items():
            for nb,B in shapes[b].items():
                proxy,gap=separate(A,B)
                detail=dict(actors=[a,b],parts=[na,nb],proxy_bound_mm=1000*proxy,visible_bound_mm=1000*gap)
                if gap*1000<desc['minimum_mm']:
                    desc.update(minimum_mm=1000*gap,closest=detail)
                if gap<=0:desc['unresolved'].append(detail)
    if FLORET in shapes and COIN in shapes:
        f,c=poses[FLORET],poses[COIN]
        v=Rotation.from_quat(f[3:]).apply(data[FLORET]['stalk'][40])+f[:3]
        local=Rotation.from_quat(c[3:]).inv().apply(v-c[:3])
        second='cucumber2_coin04'
        if second in shapes:
            p=poses[second]
            witness=Rotation.from_quat(p[3:]).apply(data[second]['skin'].reshape(-1,3)[662])+p[:3]
            in_coin=Rotation.from_quat(c[3:]).inv().apply(witness-c[:3])
            result['rind']={'actors':[COIN,second],'vertex':662,
                'clearance_mm':1000*point_clearance(in_coin,data[COIN]['skin'])}
        result['target']=dict(p40_coin_frame_m=local.tolist(),
            p40_clearance_mm=1000*point_clearance(local,data[COIN]['skin']),
            negative_control=probe(data,local))
    return result

def probe(data,p=None):
    """One-variable overlap intervention in mesh space only. No sensor or body writes."""
    skin=data[COIN]['skin']
    # Hold the rotation fixed. Move a read-only copy of the whole sprig so
    # point 40 crosses the near section by 2.65 mm. Include the clear control.
    side=1 if p is None or p[0]>=0 else -1
    center=skin[-1 if side>0 else 0].mean(axis=0)
    if p is None:p=data[FLORET]['stalk'][40]
    output={}
    for label,step in (('outside',.001),('inside',-.00265)):
        shift=center+np.array([side*step,0.,0.])-p
        gap=point_clearance(p+shift,skin)
        output[label]=dict(translation_coin_frame_m=shift.tolist(),p40_clearance_mm=1000*gap)
    return output
