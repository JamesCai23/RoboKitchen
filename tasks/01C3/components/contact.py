"""One ordered PhysX report feeds ArmKitchen and the selected food equations.

A header still contributes to the host on zero impulse. Only the selected
food transducer ignores zero impulses and the specified internal contacts.
Per-point reductions use previous transforms, before the next pose sample.
"""
import math
import numpy as np
from _rk_selected_01C3.physics import DT, FRICTION

def _actor(t,index):
    h=t.h
    try:return t.actors[index]
    except KeyError:pass
    from pxr import PhysicsSchemaTools
    path=str(PhysicsSchemaTools.intToSdfPath(index))
    leaf=path.rsplit('/',1)[-1]
    if t.combined:h.actor_paths[index]=path
    ancestor=path
    while ancestor and ancestor!='/World' and ancestor not in t.names:
        ancestor=ancestor.rpartition('/')[0]
    name=t.names[ancestor] if ancestor in t.names and ancestor!='/World' else leaf
    rank=(5 if name in t.links else 4 if name in t.chips else 3 if name=='lemon'
          else 0 if name.startswith('robot_') else 1 if name in t.keys else 2)
    v=t.actors[index]=(name,path,leaf,rank)
    return v

def _pair(t,i,j):
    a,ap,al,ar=_actor(t,i)
    b,bp,bl,br=_actor(t,j)
    host_pair=tuple(sorted((al,bl))) if ap!=bp else None
    touch=bl if ap=='/World/fridge' and bp.startswith('/World/robot_') else (
        al if bp=='/World/fridge' and ap.startswith('/World/robot_') else None)
    sign=-1.
    if ar>br:a,b,sign=b,a,1.
    enabled=not ((a not in t.keys and b not in t.keys) or
        (a.startswith('robot_') and b.startswith('robot_')) or
        (a in t.links and b in t.links and t.links[a][0]==t.links[b][0]) or
        (a in t.chips and b in t.chips))
    value=(host_pair,touch,a,b,sign,enabled)
    t.pairs[i,j]=value
    return value

def events(t,headers,data):
    h=t.h
    both=t.combined
    if not both and not t.pending:return
    pairs=t.pairs
    if t.pending:append=t.pending_hits.append
    if both:hits=h.hits
    for row in headers:
        count=row.num_contact_data
        if not count:continue
        i,j=row.actor0,row.actor1
        p=pairs.get((i,j))
        if p is None:p=_pair(t,i,j)
        pair,touch,a,b,sign,enable=p
        if both and touch:h.touch.add(touch)
        record=both and pair is not None
        task=enable and t.pending
        if record:total,position=hits.get(pair,(0.,None))
        elif not task:continue
        first=row.contact_data_offset
        for k in range(first,first+count):
            c=data[k]
            u=c.impulse
            x,y,z=u.x,u.y,u.z
            used=task and (x or y or z)
            if record:
                f=math.sqrt(x*x+y*y+z*z)
                replace=f>total or position is None
                total+=f
            if used or (record and replace):
                v=c.position
                xyz=v.x,v.y,v.z
                if record and replace:position=xyz
                if used:
                    n=c.normal
                    append((a,b,(x*sign,y*sign,z*sign),xyz,(n.x*sign,n.y*sign,n.z*sign)))
        if record:hits[pair]=total,position

def _dot(a,b):
    # Same 1x3 @ 3x1 float64 reduction as the scalar implementation.
    return (a[:,None,:]@b[:,:,None])[:,0,0]

def _velocity(t,names,x):
    index=np.fromiter((t.keys.get(n,-1) for n in names),np.intp,count=len(names))
    arm=x-t.pos[index]
    v=t.v[index]+np.cross(t.w[index],arm)
    v[index==-1]=0.
    return v

def reduce(t,dt):
    if not t.pending_hits:return
    tools,bodies,J,points,normals=zip(*t.pending_hits)
    J=np.asarray(J);x=np.asarray(points);n=np.asarray(normals)
    mag=np.sqrt(_dot(n,n))
    if (mag<.5).any():raise ValueError('invalid contact normal')
    n/=mag[:,None]
    normal=_dot(n,J)
    n[normal<0]*=-1
    normal=np.abs(normal)
    tool_v=_velocity(t,tools,x)
    velocity=tool_v-_velocity(t,bodies,x)
    approach=_dot(velocity,n)
    # Preserve CPython float.__pow__ rounding of the selected scalar law.
    squared=np.fromiter((float(v)**2 for v in approach),float,count=len(x))
    slip=np.sqrt(np.maximum(0.,_dot(velocity,velocity)-squared))
    xj,yj,zj=J.T
    tangential=np.sqrt(np.maximum(0.,xj*xj+yj*yj+zj*zj-normal*normal))
    increments=np.empty((len(x),12))
    increments[:,0]=normal
    increments[:,1:4]=x*normal[:,None]
    increments[:,4:7]=n*normal[:,None]
    increments[:,7]=tangential
    increments[:,8]=normal*slip
    increments[:,9]=normal*np.maximum(0.,approach)
    increments[:,10]=0.
    increments[:,11]=zj
    loads=t.loads
    # Preserve the sequential addition order across every header and substep.
    # Do not regroup by force magnitude or drop repeated normals.
    for q,(a,b) in enumerate(zip(tools,bodies)):
        jn=float(normal[q])
        if jn<=1e-12:continue
        tool=a
        if a in t.links:a=t.food.IDS[t.links[a][0]]
        station=face=0
        if b in t.links:
            animal,station=t.links[b]
            local=(x[q]-t.xyz[animal,station])@t.rot[animal,station]
            face=int(local[2]>0)
            b=t.food.IDS[animal]
            if tool in ('pick1','pick2'):
                vein=t.skin[animal][8]
                points=vein[1][vein[0].station==station]
                if len(points) and np.min(np.linalg.norm(points-local,axis=1))<.003:
                    a='pick_lip'
            if tool=='fork':t.fork_z[animal]+=float(zj[q])/DT
            if tool.startswith(('robot_','chopstick','pick')) or tool in ('knife','fork','teaspoon','tablespoon'):
                t.robot_food_N+=jn/DT
            if tool.startswith('chopstick') or tool in ('fork','teaspoon','tablespoon'):
                t.mixed_work+=max(0.,float(tool_v[q]@J[q]))
        elif b=='lemon' and tool not in ('plate','world'):t.robot_food_N+=jn/DT
        if a.startswith('pick') and b=='germ':a='pick'
        if a.startswith('chopstick'):a='chopsticks'
        if tangential[q]<1e-6*jn and slip[q]>.0006:
            increments[q,7]=FRICTION.get(a,.35)*jn*min(1.,float(slip[q])/.012)
        key=(a,b,station,face,tool if a in ('pick_lip','pick','chopsticks') else a)
        v=loads.get(key)
        if v is None:
            v=loads[key]=np.zeros(15)
            v[10]=t.n*dt
            v[12:15]=n[q]
        v[:12]+=increments[q]
