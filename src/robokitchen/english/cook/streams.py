"""Free surfaces for wet stove additions, reconstructed from carrier positions."""
import numpy as np
from scipy.spatial import cKDTree
from .wet.pour import stream
from .sauce import attach,shade

# Ingredient group IDs (not vessel IDs). Skip solid ingredients in the same
# vessel, and separately classify prepared wet mixtures for the audit.
LIQUIDS={
  '01C2':{0,3},'01C4':{2},'02C1':{4},'02C2':{1},'03C3':{1},
  '04C3':{3,5,6,7},'04C4':{3,4},'05C2':{1},'05C3':{1,4},'06C1':{4,5},
  '06C3':{4},'07C2':{2},'07C3':{5,6},'08C1':{3},'09C1':{4,5,6,7},
  '09C4':{2,4},'10C1':{4},'10C3':{4,6}}


def liquid_ids(plan,j):
    wet=LIQUIDS.get(plan.key,())
    return np.array([i for i in plan.members[j] if plan.lots[i]['group'] in wet],int)


def groups(q):
    # An airborne trail can already be disconnected. Never interpolate an
    # unobserved long bridge between material near the cup and the pan.
    tree=cKDTree(q)
    left=set(range(len(q)))
    while left:
        first=min(left)
        members={first}
        front=[first]
        while front:
            i=front.pop()
            for j in tree.query_ball_point(q[i],.057):
                if j not in members:
                    members.add(j)
                    front.append(j)
        left-=members
        yield np.array(sorted(members))


def surface(x,mass,temperature,vessel):
    scale=np.clip((max(mass)/5.3)**(1/3),1.,2.35)
    return stream(x,mass,temperature,grain=.0028*scale,vessel=vessel,support=.0235*scale)


def draw(t,plan,visible,report):
    j=plan.cups.index(plan.pourer.name)
    ids=liquid_ids(plan,j)
    if not len(ids):return
    pos,rot=t.k.read(plan.cups[j])
    for inside in (True,False):
        chosen=ids[visible[ids] & (plan.in_cup[j][ids]==inside) &
                   ~plan.in_pan[ids] & ~plan.in_plate[ids]]
        if not len(chosen):continue
        vessel=(pos,rot,1.06,plan.cup_heights[j]/.093) if inside else None
        for n,indices in enumerate(groups(plan.prev[chosen])):
            selected=chosen[indices]
            points=plan.prev[selected]
            parts=[plan.parts[i] for i in selected]
            temp=[p.C for p in parts]
            mass=np.array([p.grams-p.vapor for p in parts])
            key=('decant' if inside else 'stream')+'_'+str(n)
            try:
                v,f,field,total=surface(points,mass,temp,vessel)
            except ValueError as ex:
                report[key]=dict(fallback=str(ex),parcels=selected)
                continue
            colors=shade(points,v,np.array([getattr(p,'tint_rgb',p.rgb) for p in parts]))
            ownership=attach(t,parts,points,v,f,field,colors)
            visible[selected]=False
            report[key]=dict(parcels=selected,ml=total,error_ml=total-float(mass.sum()),source_faces=ownership)
