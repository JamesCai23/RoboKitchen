"""Local cutting law on measured left and right surface coordinates."""
import numpy as np
from .contact import (EDGE, SPAN, RAIL, WIDTH, BEVEL, BAND, candidates, support,
                      unilateral, rail_margin)
from .surface import N, RIM, measure, sync

from .inline_contact import edge_hit,flank

def cross(a,b):
    return np.array((a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]))

def exchange(k, j, f, pt, h):
    # Equal and opposite at the same point. Keep both force and signed work.
    i=k.knife
    k.force(j,f,pt)
    k.force(i,-f,pt)
    k.knifeN-=float(f@k.axes[i,:,2])
    relative=k.vel[j]-k.vel[i]+cross(k.omega[j],pt-k.pos[j])-cross(k.omega[i],pt-k.pos[i])
    return float(f@relative)*h

def sweep(k,b,index,local,origin,Q,h):
    """Loaded edge advance in the material plane. Work = toughness x new area.
    A small angular change on a second stroke need not retrace its predecessor.
    """
    i=k.knife
    z=local[:,2]
    line=local[RIM]
    height=float(np.ptp(line[:,2]))
    depth=min(float(line[:,2].max()),height)
    pt=origin+Q[:,1]*float(line[:,1].mean())
    def vz(n):
        return float((k.vel[n]+cross(k.omega[n],pt-k.pos[n]))@Q[:,2])
    forward=h*(.5*(vz(b.i)+vz(b.i+1))-vz(i))
    if forward<=0 or depth<=0:return 0.,False,pt
    # Require continuous entry from outside. A side approach into the
    # middle of a plane cannot stand in for a loaded sweep from the rind.
    if not b.nicked and depth>forward+.00012:return 0.,False,pt
    if np.any(abs(line[:,0])>.00145):return 0.,False,pt
    score=np.maximum(b.sweep,z)
    if not np.any((z>0)&(z>b.sweep)):return 0.,False,pt
    area=measure(b,score)
    if area<=b.area:return 0.,False,pt
    # Select the advancing chord, not the centre of the blade, for loading.
    near=(z>=0)&(z>b.sweep)&(z<forward+.00015)
    if near.any():pt=origin+Q[:,1]*float(local[near,1].mean())
    toughness=6.1 if b.idx<2 else 4.9  # J/m2, estimated wet tissue
    delta=area-b.area
    energy=delta*toughness
    force=energy/forward
    if force>1.6:return 0.,False,pt
    if not b.nicked:
        b.nicked=True
        k.nicks.append([k.tick+1,k.sub_index,b.i,index,depth,energy])
    # The plane offset at each point follows the measured blade, not the
    # seed relief. The original relief is restored behind the moving edge.
    shift=b.a.faces[1][:,0]-b.a.h
    update=z>b.sweep
    b.plane[update]=shift[update]-local[update,0]
    b.sweep=score
    b.depth=max(b.depth,depth)
    b.area=area
    b.remaining=max(0.,-float(score.min()))
    b.work+=energy
    b.a.exposed[1]=b.b.exposed[0]=area/b.total
    k.scrape.append((pt.copy(),k.sub_index,energy))
    for n in (b.i,b.i+1):
        exchange(k,n,-.5*force*Q[:,2],pt,h)
    done=bool(np.all(score>=0) and b.work>=toughness*b.total*(1-1.e-10))
    return force,done,pt

def engage(k,bond,index,Q,h):
    i=k.knife
    j=bond.i
    origin=k.pos[i]+EDGE[index]*Q[:,0]
    faces=[]
    for n,side,b in [(j,1,bond.a),(j+1,0,bond.b)]:
        faces.append(b.faces[side]@(k.axes[n].T@Q)+(k.pos[n]-origin)@Q)
    local=.5*(faces[0]+faces[1])
    ring=local[RIM]
    top=float(np.max(ring[:,2]))
    bottom=float(np.min(ring[:,2]))
    if np.max(np.abs(ring[:,1]))>SPAN or abs(np.mean(ring[:,0]))>.0045:return False
    if top<=0.:
        # Within the contact band the two lips share one material ring.
        # While that ring is below the tip there is no leading-edge load.
        # Do not also load the next, taller skin ring along a tapered end.
        return bond.intact and np.max(np.abs(ring[:,0]))<=BAND
    if bottom>=RAIL:return False
    resistance=0.;done=False
    if bond.intact:
        resistance,done,pt=sweep(k,bond,index,local,origin,Q,h)
        if not bond.nicked:return False
    bond.blade=index
    depth=min(top,top-bottom)
    gaps=[]; contacts=[]
    for n,sign,face in [(j,-1,faces[0]),(j+1,1,faces[1])]:
        probe=flank(face,bond.sweep if bond.intact else None,sign)
        nearest=int(probe[0])
        if nearest<0:
            gaps.append(None)
            continue
        gap=float(probe[1]);gaps.append(gap)
        if bond.intact:
            load=float(probe[2])
            if load<=0:continue
            at=origin+Q@probe[4:]
            force=np.array([sign,0.,-probe[3]])*min(.96,410.*load/len(face))
        else:
            p=face[nearest]
            slope=WIDTH/(2*BEVEL) if p[2]<BEVEL else 0.
            at=origin+Q@p
            normal=sign*Q[:,0]-slope*Q[:,2]
            relative=k.vel[n]-k.vel[i]+cross(k.omega[n],at-k.pos[n])-cross(k.omega[i],at-k.pos[i])
            force=unilateral(gap,slope,sign,-float(relative@normal),k.mass[n],h)
        if np.any(force):
            f=Q@force
            w=exchange(k,n,f,at,h)
            contacts.append([n,*at.tolist(),*f.tolist(),w])
        if np.any(force) or resistance:
            piece=k.a.food[n]
            heat=h*.55*(k.toolT-piece.core)
            k.toolT-=heat/162.
            piece.core+=heat/(piece.m*3050.)
    k.wedges.append([k.sub_index,j,index,depth,*gaps,resistance,contacts])
    if not done:return True
    bond.joint.GetJointEnabledAttr().Set(False)
    bond.intact=False
    bond.a.opened[1]=bond.b.opened[0]=True
    work=bond.work
    k.dirtytool+=int(k.tool_dirty)
    if bond.a.soil+bond.b.soil>.00075:k.cuts_over_pair_soil+=1
    if np.any(k.wash_dose[j:j+2]<=0.) or sum(b.soil for b in k.a.food)>.01:k.unwashed+=1
    k.cuts.append(dict(tick=k.tick+1,substep=k.sub_index,ids=[bond.a.path,bond.b.path],blade=index,
                      depth_m=depth,base_clearance_m=float(local[:,2].min()),remaining_m=bond.remaining,area_m2=bond.area,total_m2=bond.total,work_J=work,force_N=resistance,point=pt.tolist()))
    k.impacts.append((pt.copy(),work,"fracture",k.sub_index*h))
    return True

def guard_stock(k,h,Q,handled):
    # The long compliant web must also react to off-centre contacts where
    # there is no cut field. Use neighbouring skin samples as an elastic stop.
    i=k.knife
    centres=(k.pos[:k.n]-k.pos[i])@Q
    for j in np.flatnonzero((abs(centres[:,1])<SPAN+.021)&(abs(centres[:,2])<.023)):
        b=k.a.food[j]
        e=int(np.argmin(abs(EDGE-centres[j,0])))
        if (j,e) in handled or abs(centres[j,0]-EDGE[e])>b.h+.004:continue
        p=b.rind@(k.axes[j].T@Q)+centres[j]
        top=edge_hit(p,EDGE[e])
        if top is None:continue
        reaction=min(6.,5000.*top[2]+3.*max(0.,float((k.vel[j]-k.vel[i])@Q[:,2])))
        at=k.pos[i]+Q@np.array([EDGE[e],top[1],0.])
        exchange(k,j,-reaction*Q[:,2],at,h)
        k.offcentre.append([k.sub_index,int(j),e,float(top[2]),reaction])

def solve(k,h):
    i=k.knife
    Q=k.axes[i]
    # Broad phase uses each real joint anchor, independent of commanded stroke.
    anchors=k.pos[k.left]+k.axes[k.left,:,0]*k.ends_left
    opposite=k.pos[k.left+1]-k.axes[k.left+1,:,0]*k.ends_right
    local=(.5*(anchors+opposite)-k.pos[i])@Q
    handled=set()
    for n in np.flatnonzero((abs(local[:,1])<=SPAN)&(abs(local[:,2])<.025)):
        idx=candidates(local[n],EDGE)
        if idx is not None and engage(k,k.a.bonds[n],idx,Q,h):
            j=k.a.bonds[n].i
            handled.update(((j,idx),(j+1,idx)))
    guard_stock(k,h,Q,handled)
    k.cut_peak=max(k.cut_peak,k.knifeN)

def inspect(k):
    """Deformed exterior and exposed wet vertices after integration, separate from the contact solver.
    For each side report support-plane slack against *full* stock, and signed
    clearance accounting for the bevel. Positive full slack guarantees no
    triangle can intersect, including seed relief between sample points.
    """
    i=k.knife
    Q=k.axes[i]
    centres=(k.pos[:k.n]-k.pos[i])@Q
    if getattr(k,"render_sync_tick",None)!=k.tick:sync(k)
    scan=[]; rail=None
    for n in np.flatnonzero((abs(centres[:,0])<.235)&(abs(centres[:,1])<.080)):
        b=k.a.food[n]
        sample=np.vstack([b.rendered]+[p for p in b.rendered_ends if p is not None])
        pts=sample@(k.axes[n].T@Q)+centres[n]
        gap=rail_margin(pts)
        if rail is None or gap<rail[0]:rail=[gap,int(n)]
        if np.max(pts[:,2])<0 or np.min(pts[:,2])>RAIL:continue
        for e in np.flatnonzero(abs(EDGE-centres[n,0])<.031):
            sign=1 if centres[n,0]>=EDGE[e] else -1
            full=float((sign*(pts[:,0]-EDGE[e])).min()-WIDTH/2)
            if full>.007:continue
            pts[:,0]-=EDGE[e]
            contact=support(pts,sign)
            pts[:,0]+=EDGE[e]
            if contact is not None:
                scan.append([int(n),int(e),sign,full,contact[0]])
    return dict(rail_bound_m=rail,steel_m=scan)
