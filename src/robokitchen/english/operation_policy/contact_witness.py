"""Physical consistency checks for exported solver contact peaks.

These are broad-phase rejection tests. A local collision box can bound a
curved mesh. Being inside it does not prove contact with that mesh's surface.
"""
from math import dist, sqrt
from .offsets import rotation_ok
from .scoring import require, number, vector
from .observers import test

ZERO=(0.,0.,0.)
TOL=.0015


def planes(body):
    """Metric slab planes of each collider in body-local coordinates.

    USD uses row vectors. The first three rows are scaled local axes in the
    body frame, and the fourth row is the local origin. Avoid a world AABB
    between the separate rungs of a rack or opposite walls of a ladle.
    """
    primitives=[]
    for shape in body["colliders"]:
        result=[]
        m=shape["to_body_row_matrix"]
        for axis,lo,hi in zip(m[:3],shape["min_m"],shape["max_m"]):
            scale=dist(axis[:3],ZERO)
            require(scale>1.e-9,"geometry:degenerate_shape")
            x,y,z=[u/scale for u in axis[:3]]
            shift=x*m[3][0]+y*m[3][1]+z*m[3][2]
            require(all(abs(x*a+y*b+z*c)<1e-5 for a,b,c,_,_ in result),
                    "geometry:unsupported_shear")
            result.append((x,y,z,shift+scale*lo,shift+scale*hi))
        primitives.append(result)
    require(primitives,"geometry:empty_collider")
    return primitives


def project_into_actor(point,pose):
    (x,y,z),((a,b,c),(d,e,f),(g,h,i))=pose
    dx,dy,dz=point[0]-x,point[1]-y,point[2]-z
    return (a*dx+d*dy+g*dz,b*dx+e*dy+h*dz,c*dx+f*dy+i*dz)


def slab_hit(first,last,shape,margin):
    """Find one common sweep parameter inside every expanded collider slab."""
    u,v,w=first
    s,t,r=last
    lo,hi=0.,1.
    for x,y,z,a,b in shape:
        p=x*u+y*v+z*w
        delta=x*s+y*t+z*r-p
        if abs(delta)<1e-12:
            if p<a-margin or p>b+margin:return False
            continue
        enter,leave=(a-margin-p)/delta,(b+margin-p)/delta
        if enter>leave:enter,leave=leave,enter
        lo=max(lo,enter)
        hi=min(hi,leave)
        if lo>hi:return False
    return True


def gap(first,last,primitives):
    if any(slab_hit(first,last,shape,TOL) for shape in primitives):return 0.
    # Use bisection only on rejected witnesses to retain a physical excursion.
    lo,hi=TOL,.02
    while hi<64. and not any(slab_hit(first,last,s,hi) for s in primitives):hi*=2.
    for _ in range(18):
        mid=(lo+hi)/2
        if any(slab_hit(first,last,s,mid) for s in primitives):hi=mid
        else:lo=mid
    return hi


def same(p,q):
    return dist(p[0],q[0])<1e-6 and all(dist(a,b)<1e-6 for a,b in zip(p[1],q[1]))


def check_peak(witness,pair,total,bodies,hz,count,tick):
    """Require this exact substep, pair and oriented normal."""
    names=witness["actors"]
    require(len(names)==2 and sorted(names)==sorted(pair.split("/")),"peak:actor_order")
    step=witness["substep"]
    require(type(step)==int and 1<=step<=count and number(witness["sim_s"]) and
            abs(witness["sim_s"]+(count-step)/hz-tick)<1e-5,"peak:time")
    value=witness["impulse_Ns"]
    normal=witness["normal"]
    impulse=witness["impulse_vector_Ns"]
    require(vector(witness["point_m"]) and vector(normal) and vector(impulse)
            and number(value) and 0.<value<=total+1e-7 and
            abs(dist(normal,ZERO)-1.)<1e-4 and abs(dist(impulse,ZERO)-value)<1e-7
            and dist([x/value for x in impulse],normal)<1e-4,"peak:normal_or_magnitude")
    if "separation_m" in witness:require(number(witness["separation_m"]),"peak:nonfinite_separation")
    require(set(witness["pose_after"])==bodies,"peak:missing_pose")
    return step


def verify_peaks(rows,meta,actors):
    protocol=meta.get("peak_contact") or ""
    if not protocol:
        require(not any(r.get("peak_contact") for r in rows),"peak:unannounced_protocol")
        return None
    version=protocol.split(".")[0]
    require(version in ("substep-peak-1","substep-peak-2"),"peak:protocol")
    bracketed=version=="substep-peak-2"
    hz,sample=meta["integration_hz"],meta["sample_hz"]
    require(number(hz) and sample in (10,20) and hz>=sample and hz%sample==0,
            "peak:integration_period")
    total=int(hz/sample)
    names=set(rows[0]["rot"])
    shapes={n:planes(actors[n]) for n in names}
    count=outside=poses=brackets=0
    extreme=None
    rejected=[]
    rejected_pairs=0
    maximum=0.
    for prev,r in zip(rows,rows[1:]):
        peaks=r["peak_contact"]
        pairs={pair for pair,v in r["contacts_Ns"].items()
               if v>0 and names.intersection(pair.split("/"))}
        require(set(peaks)==pairs,"peak:pairs")
        cached={}
        for pair,w in peaks.items():
            bodies=names.intersection(pair.split("/"))
            step=check_peak(w,pair,r["contacts_Ns"][pair],bodies,hz,total,r["sim_s"])
            if bracketed:require(set(w["pose_before"])==bodies,"peak:no_bracket")
            count+=1
            missed=False
            for n in sorted(bodies):
                after=w["pose_after"][n]
                before=w["pose_before"][n] if bracketed else after
                for j,p in ((step,after),(step-1,before)) if bracketed else ((step,after),):
                    key=(n,j)
                    if key not in cached:
                        require(vector(p[0]) and rotation_ok(p[1]),"peak:pose")
                        if j in (0,total):
                            end=r if j else prev
                            require(same(p,(end["xyz_m"][n],end["rot"][n])),"peak:endpoint")
                        cached[key]=p
                    else:require(same(cached[key],p),"peak:inconsistent_pose")
                a=project_into_actor(w["point_m"],before)
                b=project_into_actor(w["point_m"],after)
                residual=gap(a,b,shapes[n])
                poses+=1
                brackets+=int(bracketed)
                if residual>TOL:
                    outside+=1
                    missed=True
                    event=dict(body=n,pair=pair,time_s=r["time_s"],substep=step,
                       peak_impulse_Ns=w["impulse_Ns"],gap_mm=1000.*residual,
                       before_mm=[1000.*x for x in a],after_mm=[1000.*x for x in b],
                       separation_mm=None if "separation_m" not in w else 1000.*w["separation_m"])
                    if len(rejected)<12:rejected.append(event)
                    if residual>maximum:
                        maximum=residual
                        extreme=event
            rejected_pairs+=int(missed)
    return test(count>0 and not outside,protocol=version,peak_pairs=count,actor_poses=poses,
                bracketed_poses=brackets,outside=outside,max_rejected_excess_mm=1000.*maximum,
                largest_excess=extreme,tolerance_mm=1000.*TOL,rejected_pairs=rejected_pairs,
                rejected_examples=rejected)
