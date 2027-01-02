"""Wet bed contact and load-limited entrainment at actual food surfaces."""
import numpy as np
from recipe import PLATES,TINE_X,TINE_Y,TINE_Z
from material import bounded
import batch

def init(k):
    k.cling={};k.transfer_log=[];k.stick_force=np.zeros(3);k.stick_torque=np.zeros(3)
    k.radius=np.select([k.veg,k.fungus,k.meat,k.kind=='parsley',k.kind=='grated_cheese'],
                  [.010,.006,.0059,.0013,.0026],.0026)
    k.topper=k.meat|np.isin(k.kind,['parsley','grated_cheese'])
    k.plate_work=0.;k.bed_load=0.;k.adhesion_error=0.

def prepare_tissue(k):
    # The rigid hull and detailed material vertices have different roles.
    # Keep only immutable source geometry here, never a cooked contact.
    v=[part['vertices'] if ok else np.empty((0,3)) for ok,part in zip(k.topper,k.parts)]
    k.roll_start=np.cumsum([0]+[len(a) for a in v],dtype=np.int64)
    k.roll_mesh=np.ascontiguousarray(np.vstack(v),np.float64)

def local_contacts(k,nearby,pose,held):
    f=k.food;r=k.rods;center,rot=pose
    ids=np.array([h for h in nearby if h not in k.cling],np.int64)
    if not len(ids):return
    p=r.x.reshape(-1,3)
    # Keep the edge before and after each held segment, in ID order.
    # At a half boundary the only extra legal edge is in another held half.
    candidate=np.clip((held[:,None]+[-1,0,1]).ravel(),0,len(p)-2)
    selected=np.zeros(len(p)//r.k,bool);selected[held//r.k]=True
    edges=np.unique(candidate[selected[candidate//r.k]&(candidate%r.k!=r.k-1)])
    if not len(edges):return
    assert len(edges)<=42 and edges.dtype==np.int64
    scales=np.where(k.meat[ids],1.-.044*k.setmeat[ids]-.30*k.water_deficit[ids],1.)
    args=(ids,k.roll_start,k.roll_mesh,np.ascontiguousarray(f.xyz,float),
          np.ascontiguousarray(f.rot[ids].as_matrix()),scales,np.ascontiguousarray(center,float),
          np.ascontiguousarray(rot.inv().as_matrix()),TINE_X,TINE_Y,TINE_Z)
    assert all(a.flags.c_contiguous and a.itemsize==8 for a in (*args,edges,p,r.u))
    data=np.empty((len(ids),6))
    batch.roll(len(ids),*batch.ptr(*args),len(edges),*batch.ptr(edges,p,r.u,data))
    for h,row in zip(ids,data):
        edge=int(row[0])
        if edge<0 or row[1]>.00048 or row[5]>.0055:continue
        film=r.sauce.ravel()[edge]
        at=row[2:5]
        if film<.20 or np.linalg.norm(at-center)>.024:continue
        h=int(h);offset=rot.inv().apply(f.xyz[h]-center)
        limit=(.027 if k.meat[h] else .007 if k.kind[h]=='grated_cheese' else .0058)*(.6+.4*film)
        k.cling[h]=(offset,float(limit),edge)
        k.transfer_log.append(dict(t=k.t,food=k.parts[h]['path'],action='wet roll',at_m=at.tolist(),
            offset_m=offset.tolist(),edge=edge,film=float(film),gap_m=float(row[1]),
            tine_gap_m=float(row[5]),limit_N=float(limit)))

def wet_roll(k,dt):
    r=k.rods;f=k.food
    k.stick_force[:]=0;k.stick_torque[:]=0;k.adhesion_error=0.
    if not k.forking or r.hold is None or not len(r.hold):
        for h in k.cling:k.transfer_log.append(dict(t=k.t,food=k.parts[h]['path'],action='unroll'))
        k.cling.clear()
        return
    b=k.ti['Fork'];center,rot=k.fork_pose()
    if k.winding:
        nearby=np.flatnonzero(k.topper&(np.linalg.norm(f.xyz-center,axis=1)<.033))
        local_contacts(k,nearby,(center,rot),r.hold)
    if not k.cling:return
    keys=tuple(k.cling)
    offsets,limits,edges=zip(*k.cling.values())
    ids=np.asarray(keys,np.int64)
    arms=np.ascontiguousarray(rot.apply(np.asarray(offsets)))
    ties=(ids,np.asarray(edges,np.int64),np.asarray(limits,float),arms)
    fields=tuple(np.ascontiguousarray(v,float) for v in (center,k.tools.vel[b],k.tools.spin[b]))
    inputs=(f.mass,k.dried,k.refill,r.u,*r.film.values())
    broken=np.empty(len(ids));error=np.zeros(1);push=np.zeros_like(f.force)
    out=(k.temp,r.skin,push,k.stick_force,k.stick_torque,broken,error)
    assert (f.xyz.dtype==f.vel.dtype==np.float32 and f.xyz.flags.c_contiguous and f.vel.strides==(24,4)
            and r.hold.dtype==np.int64 and r.hold.flags.c_contiguous and len(inputs)==9
            and all(x.dtype==np.float64 and x.flags.c_contiguous for x in (*inputs,*out)))
    batch.transfer(len(ids),*batch.ptr(*ties),len(r.hold),*batch.ptr(r.hold,*fields,f.xyz,f.vel,*inputs),
                   r.mass,dt,*batch.ptr(*out))
    f.force+=push
    k.adhesion_error=float(error[0])
    # Maintain the original NumPy work reductions and chronological log.
    for h,slip in zip(keys,broken):
        if slip>=0:
            del k.cling[h]
            k.transfer_log.append(dict(t=k.t,food=k.parts[h]['path'],action='tear',slip_m=float(slip)))
        else:
            k.plate_work+=float(dt*push[h]@f.vel[h])
    k.tools.force[b]+=k.stick_force;k.tools.torque[b]+=k.stick_torque

def plate_contact(k,dt,drive=None):
    f=k.food;r=k.rods;k.garnish_load=0.;k.bed_load=0.
    if r.in_cradle:return
    p=r.x.reshape(-1,3);v=r.v.reshape(-1,3)
    if np.min(p[:,0])>PLATES[0,0]+.135:return
    if drive is None:wet_roll(k,dt)
    mass=r.mass*(1+r.u.ravel())+sum(film.ravel() for film in r.film.values())*.001
    temp=np.array(f.vel,dtype=float,order="C",copy=True)
    delta=np.zeros_like(temp)
    arrays=(PLATES,np.ascontiguousarray(f.xyz,float),p,r.u,k.radius,f.mass,mass,v,temp,delta,k.slip_J)
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in arrays)
    if drive is None:
        batch.plate(len(temp),*batch.ptr(*arrays),dt)
    else:
        # The worker reads x, u, geometry and masses. Its only writes
        # are v, slip and the private temp/delta arrays. The simultaneous
        # drive and bridges update force, torque, T and skin, never v/u.
        # Keep all buffers alive through the fence, even on exceptions.
        if batch.begin_bed(len(temp),*batch.ptr(*arrays),dt):
            raise RuntimeError('plate job still active')
        try:
            drive(dt)
            wet_roll(k,dt)
        finally:
            if batch.finish_bed():raise RuntimeError('plate solve failed')
    f.force+=delta/dt
    k.bed_load=float(np.linalg.norm(delta,axis=1).sum()/dt)
    k.garnish_load=float(np.linalg.norm(k.stick_force))
    k.garnish_links={h:(edge,off) for h,(off,limit,edge) in k.cling.items()}
