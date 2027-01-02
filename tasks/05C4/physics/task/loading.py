"""Mass, moments and per-support load cell readout. SI unless noted."""
import numpy as np
from lens import names,B
def effective(w,mass,food,meat):
    live=mass.copy()
    # Liquid film is allocated by measured splash weights. It must not
    # also be added as an extra load at the plate.
    live[food]=np.maximum(1e-10,w.raw[food]*.001)
    live[meat]+=w.season.sum(axis=1)*.001
    live[food]+=w.dressing.bound[food]*.001
    for vessel,s in w.stoves.items():
        live[names.index(vessel)]+=.001*(sum(s['liquid'].values())+sum(s['residue'].values()))
    live[names.index('spoon')]+=.001*sum(w.spoon.values())
    live[names.index('mill')]+=.001*(w.stock['salt']+w.stock['black_pepper'])
    for n in ('sake','soy_sauce','oil'):live[names.index(n)]+=.001*w.stock[n]
    return live

def seated_chain(w,i,plate):
    # bed is a projected footprint. A broken link, including a mushroom
    # between the slice and a fork, cannot terminate a plate reaction.
    chain=[]
    seen=set()
    while i not in seen and w.contacts.get(i)==plate:
        if names[i]=='fork':return None
        seen.add(i)
        chain.append(names[i])
        if i not in w.stack:return chain
        i=w.stack[i]
    return None

def plates(w,food,dt):
    report={}
    for plate in ('plate0','plate1'):
        base=names.index(plate)
        # Sum the net external support impulse on all bodies connected
        # through real seated contacts. Internal fork reactions cancel.
        items=[];impulse=np.zeros(3);moment=np.zeros(3)
        for i in food:
            chain=seated_chain(w,i,plate)
            if chain is None:continue
            items.append((i,chain))
            r=np.r_[np.asarray(w.center(i))-w.q[base,:2],w.q[i,2]-w.q[base,2]]
            impulse+=w.J[i,:3];moment+=np.cross(r,w.J[i,:3])
        # Runoff on the fixed plate has no food support. Count it once,
        # separate from the bare ceramic tare and each loaded chain.
        h=int(plate[-1])
        pool_kg=w.dressing.bound[base]*.001
        pool_N=9.81*pool_kg
        reaction=impulse/dt
        reaction[2]+=pool_N
        moment+=np.cross(np.r_[w.dressing.pool_xy[h],0.],[0.,0.,pool_N*dt])
        tare_N=9.81*w.inertia_mass[base]
        report[plate]=dict(pool_N=pool_N,impact_Ns=0.,supported_kg=pool_kg+sum(w.inertia_mass[i] for i,c in items),
            load_kg=reaction[2]/9.81,net_N=reaction.tolist(),tare_N=tare_N,
            bench_reaction_N=(reaction+[0,0,tare_N]).tolist(),moment_Nm=(moment/dt).tolist(),
            chains=[c+[plate] for i,c in items])
    return report
