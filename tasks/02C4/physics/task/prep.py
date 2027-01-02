"""Breakable relative attachments. No body positions assigned during execution."""
import numpy as np
import sections
from material import bounded
from recipe import BOARD, PAN

def prepare(k):
    sections.init(k)
    k.veg=k.kind=='courgette'
    k.veg_soft=np.zeros_like(k.temp);k.glaze=k.veg_soft.copy();k.crust_C=k.temp.copy()
    k.meat=k.kind=='beef_pork_mince'
    k.fungus=(k.kind=='shimeji')&(k.region=='edible')
    k.root=np.flatnonzero(k.region=='root')[0]
    k.clove=k.kind=='garlic'
    k.germ=k.region=='germ'
    k.half=(k.rest[:,1]>k.rest[k.germ,1][0])
    k.split=False;k.root_cut=False;k.root_fixed=True
    k.pluck=False;k.rake=False
    k.thick=np.select([k.meat,k.fungus,k.kind=='courgette'],[.0066,.009,.011],.003)
    for name in ('soft','dried','refill','collapse','water_deficit','setmeat','damage'):
        setattr(k,name,np.zeros_like(k.temp))
    k.shear_J=0.;k.pull_N=0.;k.blade=None
    k.half_open=.0
    k.bond[k.root]=False
    # Neighbour graph of the packed raw mince. Yield tracked per local
    # interface, including tool loads transmitted through the mince.
    from scipy.spatial import cKDTree
    m=np.flatnonzero(k.meat)
    pairs=cKDTree(k.rest[m]).query_pairs(.015,output_type='ndarray')
    k.edges=m[pairs]
    k.span=np.linalg.norm(k.rest[k.edges[:,0]]-k.rest[k.edges[:,1]],axis=1)
    k.fatigue=np.zeros(len(pairs));k.broken=np.zeros(len(pairs),bool)
    k.bond_start=k.bond.copy()
    k.trim_reference=k.rest[k.root].copy()

def detach(k,mask,tool,point,impulse,cause):
    ids=np.flatnonzero(mask&k.bond)
    if not len(ids):return
    k.bond[ids]=False
    k.events.append(dict(t=k.t,tool=tool,point=np.asarray(point).tolist(),impulse_Ns=float(impulse),
                         detached=ids.tolist(),cause=cause))

def release_bonds(k):
    if not k.subhits:return
    f=k.food
    blade=k.ti['Blade']
    edge=k.tools.xyz[blade]
    normal=k.tools.rot[blade].apply([0.,1.,0.])
    for pair,(imp,pt) in k.subhits.items():
        if 'Blade' not in pair and 'Sticks' not in pair:continue
        idx=next((k.part_index[n] for n in pair if n in k.part_index),None)
        if idx is None or imp<.000002:continue
        kind=k.kind[idx]
        if 'Sticks' in pair and k.meat[idx]:
            # Direct local plastic work, reported by native contacts.
            near=np.linalg.norm(f.xyz-pt,axis=1)
            k.damage+=k.meat*np.exp(-(near/.017)**2)*min(2.,imp/.00021)
        if 'Blade' not in pair:continue
        if kind=='shimeji' and abs(normal[2])>.86:
            root=f.xyz[k.root]
            if abs(pt[2]-(root[2]+.005))>.006:continue
            k.root_cut=True
            bases=k.rest.copy()
            bases[k.fungus,2]=k.rest[k.root,2]+.005
            lateral=np.abs(bases[:,1]-edge[1])
            detach(k,k.fungus&(lateral<.0045),'Blade',pt,imp,'basal cut')

def cohesion(k,dt):
    f=k.food;fm=f.mass[:,None]
    sections.support(k)
    for kind in ('shimeji','garlic'):
        sel=(k.germ if kind=="garlic" else k.fungus)&k.bond
        if not sel.any():continue
        # Clamps keep cut planes aligned on the board. The median
        # opening load pulls the two halves apart before germ removal.
        target=k.rest[sel].copy()
        if kind=='shimeji':
            target+=f.xyz[k.root]-k.rest[k.root]
        load=bounded(fm[sel]*(3150*(target-f.xyz[sel])-73*f.vel[sel]+[0,0,9.81]),fm[sel]*145)
        f.force[sel]=load
        f.torque[sel]=bounded(-fm[sel]*.00013*(790*f.rot[sel].as_rotvec()+33*f.spin[sel]),fm[sel]*.12)
        if kind=='shimeji' and k.pluck and k.root_cut:
            strain=np.linalg.norm(f.xyz[sel]-target,axis=1)
            mask=np.zeros_like(sel);mask[sel]=strain>.0032
            k.pull_N=float(np.linalg.norm(load,axis=1).sum())
            detach(k,mask,'separating grips',f.xyz[k.root],dt*k.pull_N,'tensile separation of trimmed fibres')
    if k.root_fixed:
        i=k.root
        f.force[i]=bounded(fm[i]*(3200*(k.rest[i]-f.xyz[i])-82*f.vel[i]+[0,0,9.81]),fm[i]*140)
    if np.all(k.broken):return
    e=np.flatnonzero(~k.broken);a,b=k.edges[e].T
    dv=f.vel[a]-f.vel[b];dx=f.xyz[a]-f.xyz[b]
    distance=np.linalg.norm(dx,axis=1)
    n=dx/np.maximum(distance[:,None],1e-10)
    extension=distance-k.span[e]
    load=bounded(-4.2*extension[:,None]*n-.009*dv,.028)
    np.add.at(f.force,a,load);np.add.at(f.force,b,-load)
    work=np.abs((load*dv).sum(axis=1))*dt
    # Raw contacts tolerate handling. Heat reduces tack and the sticks
    # stretch and shear the weakened interfaces against the skillet.
    active=k.inpan[a]&k.inpan[b]
    setfrac=.5*(k.setmeat[a]+k.setmeat[b])
    tool=k.damage[a]+k.damage[b]
    k.shear_J+=float(work[active].sum())
    k.fatigue[e]+=active*work*(1+3*setfrac+.5*tool)/.00019
    ruptured=active&((extension>.006*(1-.60*setfrac))|(k.fatigue[e]+tool*.67>1.))
    if not ruptured.any():return
    k.broken[e[ruptured]]=True
    connected=np.zeros_like(k.bond);connected[k.edges[~k.broken].ravel()]=True
    detach(k,k.meat&~connected,'mince interfaces',f.xyz[a[ruptured]].mean(axis=0),
           dt*np.linalg.norm(load[ruptured],axis=1).sum(),'shear or tensile yield')
