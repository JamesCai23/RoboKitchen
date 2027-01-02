"""Pair tractions at coincident material coordinates. No transform corrections."""
import numpy as np
from .produce import H

def skew(r):
    x,y,z=r.T
    o=np.zeros_like(x)
    return np.stack((o,-z,y,z,o,-x,-y,x,o),axis=1).reshape(-1,3,3)

def init_bridges(m):
    # SI stiffness and damping estimates. A septum can flex relative to the
    # wall, while a wall has a wide continuous shear-bearing cross section.
    constants={'wall':(22000.,14.,6.0,.0055),
               'rib':(44.,.49,.00048,.000008),
               'seed':(1.6,.009,1.6e-6,1.8e-8)}
    k,d,kt,dt=np.array([constants[t] for t in m.kind]).T
    m.K=np.repeat(np.stack((k,kt),axis=1),3,axis=1)
    m.C=np.repeat(np.stack((d,dt),axis=1),3,axis=1)
    m.fail=np.select([m.kind=='rib',m.kind=='seed'],[.006,.0075],np.inf)
    m.peak_gap=np.zeros(len(m.a))
    m.force=np.zeros(len(m.a))
    m.gap=np.zeros(len(m.a))
    m.contact=[]
    m.wall_ids=np.where(m.kind=='wall')[0]
    # Sample the actual outer and inner lips, also at the stem and blossom.
    from .produce import wall,angle
    t=np.linspace(0.,1.,73)
    m.lips=np.stack([np.concatenate([wall(c,angle(c,k),t,d) for d in [0,1]]) for c in range(2) for k in range(8)])
    m.lip_gap=np.zeros(16)
    m.tick_gap=np.zeros(16)
    m.max_gap=np.zeros(16)

def apply_bridges(m,F,Tau):
    """Backward-Euler Kelvin-Voigt solve in relative velocity coordinates.

    Solve simultaneous intact links against the unconstrained drive, blade
    and gravity acceleration. Return only equal/opposite forces and couples
    to PhysX. PhysX still handles support, body contacts and advancement.
    """
    a,b=m.a,m.b
    q=m.rot
    rot=q.as_matrix()
    ra=q[a].apply(m.left)
    rb=q[b].apply(m.right)
    delta=(m.pos[b]+rb)-(m.pos[a]+ra)
    m.gap=np.linalg.norm(delta,axis=1)
    m.peak_gap=np.maximum(m.peak_gap,m.gap*m.active)
    # Distances between the two material traces of each matching face.
    j=m.wall_ids
    left=np.matmul(m.lips-m.off[a[j],None],rot[a[j]].transpose(0,2,1))+m.pos[a[j],None]
    right=np.matmul(m.lips-m.off[b[j],None],rot[b[j]].transpose(0,2,1))+m.pos[b[j],None]
    m.lip_gap=np.linalg.norm(right-left,axis=2).max(1)
    m.tick_gap=np.maximum(m.tick_gap,m.lip_gap*m.active[j])
    m.max_gap=np.maximum(m.max_gap,m.tick_gap)
    # Stored elastic work must reach the measured separation energy.
    energy=.5*m.K[:,0]*m.gap**2
    dv=m.vel[b]+np.cross(m.omega[b],rb)-m.vel[a]-np.cross(m.omega[a],ra)
    opening=(dv*delta).sum(1)/np.maximum(1.e-12,m.gap)
    broken=m.active&(energy>=.5*m.K[:,0]*m.fail**2)&(opening>0)
    for j in np.flatnonzero(broken):
        m.events.append(dict(t=m.t,event=m.kind[j]+'_tear',link=int(j),a=m.ids[a[j]],b=m.ids[b[j]],
                          extension_m=m.gap[j],force_N=m.force[j],elastic_J=energy[j],
                          opening_m_s=opening[j],at_m=m.pos[b[j]]+rb[j],
                          drive_N=m.external[a[j]],wall_seams_released=np.flatnonzero(~m.active&(m.kind=='wall'))))
        m.audio_events.append((m.t,'tear',float(energy[j]),m.pos[b[j],0]))
    m.active[broken]=False
    m.force.fill(0)
    live=np.flatnonzero(m.active)
    if len(live)==0:return
    i=a[live];k=b[live]
    n=len(m.mass)
    # Midpoint application preserves zero net force and torque for each pair.
    pa=ra[live]+.5*delta[live]
    pb=rb[live]-.5*delta[live]
    J=np.zeros((len(i),6,n,6))
    ix=np.arange(len(i))
    J[ix,:,i,:]=-np.eye(6)
    J[ix,:,k,:]=np.eye(6)
    J[ix,:3,i,3:]=skew(pa)
    J[ix,:3,k,3:]=-skew(pb)
    J=J.reshape(-1,6*n)
    Minv=np.zeros((n,6,n,6))
    ix=np.arange(n)
    Minv[ix,:3,ix,:3]=np.eye(3)/m.mass[:,None,None]
    Minv[ix,3:,ix,3:]=(rot/m.inertia[:,None,:])@rot.transpose(0,2,1)
    Minv=Minv.reshape(6*n,6*n)
    free=np.c_[m.vel,m.omega].ravel()+H*(Minv@np.c_[F,Tau].ravel())
    # Uniform gravity is in the null space of the relative velocity map.
    strain=np.c_[delta[live],(q[k]*q[i].inv()).as_rotvec()].ravel()
    K=m.K[live].ravel()
    visc=m.C[live].ravel()+H*K
    lhs=H*((J@Minv)@J.T)
    lhs.flat[::len(lhs)+1]+=1/visc
    response=np.linalg.solve(lhs,K/visc*strain+J@free)
    m.force[live]=np.linalg.norm(response.reshape(-1,6)[:,:3],axis=1)
    internal=-(J.T@response).reshape(n,6)
    F+=internal[:,:3]
    Tau+=internal[:,3:]
    # Flux through the actual bridges. A torn septum no longer conducts.
    g=np.select([m.kind[live]=='wall',m.kind[live]=='rib'],[.044,.006],.00032)
    Q=g*(m.temp[k]-m.temp[i])*H
    np.add.at(m.temp,i,Q/(3770*m.mass[i]))
    np.add.at(m.temp,k,-Q/(3770*m.mass[k]))
