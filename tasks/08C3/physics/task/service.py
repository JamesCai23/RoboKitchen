"""Read the last substep's support graph. No routing or recipe labels select a serving."""
from .solver import PLATES, GRIP, LOAD, M, J, SUPPORT, KIND, WELD, Z, VR, VH, np


def readings(k):
    b=k.b
    def root(i):
        seen=set()
        while i>=0:
            if i in seen or b[i,GRIP] or b[i,J]<=0 or b[i,LOAD]<=0:
                return None
            seen.add(i)
            i=int(b[i,SUPPORT])
        return -1-i

    plates=[]
    for j,center in enumerate(PLATES):
        plane=k.snames.index('plate'+str(j))
        radius=k.support_planes[plane,2]
        dist=np.linalg.norm(k.p[:,:2]-center[:2],axis=1)
        ids=np.array([i for i in np.flatnonzero((dist<radius)&(b[:,Z]>center[2])&
                            (b[:,KIND]>0)&(b[:,KIND]<=3)) if root(i)==plane],dtype=int)
        direct=k.captured.get('plate_'+str(j),[])
        ceramic={n:sum(m for a,m,p in direct if a==n and np.linalg.norm(p[:2]-center[:2])<radius)
                 for n in k.dose}
        attached={n:float(v[ids].sum()) for n,v in k.dose.items()}
        # LOAD is the force needed to constrain each node's own mass. Propagate
        # it once along the support chain. Ceramic catches have no body DOF.
        free=sum(ceramic.values())
        plates.append(dict(plate=j+1,prim='/World/Caesar/Plate'+str(j+1)+'/Ware',
           leaf_dressing_g={k.names[i]:float(1000*k.dose['dressing'][i]) for i in ids if b[i,KIND]==3},
           pieces=[k.names[i] for i in ids],counts=[int(sum(b[ids,KIND]==kind)) for kind in (1,2,3)],
           supports=[int(b[i,SUPPORT]) for i in ids],bond_roots=[k.names[int(b[i,WELD])] for i in ids],
           max_radius_m=float(max(dist[ids],default=0.)),
           max_speed_m_s=float(max(np.linalg.norm(k.v[ids],axis=1),default=0.)),
           max_rate_rad_s=float(max(np.linalg.norm(b[ids,VR:VH+1],axis=1),default=0.)),
           net_kg=float(b[ids,M].sum()+free),support_N=float(b[ids,LOAD].sum()+9.81*free),
           impulses_Ns=b[ids,J].tolist(),attached_g={n:m*1000 for n,m in attached.items()},
           ceramic_g={n:m*1000 for n,m in ceramic.items()},
           doses_g={n:1000*(m+ceramic[n]) for n,m in attached.items()}))
    return plates


def released(k):
    k.release_trace.append(dict(tick=k.tick,gripped=[k.names[i] for i in np.flatnonzero(k.b[:,GRIP])],
                                in_flight_kg=sum(x[1] for x in k.flight),plates=readings(k)))
