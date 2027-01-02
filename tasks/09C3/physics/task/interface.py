"""Interfaces in metres. Same free surface for heat, mass and mesh."""
import numpy as np
from math import pi

def bath(s,W,flat):
    a=s.A
    volume=(s.oil/.92+s.panmass.sum()*.92)*1e-6
    bottom=s.nodes[:,:,2]-a[:,8,None]
    limit=np.zeros_like(bottom)
    empty=np.zeros(s.n,dtype=bool)
    if volume<1.e-10 or abs(s.tilt)>.03:
        s.bath=(flat,volume/(pi*flat**2))
        return empty,limit,limit
    rad=min(flat,.059*(volume*1e6)**.20)
    near=np.flatnonzero(s.free & (s.beef|s.cook) &
                        (np.linalg.norm(a[:,:2]-W[:2],axis=1)<.18) &
                        (bottom.min(1)<W[2]+.020))
    inside=np.zeros_like(bottom,dtype=bool)
    inside[near]=np.linalg.norm(s.world(near)-W[:2],axis=2)<rad-.0004
    # Solve V = area * depth - displaced wet volume at the current draft.
    # Each material station contributes 1/13 of the remaining tissue volume.
    area=pi*rad**2
    depth=volume/area
    if near.size:
        low=bottom[near]-W[2]
        height=2*a[near,8,None]
        vol=inside[near]*a[near,6,None]*1e-6/(13*1.055)
        lo,hi=depth,depth+vol.sum()/area
        for _ in range(14):
            depth=.5*(lo+hi)
            if area*depth-(vol*np.clip((depth-low)/height,0.,1.)).sum()<volume:lo=depth
            else:hi=depth
    s.bath=rad,depth
    gap=bottom-(W[2]+depth)
    immersion=np.where(inside,np.clip(-gap/(2*a[:,8,None]),0,1),0)
    return immersion.any(1),immersion,gap

def paper(s,PAPER,dt):
    b=s.nodes;a=s.A
    rows=np.flatnonzero(s.beef & (np.linalg.norm(a[:,:2]-PAPER[:2],axis=1)<.14))
    if not rows.size:return
    # Capillary contact on the actual embossed sheet. Upper layers drain
    # mobile oil into the lower strip only at compressive contacts.
    xy=s.world(rows)-PAPER[:2]
    z=PAPER[2]+.00125+.00025*np.sin(xy[:,:,0]*300)*np.cos(xy[:,:,1]*615)
    gap=b[rows,:,2]-a[rows,8,None]-z
    hit=(abs(xy[:,:,0])<=.103)&(abs(xy[:,:,1])<=.099)&(b[rows,:,6]==-5)&(b[rows,:,5]>0)&(abs(gap)<.00008)
    mobile=np.maximum(0,s.oily[rows]-.014*s.m0[rows])
    leave=mobile*(.78*dt)*np.sqrt(hit.mean(1))
    if leave.sum()>1e-12:
        s.paper_max_gap=max(s.paper_max_gap,float(abs(gap[hit]).max()))
        for k in np.flatnonzero(leave>1e-10):
            i=str(rows[k])
            if i not in s.paper_contacts:
                j=hit[k].argmax()
                s.paper_contacts[i]=dict(tick=s.tick+1,node=j,xyz=xy[k,j].copy(),
                    z=z[k,j],gap_m=gap[k,j],normal_N=b[rows[k],j,5],g=leave[k])
        s.oily[rows]-=leave;s.towel+=leave.sum();s.paper_g[rows]+=leave
    below=b[rows,:,6].astype(int)
    loaded=(below>=0)&(b[rows,:,5]>0)&(abs(b[rows,:,2]-a[rows,8,None]-b[rows,:,4])<.00008)
    i,j=np.where(loaded)
    if i.size:
        lower=below[i,j]
        drip=mobile[i]*dt*.62/np.maximum(1,loaded.sum(1)[i])
        np.add.at(s.oily,rows[i],-drip);np.add.at(s.oily,lower,drip)

def contacts(s,W):
    b=s.nodes;a=s.A
    gap=b[:,:,2]-a[:,8,None]-b[:,:,4]
    valid=(s.free&(s.beef|s.cook)&(np.linalg.norm(a[:,:2]-W[:2],axis=1)<.15))[:,None]
    i,j=np.where(valid&(b[:,:,6]>=0)&(b[:,:,5]>0)&(abs(gap)<.00008))
    return i,b[i,j,6].astype(int)

def transfer(s,i,j,dt):
    # Contact printing from a laden underside to its compressed neighbour.
    # One exchange per pair, capped by the donor inventory and node count.
    if not len(i):return
    a,b=np.unique(np.stack([i,j]),axis=1)
    stock=s.glaze.sum(1)
    wet=stock/s.m0
    v=wet[a]<wet[b]
    donor=np.where(v,b,a);receiver=np.where(v,a,b)
    flow=dt*2.9*(wet[donor]-wet[receiver])*np.minimum(s.m0[donor],s.m0[receiver])
    share=np.bincount(donor,weights=flow,minlength=s.n)
    flow*=np.minimum(1.,.56*stock[donor]/(share[donor]+1e-12))
    film=s.glaze[donor]*(flow/(stock[donor]+1e-12))[:,None]
    np.add.at(s.glaze,donor,-film)
    np.add.at(s.glaze,receiver,film)
    return flow.sum()
