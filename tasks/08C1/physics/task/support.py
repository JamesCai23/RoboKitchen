"""Contact of settled tissue with a compressible bed of grains."""
import numpy as np
from .anatomy import envelope,flake,rot
angles=np.arange(24)*np.pi/24
axes=np.stack([np.cos(angles),np.sin(angles)],1)
def bed(s,k,x,y):
    if s.bin and k in ('rice','dish'):
        if k=='dish':return s.columns.heights(k,x,y)
        phase=s.columns.phase
        m=s.columns.height*(1.10-.21*(x*x+y*y)/.119**2)+.0012*np.sin(x*97+phase)*np.cos(y*147)
        return np.maximum(0.,m)*s.columns.heights(k,x,y)
    th=s.height(k)
    r=.139 if k=='dish' else .119
    d=(x*x+y*y)/r**2
    phase=s.heat.mixed*1.1 if k=='rice' else 0
    m=th*(1.10-.21*d)+.0012*np.sin(x*97+phase)*np.cos(y*147)
    if k=='dish':
        m+=min(1.,th/.022)*(.017*(.44-d)+.0017*np.sin(x*96+y*43))
        floor=np.interp(np.sqrt(x*x+y*y),[0,.096,.118,.135,.15],[0,.0004,.004,.014,.028])
        return np.maximum(floor,m)
    return np.maximum(0.,m)

def immersion(s,n):
    # Yield under weight in loose grains. Compliance varies with cut area.
    area=.00125 if n[0]=='W' else .00076
    return min(.007,s.grams[n]*.00981/(area*30500.))

def contact(s,k,n,p,v):
    x,y,z=v.T
    h=bed(s,k,p[0]+x,p[1]+y)
    sink=immersion(s,n)
    floor=0.
    if k=='dish':
        d=np.hypot(p[0]+x,p[1]+y)
        floor=float(np.max(np.interp(d,[0,.096,.118,.135,.15],[0,.0004,.004,.014,.028])-z))
    return max(floor,float(np.max(h-z))-sink)

def settle(s,k,iterations=12):
    # In-plane nonpenetration constraints only. Never convert XY error into Z.
    keys=[n for n in s.on[k] if n[0] in 'FW']
    if not keys:return
    v=[envelope(s,n) for n in keys]
    p=np.array([s.pos[n][:2] for n in keys])
    samples=[q[:,:2]@axes.T for q in v]
    # Same projected coordinates as before. Fuse the two column reductions
    # on each contiguous table. The 24 SAT axes and all vertices are retained.
    from .thermometry import library
    bounds24=library().bounds24
    hi=np.empty((len(samples),24),'d')
    lo=np.empty_like(hi)
    for row,q in enumerate(samples):
        if not (q.flags.c_contiguous and q.dtype==np.float64 and q.shape[1]==24):
            hi[row],lo[row]=q.max(0),q.min(0)
        else:bounds24(len(q),q.ctypes.data,hi[row].ctypes.data,lo[row].ctypes.data)
    wall=.118 if k=='rice' else .133
    # Soft margins can compress in the full pan. The dish has spreading room.
    margin=-.0027 if k=='rice' else .00035
    i,j=np.triu_indices(len(keys),1)
    edge=np.vstack([axes,-axes])
    bounds=np.hstack([hi,-lo])
    def project():
        excess=bounds+p@edge.T-wall
        a=excess.argmax(1)
        p[:]-=edge[a]*np.maximum(0,excess.max(1))[:,None]
    project()
    overlap=0.
    for step in range(iterations):
        if not len(i):break
        ii,jj=i,j
        near=((p[ii]-p[jj])**2).sum(1)<.061**2
        ii,jj=ii[near],jj[near]
        if not len(ii):break
        d=(p[jj]-p[ii])@axes.T
        pen=np.hstack([hi[ii]-lo[jj]-d,hi[jj]-lo[ii]+d])
        a=pen.argmin(1)
        error=pen.min(1)
        overlap=float(max(0,error.max()))
        if overlap+margin<.00006:break
        impulse=edge[a]*np.clip(.43*(error+margin),0,.0038)[:,None]
        move=np.zeros_like(p)
        np.add.at(move,ii,-impulse)
        np.add.at(move,jj,impulse)
        p+=move
        project()
    s.lateral[k]=overlap
    for xy,n,q in zip(p,keys,v):
        s.pos[n][:2]=xy
        s.pos[n][2]=contact(s,k,n,xy,q)

def check_support(s,k):
    # One interpolation call for all tissue samples on the current bed.
    # The fish underside is planar. Use the same flake for its top and XY.
    rows={}
    pieces=[]
    for n in s.on[k]:
        if n[0] not in 'FW':continue
        p=s.pos[n]
        if n[0]=='W':
            xyz=p+envelope(s,n)
            top=xyz[:,2].max()
        else:
            q=flake(int(n[1]),int(n[2]),s.heat.flake,n in s.separated)
            top=p[2]+q[:,:,2].max()
            xyz=p+(q@rot(s.yaw[n])).reshape(-1,3)
            xyz[:,2]=p[2]
        pieces.append((n,p,xyz,top))
    if not pieces:return rows
    samples=np.concatenate([q for _,_,q,_ in pieces])
    heights=bed(s,k,samples[:,0],samples[:,1])
    at=0
    for n,p,xyz,top in pieces:
        x,y,z=xyz.T
        h=heights[at:at+len(xyz)]
        at+=len(xyz)
        rows[n]=dict(base_m=p[2],min_mesh_m=z.min(),top_m=top,
                     gap_to_loose_grains_m=(z-h).min(),load_N=s.grams[n]*.00981,
                     surface_radius_max_m=np.hypot(x,y).max())
    return rows
