"""Same per-strip roughness, geometry, local thermal fields and clumps as beef60."""
from functools import lru_cache
import ctypes as ct
import numpy as np

@lru_cache(None)
def chart(count):
    from .surfaces import ball,grid,circle,random
    from .projection import kernels
    fn=kernels().ribbon
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*10
    fn.restype=None
    texels=[];contours=[];grains=[]
    u=np.linspace(-1,1,73);t=u[:,None];P=circle(24)[None,:]
    def sp(x,e):return np.sign(x)*np.abs(x)**e
    for i in range(count):
        grit=random((len(t),24),i)
        ripple=np.sin(t*12+i)+.56*np.sin(27*t-i)+.34*np.sin(4*P+41*t)
        wt=(.88+.065*ripple+.055*np.cos(t*8-i))*(1-.31*abs(t)**9)
        fleck=.5*(grit+np.roll(grit,1,1))+.3*np.roll(grit,1,0)
        blister=np.sin(29*t+4*P+2*np.sin(43*t-3*P+i))
        flake=np.maximum(0.,fleck+.38*blister-.23)**1.22
        strand=np.sin(t*47+np.sin(P*2+t*7)*1.44)
        fat=np.maximum(0.,(strand-.63)*2.1)*(.56+.38*np.sin(3*P+9*t))
        amber=np.clip(.44+.29*blister+.31*fleck,0,1)
        texels.append(grid(wt,grit,.04*np.sin(P*3+t*17),sp(np.cos(P),.71),sp(np.sin(P),.68),
                        fleck,blister,flake,strand,fat,amber,np.maximum(.38,1+.28*grit+.15*strand+.09*ripple)))
        contours.append(grid(.00072*np.sin(u*16+i),.00051*np.sin(27*u),np.sin(6*u+i),.43*np.sin(u*5+i)+.21*np.sin(u*8-i)))
        rng=np.random.default_rng(3570+i)
        grains.append(rng.integers(73,size=58)*24+rng.integers(24,size=58))
    return fn,np.array(texels),np.array(contours),np.array(grains,'i'),np.ascontiguousarray(ball([0,0,0],1.,7))

@lru_cache(None)
def patch(n):
    from .surfaces import faces
    return (faces(4,7,True)[None]+28*np.arange(n,dtype='i')[:,None,None]).reshape(-1,3)

def add(s,b,worker=None):
    from .surfaces import Surface,faces
    count=int(s.beef.sum());assert s.beef[:count].all()
    fn,*c=chart(count)
    a=s.A
    frac=s.coat.sum(1)/s.m0
    hd=s.h0+.005*s.coat.sum(1)/s.m0 if s.phase=='dust' else a[:,8]
    m=np.column_stack([s.crust,s.brown,s.gel,s.T+s.heat*.06,s.film,s.T,np.clip(frac*14,0.,1.),hd,s.spin,s.m0])
    assert m.shape==(s.n,22) and m.flags.c_contiguous and m.dtype==a.dtype==np.float64
    n=73*24;total=n+58*28
    p=np.empty((count,total,3));rgb=np.empty_like(p);temp=np.empty((count,total));groups=np.zeros((count,59),'i')
    def build(lo,hi):
        texels,contours,grains,sphere=c
        # The grain sphere is shared. Every other pointer advances by
        # whole strips, with disjoint output ranges and stable food IDs.
        fn(hi-lo,*[x[lo:hi].ctypes.data for x in (a,texels,contours,grains)],
           sphere.ctypes.data,*[x[lo:hi].ctypes.data for x in (m,p,rgb,temp,groups)])
    if worker is None:
        build(0,count)
    else:
        half=count//2
        second=worker.submit(build,half,count)
        build(0,half)
        second.result()
    # The chart depends only on material assignment and the presence of
    # real coating. Retain the same local vertex, triangle and ownership
    # order. Gather new positions, colours and temperatures on every pass.
    layout=strip_layout(count,groups.tobytes(),(m[:count,18]>.12).tobytes())
    p=p.reshape(-1,3);rgb=rgb.reshape(-1,3);temp=temp.ravel()
    for name,(slices,tri,ids) in layout.items():
        def gather(a):return np.concatenate([a[r] for r in slices],axis=0,dtype='f')
        c=gather(rgb)
        np.clip(c,0.,1.,out=c)
        b.groups[name].append(Surface(gather(p),tri,c,gather(temp),ids))

@lru_cache(maxsize=4)
def strip_layout(count,labels,coated):
    from .surfaces import faces
    groups=np.frombuffer(labels,dtype='i').reshape(count,59)
    active=np.frombuffer(coated,dtype=bool)
    mats=['lacquer','crust','dust','muscle']
    n=73*24;total=n+58*28
    f=faces(73,24,True)
    layout={}
    def piece(mat,start,end,tri,owner):
        parts,triangles,owners,offset=layout.setdefault(mats[mat],([],[],[],0))
        if parts and parts[-1].stop==start:parts[-1]=slice(parts[-1].start,end)
        else:parts.append(slice(start,end))
        triangles.append(tri+offset)
        owners.append(np.full(len(tri),owner,'i'))
        layout[mats[mat]]=(parts,triangles,owners,offset+(end-start))
    for i in range(count):
        uid=(i+1)*10
        piece(groups[i,0],total*i,total*i+n,f,uid)
        if not active[i]:continue
        g=groups[i,1:]
        lo=0
        for hi in [*(np.flatnonzero(g[:-1]!=g[1:])+1),58]:
            piece(g[lo],total*i+n+28*lo,total*i+n+28*hi,patch(hi-lo),uid+1)
            lo=hi
    return {k:(chunks,np.concatenate(t,dtype='i'),np.concatenate(ids))
            for k,(chunks,t,ids,_) in layout.items()}
