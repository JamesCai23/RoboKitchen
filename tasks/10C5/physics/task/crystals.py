"""Dry measures. One point represents a small group of crystals or pepper flakes."""
import numpy as np
from .model import AMBIENT, BOARD, DOSES, GRAMS, HOB, SHEET_L, SHEET_W, SPOON, THICK, Z, stock

DRY=(4,6,7)
NAMES=tuple(DOSES[i] for i in DRY)
RADIUS={4:.00047,6:.00036,7:.00043}
TINT={4:(.99,.92,.76),6:(.96,.98,.99),7:(.051,.029,.013)}

class Scatter:
    def __init__(self):
        self.rng=np.random.default_rng(18519)
        self.flying=[]
        self.deposits=[[] for j in range(8)]
        self.pending=np.zeros(8)
        self.landed=np.zeros(8)
        self.impulse=np.zeros(3)
        self.hit_rate=0.

    def emit(self,k,i,grams):
        from .physics import rotate_x
        rng=self.rng
        n={4:24,6:11,7:6}[i]
        # Spread across the low edge of the tilted measuring spoon.
        alpha=rng.uniform(-.48,.48,n)
        local=np.stack([.019*np.sin(alpha),-.019*np.cos(alpha),rng.uniform(.017,.019,n)],1)
        pos=k.p[SPOON]+rotate_x(local,k.spoon_tilt)
        if i==4:
            landing=HOB+rng.normal(size=(n,3))*[.012,.013,0]
            landing[:,2]+=.001
            j=-1
        else:
            # Metered flick over the nearest raw slice. Target spread within
            # the centre of its tapered area; the flight itself is ballistic.
            mid=k.p[:8,:2]+[0,.063]
            j=int(np.argmin(np.linalg.norm(mid-pos[:,:2].mean(0),axis=1)))
            landing=np.empty_like(pos)
            landing[:,0]=k.p[j,0]+rng.uniform(-.30,.30,n)*SHEET_W[j]
            landing[:,1]=k.p[j,1]+rng.uniform(.15,.85,n)*SHEET_L[j]
            landing[:,2]=BOARD[2]+THICK[j]
        vz=rng.uniform(-.21,-.08,n)
        flight=(np.sqrt(vz*vz+19.62*(pos[:,2]-landing[:,2]))+vz)/9.81
        v=(landing-pos)/flight[:,None]
        v[:,2]=vz
        self.flying.append((i,j,grams/n,pos,v,flight))
        self.pending[i]+=grams

    def advance(self,k,dt,force):
        keep=[]
        self.hit_rate=0.
        # Integrate every group in one ballistic pass. Accumulate impact
        # mass and momentum in the original emission order, per group.
        xyz=np.concatenate([g[3] for g in self.flying])
        speed=np.concatenate([g[4] for g in self.flying])
        remaining=np.concatenate([g[5] for g in self.flying])
        h=np.minimum(remaining,dt)[:,None]
        xyz+=h*(speed-4.905*Z*h)
        speed-=9.81*Z*h
        remaining-=dt
        impacts=remaining<=0
        start=0
        for i,j,m,group,_,_ in self.flying:
            end=start+len(group)
            pos,v,time=xyz[start:end],speed[start:end],remaining[start:end]
            hit=impacts[start:end]
            start=end
            if hit.any():
                g=hit.sum()*m
                self.pending[i]-=g
                self.landed[i]+=g
                dp=v[hit].sum(0)*m*.001
                self.impulse+=dp
                self.hit_rate+=g/dt
                if j<0:k.add_stock(i-2,g)
                else:
                    force[j]+=dp/dt
                    k.grains[i-6,j]+=g
                    self.deposits[j].extend((i,float(x),float(y)) for x,y in pos[hit,:2]-k.p[j,:2])
                if hit.all():continue
                pos,v,time=pos[~hit],v[~hit],time[~hit]
            keep.append((i,j,m,pos,v,time))
        self.flying=keep

    def observe(self):
        return dict(airborne_g=self.pending.tolist(),landed_g=self.landed.tolist(),
                    impact_Ns=self.impulse.tolist(),particles=sum(len(g[3]) for g in self.flying))

def mound(i,grams,tilt=0.):
    # Bulk density in grams/mL. Surface of the pile and its rolling front.
    rng=np.random.default_rng(376+i)
    n=int(np.ceil({4:2800,6:1750,7:930}[i]*grams/GRAMS[i]))
    size=(grams/{4:.60,6:1.16,7:.48}[i])**(1/3)
    phi=rng.uniform(0,2*np.pi,n)
    u=rng.uniform(0,1,n)**.5
    s=np.sin(tilt)
    radius=.009*size*u*(1-.39*s)
    x=radius*np.cos(phi)
    y=radius*np.sin(phi)-s*(.018-.006*size)
    z=.0026+.0085*size*(1-.64*u*u)+rng.normal(0,.00028,n)
    z=np.maximum(z,.002+.016*(np.hypot(x,y)/.0195)**3)
    return np.c_[x,y,z]

def draw(art):
    from .geometry import vf,ROOTPATH
    from .physics import rotate_x
    # A low-sided, irregular crystal mesh, independent facets and sizes.
    k=art.k
    if not hasattr(art,'crystal_state'):art.crystal_state={}
    for i in DRY:
        if not any(g[0]==i for g in k.scatter.flying) and not (k.action and k.action.name==DOSES[i]):
            if art.crystal_state.get(i)==k.cup[i]:continue
            art.crystal_state[i]=k.cup[i]
        else:art.crystal_state.pop(i,None)
        key='dry_'+DOSES[i]
        piles=[]
        if k.cup[i]>.0001:piles.append(stock(i)+mound(i,k.cup[i]))
        if k.action and k.action.name==DOSES[i] and k.spoon_g>.0001:
            piles.append(k.p[SPOON]+rotate_x(mound(i,k.spoon_g,k.spoon_tilt),k.spoon_tilt))
        piles.extend(g[3] for g in k.scatter.flying if g[0]==i)
        if key not in art.obj:
            art.mesh(key,np.zeros((3,3)),[[0,1,2]],'food',np.zeros((3,3)))
        obj=art.obj[key]
        art.lookup[ROOTPATH+'/'+key]=AMBIENT
        art.visible(key,bool(piles))
        if piles:facets(art,obj,i,np.vstack(piles))

def facets(art,obj,i,centers):
    from .geometry import vf
    from pxr import Vt
    # RNG, tint and connectivity depend only on kind and exact grain count.
    # Keep one realization per mesh. Centroids and thermometry remain live.
    key=str(obj.GetPath())
    n=len(centers)
    cached=art.grain_meshes.get(key)
    if cached is not None and cached[:2]==(i,n):
        _,_,verts,previous=cached
        if np.array_equal(previous,centers):return
    else:
        rng=np.random.default_rng(191+i)
        base=np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,.84],[0,0,-.78]])
        tris=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4],[1,0,5],[2,1,5],[3,2,5],[0,3,5]])
        a=rng.uniform(-3,3,(n,1))
        verts=base*rng.uniform(.63,1.42,(n,6,3))*RADIUS[i]
        x,y=verts[:,:,0].copy(),verts[:,:,1].copy()
        verts[:,:,0]=x*np.cos(a)-y*np.sin(a)
        verts[:,:,1]=x*np.sin(a)+y*np.cos(a)
        obj.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(8*n,3,np.int32)))
        obj.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy((np.arange(n)[:,None,None]*6+tris).ravel().astype(np.int32)))
        tint=np.minimum(1,np.array(TINT[i])*rng.uniform(.65,1.29,(n,1)))
        obj.GetDisplayColorPrimvar().Set(vf(np.repeat(tint,6,axis=0)))
    if centers.flags.writeable:
        centers=centers.copy()
        centers.flags.writeable=False
    art.grain_meshes[key]=(i,n,verts,centers)
    # Full-precision thermometry is independent of the USD float positions.
    art.vectors(key,obj.GetPointsAttr(),(centers[:,None,:]+verts).reshape(-1,3))
