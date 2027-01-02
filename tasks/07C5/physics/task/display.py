"""Cache display tessellation only. Thermal fields are evaluated on each exposure."""
import numpy as np
from scipy.spatial import cKDTree
from geometry import Geometry, BLADE, refine
from micro import normals

def signature(peel,b):
    i=peel.f.i
    f=peel.f
    h=b.h
    blade=(b.opening[1],b.p[BLADE,2]) if b.opening and b.opening[0]==i else None
    return (*b.p[i],b.yaw[i],blade,f.front.tobytes(),f.flex.tobytes(),f.set_angle.tobytes(),
            b.wet[i],h.salt[i],h.basted[i],h.film[i]>.001,h.film[i]+b.wet[i]>.1,h.channel[i]>.05)

def vertices(p,q,layer):
    if layer in ('Skin','Film'):
        mask=np.zeros(len(p),bool)
        mask[q]=True
        idx=np.flatnonzero(mask)
        return cKDTree(p[idx],balanced_tree=False,compact_nodes=False),idx
    return cKDTree(p,balanced_tree=False,compact_nodes=False),None

class DisplayMesh:
    def __init__(self,peel,b):
        self.peel=peel
        i=self.i=peel.f.i
        self.name='Tuber%02d'%i
        self.inputs=signature(peel,b)
        self.visual=self.fields(b)
        self.tick=b.clock
        self.mesh={}
        self.thermal={}
        self.index={}
        peel.build(b,self.mesh,self.thermal)
        self.normals=normals(peel,self.mesh[self.name+'Skin'][0])
        if not hasattr(peel,'alpha'):
            peel.alpha=np.clip((peel.u-.13)*1.25,0,1)
            peel.fine_alpha=refine(peel.alpha)

    def fields(self,b):
        i=self.i
        h=b.h
        return np.array([h.dry[i],h.gel[i],h.brown[i],min(2.,h.film[i]),h.channel[i] if h.dry[i] else 0.])

    def tree(self,key):
        if key not in self.index:
            self.index[key]=vertices(*self.mesh[key][:2],key[7:])
        return self.index[key]

    def usable(self,b):
        if self.inputs!=signature(self.peel,b):return False
        # Bound accumulated display drift from slow cooling or drainage.
        # Any manipulation of this potato invalidates its changing film.
        i=self.i
        moving=b.pad_target==i and b.name.startswith('rub')
        wetting=any(np.sum((d[0][:2]-b.p[i,:2])**2)<.0036 for d in b.drops)
        tol=[.001,.002,.001,0 if moving or wetting else .003,0 if moving else .001]
        return bool(np.all(np.abs(self.fields(b)-self.visual)<=tol))

    def emit(self,b,D):
        # Compact immutable field coefficients. Only the visible vertices
        # need interpolation. Never share mutable solver buffers with the writer.
        i=self.i
        h=b.h
        coeff=(h.base[i],h.rim[i],h.wall[i],h.oilT[i],h.film[i])
        for key,(p,q,c,_,mat) in self.mesh.items():D[key]=(p,q,c,coeff,mat)

    def temperature(self,key,coeff,index):
        base,rim,wall,oil,film=coeff
        layer=key[7:]
        if layer=='Starch':
            lip,depth=self.thermal['cut']
            k=index%len(lip)
            T=wall+(rim-wall)*lip[k]+(base-wall)*(1-depth[k])*.25
        elif layer=='Crystals':
            T=base+(rim-base)*self.peel.alpha[self.peel.sample[index//20]]
        else:
            T=base+(rim-base)*self.peel.fine_alpha[index]
            if layer=='Film':T=.57*T+.43*oil if film>.001 else T-1
        return np.asarray(T,'f')

class Display(Geometry):
    def __init__(self,b):
        super().__init__(b)
        self.meshes={}
        self.aroma_cache={}
        self.rebuilt=0
    def potatoes(self,b,D):
        # Every previous invalidation remains mandatory. While heat changes
        # slowly, refresh one additional currently valid surface with the
        # greatest dry-field drift. This tightens display accuracy and avoids
        # all 13 hitting the old 0.001 limit in the same exposure. Never reuse
        # a temperature; emit() receives the live state even on a mesh hit.
        dirty=set()
        ahead=None
        limit=.00030
        for i,p in enumerate(self.tubers):
            mesh=self.meshes.get(i)
            if mesh is None or not mesh.usable(b):
                dirty.add(i)
            elif b.h.mat>0:
                drift=abs(b.h.dry[i]-mesh.visual[0])
                if drift>limit:
                    ahead=i
                    limit=drift
        if not dirty and ahead is not None:
            dirty.add(ahead)
        for i,p in enumerate(self.tubers):
            if i in dirty:
                self.meshes[i]=DisplayMesh(p,b)
                self.rebuilt+=1
            self.meshes[i].emit(b,D)
