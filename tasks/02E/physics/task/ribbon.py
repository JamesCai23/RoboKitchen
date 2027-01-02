from mechanics import *
import ctypes as C,subprocess,sys,os
from functools import lru_cache
@lru_cache(None)
def kernel():
    name=HERE/('skin.dylib'if sys.platform=='darwin'else 'skin.so')
    if not name.exists()or name.stat().st_mtime<(HERE/'ribbon.cpp').stat().st_mtime:
        subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O3',str(HERE/'ribbon.cpp'),'-o',str(name)],check=True)
    fn=C.CDLL(str(name)).strip
    fn.argtypes=[C.c_void_p]*5+[C.c_int,C.c_int,C.c_double,C.c_double,C.c_void_p,C.c_double,C.c_void_p]
    fn.restype=None
    return fn
def ptr(a):return a.ctypes.data
class Ribbon:
    def __init__(self,stock,ids,rows,origin,Q,bed):
        self.fn=kernel();self.bed=bed;self.stock=stock
        self.ids=ids;self.mass=stock.mass[ids].sum()
        self.free=0;self.done=False;self.buried=False
        centre=np.concatenate([rows[0]]+[c[1:]for c in rows[1:]])
        self.centre=centre
        self.X=centre[:,0]
        # stations include the parent seam at both ends
        ix=np.linspace(0,len(centre)-1,65)
        path=np.column_stack([np.interp(ix,np.arange(len(centre)),v)for v in centre.T])
        self.s=path[:,0]
        self.range=np.zeros((8,2))
        self.pos=np.ascontiguousarray(path@Q.T+origin-BOWL)
        self.L=np.linalg.norm(np.diff(self.pos,axis=0),axis=1)
        self.vel=np.zeros_like(self.pos)
        self.W=np.zeros(len(path))
        self.form=[]
        T=rot(0,stock.edge[ids[0]])
        for j,idx in enumerate(ids):
            pp=(stock.cloud[idx]+stock.orig[idx])@T.T
            v=pp[:,0]
            y=pp[:,1]-np.interp(v,self.X,centre[:,1])
            z=pp[:,2]-np.interp(v,self.X,centre[:,2])
            self.range[j]=[v.min(),v.max()]
            self.W[(self.s>=v.min())&(self.s<=v.max())]=max(.001,abs(y).max())
            self.form.append((v,y,z))
        self.parent=self.pos-Q[:,2]*.014
        self.fixedQ=Q
        self.stats=np.zeros(3);self.rest=0
    def open(self,u):
        new=min(len(self.pos),int(np.searchsorted(self.s,u)))
        if new<=self.free:return
        self.vel[self.free:new]=.153*self.fixedQ[:,2]+[.031,0.,0.]
        self.free=new
    def step(self,h):
        if self.done or not self.free:return 0.
        self.stats[:]=0.
        self.fn(ptr(self.pos),ptr(self.vel),ptr(self.L),ptr(self.W),ptr(self.bed),len(self.pos),self.free,h,self.mass,ptr(self.parent),.014,ptr(self.stats))
        if self.free==len(self.pos):
            self.rest=(self.rest+1 if self.stats[1]<.028 and self.pos[:,2].max()<.106 else 0)
            if self.rest>=40:
                self.done=True;self.settle()
        return self.stats[0]
    def frame(self):
        # Material-width frame rolls with the strip and rests flat on steel.
        t=np.gradient(self.pos,axis=0);t/=np.maximum(1.e-10,np.linalg.norm(t,axis=1,keepdims=True))
        normal=self.fixedQ[:,2][None,:].repeat(len(t),axis=0)
        a=np.clip((.169-self.pos[:,2])/.103,0,1)
        normal=(1-a[:,None])*normal+a[:,None]*UP
        b=np.cross(normal,t)
        b/=np.maximum(.000001,np.linalg.norm(b,axis=1,keepdims=True))
        n=np.cross(t,b)
        return b,n
    def settle(self):
        # Bilinear bed for the next strip, sampled across the complete width.
        b,n=self.frame()
        for c in np.linspace(-1,1,9):
            points=self.pos+b*(self.W*c)[:,None]
            for p in points:
                x,y=np.rint(p[:2]*500+60).astype(int)
                if 1<=x<120 and 1<=y<120:
                    block=self.bed[y-1:y+2,x-1:x+2]
                    np.maximum(block,p[2]+.0004,out=block)
    def meshes(self):
        b,n=self.frame()
        def blend(q,x):return np.column_stack([np.interp(x,self.s,c)for c in q.T])
        for idx,(x,y,z)in zip(self.ids,self.form):
            if x.min()>self.s[min(len(self.s)-1,self.free)]+.0005:continue
            # Consistent deformation of inner peel and textured outer periderm.
            yield idx,BOWL+blend(self.pos,x)+y[:,None]*blend(b,x)+z[:,None]*blend(n,x)
