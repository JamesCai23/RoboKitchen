"""Group moving vegetables by material with stable topology across containers."""
import ctypes as ct
from .surfaces import *

class Plants:
    def __init__(self):
        self.evaluate=ct.CDLL(str(BASE/'project.so')).plant_surface
        self.evaluate.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_double]+[ct.c_void_p]*4
        self.evaluate.restype=None
        self.layout=None
        self.pose=np.empty((72,20),dtype='d')
        self.owners={}
    def collect(self,s,j,p,a):
        if j in self.owners:raise ValueError(('duplicate plant',j))
        self.owners[j]=s.key
        b=s.b
        h=0.
        if b.idkeys[j][0]=='aubergine':
            _,x,dx,*_=s.cache.vegetables[j][-1]
            h=(x[:,2]+dx[:,2]*b.soft).min()
        self.pose[j]=(cos(a),sin(a),*s.R.ravel(),*p,*s.P,b.glaze[j],b.skin[j],h)
    def assemble(self,s):
        items=tuple(sorted(self.owners))
        if items!=self.layout:
            groups=defaultdict(list)
            for j in items:
                for mat,x,dx,tri,c,dc,gloss,name in s.cache.vegetables[j]:
                    basis=np.column_stack((x,dx,c,dc,gloss))
                    groups[mat].append((basis,tri,j,name))
            self.meshes=[]
            for mat,g in groups.items():
                B,tri,js,names=zip(*g)
                sizes=list(map(len,B))
                idx=np.concatenate([t+i for t,i in zip(tri,np.cumsum([0]+sizes))]).astype('i')
                runs=np.array([(n,j,name=='ovules',0) for n,j,name in zip(sizes,js,names)],'i')
                self.meshes.append((mat,np.ascontiguousarray(np.concatenate(B),'d'),idx,runs,tuple(zip(js,names))))
            self.layout=items
        owners=self.owners
        self.owners={}
        for mat,basis,idx,runs,keys in self.meshes:
            runs[:,3]=[s.idmap.setdefault(owners[j]+'/'+name,len(s.idmap)+1) for j,name in keys]
            p=np.empty((len(basis),3),'f');c=np.empty_like(p)
            t=np.empty(len(basis),'f');ids=np.empty(len(t),'i')
            self.evaluate(len(runs),basis.ctypes.data,runs.ctypes.data,self.pose.ctypes.data,
                          s.b.soft,p.ctypes.data,c.ctypes.data,t.ctypes.data,ids.ctypes.data)
            s.surfaces.append(('greens_'+mat,mat,(p,idx,c,t,ids)))
