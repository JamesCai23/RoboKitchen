"""Exact invalidation of object-space surfaces, independent of view and tick."""
from .model import np
from struct import Struct

_pbr=Struct('6f')

class GeometryCache:
    def init_cache(self):
        self.groups={}
        self.ops={}
        self.recording=None
        self.transforms={}
        self.pending=[]
        self.writes=[]
        self.finish_state={}
        self.pbr={}
    def shade(self,key,state):
        from pxr import Gf
        obj=self.mesh[key]
        previous=obj[2]
        if previous==state:return
        # Compare the actual precision of the four shader inputs. A change
        # in solver doubles need not invalidate an identical USD material.
        encoded=_pbr.pack(*state[0],*state[1:])
        if previous and self.pbr.get(key)==encoded:return
        self.pbr[key]=encoded
        for j,v in enumerate(state):
            if not previous or v!=previous[j]:
                self.writes.append((obj[1][j],Gf.Vec3f(*v) if j==0 else v))
        obj[2]=state
    def update_coat(self,p,j):
        from .breading import tint
        tag=('shell',p.i,j)
        wet=min(1.,p.oil/4)
        state=p.brown[j],wet
        if self.finish_state.get(tag)==state:return
        self.finish_state[tag]=state
        for key in self.groups[tag][2]:
            if key.startswith('wash'):continue
            group=int(key.rsplit('_',1)[1])
            color=tint(p.brown[j]*group/7)
            if key.startswith('crumb'):
                color=color*(.94+.004*group)
                rough=.55-.19*wet
            else:rough=.59-.21*wet
            self.shade(key,(tuple(color),rough,0.,1.))

    def use(self,tag,state,body=None,temperature=None):
        # On a miss put() publishes original world-space vertices. On a
        # hit the matching material moves by the relative rigid transform
        # from that reference configuration. Vertices never accumulate drift.
        pose=None if body is None else (*body.p,body.angle)
        old=self.groups.get(tag)
        if old is None or old[0]!=state:
            self.recording=[]
            self.groups[tag]=(state,pose,self.recording)
            return False
        self.recording=None
        _,anchor,keys=old
        self.vis.update(keys)
        if temperature is not None:
            if callable(temperature):
                for key in keys:self.temp['/World/Cook/'+key]=float(temperature(key))
            else:
                for key in keys:self.temp['/World/Cook/'+key]=float(temperature)
        if pose is not None:
            pair=None if pose==anchor else (anchor,pose)
            self.place(keys,pair)
        return True
    def place(self,keys,pair):
        for key in keys:
            if self.transforms.get(key)!=pair:
                self.transforms[key]=pair
                self.pending.append((key,pair))
    def register(self,key):
        if self.recording is not None:self.recording.append(key)
        if self.transforms.get(key) is not None:self.place((key,),None)
    def publish(self):
        if not self.pending and not self.writes:return
        from pxr import Gf,Sdf
        from .surface import rot
        # No physics actor is edited. Each op is on a coupled visual mesh.
        for key,pair in self.pending:
            if key not in self.ops:self.ops[key]=self.mesh[key][0].AddTransformOp()
        cache={None:Gf.Matrix4d(1.)}
        with Sdf.ChangeBlock():
            for attr,value in self.writes:attr.Set(value)
            self.writes.clear()
            for key,pair in self.pending:
                if pair not in cache:
                    a,b=pair
                    mat=np.eye(4)
                    mat[:3,:3]=rot(b[3]-a[3])
                    mat[3,:3]=np.asarray(b[:3])-np.asarray(a[:3])@mat[:3,:3]
                    cache[pair]=Gf.Matrix4d(*mat.ravel().tolist())
                self.ops[key].Set(cache[pair])
        self.pending.clear()
