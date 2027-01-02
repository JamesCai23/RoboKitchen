"""Material coordinates are fixed at reset. Only live field values and geometry change."""
from .scene import points,index,FOOD,Gf,vec
import time
from .placement import pin
from .forms import scatter
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import numpy as np

class Sheets:
    def __init__(self,scene,s):
        self.fn=s.kernel.lib.surface104
        self.fn.argtypes=[ct.POINTER(ct.c_void_p)]+[ct.c_int]*6
        self.fn.restype=None
        n,L=s.area.shape
        E=self.edge=len(s.mesh[0])
        A=self.skin=len(s.sheets[0][0])
        F=self.faces=sum(map(len,s.sheets[0]))
        self.q=np.empty((n,2*F,4),np.int32)
        self.cnt=np.empty((n,3),np.int32)
        self.v=np.empty((n,L,3),np.float32)
        self.tint=np.empty_like(self.v)
        self.bounds=np.empty((n,2,3),np.float32)
        self.offset=np.zeros((n,3))
        self.angles=np.zeros((n,3,3))
        self.h=np.empty((n,L))
        self.dirty=np.ones(n,dtype=np.bool_)
        self.local_ops=[]
        self.last_local={}
        self.paths=[]
        self.identity=np.eye(3)
        pigments=np.array([np.vstack([layer[2] for layer in layers]) for layers,_ in scene.food])
        faces=np.array([np.vstack([i,j+E]) for i,j in s.sheets],np.int32)
        self.arrays=[s.pad_mesh,s.normal,pigments,s.area,s.relief,s.landed,s.soft,s.spread,
                     s.crush,self.angles,self.offset,faces,self.q,self.cnt,self.v,self.tint,self.bounds,self.h,self.dirty]
        self.attr=[]
        self.ready=None
        self.prev={}
        anchors=np.empty((n,5,160),'i')
        flakes=np.empty((n,5,160,40,3),'d')
        hues=np.empty(flakes.shape,'f')
        self.counts={}
        self.visible={}
        self.topology={}
        self.last_value={}
        # These local mesh defaults already exist in the editable layer.
        # Resolve them once, avoiding repeated USD composition queries in
        # the main-thread ChangeBlock. No attributes on PhysX parents.
        layer=scene.stage.GetRootLayer()
        def local_setter(attr):
            spec=layer.GetAttributeAtPath(attr.GetPath())
            if spec is None:return attr.Set
            def write(value):
                spec.default=value
            return write
        for i,(layers,relish) in enumerate(scene.food):
            meshes=[layers[0][0],layers[1][0],scene.dressing[i],relish]
            self.paths.append([str(m.GetPath()) for m in meshes])
            # Local material coordinates only. The parent translation is exclusively PhysX.
            self.local_ops.append([local_setter(m.AddTransformOp().GetAttr()) for m in meshes])
            for mesh in meshes:
                self.attr.append((local_setter(mesh.GetPointsAttr()),local_setter(mesh.GetDisplayColorPrimvar().GetAttr()),
                    local_setter(mesh.GetFaceVertexIndicesAttr()),local_setter(mesh.GetFaceVertexCountsAttr()),
                    local_setter(mesh.GetExtentAttr()),mesh.GetVisibilityAttr().Set))
            # Allocate permanent seeds and material anchors once per ingredient.
            row=[]
            for k,mm in [(0,[2.9,2.,1.65]),(1,[4.2,3.9,3.55]),(2,[3.9,2.65,2.4]),(6,[3.8,2.25,.62])]:
                rg=np.random.default_rng(6371+8*i+k)
                ids=rg.choice(L,160,p=s.area[i]/s.area[i].sum())
                col=FOOD[k]*rg.uniform(.74,1.32,(160,1))
                normal=s.normal[i,ids]
                t=np.cross(normal,np.where((abs(normal[:,2])<.9)[:,None],[0,0,1],[0,1,0]))
                t/=np.linalg.norm(t,axis=1,keepdims=True)
                axes=np.stack([t,np.cross(normal,t),normal],1)
                def part(size,col,extra,seed):
                    dim=np.array(size)*.001
                    local,faces,tints=scatter(np.zeros((160,3)),dim,col,seed)
                    local=local.reshape(160,-1,3)
                    local[:,:,2]+=dim[2]*.4+extra
                    row.append((ids,local@axes,tints.reshape(160,-1,3).astype('f')))
                part(mm,col,0.,712+i+100*k)
                if k==2:part([1.3,.67,.48],[.79,.705,.322],.003,901+i)
            for k,(anchor,shape,pigment) in enumerate(row):
                anchors[i,k],flakes[i,k],hues[i,k]=anchor,shape,pigment
        self.relish_faces=scatter(np.zeros((800,3)),[1,1,1],[1,1,1],1)[1].astype('i')
        self.pieces=np.empty((n,5),'i')
        self.changed=np.empty(n,bool)
        self.recolor=np.empty(n,bool)
        self.flakes=np.empty((n,800*40,3),'f')
        self.hues=np.empty_like(self.flakes)
        # Commit scratch pages at construction. The first landed flakes
        # otherwise fault into widely separated actor slices in surface104.
        # Counts stay zero until real deposition. No geometry is published.
        self.flakes.fill(0)
        self.hues.fill(0)
        self.limits=np.empty_like(self.bounds)
        self.arrays.extend((anchors,flakes,hues,self.pieces,self.changed,self.recolor,
                            self.flakes,self.hues,self.limits))
        assert n==32 and all(v.flags.c_contiguous for v in self.arrays)
        self.ptr=(ct.c_void_p*len(self.arrays))(*(a.ctypes.data for a in self.arrays))
        self.args=self.ptr,L,E,F,A
        self.workers=ThreadPoolExecutor(max_workers=3,thread_name_prefix='05C2-surface',initializer=pin,initargs=('surface',))
    def display(self,mesh,show):
        if self.visible.get(mesh)!=show:
            self.edits.append((self.attr[mesh][5],'inherited' if show else 'invisible'))
            self.visible[mesh]=show
        return show
    def vector_edit(self,attr,values):
        # This is the USD array itself, compared at its authored precision.
        # Thermal softening can change pigment at every step while ALL the
        # original vertices, indices, extents and seed positions stay put.
        # Keep the exact prior bytes, never references into native scratch.
        assert values.dtype==np.float32
        data=values.tobytes()
        if self.last_value.get(attr)!=data:
            self.edits.append((attr,points(values)))
            self.last_value[attr]=data
    def assign(self,mesh,v,c,q,bounds,color=True):
        pos,pigment,ids,sizes,extent,_=self.attr[mesh]
        add=self.edits.append
        self.vector_edit(pos,v)
        if color:self.vector_edit(pigment,c)
        old=self.topology.get(mesh)
        if old is None or len(old)!=len(q):
            if len(q) not in self.counts:self.counts[len(q)]=index(np.full(len(q),4,'i'))
            add((sizes,self.counts[len(q)]))
        if old is None or not np.array_equal(old,q):
            add((ids,index(q)))
            self.topology[mesh]=q.copy()
        self.vector_edit(extent,bounds)

    def prepare(self,s,mat):
        # Only completed solver states enter here. Build plain Vt/Gf values
        # without reading or touching the live stage or any sensor buffers.
        if self.ready is not None:raise RuntimeError('unconsumed material state')
        self.edits=[]
        self.prepared_at=time.monotonic()
        # During deformation, rotate the material coordinates in the same
        # C++ pass as displacement. This avoids four local transform edits
        # per turning piece. Undeformed transfers still use local transforms.
        rotated=(s.crush>0) | (s.mode=='fold')
        self.angles[:]=self.identity
        self.angles[rotated]=mat[rotated]
        intact=np.repeat(~s.cut,2)
        ids=np.flatnonzero(intact)
        shift=np.zeros_like(self.offset)
        shift[ids]=.5*(s.p[ids^1]-s.p[ids])+s.offset[ids]
        E=self.edge
        pieces=self.pieces
        pieces[:]=np.rint(s.landed[:,[0,1,2,2,6]]/[.081,.37,.19,.19,.028]).clip(0,160)
        changes=[]
        for i in range(len(self.paths)):
            turn=self.identity if rotated[i] else mat[i]
            local=turn.tobytes(),shift[i].tobytes()
            if local!=self.last_local.get(i):
                transform=Gf.Matrix4d(Gf.Matrix3d(*turn.T.ravel().tolist()),vec(shift[i]))
                for setter in self.local_ops[i]:self.edits.append((setter,transform))
                self.last_local[i]=local
            key=(s.landed[i,3:6].tobytes(),s.soft[i],s.spread[i],self.angles[i].tobytes(),
                 s.crush[i],s.cut[i//2],pieces[i].tobytes())
            prev=self.prev.get(i)
            self.dirty[i]=prev is None or prev[:6]!=key[:6]
            self.changed[i]=prev!=key
            self.recolor[i]=prev is None or prev[-1]!=key[-1]
            if self.changed[i]:changes.append((i,key,prev))
            self.prev[i]=key
        # Only the arithmetic runs in parallel. All USD writes are on the
        # Kit thread, after the entire tick's material quadrature is complete.
        if len(changes)>=8:
            jobs=[self.workers.submit(self.fn,*self.args,i,i+8) for i in (8,16,24)]
            self.fn(*self.args,0,8)
            for job in jobs:job.result()
        elif changes:self.fn(*self.args,0,32)
        for i,key,prev in changes:
            skin,face,cream,relish=range(i*4,i*4+4)
            color=prev is None or prev[:3]!=key[:3] or prev[5]!=key[5]
            a,b,c=self.cnt[i]
            v,col,q=self.v[i],self.tint[i],self.q[i]
            if self.dirty[i]:
                if self.display(skin,bool(a)):self.assign(skin,v[:E],col[:E],q[:a],self.bounds[i],color)
                if self.display(face,bool(b and not intact[i])):self.assign(face,v[E:],col[E:],q[self.skin:self.skin+b],self.bounds[i],color)
                if self.display(cream,bool(c)):self.assign(cream,v,col,q[self.faces:self.faces+c],self.bounds[i],color)
            count=int(pieces[i].sum())
            if self.display(relish,count>0):
                self.assign(relish,self.flakes[i,:40*count],self.hues[i,:40*count],
                            self.relish_faces[:32*count],self.limits[i],self.recolor[i])
        self.ready=s.tick
        self.prepared_until=time.monotonic()

    def update(self,scene,s,mat):
        overlapped=self.ready is not None
        if not overlapped:self.prepare(s,mat)
        if self.ready!=s.tick:raise RuntimeError(('material tick mismatch',self.ready,s.tick))
        for setter,value in self.edits:setter(value)
        self.transaction=dict(tick=s.tick,begin=self.prepared_at,end=self.prepared_until,
                              edits=len(self.edits),overlapped=overlapped)
        self.edits=[]
        self.ready=None
        for i,(dermis,flesh,film,herbs) in enumerate(self.paths):
            scene.temp[dermis]=float(s.skin[i])
            scene.temp[flesh]=float(s.flesh_surface[i])
            scene.temp[film]=scene.temp[herbs]=float(s.coating_T[i])
        rough=.54-.18*np.mean(s.soft)-.14*np.clip(s.wet.mean()*3,0,1)
        if rough!=getattr(self,'rough',None):
            scene.shaders['dermis'][1].GetInput('roughness').Set(float(rough))
            self.rough=rough
