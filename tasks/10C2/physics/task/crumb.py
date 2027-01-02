"""Surface meshes for paired crumb, risen shell and adhered spreads."""
from .mechanics import *
from .pastry import anatomy,limit,surface,field
from .film_surface import layers,x as X,y as Y
from functools import lru_cache

@lru_cache(16)
def cells(n):
    k=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    return np.vstack([np.stack((k,k+1,k+n),1),np.stack((k+1,k+n+1,k+n),1)]).astype('i')

def tint(c,k):
    return np.array(c)*np.asarray(k)[...,None]

def mix(c,u,k):
    t=np.clip(np.asarray(k),0,1)[...,None]
    return np.asarray(c)*(1-t)+np.asarray(u)*t

def xyz(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1)

@lru_cache(16)
def specks(i):
    return field(438+i,X,Y,3.21),field(510+i,X,Y,1.1)

def dress(mesh,f):
    from .kernels import compact
    a=f.body
    tri=cells(len(X))
    coarse,small=specks(f.index)
    for j,floor,temp,wet,melt in layers(f):
        for group in ((1,2) if j else (0,)):
            idx,faces=compact(group,tri,wet,melt)
            if not len(idx):continue
            pts=np.empty((len(idx),3),'f')
            col=np.empty_like(pts)
            t=np.empty(len(idx),'f')
            lib.coating(j,len(idx),*(a.ctypes.data for a in
                (idx,coarse,small,f.body.p,floor,melt,temp,pts,col,t)))
            key=('melt_' if group==2 else '')+f.body.key+('cream' if j else 'jam')
            mesh.data[key]=(pts,faces,col,t,'clotted' if group==1 else 'wet')

from .pastry import noise
from .kernels import lib

def coords(*args):
    v=xyz(*args[:3])
    data=np.zeros((*v.shape[:2],13))
    for j,value in enumerate(args):data[...,j]=value
    return data

def flakes(i,upper,a,wall):
    gen=np.random.default_rng(1721+i*2+upper)
    vertex=[]; triangles=[]; offset=0
    for _ in range(68):
        start=gen.integers(0,wall.shape[1])
        row=gen.integers(3,len(wall)-5)
        span=gen.integers(8,30)
        idx=(start+np.arange(span))%wall.shape[1]
        peak=gen.uniform(.53,2.35)
        edge=peak*np.sin(np.linspace(0,pi,span))**.52*(1+.18*gen.normal(size=span))
        lean=gen.uniform(-.42,.86)
        spec=np.repeat(wall[row,idx][None,:,:],5,axis=0)
        spec[:,:,6]=np.array([.64,.91,1.05,1.,.83])[:,None]
        spec[[0,4],:,9:11]=-np.array([.44,.43])[:,None,None]*spec[[0,4],:,:2]
        spec[1:4,:,11]=np.array([.72,1.,.47])[:,None]*edge
        spec[1:4,:,4]+=np.array([lean-.12,lean,lean+.39])[:,None]*edge
        spec[4,:,12]=.41
        k=np.arange(span*4).reshape(4,span)[:,:-1].ravel()+offset
        tri=np.vstack((np.stack((k,k+1,k+span),1),np.stack((k+1,k+1+span,k+span),1)))
        vertex.append(spec.reshape(-1,13))
        triangles.append(tri)
        offset+=span*5
    return np.concatenate(vertex),np.concatenate(triangles).astype('i')

@lru_cache(8)
def templates(i):
    from .geometry import faces
    a=anatomy(i)
    parts=[]
    disc=cells(len(a.x))
    rev=np.ascontiguousarray(disc[:,::-1])
    for upper in (False,True):
        u,h,radius,chips,tone,crack=a.shells[upper]
        torn=a.fracture+(.8 if upper else -1)*a.void
        z=chips+torn.ravel()[a.rim]*(1-u if upper else u)
        if upper:z+=u*a.crown.ravel()[a.rim]
        wall=coords(np.cos(a.a),np.sin(a.a),radius,h,z,tone,1,h**5,(1-h)**5)
        parts.append((upper,0,'upper' if upper else 'lower',wall.reshape(-1,13),faces(*wall.shape[:2])))
        if upper:
            cap=coords(a.x,a.y,a.w*a.Rt,1,a.crown,a.brown,a.splits)
            parts.append((True,2,'glaze',cap.reshape(-1,13),disc))
        else:
            sole=coords(a.x,a.y,a.w*radius[0].mean()).reshape(-1,13)
            sole[a.rim]=wall[0]
            parts.append((False,1,'sole',sole,rev))
        tear=coords(a.x,a.y,a.w*a.R,.49,torn,-.36*np.clip(a.void,0,1.86)+.042*a.fracture,a.w**3)
        parts.append((upper,3,'lidtear' if upper else 'crumb',tear.reshape(-1,13),rev if upper else disc))
        parts.append((upper,0,'topflakes' if upper else 'flakes',*flakes(i,upper,a,wall)))
    return parts

class ServiceMesh:
    """Persistent material coordinates only. Allocate new observation buffers every time."""
    def __init__(self,p):
        from .film_surface import W,total,refine
        self.W,self.tri=W,cells(len(X))
        self.template=templates(p.index)
        self.noise=noise(243+p.index)
        self.parts=np.array([(upper,part,len(src),src.ctypes.data)
            for upper,part,_,src,_ in self.template],dtype=np.intp)
        self.count=sum(len(src) for _,_,_,src,_ in self.template)
        assert [len(src) for _,part,_,src,_ in self.template if part==3]==[97*97,97*97]
        assert all(src.dtype==np.float64 and src.flags.c_contiguous for _,_,_,src,_ in self.template)
        self.prior=np.zeros((len(self.template),2),dtype=np.intp)
        self.err=np.empty_like(self.prior,dtype='f')
        self.sizes=np.empty((2,3,2),'i')
        a=anatomy(p.index)
        warp=a.w*a.R
        self.fields=[]
        for q in (p,p.top):
            f=q.dress
            smooth=np.divide(refine(f.z),total,out=np.zeros_like(X),where=total>0)
            self.fields.append((warp,smooth,f.g,f.energy,*specks(f.index)))
        assert all(v.dtype==np.float64 and v.flags.c_contiguous for row in self.fields for v in row)
        self.layers=np.array([[v.ctypes.data for v in row] for row in self.fields],dtype=np.intp)
        self.inputs=[a.ctypes.data for a in (self.parts,self.prior)]
        self.film=[a.ctypes.data for a in (self.W,self.tri,self.layers,self.sizes)]

    def build(self,mesh,p,low,high):
        specs=np.array((low,high),dtype=np.float64)
        assert specs.shape==(2,16)
        xyz=np.empty((self.count,3),'f')
        rgb=np.empty_like(xyz)
        temp=np.empty(self.count,'f')
        pts=np.empty((6*X.size,3),'f')
        idx=np.empty((6*len(self.tri),3),'i')
        col=np.empty_like(pts)
        heat=np.empty(len(pts),'f')
        lib.service_piece(len(self.parts),*self.inputs,specs.ctypes.data,self.noise.ctypes.data,
            xyz.ctypes.data,rgb.ctypes.data,temp.ctypes.data,self.err.ctypes.data,
            limit(p),*self.film,pts.ctypes.data,idx.ctypes.data,col.ctypes.data,heat.ctypes.data)
        p.shell_error=[0.,0.]
        start=0
        for i,((_,part,suffix,src,indices),(dp,dc)) in enumerate(zip(self.template,self.err.tolist())):
            stop=start+len(src)
            # Identical filter against the last published value as in 107.
            if dp<=.0015 and dc<=.00002:
                pos,colour=p.settled_shell[suffix]
                p.shell_error=[max(p.shell_error[0],float(dp)),max(p.shell_error[1],float(dc))]
            else:
                pos,colour=xyz[start:stop],rgb[start:stop]
                p.settled_shell[suffix]=pos,colour
                self.prior[i]=pos.ctypes.data,colour.ctypes.data
            mat='glaze' if part==2 and p.glaze else 'dry'
            mesh.data[p.key+suffix]=pos,indices,colour,temp[start:stop],mat
            start=stop
        v=i=0
        for q,groups in zip((p,p.top),self.sizes.tolist()):
            for group,(n,m) in enumerate(groups):
                if not n:continue
                key=('melt_' if group==2 else '')+q.key+('cream' if group else 'jam')
                mesh.data[key]=(pts[v:v+n],idx[i:i+m],col[v:v+n],heat[v:v+n],
                                'clotted' if group==1 else 'wet')
                i+=m
                v+=n

def scone(mesh,p):
    vals=[p.rise,p.r,p.h,p.set,p.golden,clamp(p.glaze/1.65),*p.temp]
    low=V(*vals,*p.p,1,0,0)
    if p.top:
        co=cos(p.top.a)
        high=V(*vals,*p.top.p,co,sin(p.top.a),p.h*.49+(1-co)*.5*(limit(p)-p.h*.49))
    else:
        high=low.copy()
        high[12]+=4*p.fracture**3
    if hasattr(p,'settled_shell'):
        assert p.support==p.top.support=='dish' and not p.held and not p.top.held
        if not hasattr(p,'service_mesh'):p.service_mesh=ServiceMesh(p)
        p.service_mesh.build(mesh,p,low,high)
        return
    tex=noise(243+p.index)
    for upper,part,suffix,source,indices in templates(p.index):
        if part==3 and not (p.top or p.fracture>0):continue
        if suffix.endswith('flakes') and p.rise<=.25:continue
        n=len(source)
        temp=np.empty(n,'f')
        spec=high if upper else low
        xyz=np.empty((n,3),'f')
        col=np.empty_like(xyz)
        lib.shell(part,n,source.ctypes.data,spec.ctypes.data,
                  tex.ctypes.data,xyz.ctypes.data,col.ctypes.data,temp.ctypes.data)
        mat='glaze' if part==2 and p.glaze else 'dry'
        mesh.data[p.key+suffix]=xyz,indices,col,temp,mat
    if p.top:
        for q in (p,p.top):
            if hasattr(q,'dress'):dress(mesh,q.dress)
