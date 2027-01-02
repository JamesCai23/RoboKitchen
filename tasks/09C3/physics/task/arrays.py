"""Batched evaluation of the seeded 101 material charts, in original face order."""
from .surfaces import *

@lru_cache(None)
def layout(shape, cap, codes):
    m,n=shape
    f=faces(m,n,cap)
    offsets=(m*n*np.arange(len(codes),dtype='i'))[:,None,None]
    return (f[None]+offsets).reshape(-1,3), np.repeat(np.array(codes,'i'),len(f))

def bundle(b,mat,ids,v,c,t,cap=True):
    f,codes=layout(v.shape[1:3],cap,tuple(ids))
    b.groups[mat].append(Surface(v.reshape(-1,3),f,np.broadcast_to(c,v.shape).reshape(-1,3),
        np.broadcast_to(np.asarray(t).reshape(len(ids),-1,1),v.shape[:-1]).ravel(),codes))

@lru_cache(None)
def noodle_chart(ids):
    from .projection import kernels
    fn=kernels().nest_pose
    fn.argtypes=[ct.c_int]+3*[ct.c_void_p]
    fn.restype=None
    materials=[nest(i) for i in ids]
    curves=np.ascontiguousarray([x for x,c in materials])
    rgb=np.broadcast_to(np.array([c for x,c in materials]),curves.shape).reshape(-1,3).clip(0,1).astype('f')
    f,codes=layout(curves.shape[2:4],True,tuple(np.repeat(10*(np.array(ids)+1),curves.shape[1])))
    assert len(ids)==2 and np.array_equal(f[len(f)//2:]-len(rgb)//2,f[:len(f)//2])
    return fn,curves.reshape(len(ids),-1,3),rgb,f,codes

def noodles(s,ids):
    fn,curves,c,f,codes=noodle_chart(tuple(ids))
    p=np.empty((len(ids),curves.shape[1],3),'f')
    t=np.empty(p.shape[:2],'f')
    for k,i in enumerate(ids):
        x,y,a=s.A[i,:3]
        frame=np.array([cos(a),sin(a),x,y,s.nodes[i,:,2].mean()])
        fn(len(p[k]),curves[k].ctypes.data,frame.ctypes.data,p[k].ctypes.data)
        t[k].fill(s.T[i].mean())
    return {'noodle':Surface(p.reshape(-1,3),f,c,t.ravel(),codes)}

def rotate(q):
    z=np.zeros_like(q);d=z+1
    return np.stack((np.cos(q),-np.sin(q),z,np.sin(q),np.cos(q),z,z,z,d),1).reshape(-1,3,3)
def transform(p,R,base):
    return (p.reshape(len(p),-1,3)@R.transpose(0,2,1)).reshape(p.shape)+base[:,None,None,:]

def rings(s,b,kind,ids):
    if not len(ids):return
    a=s.A[ids];r=a[:,7]*a[:,12];h=a[:,8];roll=s.roll[ids]
    R=rotate(a[:,2])@np.array([tilt(v*pi/2) for v in roll])
    base=np.column_stack((a[:,:2],np.where(s.free[ids],s.nodes[ids,:,2].mean(1)+(r-h)*np.sin(roll*pi/2),BOARD[2]+r)))
    tc=s.T[ids].mean(1)
    if kind==GREEN and s.free[ids].all():
        # The slit opens as the same blade is lifted and rolled.
        i=ids[:,None];op=1-roll[:,None];u=np.linspace(0,1,38)
        ang=(2*pi-op*(.45+3.42*(.5+.5*np.sin(i*7.2))))*u
        radius=r[:,None]*(1+.09*np.sin(3*ang+i)+op*(.33*u+.19*np.cos(ang+i)+.27*np.sin(i)))
        width=r[:,None]*(.108+.032*np.sin(2*ang+i))
        thin=h[:,None]*(1-op*(.22+.105*np.sin(i)))
        X,Z=np.array([[-.86,-1],[.86,-1],[1,-.83],[1,.83],[.86,1],[-.86,1],[-1,.83],[-1,-.83]]).T
        dz=op*(h[:,None]-thin)*np.sin(ang*(1.19+.15*np.cos(i))+i)
        rad=radius[:,:,None]+width[:,:,None]*X
        xyz=grid(rad*np.cos(ang[:,:,None]),rad*np.sin(ang[:,:,None]),dz[:,:,None]+thin[:,:,None]*Z)
        outer=grid(.028+.029*(ids%4),.26+.065*(ids%5),.012+.012*(ids%3))
        tint=mix(outer[:,None,:],[.296,.537,.061],[.62,.54,.025,.015,.71,.9,.42,.36])
        col=tint[:,None,:,:]*(.97+.095*np.sin(ang*3+i))[:,:,None,None]
        xyz[:,:,:,0]*=(1+op*.29*np.cos(1.51*i))[:,:,None]
        xyz[:,:,:,1]*=(1-op*.26*np.cos(1.51*i))[:,:,None]
        xyz[:,:,:,0]+=.0013*op[:,:,None]*Z*np.sin(1.6*ang+i)[:,:,None]
        xyz[:,:,:,1]+=.0014*op[:,:,None]*Z*np.cos(1.6*ang+i)[:,:,None]
        bundle(b,'leaf',10*(ids+1),transform(xyz,R,base),col,tc)
        return
    if kind==GREEN and s.free[ids].any():
        edibles(s,b,ids)
        return
    f={WHITE:.52,GREEN:.836,HOT:.733}[kind]
    rp=r[:,None,None]*np.array([f,.94,1,1,.955,f,f*.93,f*.92,f])[:,None]
    z=h[:,None,None]*np.array([-.94,-1,-.91,.83,1,.96,.84,-.87,-.94])[:,None]
    t=circle(26)
    pts=grid(rp*np.cos(t),rp*np.sin(t),z)
    pts[:,:,:,:2]*=(1+.052*np.sin(3*t+ids[:,None]*.8)+.031*np.cos(5*t+ids[:,None]))[:,None,:,None]
    pts[:,:,:,2]+=.11*(1-roll)[:,None,None]*pts[:,:,:,1]
    if kind==HOT:outer=[.69,.013,.004];inner=[1.,.19,.038]
    elif kind==WHITE:outer=[.64,.78,.29];inner=[.86,.89,.60]
    else:outer=grid(.027+.033*(ids%4),.24+.064*(ids%5),.012);inner=[.34,.62,.083]
    col=np.empty((len(ids),9,1,3));col[:]=inner
    col[:,2:4]=np.asarray(outer).reshape(-1,1,1,3)
    if kind==WHITE:col=mix(col,[.417,.158,.036],np.minimum(.86,s.glaze[ids].sum(1)/(.14*s.m0[ids]))[:,None,None])
    col*=1-.19*s.soft[ids].mean(1)[:,None,None,None]
    bundle(b,'skin',10*(ids+1),transform(pts,R,base),col,tc,False)
    if kind==HOT:
        ix=ids%3!=0
        seed=ball([0,0,0],[.00145,.0019,.00087],10)[None]+grid(r[ix]*f*.83,0,0)[:,None,None,:]
        bundle(b,'flesh',10*(ids[ix]+1)+1,transform(seed,R[ix],base[ix]),[.94,.72,.31],tc[ix])

@lru_cache(None)
def indices(n):
    u=np.linspace(-1,1,31)
    domain=np.linspace(-1,1,n)
    j=np.searchsorted(domain,u,side='right').clip(1,n-1)
    return j,u-domain[j-1],domain[j]-domain[j-1]

def interp(values):
    j,offset,span=indices(values.shape[1])
    lo=values[:,j-1]
    return lo+((values[:,j]-lo)/span)*offset

def strips(s,b,kind,ids):
    a=s.A[ids];nodes=s.nodes[ids];i=ids[:,None,None]
    sc=a[:,None,None,12];r=a[:,None,None,7];h=a[:,None,None,8]
    u=np.linspace(-1,1,31);P=circle(14)[None,None,:];t=u[None,:,None]
    x,y,z=[interp(nodes[:,:,k])[:,:,None] for k in range(3)]
    def sp(x,e):return np.sign(x)*abs(x)**e
    if kind==PEP:
        Y=.98*r*sc*sp(np.cos(P),.6)*(1+.06*np.sin(5*t+i))
        H=h*sp(np.sin(P),.6)*(.965+.031*np.sin(t*12))
        c=mix([.63,.019,.003],[.93,.133,.011],.48+.46*np.sin(P)+.04*np.sin(t*8+i))
        c*=1-.2*s.soft[ids].mean(1)[:,None,None,None]
        wet=np.clip(s.glaze[ids].sum(1)/(.2*s.m0[ids]),0,1)[:,None,None]
        c=mix(c,[.39,.044,.002],wet*(.46+.31*np.cos(12*t+i+P)))
        Y*=1+.08*wet*np.sin(t*21+P+i)
        mat='skin'
    else:
        Y=r*.91*sp(np.cos(P),.43)*(1+.04*np.sin(t*15+i))
        H=h*.95*sp(np.sin(P),.43)
        c=mix([.77,.51,.107],[.4,.123,.024],np.minimum(.84,s.glaze[ids].sum(1)/(.12*s.m0[ids])))[:,None,None,:]
        mat='flesh'
    d=unit(np.gradient(grid(x*sc,y*sc)[:,:,0,:],axis=1))
    pts=grid(x*sc-d[:,:,1,None]*Y,y*sc+d[:,:,0,None]*Y,z+H)
    if kind==PEP and s.roll[ids].any():
        roll=s.roll[ids,None,None]*pi/2
        Z=np.where(s.free[ids,None,None],z,BOARD[2]+h)
        tilted=grid(x*sc,(y*sc+Y)*np.cos(roll)-H*np.sin(roll),
                   Z+((y*sc+Y)*np.sin(roll)+H*np.cos(roll)+np.sin(roll)*(.0433-h)))
        pts=np.where(roll[:,:,:,None]!=0,tilted,pts)
    p=transform(pts,rotate(a[:,2]),grid(a[:,0],a[:,1],0))
    bundle(b,mat,10*(ids+1),p,c,interp(s.T[ids]))

def veg(s):
    b=Batch()
    for kind in (PEP,HOT,WHITE,GREEN,GAR,GING):
        ids=np.flatnonzero(s.kind==kind)
        if kind in (PEP,GING):strips(s,b,kind,ids)
        elif kind==GAR:edibles(s,b,ids)
        elif kind==GREEN and not s.free[ids].all():
            # White and green sections share one skin mesh in parent order.
            if s.free[ids].any():
                b.groups['skin'].pop()
                edibles(s,b,np.flatnonzero((s.kind==GREEN)|(s.kind==WHITE)))
            else:
                rings(s,b,kind,ids)
                skin=b.groups['skin']
                white,green=skin[-2:]
                order=np.argsort(np.r_[np.flatnonzero(s.kind==WHITE),ids])
                def interleave(k):
                    count=len(order)
                    return np.concatenate((white[k],green[k])).reshape(count,-1,*white[k].shape[1:])[order].reshape(-1,*white[k].shape[1:])
                f,codes=layout((9,26),False,tuple(10*(np.flatnonzero((s.kind==GREEN)|(s.kind==WHITE))+1)))
                skin[-2:]=[Surface(interleave(0),f,interleave(2),interleave(3),codes)]
        else:rings(s,b,kind,ids)
    return b.merge()
