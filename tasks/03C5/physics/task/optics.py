"""Optical meshes only. Preserve independent thermal and contact fields."""
import numpy as np
import ctypes as ct
from kernels import c
from model import R,rot,plates,sat,pi
D=ct.c_void_p
c.sectors.argtypes=[ct.c_int]+[D]*5+[ct.c_double,ct.c_int]+[D]*6
c.sectors.restype=None

def raw_basis(b,phi,rho,theta,rigid):
    # With fixed cut angles the tissue deformation is affine in the local
    # strain. Recompute the coefficients if a sector has turned.
    turn=b.turn
    a=b.ring[:,None,None]+theta
    i=b.index[:,None,None]
    r=(R[b.index]-.0013)[:,None,None]
    spread=1+.026*np.sin(5*a+i+.4*phi)+.013*np.cos(3*a-phi+i)+.052*np.sin(phi)
    radius=.0102+rho*(r*np.cos(phi)*spread-.0102)
    z=.038+.0391*np.sin(phi)-.005*(1-rho)*np.sin(phi)**5+.00065*np.sin(a*3+i)*rho
    loc=np.stack([radius*np.cos(theta)-.023,radius*np.sin(theta),z-.038],-1)
    corner=abs(2*rho-1)**5*abs(theta*16/pi)**2
    rad=np.broadcast_to(rho,phi.shape).astype('d',order='C')
    corner=np.broadcast_to(corner,phi.shape).astype('d',order='C')
    if rigid:
        # Before softening only rigid rotations depend on the current turn.
        return loc,rad,corner
    beta=b.ring*(1-turn)
    raw=np.einsum('nij,nklj->nkli',np.array([rot(u) for u in beta]),loc)
    ph=np.clip(turn,0,1)*pi/2
    co=np.cos(ph)[:,None,None];si=np.sin(ph)[:,None,None]
    x=raw[...,0]*co+raw[...,2]*si
    z=-raw[...,0]*si+raw[...,2]*co
    y=raw[...,1]*co-z*si
    z=raw[...,1]*si+z*co
    # Direct coefficients of model.flesh_shape, independent of solution state.
    j=np.arange(48)[:,None,None]
    strain=1.
    phase=j*2.399963
    wave=np.sin(137*x+phase+.5*np.cos(235*y))
    rough=np.sin(382*x+222*y+phase)*np.cos(556*y-phase)
    thin=sat(abs(x)/.036)
    dx=strain*(-x*(.068+.058*np.sin(phase))+.00185*wave+.0011*rough)
    dy=strain*(.0029*wave+.0013*rough+.0021*np.sin(66*x+phase)*thin)
    dz=strain*(.00132*wave+.00069*rough+.00138*np.cos(98*x-phase)*thin)
    # Pectin breakdown and differential contraction along bundles.
    grain=np.sin(2750*y+phase+1.65*np.sin(x*102+phase)+.45*np.sin(x*370))
    crease=np.sin(1100*y+phase+1.4*np.sin(93*x-phase))
    dz+=strain*(.00023*crease+.00012*grain+.00015*np.sin(930*x+320*y+phase))
    dx+=strain*(.0011*thin*crease-.00065*np.sin(146*y+phase))
    dy+=strain*.00057*np.cos(397*x+phase+241*y)
    dz-=z*(.25+.09*np.cos(phase)+.085*wave)
    base=np.stack((x,y,z,dx,dy,dz),-1)
    return base,rad,corner

def state(b):
    h=b.h
    s=np.zeros((48,32))
    s[:,0]=b.ring+b.index*1.37;s[:,1]=h.soft
    s[:,2]=h.soft*(.63+.37*sat(h.juice/1.4))
    s[:,3]=h.juice+.61*b.syrup.wet
    s[:,4]=np.cos(b.spin);s[:,5]=np.sin(b.spin)
    s[:,6:9]=(1-b.turn[:,None])*np.column_stack([.023*np.cos(b.ring),.023*np.sin(b.ring),np.full(48,.038)])
    s[:,9:18]=np.eye(3).ravel()
    s[:,18:21]=b.flesh.p
    s[:,26]=b.index
    if not s[:,2].any():
        ph=np.clip(b.turn,0,1)*pi/2
        s[:,27:29]=np.array([rot(u)[0:2,0] for u in b.ring*(1-b.turn)])
        s[:,29]=np.cos(ph);s[:,30]=np.sin(ph);s[:,31]=1
    if b.service is not None:
        if b.pitch.any():
            s[:,9:18]=np.array([rot(a,t)@rot(-a) for a,t in zip(b.service.axis[:48],b.pitch)]).reshape(48,9)
        ids=np.flatnonzero(b.served)
        if len(ids):
            s[ids,21]=1
            s[ids,22]=h.soft[ids]*sat(h.juice[ids]/1.68)
            s[ids,23]=sat(b.service.damage[ids]/.002)
            s[ids,24:26]=plates[[int(b.flesh.owner[i][-1]) for i in ids],:2]
    return s

def optical_sector(surface,b,phi,rho,theta,shade,g,upper):
    m=phi.size
    cache=surface._basis
    key=surface._part
    surface._part+=1
    rigid=bool(surface._state[0,31])
    version=(b.ring.tobytes(),None if rigid else b.turn.tobytes(),b.index.tobytes())
    if key not in cache or cache[key][0]!=version:
        cache[key]=(version,raw_basis(b,phi,rho,theta,rigid))
    base,rad,corner=cache[key][1]
    previous=surface._pattern.get(key)
    if previous is None or previous[0]!=g.bit_generator.state:
        start=g.bit_generator.state
        noise=g.normal(0,.043,(48,*phi.shape))
        surface._pattern[key]=(start,noise,g.bit_generator.state)
    else:
        _,noise,g.bit_generator.state=previous
    # Cache only the local double-precision workspace. A change to the
    # frame, strain, phase, RNG or local basis invalidates the pigment
    # coefficients. A changed pose, load or film still updates all outputs.
    entry=surface._tissue_work.get(key)
    state=surface._state
    if entry is None or entry[0] is not base or entry[1] is not noise:
        out=[np.empty((*noise.shape,3)) if i<2 or upper else np.empty(0) for i in range(4)]
        pattern=np.empty((*noise.shape,4))
        mode=np.full(48,2,'u1')
    else:
        _,_,prev,out,pattern=entry
        change=prev.view('u8')!=state.view('u8')
        mode=change.any(1).astype('u1')
        mode[change[:,0]|change[:,2]|change[:,26:].any(1)]=2
    surface._tissue_work[key]=base,noise,state,out,pattern
    ins=(base,surface._state,noise,rad,corner)
    assert base.shape==(*noise.shape,3 if rigid else 6) and all(q.dtype==np.float64 and q.flags.c_contiguous for q in ins)
    c.sectors(m,*(q.ctypes.data for q in ins),shade,int(upper),*(q.ctypes.data for q in (*out,mode,pattern)))
    return out

from functools import lru_cache
c.relief.argtypes=[ct.c_int]*2+[D]*10
c.relief.restype=None
c.particles.argtypes=[ct.c_int]*3+[D]*14
c.particles.restype=None

def random_shape(verts,faces,n,yaw,g):
    m=len(verts)
    out=np.empty((n,m,3)),np.empty((n,m)),np.empty((n,m,3))
    draw=(verts,yaw,g.uniform(-1,1,(n,m,3)),g.uniform(-np.pi,np.pi,(4,n,1)),
          g.uniform(-1.,1.,(n,m)),g.uniform(.69,1.15,(n,1)),g.uniform(-1.2,1.2,(n,1)))
    c.relief(n,m,*(v.ctypes.data for v in (*draw,*out)))
    return (*out,None,None)

@lru_cache(maxsize=16)
def pores(n,m,tri_bytes,hole_bytes):
    idx=np.frombuffer(tri_bytes,'i').reshape(n,-1,3)
    hole=np.frombuffer(hole_bytes,'?').reshape(n,-1)
    q,f=np.nonzero(hole)
    tri=idx[q,f]
    inner=np.arange(tri.size,dtype='i').reshape(-1,3)+n*m
    walls=[]
    for j in range(3):
        k=(j+1)%3
        walls.extend([np.stack((tri[:,j],tri[:,k],inner[:,k]),1),
                      np.stack((tri[:,j],inner[:,k],inner[:,j]),1)])
    return np.vstack([idx[~hole],inner,*walls]),tri,q.astype('i')

def queue(surface,tag,p,r,col,temp,verts,faces,yaw):
    from finish import local_shape
    n,m=len(p),len(verts)
    # The topology and chamfered wall indices depend on the local
    # fracture pattern, not the position, temperature, or live radius.
    packet=(tag,n,verts.shape,faces.shape,yaw.tobytes())
    cache=surface._relief
    if packet not in cache:
        local,shade,coat,idx,hole=local_shape(tag,n,verts.tobytes(),faces.tobytes(),packet[-1])
        if hole is None:
            tri=q=np.empty(0,dtype='i')
        else:
            faces,tri,q=pores(n,m,idx.tobytes(),hole.tobytes())
        cache[packet]=local,shade,coat,tri,q,faces
    local,shade,coat,tri,q,faces=cache[packet]
    buff=(np.ascontiguousarray(p,'d'),np.ascontiguousarray(r,'d'),np.ascontiguousarray(col,'d'),
          local,shade,coat,tri,q,np.ascontiguousarray(temp,'i'))
    assert all(v.flags.c_contiguous for v in buff)
    assert p.shape==r.shape==col.shape==(n,3) and len(temp)==n
    surface._particles[tag].append((n,m,len(q),buff,faces))

def assemble(surface,origin,need_contact):
    # Keep the satellite groups in local material coordinates. Only the
    # surviving vertices are expanded by the view pass in layout.cpp.
    surface.coating={}
    for key,parts in surface._particles.items():
        if key in ('grist','fines'):
            surface.coating[key]=parts
            continue
        (n,m,nh,buff,f),=parts
        count=n*m+3*nh
        v=np.empty((count,3),'f');color=np.empty_like(v);t=np.empty(count,'i')
        if need_contact:
            raw=np.empty((count,3),'d')
            surface.data[key].append((raw,))
        c.particles(n,m,nh,*(q.ctypes.data for q in buff),origin.ctypes.data,
                    v.ctypes.data,color.ctypes.data,t.ctypes.data,
                    raw.ctypes.data if need_contact else None)
        yield key,(v,f,color,t)
    surface._particles.clear()

class Coat(ct.Structure):
    _fields_=[('p',D),('r',D),('local',D),('n',ct.c_int),('m',ct.c_int)]
c.coat_support.argtypes=[D,D,ct.c_int,ct.POINTER(Coat)]
c.coat_support.restype=None
def deposit_coating(z,coating):
    packets=[Coat(buf[0].ctypes.data,buf[1].ctypes.data,buf[3].ctypes.data,n,m)
             for parts in coating.values() for n,m,_,buf,_ in parts]
    c.coat_support(z.ctypes.data,plates.ctypes.data,len(packets),(Coat*len(packets))(*packets))

c.skin_pack.argtypes=[ct.c_int]+[D]*5
c.skin_pack.restype=None

@lru_cache(maxsize=32)
def sector_faces(n,m,reverse):
    from surface import grid
    faces=grid(n,m,False)[None]+(np.arange(48,dtype='i')*(n*m))[:,None,None]
    return faces[...,::-1].copy() if reverse else faces

@lru_cache(maxsize=64)
def selected_faces(n,m,reverse,mask):
    return sector_faces(n,m,reverse)[np.frombuffer(mask,dtype=bool)]

@lru_cache(maxsize=16)
def parent_cells(count):
    return np.repeat(np.arange(48,dtype='i'),count)

def pack_tissue(groups,origin,previous):
    count=sum(len(x[0]) for x in groups)
    v=np.empty((count,3),'f');col=np.empty_like(v)
    ia=0
    for p,_,pigment,_ in groups:
        if not all(q.flags.c_contiguous and q.dtype==np.float64 for q in (p,pigment)):
            raise ValueError('expected double precision tissue')
        c.skin_pack(len(p),p.ctypes.data,pigment.ctypes.data,origin.ctypes.data,
                    v[ia:].ctypes.data,col[ia:].ctypes.data)
        ia+=len(p)
    if previous is not None and len(previous[0])==len(groups) and all(
        p.shape==old[0].shape and f.shape==old[1].shape and
        (np.shares_memory(f,old[1]) or np.array_equal(f,old[1]))
        for (p,f,_,_),old in zip(groups,previous[0])):
        faces=previous[1][1]
    else:
        faces=np.empty((sum(len(g[1]) for g in groups),3),'i')
        v0=f0=0
        for p,f,_,_ in groups:
            np.add(f,v0,out=faces[f0:f0+len(f)],casting='unsafe')
            v0+=len(p);f0+=len(f)
    return v,faces,col,np.concatenate([g[3] for g in groups]).astype('i',copy=False)

c.bundles.argtypes=[ct.c_int]*3+[D]*8
c.bundles.restype=None

@lru_cache(maxsize=48)
def bundle_topology(n):
    from surface import grid
    return grid(8,3,False)[None,:,::-1]+np.arange(n,dtype='i')[:,None,None]*24

@lru_cache(maxsize=1)
def bundle_stations():
    import math
    return np.array([(z,math.sin(pi*z),.048*math.sin(5*z)) for z in np.linspace(0.,1.,8)])

def bundles(glass,glaze,axis,soft,samples):
    q=samples[0]
    n=len(q)
    x=np.empty((n*24,3))
    col=np.empty_like(x)
    args=(glass,glaze,np.ascontiguousarray(axis),soft,np.column_stack(samples),bundle_stations(),x,col)
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in args)
    c.bundles(n,glass.shape[1],glass.shape[2],*(a.ctypes.data for a in args))
    return x,bundle_topology(n),col,np.repeat(q.astype('i'),24)
