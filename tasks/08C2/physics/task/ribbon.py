"""Wet coating on the triangulated blondie, expressed in the same material UV.
A normalized contact kernel gives each packet (including a lone drop) a finite
volume. Overlapping packets coalesce. Split only where the knife opens a seam.
"""
import numpy as np
from functools import lru_cache
from scipy.ndimage import uniform_filter,maximum_filter,gaussian_filter

SUB=3
N=64*SUB
L=N+1
SHAPE=(3*N+1,4*N+1)
RHO=1.26e6  # g/m^3

@lru_cache(1)
def basis():
    # Linear shape functions of the two triangles of each pastry quad.
    v,u=np.indices((N+1,N+1))/SUB
    j,i=np.minimum(v.astype(int),63),np.minimum(u.astype(int),63)
    x,y=u-i,v-j
    other=(x+y)>1
    a=np.where(other,i+1,i)
    b=np.where(other,j+1,j)
    weights=np.stack((np.abs(1-x-y),np.where(other,1-y,x),np.where(other,1-x,y)),axis=2)
    ids=np.stack((b*65+a,j*65+i+1,(j+1)*65+i),axis=2)
    return weights,ids

def interpolate(p):
    w,idx=basis()
    return np.einsum('ijk,ijkl->ijl',w,p.reshape(-1,3)[idx])

import ctypes as ct
from pathlib import Path
@lru_cache(1)
def lib():
    obj=ct.CDLL(str(Path(__file__).with_name('register.so')))
    obj.deposit.argtypes=[ct.c_int,ct.c_void_p,ct.c_double]+[ct.c_void_p]*3
    obj.contact.argtypes=[ct.c_void_p]*5
    obj.contact.restype=None
    obj.compress.argtypes=[ct.c_void_p]*9
    return obj

def ptr(*a):
    assert all(x.flags.c_contiguous for x in a)
    return [x.ctypes.data for x in a]

def footprint(s):
    h,t=np.zeros((2,*SHAPE))
    amounts=np.zeros(12)
    q=np.ascontiguousarray(s.white[np.argsort(s.white[:,4])],dtype='d')
    status=lib().deposit(len(q),q.ctypes.data,s.shrink,*ptr(h,t,amounts))
    if status:raise ValueError(('coating conservation/domain',status))
    return h,t,amounts

def reference_footprint(s):
    q=s.white[np.argsort(s.white[:,4])]
    # Integrate each section of the falling thread up to the midpoints
    # of its physical neighbours. Never bridge a refill or missing packet.
    links=(np.diff(q[:,4])==1)&(np.diff(q[:,5])==0)
    dxy=np.diff(q[:,:2],axis=0)*links[:,None]
    left,right=np.zeros_like(q[:,:2]),np.zeros_like(q[:,:2])
    left[1:]=-.5*dxy
    right[:-1]=.5*dxy
    dx,dy=.296*s.shrink/(4*N),.196*s.shrink/(3*N)
    # Local section area = deposited volume / arc length. Integrating a
    # compact disk along the line gives a rounded bead with a finite contact
    # angle. The aspect ratio is an estimate for viscous white chocolate.
    ds=np.linalg.norm(left,axis=1)+np.linalg.norm(right,axis=1)
    section=q[:,2]/(RHO*np.maximum(.00036,ds))
    radius=np.clip(.461*np.sqrt(section),.00044,.00285)
    # Quadrature on both halves, with no bridge across an empty spoon.
    offsets=np.stack((.75*left,.25*left,.25*right,.75*right),axis=1)
    points=(q[:,None,:2]+offsets).reshape(-1,2)
    x,y=points[:,0]/dx+2*N,points[:,1]/dy+1.5*N
    if x.min()<0 or y.min()<0 or x.max()>=4*N or y.max()>=3*N:
        raise RuntimeError(('icing outside crust',x.min(),x.max(),y.min(),y.max()))
    r=np.repeat(radius,4)
    g=np.repeat(q[:,2]*.25,4)
    temp=np.repeat(q[:,3],4)
    m,e=np.zeros((2,*SHAPE))
    # Normalize each packet over its actual contact cells. Outside this
    # support neither mass nor geometry exists, even for a single droplet.
    for cells in (5,7,9):
        use=np.where((r<=cells*min(dx,dy)) & (r>0))[0]
        if not len(use):continue
        axis=np.arange(-cells,cells+1)
        for start in range(0,len(use),1024):
            b=use[start:start+1024]
            i=np.rint(x[b]).astype(int)[:,None]+axis
            j=np.rint(y[b]).astype(int)[:,None]+axis
            rr=((x[b,None]-i)*dx)**2
            rr=rr[:,None,:]+(((y[b,None]-j)*dy)**2)[:,:,None]
            w=np.maximum(0.,1.-rr/r[b,None,None]**2)**.48
            w*=((i>=0)&(i<SHAPE[1]))[:,None,:]&((j>=0)&(j<SHAPE[0]))[:,:,None]
            w*= (g[b]/w.sum(axis=(1,2)))[:,None,None]
            k,v,u=np.nonzero(w)
            ij=(j[k,v],i[k,u])
            dm=w[k,v,u]
            np.add.at(m,ij,dm)
            np.add.at(e,ij,dm*temp[b[k]])
        r[use]=0.
    # Only local crossover pools above the pinned cap can spread. Limit the
    # reach of each pressure relaxation and transport sensible heat with it.
    # Neighbour flux is proportional to excess over the pinning height.
    # A contact line only advances when the edge cell itself exceeds it.
    # Approximate two capillary lengths for the warm emulsion. Keep a
    # rounded meniscus and redistribute the excess from overlapping turns.
    pin=.00410*RHO*dx*dy
    for _ in range(92):
        y,x=np.nonzero(m > 1.001*pin)
        if not len(x):break
        src=m[y,x]
        flux=(src-pin)*.23
        heat=flux*e[y,x]/src
        m[y,x]-=4*flux
        e[y,x]-=4*heat
        for a,b in ((1,0),(-1,0),(0,1),(0,-1)):
            dest=(np.clip(y+a,0,3*N),np.clip(x+b,0,4*N))
            np.add.at(m,dest,flux)
            np.add.at(e,dest,heat)
    assert abs(m.sum()-q[:,2].sum()) < 1.e-7
    assert abs(e.sum()-q[:,2]@q[:,3]) < 1.e-6
    t=np.divide(e,m,out=np.zeros_like(m),where=m>0)
    # Lumped vertex area on the shared grid, with half-cells at the rim.
    areas=np.ones_like(m)*(dx*dy)
    areas[[0,-1]]*=.5
    areas[:,[0,-1]]*=.5
    z=m/(areas*RHO)
    vol=(z[1:,1:]+z[:-1,:-1]+2*(z[1:,:-1]+z[:-1,1:]))*(dx*dy*RHO/6)
    portions=vol.reshape(3,N,4,N).sum(axis=(1,3)).ravel()
    scale=q[:,2].sum()/portions.sum()
    return z*scale,t,portions*scale

def level(h,T,area,contact,syrup):
    """Relax warm crossover pools over the rough contact mesh.
    A symmetric averaging kernel transports excess to available wet neighbours
    or the one-cell moving front. Receiver capacity limits both debit and
    credit. The same flux transports heat. No material crosses an open kerf.
    """
    mass=h*area
    heat=mass*T
    # A raised crumb asperity takes less coating than its neighbours.
    rough=contact-gaussian_filter(contact,2.)
    limit=area*(.00383-np.clip(rough,-.00029,.00029))
    for radius in (3,5,8,12,18,26,36,48,60,72):
        excess=np.maximum(0.,mass-limit)
        if excess.max()<1e-12:break
        def avg(q):return uniform_filter(q,2*radius+1,mode='constant')
        front=maximum_filter(mass>.16*limit,3)
        room=front*np.maximum(0.,limit-mass)
        # Prefer filling the sides of the thread to wetting fresh crumb.
        # Fat-rich chocolate spreads less over water-rich compote than
        # over the adjacent porous crumb. A trace film cannot drive a front.
        room*=np.where(mass>.03*limit,1.,.54*(1.-.96*syrup))
        nearby=avg(room)
        source=np.divide(excess,nearby,out=np.zeros_like(h),where=nearby>1.e-15)
        ask=np.maximum(0.,avg(source))
        room/=np.maximum(1.,ask)
        give=source*np.maximum(0.,avg(room))
        mass+=room*ask-give
        heat+=room*np.maximum(0.,avg(source*T))-give*T
        T=np.divide(heat,mass,out=np.zeros_like(h),where=mass>1.e-13)
    assert abs(mass.sum()-(h*area).sum())<1.e-8
    return np.divide(mass,area,out=np.zeros_like(h),where=area>1.e-14),T

def coating(parts,k,p,film,tri,syrup):
    j,i=divmod(k,4)
    sl=np.s_[j*N:j*N+N+1,i*N:i*N+N+1]
    h,T=film[0][sl],film[1][sl]
    if not h.any():return
    contact=np.empty((L,L,3))
    wet=np.empty((L,L))
    weights=np.zeros((L,L))
    lib().contact(*ptr(np.ascontiguousarray(p,'d'),np.ascontiguousarray(syrup,'d'),contact,wet,weights))
    h=h*(film[2][k]/np.sum(weights*h))
    initial_heat=(h*T*weights).sum()
    h,T=level(h,T,weights,contact[:,:,2],wet)
    assert abs(initial_heat-(h*T*weights).sum())<1.e-6
    delivered=np.sum(weights*h)
    assert abs(delivered-film[2][k])<1.e-6
    parts.profile.append((k,delivered,h[h>1.e-9]*1000))
    points=np.empty((L*L,3),'f')
    colors=np.empty_like(points)
    temps=np.empty(L*L,'f')
    faces=np.empty((2*N*N,3),'i')
    count=np.zeros(1,'i')
    nf=lib().compress(*ptr(h,T,contact,parts.offset,faces,points,temps,colors,count))
    nv=int(count[0])
    parts.parts.setdefault('melt',[]).append((points[:nv],faces[:nf],colors[:nv],temps[:nv],np.full(nv,480+k,'i')))
    top=contact.copy()
    top[:,:,2]+=h
    # Exposed cross sections of the coating in the kerfs.
    for side in (np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]):
        if h[side].any():
            a=T[side]
            t=np.where(a>0,a,a[a>0].mean())
            parts.add(np.stack((contact[side],top[side])),[1.,.92,.75],'melt',t,480+k,False)

@lru_cache(1)
def scratch():
    return (np.empty((12,2*N*N,3),'i'),np.empty((12,L*L,3),'f'),np.empty((12,L*L),'f'),
            np.empty((12,L*L,3),'f'),np.empty((12,2),'i'),np.empty((12,L,L)),np.empty((12,L,L)),
            np.empty((12,L,L,3)),np.empty(12))

def coat_all(parts,tiles,origins,film):
    tops,wet=map(np.ascontiguousarray,zip(*tiles))
    buf=scratch()
    faces,points,temp,color,sizes,h,T,p,grams=buf
    sizes.fill(0);grams.fill(0)
    fn=lib().coats
    fn.argtypes=[ct.c_void_p]*15
    assert not fn(*ptr(tops,wet,*film,origins,*buf)), 'deformed coating conservation'
    for k,(nv,nf) in enumerate(sizes):
        if nv==0:continue
        parts.parts.setdefault('melt',[]).append((points[k,:nv],faces[k,:nf],color[k,:nv],temp[k,:nv],np.full(nv,480+k,'i')))
        parts.profile.append((k,grams[k],h[k][h[k]>1.e-9]*1000))
        parts.offset=origins[k];parts.R=np.eye(3)
        for side in (np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]):
            if h[k][side].any():
                a=T[k][side]
                t=np.where(a>0,a,a[a>0].mean())
                edge=p[k][side]
                top=edge.copy();top[:,2]+=h[k][side]
                parts.add(np.stack((edge,top)),[1.,.92,.75],'melt',t,480+k,False)
