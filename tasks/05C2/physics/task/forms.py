"""Mesh construction in metres. All stochastic detail is stable in material coordinates."""
import numpy as np
from math import pi
from functools import lru_cache
def rot(a):
    x,y,z=a
    i,j,k=np.cos(a)
    u,v,w=np.sin(a)
    return np.array([[j*k,u*v*k-i*w,i*v*k+u*w],[j*w,u*v*w+i*k,i*v*w-u*k],[-v,u*j,i*j]])

@lru_cache(None)
def grid(m,n):
    a=np.arange((m-1)*n).reshape(-1,n)
    b=np.roll(a,-1,axis=1)
    return np.stack([a,b,b+n,a+n],axis=-1).reshape(-1,4)
def revolve(profile,n=80,scale=(1,1,1)):
    r,z=np.asarray(profile,float).T
    w=(np.arange(n)*2*pi/n)[None,:]
    p=np.stack((r[:,None]*np.cos(w),r[:,None]*np.sin(w),z[:,None]+0*w),axis=2)
    return p.reshape(-1,3)*scale,grid(len(r),n)
def orb(size,m=8,n=12):
    t=np.linspace(-pi/2+.012,pi/2-.012,m)
    return revolve(np.column_stack((np.cos(t),np.sin(t))),n,size)
def scatter(xyz,size,col,seed,m=5,n=8):
    rng=np.random.default_rng(seed)
    g,f=orb([1,1,1],m,n)
    k=len(xyz)
    sz=np.broadcast_to(size,(k,3))
    a=rng.random(k)*6.28
    cs=np.cos(a)[:,None]
    sn=np.sin(a)[:,None]
    q=g[None,:,:]*sz[:,None,:]*rng.uniform(.82,1.17,(k,len(g),1))
    q[:,:,0],q[:,:,1]=q[:,:,0]*cs-q[:,:,1]*sn,q[:,:,0]*sn+q[:,:,1]*cs
    q+=np.asarray(xyz)[:,None,:]
    f=(f[None,:,:]+np.arange(k)[:,None,None]*len(g)).reshape(-1,4)
    c=np.broadcast_to(col,(k,3))[:,None,:]*rng.uniform(.72,1.24,(k,len(g),1))
    return q.reshape(-1,3),f,c.reshape(-1,3)
def tuber(axes,sign,seed):
    rng=np.random.default_rng(172+seed)
    n=80
    w=np.arange(n)*2*pi/n
    t=np.linspace(.0,pi/2-.0001,30)[:,None]
    x,y,z=np.broadcast_arrays(sign*np.sin(t),np.cos(t)*np.cos(w),np.cos(t)*np.sin(w))
    u=np.stack([x,y,z],-1)
    ph=rng.uniform(0,6.28,9)
    field=.061*x*np.cos(ph[0])+.043*np.sin(x*3+ph[1])*y+.042*np.sin(3*y+ph[2])*z+.023*np.sin(6*x+2*z+ph[3])*y
    scale=1+field+.006*np.sin(y*23+x*17+ph[4])*np.sin(z*18-7*y)
    freckles=np.zeros_like(x)
    pits=np.zeros_like(x)
    for i in range(25):
        d=rng.normal(size=3)
        d/=np.linalg.norm(d)
        r2=((u-d)**2).sum(-1)
        width=rng.uniform(.0016,.011)
        spot=np.exp(-r2/width)
        pits+=spot*.054
        freckles+=spot*.69+.15*np.exp(-r2/(5*width))
    grain=rng.normal(0,.005,x.shape)
    grain[0]=0
    scale+=grain-pits
    skin=u*scale[:,:,None]
    skin[:,:,1]+=.069*(x*x-.3)*np.sin(ph[5])
    skin[:,:,2]+=.069*x*np.sin(ph[6])
    skin*=axes
    pigment=.81+.115*np.sin(y*8+x*9+ph[7])*np.sin(5*z-4*x)+.073*np.sin(30*y+ph[1])*np.sin(29*x+ph[3])+rng.normal(0,.09,x.shape)
    pigmentation=np.maximum(.074,pigment*(1-np.minimum(.87,freckles)))
    sc=pigmentation[:,:,None]*np.array([.67,.394,.148])*rng.uniform(.84,1.12)
    sc+=np.maximum(0,pigment-.85)[:,:,None]*[.1,.12,.092]
    # Both starchy surfaces share the same relief, cambium band and vascular ring.
    r=np.linspace(1,.0001,23)[:,None]
    face=skin[0:1]*r[:,:,None]
    v=face[:,:,1]/axes[1]
    h=face[:,:,2]/axes[2]
    face[:,:,0]=(1-r)*(.00048*np.cos(12*v+ph[1])*np.sin(18*h+ph[4])+rng.normal(0,.00021,v.shape))
    ring=np.exp(-((r-.78-.04*np.sin(w*5+ph[0]))/.065)**2)
    fc=np.array([.91,.783,.473])*(1-.093*ring+.056*np.cos(5*v+ph[4])*np.sin(7*h)+rng.normal(0,.049,v.shape))[:,:,None]
    fc[0]=sc[0]*1.12
    sf=grid(len(t),n)
    ff=grid(len(r),n)
    if sign<0:sf=sf[:,::-1]
    if sign>0:ff=ff[:,::-1]
    return [(skin.reshape(-1,3),sf,sc.reshape(-1,3)),(face.reshape(-1,3),ff,fc.reshape(-1,3))]
def blade():
    cross=np.array([[-.00009,0],[-.0014,.033],[-.00142,.042],[.00142,.042],[.0014,.033],[.00009,0]])
    rows=[]
    for t in np.linspace(0,1,50):
        edge=max(0,(t-.86)/.14)**2
        rows.append(np.column_stack([cross[:,0]*(1-edge*.96),np.full(6,-.113+.254*t),cross[:,1]*(1-edge*.99)+edge*.036]))
    return np.vstack(rows),grid(len(rows),6)
def wood():
    # Bevelled end grain and faint parallel knife marks.
    x,y=np.meshgrid(np.linspace(-.183,.183,148),np.linspace(-.145,.145,128))
    r=np.random.default_rng(135)
    a=1+.066*np.sin(732*y+5*np.sin(x*18+y*11))+.041*np.cos(1125*y+1.3*x)+r.normal(0,.036,x.shape)
    return np.stack([x,y,x*0],2).reshape(-1,3),grid(len(x),x.shape[1]).reshape(len(x)-1,-1,4)[:,:-1].reshape(-1,4),a.reshape(-1,1)*[.56,.282,.107]
