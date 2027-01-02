"""Persistent anatomical surfaces. Dimensions here in mm, SI at the model interface."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

pi=np.pi
sin,cos=np.sin,np.cos
A=np.array

@dataclass
class Patch:
    name:str
    p:np.ndarray
    color:np.ndarray
    rough:float
    metal:float=0.
    alpha:float=1.

def grid(m,n):
    return np.meshgrid(np.linspace(0,1,n), np.linspace(0,1,m))
def xyz(*args):
    return np.stack(np.broadcast_arrays(*args),axis=-1)
def ell(c,r,B=np.eye(3),n=13):
    u,v=grid(max(n//2,5),n)
    u,v=u*2*pi,(v-.5)*pi
    return (xyz(cos(u)*cos(v),sin(u)*cos(v),sin(v))*r)@B.T+c
def R(axis,a):
    return Rotation.from_euler(axis,a).as_matrix()
def grain(x,y,z):
    return sin(45.93*sin(9*x+12.2*y-2.31*z)+33.38*cos(17.3*x-7.14*y+2.67*z))
def rgb(c,f):
    return A(c,dtype=float)*np.asarray(f)[...,None]
def add(parts,name,p,c,r=.4,m=0.,alpha=1.):
    parts.append(Patch(name,p,np.broadcast_to(c,p.shape).clip(0.002,1.),r,m,alpha))
def fruit(name,lot,k,parts,cen,cloud,mass,B):
    for a in parts:a.p=(a.p-cen)*.001
    cloud=(cloud-cen)*.001
    return dict(name=name,lot=lot,k=k,parts=parts,offset=cen*.001,cloud=cloud,mass=mass,
                axis=Rotation.from_matrix(B).as_rotvec())

def cucumber(j):
    # Slight bow, lobed stripes, small raised warts, tapered blossom and stem scars
    L=[128,133][j]
    slices=A([-1,-.703,-.459,-.236,.015,.233,.475,.712,1])*64
    slices[[0,-1]]=[-L/2,L/2]
    def surface(x,t,h=1):
        s=x*2/L
        a=t+.48*s+.7*j
        r=(16.4+.38*j+.46*cos(s*6+j)+.22*sin(11*s+1.1))*np.sqrt(np.clip(1-np.abs(s)**7,.002,1))
        r=r*(1+.015*sin(5*a+2*s)+.012*cos(3*a)+.008*cos(12*a)+.003*grain(x,sin(t),cos(t)))
        return xyz(x,2.05*sin(s*2+j)+h*r*cos(t),.56*cos(4*s+j)+h*r*sin(t))
    ans=[]
    for k,(lo,hi) in enumerate(zip(slices[:-1],slices[1:])):
        P=[]
        t,v=grid(44,129)
        t*=2*pi
        x=lo+(hi-lo)*v
        p=surface(x,t)
        _,y,z=p.transpose(2,0,1)
        g=grain(x,y,z)
        u=t+.96*x/L+.7*j
        freckles=(sin(9*u+sin(.3*x))**12*np.maximum(g,0)**8)
        stripes=.78+.13*cos(9*u+.24*sin(x*.49))+.06*cos(15*u)+.11*sin(4*u+x*.03)+.11*g
        c=rgb([.047,.177,.018],stripes*(1+.26*x/L+.18*j))+rgb([.26,.24,.065],freckles+.29*(x/L+.5)**6)
        add(P,'rind',p,c,.32)
        gen=np.random.default_rng(305+j*19+k)
        for i in range(15):
            ax=gen.uniform(lo+.3,hi-.3)
            t0=gen.uniform(0,2*pi)
            q=surface(ax,t0)
            add(P,'papilla',ell(q,gen.uniform(.17,.46),n=7),[.12,.255,.04],.34)
        cloud=p[::3,::4].reshape(-1,3).copy()
        cloud=np.vstack([cloud,p[-1,::4]])
        cloud[:,0]=(cloud[:,0]-(lo+hi)/2)*.989+(lo+hi)/2
        for e in [lo,hi]:
            t,v=grid(36,113)
            t*=2*pi
            h=.001+.999*v
            p=surface(e,t,h)
            x,y,z=p.transpose(2,0,1)
            g=grain(x,y,z)
            p[:,:,0]+=.047*g*h*(1-h)*3
            zone=.51+.082*cos(3*t+.025*e+j)+.025*sin(t*6-.02*e)
            gel=np.clip((zone-h)*32,0,1)
            c=rgb([.72,.874,.422],1-.20*h**4+.054*g+.043*cos(14*t)*h)
            c=c*(1-gel[...,None])+rgb([.359,.627,.19],gel*(1+.12*g+.16*sin(3*t+.025*e+j)**2))
            c*=1-.81*np.clip((h-.9)*12,0,1)[...,None]
            add(P,'chamber',p,c,.2)
            if abs(e)>=L/2:continue
            # Seed coats lie in pairs in three gel-filled locules. Both faces use the same field.
            for n in range(3):
                for d in [-1,1]:
                    phi=(2*pi*n-.025*e-j)/3+d*.37
                    q=surface(e,phi,.351+.026*sin(e+n+d))
                    add(P,'seed',ell(q,[.105,2.38+.19*sin(e*d),.94],R('x',phi+.3*d)),[.928,.91,.56],.18,0,.83)
                    add(P,'hilum',ell(q,[.115,1.47,.29],R('x',phi+.3*d)),[.66,.74,.328],.2)
        # integrate actual cross sections rather than the convex support proxy
        xx=np.linspace(lo,hi,45)[:,None]
        yz=surface(xx,np.linspace(0,pi*2,101)[None,:])[...,1:]
        vol=(hi-lo)*.5*np.mean(np.sum(yz[:,:-1,0]*yz[:,1:,1]-yz[:,:-1,1]*yz[:,1:,0],axis=1))
        cen=surface((lo+hi)/2,0,0)
        B=R('z',.14*sin(4*k+j))@R('y',pi/2 if k==0 else -pi/2)
        a=fruit(f'C{j}_{k}',f'cucumber{j+1}',k,P,cen,cloud,vol*9.67e-7,B)
        a['cuts']=(lo*.001,hi*.001)
        ans.append(a)
    return ans

def pear(j):
    H=[77.,80.][j]
    rc=10.
    def radius(t,z):
        s=z/H
        profile=(32.5+1.1*j)*(1-.465/(1+np.exp(-13*(s-.592))))
        shoulder=np.sqrt(np.maximum(0,1-np.maximum((.34-s)/.34,0)**2.5))
        tip=np.sqrt(np.maximum(0,1-np.maximum((s-.794)/.206,0)**2))
        return rc+(profile-rc)*shoulder*tip*(1+.034*cos(5*t+.42*s+j)+.023*sin(2*t+3*s)+.049*sin(t+j)*s)
    def skin(t,z):
        r=radius(t,z)
        return xyz(r*cos(t),r*sin(t),z)
    ans=[]
    for k in range(6):
        P=[]
        a=k*pi/3
        t,v=grid(136,60)
        t=a+t*pi/3
        z=v*H
        p=skin(t,z)
        x,y,z=p.transpose(2,0,1)
        g=grain(x,y,z)
        spot=(g>.988)&(sin(2.6*x+y-z)>.73)
        q=.74+.09*cos(t*5+v)+.051*sin(x+.6*y)+.092*g+.072*sin(.5*z+.2*x)
        blush=np.maximum(0,sin(t-.4+1.9*j))**4*(.18+.61*v)
        c=rgb([.59+.11*j,.562,.068],q)
        c+=rgb([.234,-.33,-.019],blush)
        c[spot]*=.22
        add(P,'peel',p,c,.408)
        rng=np.random.default_rng(1712+j*112+k)
        for _ in range(54):
            t0=rng.uniform(a+.02,a+pi/3-.02)
            z0=rng.uniform(2,H-2)
            add(P,'lenticel',ell(skin(t0,z0),[.07,.23,rng.uniform(.16,.44)],R('z',t0),7),[.229,.117,.031],.61)
        cloud=p[::7,::7].reshape(-1,3)
        for e in [a,a+pi/3]:
            h,v=grid(105,35)
            z=H*v
            r=rc+h*(radius(e,z)-rc)
            g=grain(r,z,e)
            off=.066*g*sin(h*pi)
            f=xyz(r*cos(e)-off*sin(e),r*sin(e)+off*cos(e),z)
            c=rgb([.899,.81,.534],.99+.057*g+.03*sin(.84*r+.27*sin(z))-.17*np.exp(-h*16))
            add(P,'flesh',f,c,.298)
            cloud=np.vstack([cloud,f[::7,::6].reshape(-1,3)])
        u,v=grid(57,14)
        t=a+u*pi/3
        z=v*H
        add(P,'bore',xyz(rc*cos(t),rc*sin(t),z),rgb([.72,.558,.279],1+.13*grain(t,z,v)),.32)
        vol=H*pi/6*np.mean(radius(a+np.linspace(0,pi/3,21)[None,:],np.linspace(0,H,201)[:,None])**2-rc**2)
        cen=A([18.8*cos(a+pi/6),18.8*sin(a+pi/6),H*.421])
        cloud[:,:2]=cen[:2]+(cloud[:,:2]-cen[:2])*.984
        B=R('z',.045*sin(k*3.7+j))@R('x',pi/2)@R('z',-a)
        ans.append(fruit(f'P{j}_{k}',f'pear{j+1}',k,P,cen,cloud,vol*9.54e-7,B))
    P=[]
    u,v=grid(80,61)
    t=u*pi*2
    p=xyz(rc*cos(t),rc*sin(t),v*H)
    add(P,'pith',p,rgb([.698,.493,.221],.92+.061*sin(17*t+5*v)+.15*grain(t,v*H,v)),.4)
    for z in [0,H]:
        add(P,'calyx',xyz(rc*cos(t)*v,rc*sin(t)*v,z),rgb([.32,.225,.044],1+.33*cos(5*t)),.58)
    for k in range(5):
        phi=k*2*pi/5+j
        add(P,'pip',ell([9.23*cos(phi),9.23*sin(phi),H*(.36+.045*cos(k))],[1.38,2.69,4.91],R('z',phi)@R('x',.37),19),[.085,.026,.012],.24)
    add(P,'stalk',xyz((2.2-.65*v)*cos(t)+4*v**2,(2-.43*v)*sin(t)-v,H+14*v),rgb([.112,.057,.012],.91+.25*cos(t*11)),.6)
    cloud=np.vstack([p[[0,-1],::4].reshape(-1,3),[4,0,H+14]])
    cloud[:,:2]*=.825
    ans.append(fruit(f'K{j}',f'pear{j+1}',6,P,A([0.,0.,H*.5]),cloud,(pi*rc**2*H*.86+130)*1.e-6,np.eye(3)))
    return ans

def make():
    return [cucumber(0),cucumber(1),pear(0),pear(1)]
