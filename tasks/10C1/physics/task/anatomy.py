"""One deterministic cut plane shared by both adjoining tomato quarters."""
from functools import lru_cache
from math import sin,cos,sqrt,pi
import numpy as np
from tissue import shell,turn,roll
@lru_cache(None)
def chamber(i,k):
    rng=np.random.default_rng(2591+13*i+k)
    # Locule centre, width, height, asymmetry, inclination and ripeness.
    params=rng.uniform([.465,-.14,.21,.47,.04,-.088,.75],[.615,.12,.324,.715,.16,.088,1.18])
    n=rng.integers(4,10)
    seeds=[]
    for j in range(n):
        a=2*pi*(j+rng.uniform(-.22,.22))/n
        u=rng.uniform(.38,.78)*cos(a);v=rng.uniform(.45,.81)*sin(a)
        seeds.append((u,v,rng.uniform(.71,1.18),a+rng.uniform(-.55,.55)))
    return params,seeds
def geometry(i,k,z,r):
    (c,h,w,l,b,t,q),_=chamber(i,k)
    v=(z-h)/l
    u=(r-c-t*v-b*.33*np.sin(4*v+i+k))/w
    d=u**2+v**2+b*np.cos(4.8*v+1.45*u+i)
    gel=np.exp(-1.35*d*d)
    # Rounded seed pockets and raised radial pith. Taper at shared boundaries.
    depth=.00154*gel*q*np.minimum(1.,np.maximum(0.,r*(1-r)*9))
    return d,gel,depth
def cut(scene,i,k,side,h,r,ma,origin,L,part,T):
    phi=k*pi/2;normal=turn(phi)[:,1]*(1-2*side)
    z=-np.cos(pi*h);w=np.sin(pi*h)
    def vertex(z,w,r):
        p=shell(i,z,w,phi)*[r,r,1] if np.ndim(r)==0 else shell(i,z,w,phi)*np.stack([r,r,np.ones_like(r)],axis=-1)
        p[...,2]-=.011*ma[2]*np.maximum(0,1-w*r/.295)*(z>.62)
        return p
    F=vertex(z,w,r)
    d,gel,depth=geometry(i,k,z,r)
    F+=depth[...,None]*normal
    (c,h0,width,length,b,t,q),seeds=chamber(i,k)
    pith=np.exp(-13*r*r)*(.52+.45*np.sin(2.6*z+i)**2)
    septum=np.exp(-15*(d-1.22)**2)*(.26+.31*np.cos(6*r+2*z+i)**2)
    grain=.045*np.sin(58*r+3*i+32*z)*np.cos(34*z-9*r)+.034*np.cos(17*r-22*z+k)
    colour=(1+grain)[...,None]*np.array([.665+.082*q,.05+.025*q,.022])
    colour+=gel[...,None]*[-.245,.048,.007]+(pith+septum)[...,None]*[.115,.194,.095]
    colour-=np.maximum(0,1-(1-r)*18)[...,None]*[.15,.05,.013]
    scene.mesh(F,colour,part,T,'wet',origin,L)
    for u,v,scale,ang in seeds:
        z1=h0+length*v
        r1=c+t*v+b*.33*sin(4*v+i+k)+width*u
        pos=vertex(z1,sqrt(1-z1*z1),r1)
        _,_,dep=geometry(i,k,z1,r1)
        # Each half-seed is embedded in the same gel pocket on the cut.
        pos+=normal*(dep-.00016)
        orient=L@turn(phi)@np.array([[cos(ang),0,sin(ang)],[0,1,0],[-sin(ang),0,cos(ang)]])
        scene.oval(origin+L@pos,scale*np.array([.00157,.00045,.00084]),
                   [.836,.44+.115*q,.117],part+1,T,'wet',10,orient)
