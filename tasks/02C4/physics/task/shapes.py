"""Closed source-scale food meshes. All coordinates in metres, colours linear."""
import numpy as np
from scipy.spatial.transform import Rotation

def rings(xyz, colours, closed=True):
    xyz=np.asarray(xyz)
    n,k,_=xyz.shape
    faces=[]
    for j in range(n-1):
        for i in range(k):
            a=j*k+i; b=j*k+(i+1)%k
            faces.extend([(a,b,b+k),(a,b+k,a+k)])
    if closed:
        for i in range(1,k-1):
            faces.extend([(0,i+1,i),((n-1)*k,(n-1)*k+i,(n-1)*k+i+1)])
    return xyz.reshape(-1,3), np.array(faces), np.broadcast_to(colours,xyz.shape).reshape(-1,3).copy()

def lathe(profile, colors, n=48):
    a=np.linspace(0,2*np.pi,n,endpoint=False)
    xyz=np.array([np.stack([r*np.cos(a),r*np.sin(a),np.full(n,z)],axis=-1) for r,z in profile])
    return rings(xyz,np.asarray(colors)[:,None,:])

def vessel(radius,height,color,foot=.74):
    r,h=radius,height
    profile=[(.0001,0),(r*foot,0),(r*.86,h*.18),(r*.99,h*.90),(r,h),
             (r-.002,h+.0005),(r-.003,h*.91),(r*.84,h*.2),(r*foot,.003),(.0001,.003)]
    return lathe(profile,[color]*len(profile),64)

def ellipsoid(r, color, rng, seed_curve=0):
    n=16
    a=np.arange(n)*2*np.pi/n
    rows=[];cols=[]
    for p in np.linspace(-1.51,1.51,10):
        wave=1+.09*np.sin(3*a+p+seed_curve)+.04*np.cos(5*a-2*p)
        rows.append(np.stack([r[0]*(np.cos(p)*np.cos(a)*wave+.15*np.sin(2*p)),
                              r[1]*np.cos(p)*np.sin(a)*wave,
                              r[2]*np.full(n,np.sin(p))],axis=-1))
        cols.append(np.asarray(color)*rng.uniform(.84,1.15,(n,1)))
    return rings(rows,cols)

def shimeji(rng, outward):
    n=48;a=2*np.pi*np.arange(n)/n
    h=rng.uniform(.033,.049); r=rng.uniform(.006,.009)
    ringspec=[(.0028,0),(.0034,.14*h),(.0026,.6*h),(.0024,.83*h),
              (.003,.84*h),(.72*r,.84*h),(r,.88*h),(.96*r,.95*h),(.75*r,1.04*h),(.15*r,1.10*h)]
    rows=[];colors=[]
    bend=outward+rng.uniform(-.002,.002,2)
    for i,(rr,z) in enumerate(ringspec):
        q=rr*(1+.043*np.sin(3*a+2*z/h)+.015*np.cos(7*a))
        rows.append(np.stack([q*np.cos(a)+bend[0]*(z/h)**2,q*np.sin(a)+bend[1]*(z/h)**2,np.full(n,z)],axis=-1))
        if i in (4,5):rows[-1][:,2]+=.00052*np.cos(21*a)
        tint=np.array((.76,.68,.50) if i<6 else (.35,.235,.143))
        grain=(.84+.14*np.cos((13 if i<6 else 4)*a+i*.2)**2)[:,None]
        colors.append(tint*grain)
    return rings(rows,colors)

def tube(path,r,colour,sides=7):
    p=np.asarray(path); tangent=np.gradient(p,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=-1,keepdims=True),1e-9)
    helper=np.broadcast_to([0,0,1.],p.shape).copy()
    helper[np.abs(tangent[:,2])>.9]=[0,1.,0]
    u=np.cross(tangent,helper);u/=np.maximum(1e-9,np.linalg.norm(u,axis=1,keepdims=True))
    v=np.cross(tangent,u);a=2*np.pi*np.arange(sides)/sides
    return rings(p[:,None,:]+r*(u[:,None,:]*np.cos(a)[None,:,None]+v[:,None,:]*np.sin(a)[None,:,None]),colour)

def garlic_cell(i):
    # Six adjacent axial sections on each side of a tapered central
    # channel. The median and five transverse cuts follow these faces.
    j,side=divmod(i,2)
    a=np.linspace(-np.pi/2,np.pi/2,23)+np.pi*side
    rows=[];colors=[]
    for x in np.linspace(-.0108+.0036*j,-.0072+.0036*j,6):
        u=x/.011
        size=(1-.11*u)*np.sqrt(max(.03,1-u*u))
        angle=np.r_[a,a[::-1]]
        radii=np.r_[np.full(len(a),size),np.full(len(a),.14*size)]
        rows.append(np.stack([np.full(len(angle),x),.008*radii*np.cos(angle),
                              .007*radii*np.sin(angle)+.001*u*u],axis=-1))
        colors.append(np.array([.84,.74,.49])*(.93+.07*np.cos(angle[:,None]+u)))
    v,f,c=rings(rows,colors)
    center=v.mean(0)
    return center,(v-center,f,c)

def chopped_leaf(rng):
    a=np.arange(14)*np.pi/7
    angle=rng.uniform(-np.pi,np.pi)
    scale=rng.uniform(.84,1.12)
    r=scale*(1+.19*np.sin(5*a+angle))
    u,v=.0041*r*np.cos(a),.0028*r*np.sin(a)
    x=u*np.cos(angle)-v*np.sin(angle)
    y=u*np.sin(angle)+v*np.cos(angle)
    col=np.array([.026,.20,.009])*rng.uniform(.72,1.26)
    return rings([np.stack([x*s,y*s,.0008*(u/.004)**2+h+v*.18],-1)
        for s,h in [(.05,-.00045),(1.,-.00036),(1.,.00025),(.1,.0005)]],
        np.array([col*.6,col*.74,col,col*1.35])[:,None,:])

from tissue import courgette, granule

def nakiri():
    # 122 mm straight-ground edge, 1.4 mm spine and a clipped nose.
    from sections import HALF
    x=np.linspace(-HALF,HALF,64)
    rows=[];cols=[]
    for a in x:
        t=(a+HALF)/(2*HALF)
        h=.045-.002*t-.006*(max(0,t-.935)/.065)**2
        yz=[(-.00004,0),(-.00056,.004),(-.00070,h-.001),(-.00061,h),
            (.00061,h),(.00070,h-.001),(.00056,.004),(.00004,0)]
        rows.append([[a,y,z] for y,z in yz])
        cols.append(np.outer([.9,.62,.45,.58,.58,.45,.62,.9],np.array([.90,.95,1.])*(1+.025*np.sin(a*740))))
    return rings(rows,cols)
