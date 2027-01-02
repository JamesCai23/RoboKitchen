"""Identical material coordinates for visible rims, bearing surfaces and inspection."""
import numpy as np
from scipy.spatial import ConvexHull
from .spec import *

def outline(i,a):
    # Folds on the side muscle and an offset insertion at the mantle scar.
    theta=a+.49*i
    cleft=np.exp(-39*(1-np.cos(a-1.66*i-.54)))
    scallop=(1.+.081*np.cos(3*theta)+.045*np.sin(5*a-.7*i)+.029*np.cos(a+.6*i)
             +.018*np.sin(8*a+2*i)-.125*cleft+.009*np.sin(14*theta))
    aspect=(1.055,1.105,1.025,1.09,1.045,1.065)[i]
    beta=(.22,-.45,.13,.74,-.63,.16)[i]
    x,y=aspect*np.cos(a),np.sin(a)/aspect
    return np.column_stack((x*np.cos(beta)-y*np.sin(beta),x*np.sin(beta)+y*np.cos(beta)))*scallop[:,None]

def section(i,f,a):
    shape=outline(i,a)
    return f*RADII[i]*shape

@lru_cache(None)
def boundary(j,up):
    # Broad contact planes stop just short of the rounded shoulder. Use
    # the same vertices for the PhysX convex and the measured patches.
    i=j//2
    outer=(j%2==int(up))
    f=.805 if outer else .929
    xy=section(i,f,np.arange(24)*np.pi/12)
    return xy[ConvexHull(xy).vertices]

@lru_cache(None)
def shoulder(j):
    xy=section(j//2,.987,np.arange(24)*np.pi/12)
    return xy[ConvexHull(xy).vertices]

def support_solid(j):
    h=.247*HEIGHT[j//2]
    edge=shoulder(j)
    cloud=np.vstack([np.c_[xy,np.full(len(xy),z)] for xy,z in
                     ((boundary(j,False),-h),(edge,0.),(boundary(j,True),h))])
    hull=ConvexHull(cloud)
    faces=[]
    for tri,eq in zip(hull.simplices,hull.equations):
        a,b,c=cloud[tri]
        faces.append(tri if np.dot(np.cross(b-a,c-a),eq[:3])>0 else tri[::-1])
    return cloud,faces

def rotations(xyzw):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(xyzw).as_matrix()
