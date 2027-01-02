"""Pitch and support of the fork, whisk and knife on the worktop."""
from functools import lru_cache
from math import atan2,cos,pi,sin

import numpy as np
from scipy.spatial import ConvexHull

from .surfaces import tools

# Hinge axis, transverse centre of mass, centre height and gyration radius in m.
PROPERTIES={'Fork':('x',-.036,.100,.053),'Whisk':('x',0.,.135,.062),'Knife':('y',0.,.070,.057)}

@lru_cache(3)
def profile(name):
    axis,cy,cz,k=PROPERTIES[name]
    xyz=tools()[name].a[:,:3]
    yz=np.column_stack((xyz[:,1] if axis=='x' else -xyz[:,0],xyz[:,2])).astype(float)
    hull=yz[ConvexHull(yz).vertices]
    slopes=[]
    for a,b in zip(hull,np.roll(hull,1,axis=0)):
        y,z=a-b
        direction=atan2(-z,y)
        for angle in (direction-pi,direction,direction+pi):
            if -2.8<angle<-.9:
                vertical=np.array([sin(angle),cos(angle)])
                base=-min(hull@vertical)
                slopes.append((base+cy*vertical[0]+cz*vertical[1],angle))
    return hull,min(slopes)[1]

@lru_cache(1)
def fork_points():
    return np.unique(tools()['Fork'].a[:,:3],axis=0).astype(float)

def glass_contact(fork,pitch):
    from .model import rot
    frame=rot(fork.angle)@pitch.matrix()
    points=fork_points()@frame.T
    # The pressure centre of the actual touching tine ends on the horizontal
    # glass base, in the same frame as the optical mesh and the microphones.
    touching=points[:,2]<=points[:,2].min()+.00002
    offset=points[touching].mean(axis=0)
    return fork.p+offset

class Pitch:
    def __init__(self,name):
        self.axis,self.cy,self.cz,self.k=PROPERTIES[name]
        self.hull,self.rest=profile(name)
        self.angle=self.rest
        self.rate=0.
        self.previous=None
        self.support()
        self.park_height=self.clearance
    def support(self):
        if self.previous==self.angle:return
        sine,cosine=sin(self.angle),cos(self.angle)
        z=self.hull@np.array([sine,cosine])
        self.clearance=-float(z.min())
        region=self.hull[z<z.min()+.00002]@np.array([cosine,-sine])
        self.centre=self.cy*cosine-self.cz*sine
        self.bearing=float(np.clip(self.centre,region.min(),region.max()))
        self.previous=self.angle
    def matrix(self):
        c,s=cos(self.angle),sin(self.angle)
        if self.axis=='x':return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    def step(self,kitchen,body,plane,target):
        self.support()
        contact=body.p[2]<=plane+self.clearance+.00001 and body.v[2]<.01
        # At rest the support resultant can move between the actual contacting
        # hull vertices. Away from support, gravity acts through the free COM.
        lever=self.centre-self.bearing if contact else self.centre if target is not None else 0.
        gravity=-body.mass*9.81*lever
        inertia=body.mass*(self.k**2+(lever**2 if contact else 0.))
        h=kitchen.h
        external=0.
        if target is not None:
            desired=np.clip((target-self.angle)*18.,-5.,5.)
            external=float(np.clip(inertia*(desired-self.rate)*44.-gravity,-.24,.24))
        damping=(34. if contact else 1.6)*inertia
        old=self.angle
        self.rate=(self.rate+h*(external+gravity)/inertia)/(1.+h*damping/inertia)
        self.angle+=self.rate*h
        self.support()
        if target is not None:
            torque=(external,0.,0.) if self.axis=='x' else (0.,external,0.)
            kitchen.force(body.name,body.p,(0.,0.,0.),torque,external*(self.angle-old))
        return plane+self.clearance
