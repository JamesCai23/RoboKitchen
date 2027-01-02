"""Optical mesh of the water surface; all lengths in metres."""
from functools import lru_cache
import numpy as np
from scipy.special import j1
from .spec import DATA, V, ML, depth

@lru_cache(maxsize=3)
def surface_basis(k):
    r = DATA[k][0]
    radii = r * np.r_[np.linspace(.00001, .88, 22), .91,.93,.95,.965,.978,.987,.994,1.]
    az = -np.arange(128) * (2*np.pi/128)
    co, si = np.cos(az), np.sin(az)
    rho = radii[:, None]
    x, y = rho*co, rho*si
    # Capillary length for room-temperature water. Local contact angle varies
    # slightly along the turned wall. Preserve the charge by subtracting its mean.
    phase = (1.2, 3.1, .45)[V.index(k)]
    wet = .00215 * (1 + .085*np.cos(3*az+phase) + .045*np.sin(7*az-phase))
    edge = wet * np.exp((rho-r)/.0027)
    mean = np.sum(np.diff(radii**2) * (edge[1:]+edge[:-1]).mean(axis=1)/2) / radii[-1]**2
    z0 = .006 + edge - mean
    # Higher antisymmetric cylindrical free-surface mode has a radial node.
    mode = r * j1(5.3314*rho/r)
    def gradient(z):
        dr = np.gradient(z,radii,axis=0)
        da = (np.roll(z,-1,axis=1)-np.roll(z,1,axis=1))/(2*(az[1]-az[0])*rho)
        return np.stack((dr*co-da*si,dr*si+da*co),axis=-1)
    wx,wy=mode*co,mode*si
    return x,y,z0,wx,wy,gradient(z0),gradient(wx),gradient(wy)

def water_surface(k, slope=(0.,0.), ripple=(0.,0.), ml=ML):
    x,y,z0,wx,wy,g0,gx,gy = surface_basis(k)
    z = z0 + depth(k,ml) + x*slope[0] + y*slope[1] + wx*ripple[0] + wy*ripple[1]
    grad=g0+gx*ripple[0]+gy*ripple[1]+slope
    normal=np.empty((*z.shape,3))
    normal[:,:,:2]=-grad
    normal[:,:,2]=1.
    normal /= np.sqrt(1.+grad[:,:,0]**2+grad[:,:,1]**2)[:,:,None]
    return np.stack((x,y,z),axis=-1), normal

@lru_cache(maxsize=3)
def submerged_boundary(k):
    x,y,*_ = surface_basis(k)
    # Continue around the liner and beneath the crowned steel. The surface
    # remains inside the opaque metal everywhere along the lower closure.
    rho=np.linspace(1.+.0004/DATA[k][0],.00001,18)[:,None]
    rad=DATA[k][0]
    floor=np.stack((x[-1]*rho,y[-1]*rho,
                    np.broadcast_to(floor_height(rho*rad,rad)-.0004,(len(rho),x.shape[1]))),axis=-1).reshape(-1,3)
    return floor, np.tile((0.,0.,-1.),(len(floor),1))

def floor_height(radius,r):
    # Slight crown of a drawn, bonded pan floor. The area-weighted integral
    # of (1-u)^2(1-4u) with u=(radius/r)^2 is zero.
    u=(radius/r)**2
    return .006+.00105*(1-u)**2*(1-4*u)

def water_volume(k,slope=(0.,0.),ripple=(0.,0.),ml=ML):
    top,normals=water_surface(k,slope,ripple,ml)
    floor,bottom_normals=submerged_boundary(k)
    # Continue the interface behind the metal after its exact shared contact
    # polygon. Every optically visible sidewall point belongs to the liner.
    edge=top[-1].copy()
    dr=edge[:,:2]*(.0004/DATA[k][0])
    edge[:,2]-=(normals[-1,:,:2]*dr).sum(axis=1)/normals[-1,:,2]
    edge[:,:2]+=dr
    return (np.concatenate((top.reshape(-1,3),edge,floor)),
            np.concatenate((normals.reshape(-1,3),normals[-1],bottom_normals)))
