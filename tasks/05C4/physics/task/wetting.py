"""Quasi-static wetting footprint of the measured liquid in each vessel."""
import math
import numpy as np

_THETA=np.linspace(-np.pi,np.pi,121)
_PIN=.48*np.sin(3*_THETA+.7)+.31*np.sin(5*_THETA-1.2)+.21*np.cos(9*_THETA+.3)
_R=np.linspace(0.,1.,33)
_H=1.-.99*_R**8
_MEAN_HEIGHT=np.sum(np.diff(_R)*(_R[:-1]*(2*_H[:-1]+_H[1:])+
                                  _R[1:]*(_H[:-1]+2*_H[1:]))/3)


def footprint(liquid, temperature, radius, landing):
    ml = sum(m/(.92 if k=='oil' else 1.17 if k=='soy_sauce' else 1.) for k,m in liquid.items())
    if ml<=0:
        return (0.,)*6
    total = sum(liquid.values())
    lipid = (liquid['oil']+.81*liquid['salted_butter'])/total
    heated = min(1.,max(0.,(temperature-21.)/145.))
    # Millimetre-scale capillary length with a pinned contact angle on enamel.
    tension = (.061-.029*lipid)*(1.-.16*heated)
    density = 1000.-80.*lipid
    angle = math.radians(20.-5.*lipid-7.*heated)
    height = 2.*math.sqrt(tension/(density*9.81))*math.sin(.5*angle)
    area = min(math.pi*radius**2, ml*1.e-6/height)
    fraction = area/(math.pi*radius**2)
    pinning = (1.-fraction)*(.78-.18*heated)
    edge = radius*np.sqrt(fraction*(1.+pinning*_PIN))
    # Sum the areas of the actual 120 faceted angular sectors. Each radial
    # triangle integrates its linearly interpolated free surface exactly.
    mesh_area = .5*math.sin(2*math.pi/120)*np.dot(edge[:-1],edge[1:])
    central_depth = ml*1.e-6/(mesh_area*_MEAN_HEIGHT)
    free = radius-edge.max()
    dx,dy = landing
    scale = min(1.,free/max(1.e-12,math.hypot(dx,dy)))
    return ml, fraction, pinning, central_depth, dx*scale, dy*scale


def wet_fraction(points, field, radius):
    _, fill, pinning, _, dx, dy = field
    x,y = points.T
    theta = np.arctan2(y-dy,x-dx)
    shape = .48*np.sin(3*theta+.7)+.31*np.sin(5*theta-1.2)+.21*np.cos(9*theta+.3)
    edge = radius*np.sqrt(fill*(1.+pinning*shape))
    # Area quadrature for a strip touching the pan. Integrate the edge over
    # the approximately 20 mm cut width without making a discontinuous switch.
    return np.clip(.5+(edge-np.hypot(x-dx,y-dy))/.020,0.,1.)
