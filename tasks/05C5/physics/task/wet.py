"""Mesh the displaced air/white blocks, lifted wires and blade-coated emulsion."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .surfaces import update
from . import height

def whites(x,y,u,r,v,b,surface):
    rotor=b.shafts
    # Smooth particle-in-cell height; normalize the surface integral after displacement.
    # The particle field in a bowl depends on material coordinates,
    # not shaft stretch. Always apply current air, wire loads and lift.
    key=(r,rotor.blocks.tobytes(),rotor.start.tobytes())
    if getattr(surface,'white_key',None)!=key:
        grid=np.histogram2d(*rotor.blocks.T,bins=56,range=[[-1,1],[-1,1]])[0]
        base=np.histogram2d(*rotor.start.T,bins=56,range=[[-1,1],[-1,1]])[0]
        field=gaussian_filter(grid-base,1.95)
        d=map_coordinates(field,[(x/r+1)*28-.5,(y/r+1)*28-.5],order=1)
        surface.particle_field=.0045*np.tanh(d*8.)
        surface.white_key=key
    z=surface.particle_field*v.phi
    if height.lib is not None:
        args=np.array([*rotor.centres.ravel(),*rotor.pull.ravel(),v.phi,
                 rotor.contact*min(1.,rotor.omega/60.),rotor.motion,rotor.lift,rotor.stretch],float)
        height.lib.whites(x.size,x,y,args,z)
        return z
    for j,xy in enumerate(rotor.centres):
        dx,dy=x-xy[0],y-xy[1]
        rho=np.hypot(dx,dy)
        theta=np.arctan2(dy,dx)
        wake=np.sin(301*rho+(2*j-1)*theta*2.-rotor.motion)
        speed=rotor.contact*min(1.,rotor.omega/60.)
        z+=speed*(.0048*np.exp(-((rho-.022)/.010)**2)
                  -.0085*np.exp(-(rho/.014)**2)+wake*.0028*np.exp(-(rho/.031)**2))
    for j,xy in enumerate(rotor.pull):
        dx=x-xy[0]
        dy=y-xy[1]
        rho=np.hypot(dx,dy)
        curl=.004*np.exp(-rho/.010)*(1.-.77*rotor.lift/.021)
        rho=np.hypot(dx+curl,dy+curl*(2*j-1))
        z+=rotor.lift*rotor.stretch*(1.35*np.exp(-rho/.008)+.40*np.exp(-(rho/.020)**2))
    z+=v.phi*(.0029*np.sin(197*np.hypot(x+.008,y-.004)+np.cos(63*y)+np.sin(62*x)-rotor.motion)
              +.00040*np.sin(355*x+190*y+np.cos(280*y)))
    return z

def emulsion(x,y,v,b):
    # Compressed leading bank and a stretched wake. Both are oriented by the blade.
    chips=b.chips
    dx,dy=x-chips.wake[0],y-chips.wake[1]
    a,c=chips.forward
    p,q=dx*a+dy*c,dy*a-dx*c
    t=p-.006*np.sin(105*q)+.004*np.sin(58*p-67*q)
    ridge=.014*np.exp(-((t-.012)/.011)**2-(q/.032)**2)
    channel=-.009*np.exp(-((t+.007)/.008)**2-(q/.030)**2)
    if not v.phi:return (ridge+channel)*chips.roll
    swirl=np.hypot(x+.008*np.sin(54*y),y-.008*np.cos(61*x))
    crest=.5+.5*np.sin(267*swirl-2.*np.arctan2(y,x)+np.sin(90*x+34*y))
    seams=.0012*np.sin(413*x+129*y+2.*np.sin(178*y))+.00071*np.cos(763*y-448*x)
    return (ridge+channel)*chips.roll+v.phi*(.008*crest**3+seams)

def wet_wires(b,j,bulb,sleeves,wires,edits):
    v=b.v['wire']
    if v.ml<.012:
        edits.show(bulb,False)
        for sleeve in sleeves:edits.show(sleeve,False)
        return
    # Reserve part of the carried volume for the film enveloping the actual wire arcs.
    volume=v.ml*1.e-6*(.53 if j==0 else .47)
    reach=min(.047,b.wet_height['wire'])
    paths=[wire[wire[:,2]<=reach] for wire in wires]
    length=sum(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum() for pts in paths)
    film=min(.37*volume,length*np.pi*(.00152**2-.000675**2))
    outer=np.sqrt(.000675**2+film/(np.pi*max(1.e-8,length)))
    from pxr import Vt
    for k,(sleeve,pts) in enumerate(zip(sleeves,paths)):
        if len(pts)<2:
            edits.show(sleeve,False)
            continue
        edits.set(sleeve.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        edits.set(sleeve.GetCurveVertexCountsAttr(),[len(pts)])
        w=2*outer*(1+.18*np.cos(312*pts[:,2]+1.75*k)+.12*np.sin(670*pts[:,0]))
        edits.set(sleeve.GetWidthsAttr(),Vt.FloatArray.FromNumpy(w.astype(np.float32)))
        edits.show(sleeve,True)
    # An asymmetric hanging cusp and web caught between loops. Integrate radial sections
    # to fit exactly the remaining wet volume, independently for the two beaters.
    s=np.linspace(0,1,45)[:,None]
    a=np.arange(56)*2*np.pi/56
    extent=min(1.,(volume/3.8e-6)**.32)
    tip=(.003+v.peak*(.80-.13*j))*extent
    z=-tip+(tip+min(.035,reach)*extent)*s
    shape=(.001+np.sin(np.pi*s)**.82)*(.45+.78*s)
    profile=shape*(1.+.11*np.sin(5*a+9*s+j)+.059*np.cos(3*a+16*s)+.047*np.sin(11*a-11*s))
    area=np.pi*np.mean(profile**2,axis=1)
    rad=profile*np.sqrt((volume-film)/max(1.e-14,np.sum((area[1:]+area[:-1])*.5*np.diff(z[:,0]))))
    bend=(1-s)**4*(.004+.003*(1.-min(1.,v.peak/.019)))
    update(bulb,np.stack((rad*np.cos(a)+bend*(1-2*j),rad*np.sin(a)+.52*bend,z+np.zeros_like(rad)),-1),edits)

def smear(b,geo,shader,edits):
    v=b.v['smear']
    if v.ml<.004:
        edits.show(geo,False)
        return
    from pxr import Gf
    a=np.arange(96)*np.pi/48
    s=np.linspace(0,1,38)[:,None]
    # Use the measured head on the silicone face, including streaks of uneven height.
    reach=min(.051,max(.005,b.wet_height['smear']*1.12))
    z=s*reach*(.87+.065*np.sin(7*a)+.045*np.cos(17*a)+.02*np.sin(23*a))
    rx=np.interp(z,[0,.004,.029,.040,.054],[.009,.023,.026,.021,.006])
    ry=np.interp(z,[0,.004,.029,.040,.054],[.004,.005,.006,.005,.004])
    profile=(1.-s**4)*(.91+.23*np.cos(5*a+6*s)+.21*np.sin(12*a-3*s)+.12*np.cos(24*a+2*s))
    # Normal offset of the wet skin over the elliptical face, tapered at the wipe line.
    nx,ny=np.cos(a)/rx,np.sin(a)/ry
    length=np.hypot(nx,ny)
    area=2.*np.pi*np.mean(profile*np.hypot(rx*np.sin(a),ry*np.cos(a))*z[-1])
    d=profile*v.ml*1.e-6/area+.00008
    lip=np.exp(-s*22.)
    z-=lip*d*(.6+.42*np.sin(6*a))
    update(geo,np.stack((rx*np.cos(a)+nx*d/length,ry*np.sin(a)+ny*d/length,z),-1),edits)
    color=np.array([.096,.020,.009])*(1.+v.phi*1.84)
    edits.set(shader.GetInput('diffuseColor'),Gf.Vec3f(*map(float,color)))
