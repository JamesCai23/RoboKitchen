"""Separate portions resting on a prepared main layer.

When two wet faces share a load, an effective contact area transfers heat
between their surface nodes. The same area shades the lower face. The model
uses no fixed attachment, contact override or force on the ingredients.
"""
from __future__ import annotations
import math
import numpy as np

from ..bodies import Part

CASES = {'04C5','05C1'}


def layout(key):
    if key=='04C5':
        p = [Part('ENLeekBed',594.,.101,.022,(.95,.85,.51),'leek_bed')]
        for i in range(2):
            p.append(Part(f'ENTrayFillet{i}',150.,.037,.030,(.99,.38,.19),'tray_fillet'))
        return p,np.array([[0.,0.,.0118],[-.036,.003,.0386],[.036,-.003,.0386]])
    if key!='05C1':
        raise ValueError(key)
    p = [Part('ENChickenStew',2240.,.126,.048,(.81,.16,.09),'chicken_stew')]
    pos = [[0.,0.,.0248]]
    for i,(x,y) in enumerate([(-.090,-.035),(-.035,-.043),(.024,-.042),(.085,-.033),
                              (-.083,.035),(-.025,.040),(.036,.034),(.094,.036)]):
        p.append(Part(f'ENParmesanDumpling{i}',45.,.023,.040,(1.,.85,.57),'dumpling'))
        pos.append([x,y,.0696])
    return p,np.array(pos)


def exchange(names,xyz,temperatures,radii,grams,contacts,dt):
    """Compute signed joules, supported paths and sheltered area from raw contact."""
    n=len(names)
    direct=[contacts.get('/'.join(sorted(('ENMix',name))),0.)>1.e-9 for name in names]
    support=['ENMix' if direct[i] else None for i in range(n)]
    flux=[0.]*n
    shield=[0.]*n
    if n<2 or names[0] not in ('ENLeekBed','ENChickenStew'):
        return flux,support,shield
    for i in range(1,n):
        pair='/'.join(sorted((names[0],names[i])))
        j=contacts.get(pair,0.)
        if j<=1.e-9 or xyz[i][2]<=xyz[0][2]:
            continue
        if direct[0] and not direct[i]:
            support[i]=names[0]
        if dt<=0:
            continue
        # The pressure fraction saturates at a static body weight. 58% is
        # the nominal contact patch of a flattened 45 g dumpling.
        load = min(1.,j/(grams[i]*.001*9.81*dt))
        factor = .58 if names[0]=='ENChickenStew' else .82
        area = math.pi*radii[i]**2*factor*math.sqrt(load)
        heat = 95.*area*dt*(temperatures[0]-temperatures[i])
        shield[0] += area
        flux[i] += heat
        flux[0] -= heat
    return flux,support,shield


def mesh(p,i):
    from robokitchen.english.cook.bridge.mesh import _surface
    if p.group=='tray_fillet':
        from . import fillet_surface
        return fillet_surface.shape(i)
    a=np.arange(80)*2.*math.pi/80
    if p.group=='dumpling':
        x,y=np.cos(a),np.sin(a)
        wrinkle = .026*np.sin(8.*a+i)+.02*np.sin(5.*a+i*.19)+.014*np.sin(21.*a-.34)
        rings=[]
        for t in np.linspace(-.999,.999,47):
            r=.023*np.sqrt(1.-t*t)*(1.+wrinkle)
            z=np.maximum(-.5,.575*t-.075+.014*np.cos(7.*a+i)*np.cos(t*15))
            rings.append(np.c_[x*r,y*r,.04*z])
    else:
        hw,hd=(.094,.094) if p.group=='leek_bed' else (.141,.095)
        x,y=(np.sign(q)*np.abs(q)**.26 for q in (np.cos(a),np.sin(a)))
        rings=[]
        shape=[(.07,-.5),(.9,-.5),(.979,-.45),(1.,-.1),(1.,.38),(.977,.49)]
        shape += [(r,.5) for r in np.linspace(.955,.01,55)]
        for r,z in shape:
            # Cohesive cooked lower layer. The upper surface is essentially
            # level to support loose portions. Texture follows local geometry.
            grain=.00028*np.sin(36.*r*x)*np.cos(48.*r*y+3.*x) if z>.42 else 0.
            rings.append(np.c_[r*hw*x,r*hd*y,p.height*z+0.*x+grain])
    rings=np.asarray(rings)
    v,f=_surface(rings)
    if p.group=='dumpling':
        hull=rings[::2,::4,:].reshape(-1,3)
    else:
        hull=rings[[0,1,2,3,4,5,6,14,35,-1],::4,:].reshape(-1,3)
    return v,f,hull


def colours(p,i):
    x,y,z=p.xyz.T
    rng=np.random.default_rng(4862+i)
    base=np.tile(p.rgb,(len(x),1))
    grain=np.sin(151.*x+342.*y)*np.cos(272.*x-60.*y)
    if p.group=='chicken_stew':
        base[(grain<-.68)&(z>.013)]=[.90,.43,.17]
        base[(grain>.62)&(z>.013)]=[.72,.084,.038]
    if p.group=='leek_bed':
        for cx in np.linspace(-.070,.070,5):
            for cy in np.linspace(-.069,.069,5):
                r=np.hypot(x-cx-rng.normal(0,.002),y-cy-rng.normal(0,.002))
                base[(r<.016)&(z>.004)]=[.97,.83,.44]
                base[(r>.014)&(r<.016)&(z>.004)]=[.73,.49,.19]
        base[(grain>.46)&(z>.004)]=[.51,.62,.17]
    dye=p.brown*np.clip(.75+.35*z/p.height,0.,1.)
    shade=(1.-dye[:,None])*base+dye[:,None]*[.49,.245,.061]
    return np.clip(shade*(1.+grain*.057+rng.normal(0.,.036,len(z)))[:,None],0.,1.)**2.2
