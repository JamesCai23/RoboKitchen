"""Meshes sampled from the cream/foam interface and from the measured chip arrivals."""
import numpy as np
from . import height as kernels
from .service import depth,radius

def update(geo,xyz,edits,faces=None):
    from pxr import Vt
    if not isinstance(xyz,Vt.Vec3fArray):
        xyz=Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz,dtype=np.float32).reshape(-1,3))
    edits.set(geo.GetPointsAttr(),xyz)
    if faces is not None:
        idx=np.ascontiguousarray(faces,dtype=np.int32).reshape(-1,4)
        edits.set(geo.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(idx),4,np.int32)))
        edits.set(geo.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(idx.ravel()))
    if geo.GetVisibilityAttr().Get()!='inherited':edits.show(geo,True)

def flake_geometry(top,surface):
    # Each landing appends to this cup. Repack only the new suffix.
    # Flying fragments still use their individual fresh coordinates.
    landed=len(top.landed)
    n=landed+sum(len(row[4]) for row in top.falling)
    if not n:return None
    if not hasattr(surface,'strip_data') or n>len(surface.strip_data):
        surface.strip_data=np.empty((max(256,2*n),3))
        surface.bonded=0
    data=surface.strip_data[:n]
    if landed>surface.bonded:
        data[surface.bonded:landed]=top.landed[surface.bonded:]
    surface.bonded=landed
    heights=np.empty(n-landed)
    k=landed
    for pts,_,z,_,mass,_ in top.falling:
        end=k+len(mass)
        data[k:end,:2]=pts
        data[k:end,2]=mass
        heights[k-landed:end-landed]=z
        k=end
    rnd=np.random.default_rng(1939+top.i).uniform(-1.,1.,(n,5))
    points=np.empty((n,6,4,3),np.float32)
    probes=np.empty((2,5,n),np.float64)
    shape=np.empty((3,n,24),np.float64)
    faces=np.empty((n*22,4),np.int32)
    kernels.lib.strip_layout(n,data,rnd,np.linspace(-.5,.5,6),points,faces,probes,shape)
    return points,faces,probes,shape,heights,np.empty(50*n)


_ang=np.arange(24)*2*np.pi/24
_t=np.linspace(-1,1,13)[:,None]
_section=np.sqrt(1-_t*_t)
_lobes=.995+.048*np.sin(_ang*3-2*_t)+.10*_t
_cs,_sn=np.cos(_ang),np.sin(_ang)

def ribbon(geo,b,shader,edits,cache):
    if not b.parcels:
        edits.show(geo,False)
        return
    points=[]
    t=_t
    v=b.parcels[0]['vol']
    color=(.91,.84,.69) if v.g[3] else (.17,.051,.025) if v.g[2] else (.94,.89,.79) if v.g[0] else (.74,.53,.24)
    from pxr import Gf
    if cache.get('flow_color')!=color:
        edits.set(shader.GetInput('diffuseColor'),Gf.Vec3f(*color))
        cache['flow_color']=color
    for piece in b.parcels:
        x,y,z=piece['xyz']
        h=min(.019,.008+abs(piece['vz'])*.009)
        r=np.sqrt(piece['vol'].ml*1.e-6*3/(4*np.pi*h))
        ring=r*_section*_lobes
        points.append(np.stack([x+ring*_cs,y+ring*_sn+.001*t*t,
                                z+np.broadcast_to(t*h,ring.shape)],-1))
    faces=None
    if cache.get('flow_count')!=len(points):
        j=np.arange(len(points)*13*24,dtype=np.int32).reshape(-1,13,24)
        k=np.roll(j,-1,axis=2)
        faces=np.stack([j[:,:-1],k[:,:-1],k[:,1:],j[:,1:]],-1)
        cache['flow_count']=len(points)
    update(geo,np.concatenate(points),edits,faces)


def glass_geometry(surface,top,v):
    n,na,rows=surface.u.size,surface.n,surface.side_count
    if not hasattr(surface,'scratch'):
        if surface.p.shape!=(n+na*rows,3) or surface.cos.size!=n or surface.sin.size!=n:
            raise ValueError('invalid glass grid')
        surface.scratch=np.empty(11*(n+37*104)+rows*na)
        a=np.arange(104)*2*np.pi/104
        u=np.linspace(.0001,1.,37)[:,None]
        p,q=u*np.cos(a),u*np.sin(a)
        surface.cream_grid=np.stack((p,q,top.relief(p,q)))
        surface.base_key=surface.cream_key=surface.flake_cache=None
    h=depth(v.ml,surface.shape)
    r=radius(h,surface.shape)-.00035
    drops=np.ascontiguousarray(v.drops,np.float64).reshape(-1,5)
    center,rx,ry,c,s=v.footprint if v.footprint is not None else ((0.,0.),1.,1.,1.,0.)
    params=np.array([h,r,2.40*top.i+.71,v.peak,v.phi,v.indent,v.sag if v.footprint is not None else 0.,
                     *center,rx,ry,c,s,surface.phase[0],*top.center,top.rx,top.ry,top.c,top.s,top.turn,top.h])
    # Cache terms independent of air, sag and probe compression only when
    # the material coordinates and deposit inputs are exactly unchanged.
    key=(top.i,h,r,v.peak,v.indent!=0.,drops.tobytes())
    reuse=surface.base_key==key
    if not reuse:
        height=.004+np.linspace(1.-1/rows,0.,rows)*h
        surface.wall=np.concatenate((height,radius(height-.004,surface.shape)-.00023,surface.a[:na]))
    cream_key=tuple(params[14:20]) if top.h else None
    cream=np.empty((73,104,3),np.float32) if top.h else np.empty(0,np.float32)
    # Bonded chips are append-only. In flight, rebuild from this tick's
    # positions, masses and heights. Reevaluate the contact plane every time.
    cache=surface.flake_cache
    fixed=not top.falling and cache is not None and len(top.landed)==len(cache[0])
    if not fixed:
        cache=flake_geometry(top,surface)
        surface.flake_cache=None if top.falling else cache
    if cache:
        points,faces,probes,shape,heights,grid=cache
        if len(points)!=len(top.landed)+len(heights):raise ArithmeticError('chip count mismatch')
    else:
        points=np.empty(0,np.float32)
        probes=shape=heights=grid=np.empty(0)
    # The five relief samples at a bonded chip change only with the
    # cream footprint, turn or height. Recalculate loaded z and slope below.
    relief_key=tuple(params[14:22])
    reuse_relief=fixed and relief_key==getattr(surface,'relief_key',None)
    kernels.lib.vessel(n,na,rows,len(drops),params,drops,surface.u,surface.cos,surface.sin,
        surface.wall,surface.scratch,int(reuse),surface.p,surface.cream_grid,cream,
        int(reuse and cream_key==surface.cream_key),len(points),len(top.landed),
        probes,shape,heights,points,int(reuse and fixed),grid,int(reuse_relief))
    surface.relief_key=relief_key
    surface.base_key,surface.cream_key=key,cream_key
    return (cream if top.h else None),((points,faces) if cache else None)
