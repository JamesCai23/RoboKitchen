"""Small, flexible compound sprigs relative to the carried garnish."""
import numpy as np
from functools import lru_cache
from .model import A, Z


def advance(c,dt,previous):
    # First bending mode about a sagged rest state. Carriage impulse
    # enters only through actual velocity changes, including landing.
    dv=c.side.v-previous
    c.sprig_rate-=dv
    c.sprig_rate-=dt*(540*c.sprig+26*c.sprig_rate)
    c.sprig=np.clip(c.sprig+dt*c.sprig_rate,-.006,.006)


@lru_cache(None)
def plant(i,grid):
    # Store the same seeded leaf parameters in node order. Deformation,
    # leaf margins and stem cross-sections still follow the current impulse.
    g=np.random.default_rng(551+i)
    spans=[]
    flex=[]
    leaves=[]
    faces=[]
    twigs=[]
    base=0
    for shoot in range(4):
        t=np.linspace(0.,1.,23)[:,None]
        start=A(g.uniform(-.029,.029),g.uniform(-.009,.005),g.uniform(.0002,.0006))
        end=A(g.uniform(-.032,.032),g.uniform(.002,.017),g.uniform(.010,.031))
        curve=A(g.uniform(-.007,.007),g.uniform(-.003,.006),g.uniform(-.004,.006))
        flex.append(g.uniform(.52,1.15))
        spans.append((1-t)*start+t*end+np.sin(np.pi*t)*curve)
        twigs.append(grid(7,23)+base)
        base+=7*23
        phi=g.uniform(0,2*np.pi)
        for k,node in enumerate([9,14,19,22]):
            theta=phi+2.45*k+g.uniform(-.42,.42)
            direction=A(np.cos(theta),np.sin(theta),0.)
            side=A(-direction[1],direction[0],0.)
            length=g.uniform(.013,.025)
            width=length*g.uniform(.42,.63)
            roll=g.uniform(-.98,.98)
            pitch=g.uniform(-.002,.015)
            # The terminal blade broadens away from the attachment,
            # twists along its midrib and droops under its own weight.
            u,s=np.meshgrid(np.linspace(-1,1,15),np.linspace(0,1,21))
            half=width*np.sin(np.pi*s)**.51*(.62+.65*s)
            half*=1+.085*np.sin(15*s+u+phi)+.05*np.cos(24*s+4*u)
            x=half*u
            y=length*s+.0015*np.sin(9*s+phi)*s*u
            twist=roll+g.uniform(-.82,.82)*s
            h=(pitch*s-g.uniform(.003,.012)*s**2+.003*np.sin(np.pi*s)
               +.0015*u*u*np.sin(np.pi*s)+.00036*np.sin(12*s+3*u)*np.abs(u))
            leaves.append(side*(x*np.cos(twist))[...,None]+direction*y[...,None]+Z*(h+x*np.sin(twist))[...,None])
            faces.append(grid(15,21,False)+(4*shoot+k)*315)
            twigs.append(grid(7,14)+base)
            base+=7*14
    return (np.stack(spans),np.array(flex),np.stack(leaves).reshape(4,4,21,15,3),
            (.35*s[...,None]),t*t,np.concatenate(faces),np.concatenate(twigs))

def tubes(paths,r):
    a=np.arange(7)*np.pi*2/7
    tangent=np.gradient(paths,axis=-2)
    tangent/=np.maximum(1e-10,np.linalg.norm(tangent,axis=-1,keepdims=True))
    cross=np.cross(tangent,Z)
    cross/=np.maximum(1e-10,np.linalg.norm(cross,axis=-1,keepdims=True))
    n=np.cross(cross,tangent)
    return paths[...,None,:]+r*(np.cos(a)[:,None]*n[...,None,:]+np.sin(a)[:,None]*cross[...,None,:])

def group(c,i,grid,combine):
    spans,factor,leaves,s,t2,faces,twigs=plant(i,grid)
    origin=c.side.p-.014*Z
    flex=factor[:,None]*c.sprig
    def bound(v):
        v[...,1]=np.maximum(-.011,v[...,1])
        v[...,2]=np.maximum(.00022,v[...,2])
        return v
    spine=bound(spans+t2*flex[:,None,:])
    starts=spine[:,[9,14,19,22],None,None,:]
    pts=starts+leaves+flex[:,None,None,None,:]*s
    for ax,mid,span in [(0,0.,.041),(1,.006,.0195)]:
        d=pts[...,ax]-starts[...,ax]
        room=np.maximum(.002,span+np.sign(d)*(mid-starts[...,ax]))
        pts[...,ax]=starts[...,ax]+room*np.tanh(d/room)
    pts=bound(pts)+origin
    stems=np.concatenate((tubes(spine+origin,.00056).reshape(4,-1,3),
                          tubes(pts[:,:,:14,7],.000166).reshape(4,-1,3)),axis=1)
    return (pts.reshape(-1,3),faces),(stems.reshape(-1,3),twigs)
