"""Shared surface and contact samples in local tissue coordinates, metres."""
from functools import lru_cache
from math import pi, sin, cos
import numpy as np

def stack(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1)

def rot(a):
    return np.array([[cos(a),sin(a),0],[-sin(a),cos(a),0],[0,0,1]])

def pitch(a):
    return np.array([[cos(a),0,-sin(a)],[0,1,0],[sin(a),0,cos(a)]])

def wedge_matrix(s,n):
    a=s.lean[n]
    roll=np.array([[1,0,0],[0,cos(a),sin(a)],[0,-sin(a),cos(a)]])
    return pitch(s.turn[n])@roll@rot(pi/4+int(n[2])*pi/2+s.yaw[n])

@lru_cache(None)
def white(i,j):
    # Both sides share the sampled outlines at the two cut meridians.
    scale=[1.,.982,1.018,.991][i]
    b=np.linspace(-pi/2,pi/2,31)[:,None]
    a=np.linspace(-pi/4,pi/4,17)
    theta=a+pi/4+j*pi/2
    R=(.0224*scale-.00057)*np.cos(b)*(1-.11*np.sin(b))
    R=R*(1+.012*np.cos(3*theta+i)*np.cos(b*2)+.006*np.sin(7*theta+5*b))
    return stack(R*np.cos(a),R*np.sin(a),.02745*np.sin(b)),b

@lru_cache(None)
def muscle(i,j):
    # Coherent oblique separation planes across the fillet.
    rng=np.random.default_rng(201+17*i)
    seam=np.linspace(-.0665,.0665,8)
    seam[1:-1]+=rng.uniform(-.0037,.0037,6)
    a=np.linspace(0,1,19)
    b=np.linspace(-1,1,25)[:,None]
    X=seam[j]*(1-a)+seam[j+1]*a
    x=X-(j-3)*.019 + .0035*(abs(b+.12)-.38)+.0016*np.sin(5*b+65*X+i)+.00058*np.sin(11*b-121*X)
    w=.024*(.92-.16*X/.0665+.06*np.sin(X*112+i)+.033*np.sin(X*242+i))
    y=w*b+.00125*np.cos(109*X+i)
    H=(.0193+.0021*np.cos(83*X+i)-.0036*X/.0665)*(1-.48*abs(b)**2.4)
    rng=np.random.default_rng(1111+i*7+j)
    torn=(.11+.09*rng.random())*(2*a-1)**4
    edge=.9+.09*np.sin(5*b+3*a+i+j)+.042*np.cos(10*b-11*a+i)
    u=.0012*np.sin(5*b+4*a+i+j)+.00055*rng.normal(size=x.shape)
    return x,y,H,a,b,torn,edge,u

@lru_cache(None)
def torn_coefficients(i,j):
    # Local fracture detail is constant. The contraction and height below
    # still depend on the instantaneous denaturation and the bond state.
    x,y,H,a,b,torn,edge,u=muscle(i,j)
    return (.0011*np.sin(6*b+a*3+j), .0015*np.sin(6*a+2*b+j),
            1-.05*np.cos(a*2*pi), .002*np.cos(b*3+a*5+j))

@lru_cache(64)
def loose_surface(i,j,cooked):
    # Shared read-only contact samples. Never cache the connected surface,
    # whose two edge heights are adjusted in place during peeling.
    local=make_flake(i,j,cooked,True)
    local.setflags(write=False)
    return local

def flake(i,j,cooked,loose):
    return loose_surface(i,j,cooked) if loose else make_flake(i,j,cooked,False)

def make_flake(i,j,cooked,loose):
    x,y,H,a,b,torn,edge,u=muscle(i,j)
    # Contraction on heating, curling of detached margins after shear.
    # Intact fibres contract about the parent axis. Local contraction about
    # each flake's centre opens a spurious gap before the fork arrives.
    offset=0. if loose else (j-3)*.019
    x=x-.035*cooked*(x+offset)
    y=y*(1-.056*cooked)
    if loose:
        dx,dy,scale,dz=torn_coefficients(i,j)
        x=x*edge+dx
        y=y*(1-torn)+dy
        z=(H*(1-.112*cooked)*scale+u*.52)*(1.055-torn)+u*.52+dz
    else:
        # Low relief at the myosepta. Adjacent edges have the same height.
        X=x+offset
        fine=.00021*np.sin(535*X+9*b+i)+.00014*np.sin(992*X-21*b+i)
        z=H*(1-.112*cooked)+fine+(.20*u+.00022)*np.sin(pi*a)**2
    return stack(x,y,z)

def envelope(s,n):
    """Samples at the same zero as the rendered mesh, including the cut edges."""
    if n[0]=='W':
        v=white(int(n[1]),int(n[2]))[0]@wedge_matrix(s,n)
        v[:,:,2]-=v[:,:,2].min()
        return v.reshape(-1,3)
    if n[0]=='F':
        v=flake(int(n[1]),int(n[2]),s.heat.flake,n in s.separated)@rot(s.yaw[n])
        v[:,:,2]=0.
        return v.reshape(-1,3)
    return np.zeros((1,3))
