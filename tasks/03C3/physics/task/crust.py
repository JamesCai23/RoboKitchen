"""Baked bread. Same seeded metric profile for the cut structure, wetted edge and clearance."""
import numpy as np
from plan import crumb_outline,crumb_bottom

N_THETA=288

def loaf(i):
    rng=np.random.default_rng(49530+i)
    a=np.arange(N_THETA)*2*np.pi/N_THETA
    cx,cy=crumb_outline(i,a)
    r=np.linspace(.00015,1,72)[:,None]
    x,y=r*cx,r*cy
    # The larger gas pockets tear through the more numerous small cells.
    # Elongation varies with the pull and with the compression near the rind.
    void=np.zeros_like(x)
    for count,lo,hi in [(36,.0015,.0039),(178,.00045,.0014),(300,.00020,.00074)]:
        for _ in range(count):
            u,v=rng.uniform([-.034,-.029],[.034,.029])
            axis=rng.uniform(-1.5,1.5);c,s=np.cos(axis),np.sin(axis)
            h=rng.uniform(lo,hi);k=h*rng.uniform(.42,1.18)
            window=(abs(x-u)<h*3)&(abs(y-v)<h*3)
            xx=x[window]-u;yy=y[window]-v
            d=((c*xx-s*yy)/h)**2+((s*xx+c*yy)/k)**2
            void[window]+=np.exp(-d**1.3)*rng.uniform(.55,1.15)
    void=np.minimum(1.3,void)*np.clip((1-r)*13,0,1)
    grain=rng.normal(0,1,x.shape)*np.minimum(1,5*r)
    stretch=np.sin(1493*x+8*np.sin(179*y+i)+267*y)
    tear=.5*np.sin(267*x+201*y+i)+.32*np.cos(530*y-399*x)+.18*stretch
    # Irregular toast contact patches across the exposed torn face.
    toast=np.zeros_like(x)
    for _ in range(13+i):
        u,v=rng.uniform([-.033,-.027],[.034,.027])
        h,k=rng.uniform(.0017,.0057,2)
        toast+=np.exp(-((x-u)/h)**2-((y-v)/k)**2)
    toast=np.clip((toast+.23*tear+.08*grain-.08)*.92,0,1)
    rind=np.clip((r-.84+.035*tear+.014*grain)*7.8,0,1)
    # At the dip edge the underside coordinate stays on the mechanical contour.
    z=.014+.0008*i+.0011*np.sin(131*x+80*y+i)+.0013*tear+.00022*grain-.0041*void
    z+=.0011*rind-.00085*toast
    top=np.stack([x,y,z],-1)
    crumb=np.array([.65,.402,.165])*(1+.14*tear+.084*grain+.042*stretch)[...,None]
    crumb*=np.exp(-void[...,None]*[1.2,1.45,1.75])
    crumb*=np.exp(-toast[...,None]*[1.65,2.52,3.6])
    v=np.linspace(0,1,34)[1:-1,None]
    noise=rng.normal(0,1,(len(v),len(a)))
    fissure=np.sin(19*a+2.5*v+i)+.62*np.cos(29*a-9*v)+.33*np.sin(78*a+2.7*np.sin(13*v))
    shelf=np.sin(np.pi*v)
    swell=1+shelf*(.014+.011*fissure+.0047*noise)
    side=np.stack([cx*swell,cy*swell,z[-1]*(1-v)+crumb_bottom(cx)*v],-1)
    baked=np.clip(.58+.27*np.sin(8*a+i+v*3)+.11*np.cos(15*a-5*v)+.16*fissure+.091*noise,.1,1.4)
    crust=np.array([.375,.116,.022])*baked[...,None]**[1.,1.32,1.42]
    crumb=crumb*(1-rind[...,None])+crust[:1]*rind[...,None]
    b=np.linspace(1,.0001,19)[:,None]
    base=np.stack([cx*b,cy*b,crumb_bottom(cx*b)],-1)
    underside=np.broadcast_to(crust[-1:],base.shape)*(.62+.32*b[...,None])
    return np.concatenate([top,side,base]),np.clip(np.concatenate([crumb,crust,underside]),.001,1),base
