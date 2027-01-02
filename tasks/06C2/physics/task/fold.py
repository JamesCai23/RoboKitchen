"""Plane strain plastic roll-over made by a pad advancing from the loose edge.
The flat, curved and inverted runs are one arclength-parametrized strip.
"""
import numpy as np

class Turn:
    h=.018
    width=.142
    nose=.0159
    def __init__(self,mass):
        self.L=mass*.001/(1150*self.width*self.h)
        self.start=-.75*self.L
        self.dx=0.
        self.maxtravel=(self.L+np.pi*self.h/2)/2-self.h
        self.force=self.work=self.peak=0.

    @property
    def theta(self):
        return min(np.pi, self.dx/(self.h*.48))

    def contact(self,t,board,dt):
        x,y,z=t.p-board
        overlap=x+self.nose-(self.start+self.dx)
        self.force=0.
        if overlap<=0 or abs(y)>self.width*.5 or z>=self.h:return 0.
        # Stiff pad pushing a yielded edge, including board drag.
        f=min(12.,1550*overlap)
        t.v[0]-=f*dt/(t.tare*.001)
        self.force=f
        self.peak=max(self.peak,f)
        adv=min(self.maxtravel-self.dx,overlap,dt*max(0,f-1.65)/17.)
        self.dx+=adv
        self.work+=adv*f
        return adv*f

    def section(self,s,eta):
        # Positive eta is the upper face on the board, the lower face after turning.
        r=self.h/2
        front=self.start+self.dx+self.h*np.sin(min(np.pi/2,self.theta))
        u=front-self.start-s
        a=np.clip(u/r,0,self.theta)
        extra=np.maximum(0,u-r*a)
        radius=r*(1-eta)
        x=front-np.minimum(0,u)-radius*np.sin(a)-extra*np.cos(a)
        z=self.h-radius*np.cos(a)+extra*np.sin(a)
        return x,z

    def state(self):
        start=self.section(0.,0.)
        end=self.section(self.L,0.)
        return dict(edge_xz_m=start,far_xz_m=end,angle_rad=self.theta,
                    contact_N=self.force,peak_N=self.peak,work_J=self.work,
                    travel_m=self.dx,layer_overlap_m=max(0,start[0]-self.section(self.dx+self.h,0.)[0]) if self.theta>np.pi/2 else 0.)

    def draw(self,s,b,board,T):
        from .surface import xyz,noise,ramp,RAW
        from .pastry import gridfaces
        # Stretching under the later pin conserves volume in both layers.
        squeeze=min(1., b.thick/(2*self.h)) if self.theta>=np.pi-.001 else 1.
        expansion=np.sqrt(b.dough*.001/(1150*self.width*self.h*self.L*squeeze))
        u=np.linspace(0,self.L,159)[:,None]
        y=np.linspace(-1.,1.,51)[None,:]
        def points(u,y,eta):
            x,z=self.section(u,eta)
            grain=noise(u*39,y*2,4)
            return board+xyz(expansion*(x+.0006*grain),expansion*y*(.5*self.width+.002*grain),
                             squeeze*z*(1+.028*grain))
        def surface(v):
            tint=noise(123*v[...,0],133*v[...,1]+51*v[...,2],5)
            s.add('Dough',v,gridfaces(*v.shape[:2]),ramp(RAW,1+.18*tint),T)
        for side in (-1,1):
            surface(points(u,y,side))
            surface(points(u,side,np.linspace(-1,1,9)[None,:]))
            surface(points(self.L if side>0 else 0.,y,np.linspace(-1,1,9)[:,None]))
