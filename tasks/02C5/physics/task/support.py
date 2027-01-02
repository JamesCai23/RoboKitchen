"""Pitch-plane counter contact of detached, drained halves. SI units."""
from math import sin,cos
import numpy as np

# /World/Suite/surface and /World/Suite/smoke1. The quartz veneer is
# 0.15 mm higher than the structural slab underneath.
STONE=.89015007
PANEL=.78270006
# x, y, pitch magnitude, free gap. Separate landing strips so the halves
# can rock independently without contacting the toast, tool cups or panel.
LANDINGS=(
    ((.687,-.594,1.25,.0031),(.719,-.530,1.18,.0040)),
    ((.682,-.464,1.27,.0042),(.722,-.396,1.23,.0034)),
    ((.693,-.331,.92,.0035),(.720,-.277,.54,.0041)),
    ((.685,-.221,.81,.0044),(.715,-.166,.63,.0033)),
)

def silhouette(vertices):
    # Pitch is the sole rotational DOF. Projection of the convex hull
    # preserves the lowest actual vertex at every attainable orientation.
    points=sorted(set(zip(vertices[:,0].tolist(),vertices[:,2].tolist())))
    def chain(order):
        out=[]
        for x,z in order:
            while len(out)>1:
                a,b=out[-2];u,v=out[-1]
                if (u-a)*(z-b)>(v-b)*(x-a):break
                out.pop()
            out.append((x,z))
        return out[:-1]
    return np.array(chain(points)+chain(reversed(points))).T.copy()

class Rocker:
    def __init__(self,i,d,r,vertices):
        self.x,self.z=silhouette(vertices)
        self.ylo,self.yhi=vertices[:,1].min(),vertices[:,1].max()
        # Approximate centroid of rind + drained pulp or a thin shell,
        # inertia about that centroid per kg, friction and rolling resistance.
        self.offset=d*r*((1.35+.04*i)*.416 if i<2 else 1.30*.465)
        self.inertia=((.67 if i<2 else .73)*r)**2
        self.mu=.58 if i<2 else .42
        self.patch=.00082 if i<2 else .00037
        self.visc=.00062 if i<2 else .00032
        self.compliance=.00018 if i<2 else .000026
        self.cached=None
        self.initial=None
        self.low=float('inf')
        self.peak=0.
        self.first_contact=None
        self.work=0.
        self.normal=self.horizontal=self.lateral=self.moment=0.
        x,y,a,gap=LANDINGS[i][int(d>0)]
        self.target=np.array([x,y,STONE+gap-self.foot(d*a)[1],d*a])

    def foot(self,a):
        if a!=self.cached:
            c,s=cos(a),sin(a)
            z=self.z*c-self.x*s
            x=self.x*c+self.z*s
            j=z.argmin()
            # Finite pressure patch. Rind and stalk can share the support
            # within 0.18 mm elastic relief, eggshell within 26 microns.
            near=x[z<=z[j]+self.compliance]
            self.geom=(float(min(max(c*self.offset,near.min()),near.max())),
                       float(z[j]),float(x.min()),float(x.max()))
            self.cached=a
        return self.geom

    def observe(self,q,v):
        x,z,lo,hi=self.foot(float(q[3]))
        return dict(gap_m=q[2]+z-STONE,min_gap_m=self.low,side_gap_m=PANEL-q[0]-hi,
            x_m=[q[0]+lo,q[0]+hi],y_m=[q[1]+self.ylo,q[1]+self.yhi],
            roll_rad=q[3]-self.initial[3],dx_m=q[0]-self.initial[0],pitch_rate=v[3],
            reaction_N=self.normal,tangent_N=self.horizontal,lateral_N=self.lateral,rolling_Nm=self.moment,
            peak_N=self.peak,first_hit_s=self.first_contact,loss_J=self.work)

    def step(self,k,q,v,m,h,f):
        if self.initial is None:self.initial=q.copy()
        a,w=float(q[3]),float(v[3])
        px,pz,_,_=self.foot(a)
        gap=float(q[2])+pz-STONE
        self.low=min(self.low,gap)
        cx,cz=self.offset*cos(a),-self.offset*sin(a)
        rx,rz=px-cx,pz-cz
        # Transform from the material origin on the cut to its mass centre.
        # Backward difference cancels the preceding finite rotation exactly.
        ux=float(v[0])+(cx-self.offset*cos(a-h*w))/h
        uz=float(v[2])+(cz+self.offset*sin(a-h*w))/h
        free=uz-9.81*h
        J=self.inertia
        skin=.000004+min(.000035,.000012*abs(w))
        limit=(skin-gap)/h
        jt=jn=roll=0.
        omega=w
        if free-rx*w<limit:
            # Inelastic normal impulse, Coulomb tangential impulse and a
            # bounded rolling moment. Solve using the full off-centre arm.
            # Refine the normal constraint for the actual rotating support.
            bias=limit
            for _ in range(4):
                momentum=J*w-rz*ux+rx*(free-bias)
                radius=J+rx*rx+rz*rz
                guess=momentum/radius
                n=max(0.,bias+rx*guess-free)
                resistance=n*(self.patch+min(.0035,self.visc*abs(guess)))
                roll=-max(-resistance,min(resistance,momentum))
                omega=(momentum+roll)/radius
                jn=max(0.,bias+rx*omega-free)
                jt=-ux-rz*omega
                if abs(jt)>self.mu*jn:
                    ratio=self.mu if jt>0 else -self.mu
                    omega=(J*w+roll+(rz*ratio-rx)*(bias-free))/(J+rx*(rx-rz*ratio))
                    jn=max(0.,bias+rx*omega-free)
                    jt=ratio*jn
                # Revise for a change of the lowest vertex during the step.
                znew=self.foot(a+h*omega)[1]
                bias=limit+(pz-znew-self.offset*sin(a+h*omega)-cz)/h-rx*omega
            if jn>0:
                if self.first_contact is None:self.first_contact=f.t
                # Subtract the potential change. A static contact does no work.
                self.work+=.5*m*max(0.,ux*ux+uz*uz+J*w*w-2*9.81*h*(free+jn)-
                                 ((ux+jt)**2+(free+jn)**2+J*omega*omega))
        limit_y=max(0.,(self.mu*jn)**2-jt*jt)**.5
        self.lateral=m*max(-limit_y,min(limit_y,-float(v[1])))/h
        self.horizontal=m*jt/h
        self.normal=m*jn/h
        self.moment=m*roll/h
        self.peak=max(self.peak,self.normal)
        if jn>0 and (abs(uz-rx*w)>.0001 or abs(w)>.006):
            f.contacts.append((k,'quartz',[self.horizontal,self.lateral,self.normal],
                [q[0]+px,q[1],STONE],h,abs(uz-rx*w),abs(ux+rz*w)))
        # PhysX advances the original material origin. Return accelerations
        # only, including the angular contribution to that origin's motion.
        vx=ux+jt-(self.offset*cos(a+h*omega)-cx)/h
        vz=free+jn-(-self.offset*sin(a+h*omega)-cz)/h
        return (vx-v[0])/h,(vz-v[2])/h+9.81,(omega-w)/h
