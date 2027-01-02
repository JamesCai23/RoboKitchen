"""Two driven bamboo tips in SI units, with unilateral compliance and Coulomb limits."""
import numpy as np
from math import sin,cos,pi
def rotate(r,a):
    x,y,z=r
    return np.array([x,y*cos(a)-z*sin(a),y*sin(a)+z*cos(a)])
def smooth(x):
    t=min(1.,max(0.,x))
    return t*t*(3-2*t)
def stroke(a,goal,u,high):
    # approach, pinch, lift, traverse and roll, set down, open, withdraw
    x=a+(goal-a)*smooth((u-.32)/.36)
    x[2]=a[2]+(high-a[2])*smooth((u-.145)/.18)+(goal[2]-high)*smooth((u-.68)/.17)
    return x

class Sticks:
    def __init__(self):
        self.tips=np.zeros((2,3))
        self.forces=np.zeros((2,3))
        self.normal=np.zeros(2)
        self.depth=np.zeros(2)
        self.grip=-1
        self.work=0.
        self.impulse=0.
        self.noise=0.
        self.angle=0.
        self.tick()
    def tick(self):
        self.noise=0.
        self.normal.fill(0.)
        self.forces.fill(0.)
        self.depth.fill(0.)
        self.grip=-1
    def contact(self,b,f,j,goal,roll,dx,cy,r,seat,dt):
        herb=j>=6
        self.grip=j
        u=b.u
        high=1.114 if b.tag in ('flip','glaze') else 1.158
        center=stroke(b.a[j],goal,u,high)
        # Angular encoder on the fixture, independent of the food's response.
        theta=0. if herb else b.a0[j]
        self.angle=theta+roll*smooth((u-.338)/.325)
        angle=0. if herb else b.angle[j]
        w=0. if herb else b.w[j]
        closing=smooth((u-.074)/.053)-smooth((u-.872)/.048)
        center[2]+=.085*(1-smooth(u/.073)+smooth((u-.92)/.08))
        if b.failure=='miss':center[0]-=.065
        # At the intact neck, both tips land at the edge of the curved skin.
        k,damp,mu,limit=(95.,.36,.83,.26) if herb else (875.,3.35,.84,2.65)
        radius=.00195
        squeeze=.00130 if herb else .00192
        separation=.0055*(1.-closing)-squeeze*closing
        lever=0.
        for n,side in enumerate((-1,1)):
            patch=(dx,cy+side*r,seat)
            offset=rotate(patch,angle)
            desired=rotate(patch,self.angle)
            normal=rotate((0,side,0),angle)
            tip=center+desired+rotate((0,side*(radius+separation),0),self.angle)
            vt=(tip-self.tips[n])/dt if b.local or u>1/(12*b.n)+1e-7 else np.zeros(3)
            self.tips[n]=tip
            err=tip-(b.p[j]+offset)
            depth=radius-float(err@normal)
            tangent=err-normal*(radius-depth)
            self.depth[n]=depth
            before=self.normal[n]
            self.normal[n]=0.
            self.forces[n]=0.
            if depth<=0 or depth>.010 or tangent@tangent>.010**2:continue
            rel=vt-b.v[j]-w*np.array([0.,-offset[2],offset[1]])
            vn=float(rel@normal)
            load=min(limit,max(0.,k*depth-damp*vn))
            shear=.88*k*tangent+damp*(rel-normal*vn)
            shear*=min(1.,mu*load/(float(shear@shear)**.5+1.e-12))
            force=shear-load*normal
            self.normal[n]=load
            self.forces[n]=force
            f[j]+=force
            lever+=offset[1]*force[2]-offset[2]*force[1]
            self.noise+=max(0.,load-before)*abs(vn)*dt+abs(float(shear@rel))*dt
            self.work+=float(force@vt)*dt
            self.impulse+=load*dt
        if not herb:b.torque[j]+=lever
    def record(self):
        return dict(body=self.grip,center_m=self.tips,angle_rad=self.angle,compression_m=self.depth,
                    normal_N=self.normal,force_N=self.forces,reaction_N=-self.forces,
                    normal_impulse_Ns=self.impulse,work_J=self.work,friction_J=self.noise)
