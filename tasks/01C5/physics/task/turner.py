"""Slotted wedge. Coordinates are anchored at the sharpened leading edge.
The heel points down local -Y. The loading face is the Z=0 plane.
"""
import numpy as np
from math import sin,cos,pi,sqrt
from .contact import reach, head, length
from .accel import distance
width=.060
tine=.0011

def frame(yaw,pitch):
    cy,sy=cos(yaw),sin(yaw)
    cp,sp=cos(pitch),sin(pitch)
    return np.array([[cy,sy,0.],[-sy*cp,cy*cp,-sp],[-sy*sp,cy*sp,cp]])

def approach(u,a,b,sign,path):
    # Enter from the free side of each row, never through the other row.
    # The blade is steep only at the rim. Bring it level under the centre
    # before applying lift. Retract under the same edge before going up.
    def tip(p,y,z):
        return p+[0.,sign*y,z]
    knots=[(-.42,tip(a,-.054,.155)),(-.21,tip(a,-.054,.155)),
           (-.025,tip(a,-.054,.00073)),(.015,tip(a,-.054,.00073)),
           (.17,tip(a,-.004,.00008)),(.34,tip(a,reach,.00120)),
           (.62,tip(a,reach,.082)),(.7,tip(a,reach,.104)),
           (1.15,tip(b,reach,.104)),(1.39,tip(b,reach,.00122)),
           (1.54,tip(b,-.004,.00008)),(1.71,tip(b,-.054,.00073)),
           (1.765,tip(b,-.054,.00073)),(1.97,tip(b,-.054,.155))]
    # Stay steep until the heel has passed the inward-sloping lip.
    # Start to retract only when the grip has run back up that slope.
    tilt=path(u,(-.42,1.01),(.015,1.01),(.17,.60),(.25,.40),(.31,.17),(.35,0.),
              (1.36,0.),(1.412,.19),(1.455,.41),(1.54,.63),(1.71,1.01)).item()
    target=path(u,*knots)
    # Seat the ground edge on the cooking surface before flattening.
    # Avoid a sudden tilt under the food on withdrawal.
    if .07<u<.26:
        target[2]=a[2]+path(u,(.07,.00042),(.12,.00006),(.21,.00006),(.26,.00069)).item()
    return target,tilt

def pitch_servo(m,q,h):
    I=.00072
    tau=float(np.clip(I*((q-m.pitch)*77**2-141*m.pitch_v),-.36,.36))
    m.pitch_v+=tau*h/I
    m.pitch+=m.pitch_v*h
    m.force('turner_pitch_Nm',m.spade,np.array([tau,0.,0.]),np.array([m.pitch_v,0.,0.]),h)

def support(m,g,dt,mass,base_z):
    # Normal complementarity on the actual pitched blade. The opposed
    # fingers supply lateral constraint and the measured roll torque.
    p,v=m.pats[g],m.velocity[g]
    a=m.turn[g]
    floor=base_z+m.height_pat*abs(cos(a))+m.half_width[g]*abs(sin(a))
    dz,patch=distance(m,g)
    z0=p[2]
    lower=floor if dz is None else max(floor,p[2]-dz)
    if p[2]<lower:
        speed=(lower-p[2])/dt
        v[2]+=speed
        p[2]=lower
        if lower>floor:
            load=speed*mass/(dt*cos(m.pitch))
            m.wedge_N[g]=load
            # The opposed hand supplies the balancing reaction at the
            # guided head. Record load and work separate from its inertia.
            basis=frame(m.handle_angle,m.pitch)
            point=patch@basis
            u=m.spv+np.cross(basis[0]*(-m.pitch_v),point)
            m.force('turner_backing',m.spade+point,load*basis[2],u,dt)
            m.wedge_max[g]=max(m.wedge_max[g],load)
            m.wedge_J[g]+=load*dt*cos(m.pitch)*v[2]
            m.wedge_ticks[g]+=dt
            if not m.was_wedge[g] and speed>.035:m.impact+=mass*(speed-.035)
            if g==m.active_tool and m.spade[2]<base_z+.002:
                m.scrape+=dt*abs(m.spv[1])
        else:
            m.normal[g]=mass*speed/dt
    m.was_wedge[g]=bool(m.wedge_N[g]>0.)
    if dz is not None:
        m.wedge_gap[g]=dz+p[2]-z0
        m.patch[g]=patch
        if m.was_wedge[g]:
            m.loaded_max[g]=max(m.loaded_max[g],abs(m.wedge_gap[g])*cos(m.pitch))
