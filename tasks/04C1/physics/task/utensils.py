"""Grip, shaft and edge geometry shared by actuators, surface contact and USD."""
import math
import numpy as np
from material import SX,SY,SZ,BLADE,PAN

TIP=.00170
LENGTH=.176
HEEL=.00372
BAND=SY/2+.00026
OPEN=.0246
HOLD=BAND+TIP-.00056
SIGNS=np.array([-1.,1.])
STATIONS=np.array([[-.080,.022,.022],[-.073,.002,.028],[BLADE[0],0,.031],
                   [.018,0,.032],[BLADE[1],0,.033]])
TANG=np.array([[.062,0,.030],[.148,0,.034]])
TANG_RADII=(.009,.010)

def slit_offset(i):
    return .016 if i%2 else -.012

def stick_axis(normal,probe=0.):
    # Pitch about the contact normal, independently of the food roll.
    # Up projected on the band's tangent plane keeps the shank clear at
    # both landings. Mid-roll the tangent is horizontal, along the slit.
    n=np.asarray(normal)
    up=np.array([0.,0.,1.])
    tangent=up-n*n[2]
    fan=.084+.16*probe
    d=(.89-.56*probe)*tangent+fan*n
    x=np.array([-1.,0.,0.])
    along=x-n*(x@n)
    along/=np.linalg.norm(along)
    d+=along*(np.sqrt(max(0.,1.-d@d+(d@along)**2))-d@along)
    return d/np.linalg.norm(d)

def axes(m):
    if m.drive_sticks:
        normal=m.rot[m.piece].as_matrix()[:,1]*m.handed
    else:
        normal=np.array([0.,m.order_y,0.])
    return np.array([stick_axis(side*normal,m.probe_pitch) for side in SIGNS])

def seat(m,i,points):
    """Displace the wet wrap and underlying curd by the loaded taper.
    Points in carrier coordinates, including the local band origin offset.
    """
    if i!=m.piece or not m.drive_sticks:return points
    R=m.rot[i].inv()
    tips=R.apply(np.array([h.p for h in m.tips])-m.pos[i])
    for p,d,f in zip(tips,R.apply(axes(m)),m.tip_load):
        if f<=0.:continue
        diff=points-p
        d2=np.sum(diff**2,axis=1)
        near=d2<.015**2
        if not near.any():continue
        a=diff[near]
        s=np.maximum(0.,(a*d).sum(axis=1))
        radius=TIP+(HEEL-TIP)*s/LENGTH
        ortho=a-s[:,None]*d
        # Rounded compliant dimple. The neighbouring vertices share the
        # displacement, leaving a continuous cheek outside the pressure patch.
        rr=np.sum(ortho[:,[0,2]]**2,axis=1)
        side=np.sign(p[1])
        limit=side*(p[1]+s*d[1])-radius*np.exp(-rr/(2.7*radius**2))-.000045
        points[near,1]=side*np.minimum(points[near,1]*side,limit)
    return points

def steel_margin(tips,directions):
    # Conservative lower bound, in metres. Enclose the tapered shafts by
    # balls at 1 mm spacing. Include the carbon lining, rolled rim, pins
    # and handle of kitchen_04, with the 64-sided lining rounded inward.
    u=np.linspace(0.,LENGTH,177)
    r=TIP+(HEEL-TIP)*u/LENGTH+.00051
    q=(np.asarray(tips)-PAN)[:,None,:]+directions[:,None,:]*u[None,:,None]
    x,y,z=q.transpose(2,0,1)
    radius=np.hypot(x,y)
    floor=z-.00010
    # Outward profile in the radial/vertical section, relative to PAN.
    # Under each ramp use the signed distance to its supporting line.
    wall=np.minimum(floor,(z-.00010-.0005/.007*(radius-.0918))/1.003)
    for a,h,b,k in [(.0988,.0006,.1038,.002),(.1038,.002,.1108,.009),
                    (.1108,.009,.1198,.021),(.1198,.021,.1316,.0413)]:
        slope=(k-h)/(b-a)
        wall=np.minimum(wall,(z-h-slope*(radius-a))/np.hypot(1.,slope))
    wall=np.maximum.reduce([wall,z-.043,radius-.139])
    handle=np.maximum.reduce([x+.156,-x-.334,abs(y)-.018,z-.0675])
    pins=np.maximum.reduce([x+.115,-x-.181,abs(y)-.030,z-.059])
    return np.minimum(np.minimum(handle,pins),wall)-r

def knife_margin(blade,centres,i):
    # Separating planes against the same-row neighbour. Bound its maximum
    # lip and cut relief by another 0.9 mm on each face.
    q=centres[i^1]-blade
    blade_gap=abs(q[0])-SX/2-.0009-(STATIONS[-1,0] if q[0]>0 else -STATIONS[0,0])
    handle_gap=TANG[:,2].min()-max(TANG_RADII)-q[2]-SZ/2-.0009
    return float(min(blade_gap,handle_gap))

def stick_contact(m,i,dt):
    # Measure the two unilateral contacts at the SAME substep as the
    # carrier. Never compare a new tip pose with an extrapolated steak.
    local=m.rot[i].inv().apply(np.array([h.p for h in m.tips])-m.pos[i])
    depth=BAND+TIP-SIGNS*m.handed*local[:,1]
    touches=(abs(local[:,0])<.023)&(abs(local[:,2])<SZ/2)&(depth>0.)&(depth<.00115)
    m.tip_load=np.where(touches,np.minimum(1.53,2584.*depth),0.)
    m.pinch_N[i]=m.tip_load.min()


def move_loaded(m,i,dt):
    # Force-controlled sticks. Match both velocity and position of the
    # moving surface over each of eight handle steps. The actuator must
    # carry the full reaction as well as moving the stick itself.
    normal=m.rot[i].as_matrix()[:,1]*m.handed
    arm=(SIGNS*HOLD)[:,None]*normal
    velocity=m.vel[i,:3]+np.cross(m.vel[i,3:],arm)
    couple=np.cross(m.torque[i],normal)/(2*BAND)
    stiffness=22500. if m.mask[i] else 1850.
    for j,h in enumerate(m.tips):
        reaction=SIGNS[j]*(normal*m.pinch_N[i]-couple)-.5*m.force[i]
        m.jaw_reaction[j]=reaction
        # Midpoint of the eight explicit spring evaluations eliminates
        # the half-step position bias at maximum translation speed.
        lead=(2/math.sqrt(stiffness)+dt*7/16)*velocity[j]
        goal=m.pos[i]+arm[j]+lead-reaction/(h.mass*stiffness)
        h.advance(goal,.926,dt,stiffness,external=reaction)


def neighbour_margin(m,tips,directions):
    # Enclose food in its local coordinates. Include the nori seam and
    # separate cheese overhangs. A 0.51 mm allowance bounds the gap
    # between 1 mm samples, including taper. Exclude only the active item.
    u=np.linspace(0.,LENGTH,177)
    r=TIP+(HEEL-TIP)*u/LENGTH+.00051
    points=tips[:,None,:]+directions[:,None,:]*u[None,:,None]
    worst=np.full(2,1.)
    for i in range(4):
        if i==m.piece:continue
        d=(points-m.pos[i])@m.rot[i].as_matrix()
        curd=np.max(np.abs(d)-[.0324,.02038,.01535],axis=2)
        paste=np.max(np.abs(d)-[.0395,.010,.016],axis=2)
        worst=np.minimum(worst,(np.minimum(curd,paste)-r).min(axis=1))
    return worst
