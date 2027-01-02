"""03P petiole contacts on the rotor made in scene.setup (SI)."""
from math import atan2, cos, hypot, pi, sin
import numpy as np

SOCKET = .0015         # blade.surfaces, root to wet underside
FOOT_R = .024
FOOT_Z = .016
BANDS = (.042, .064, .086, .104)
SPOKES = 48
PITCH = 2*pi/SPOKES
SHEAR_LIMIT = .235     # N per petiole, as in the original grip model
TRACTION = 1.20        # estimated effective static traction of the seated rib

def support(x, y):
    """Local material under the root. An open slot exerts no force."""
    radius = hypot(x, y)
    if radius <= FOOT_R:
        return 'Foot', FOOT_Z
    for j, centre in enumerate(BANDS):
        if abs(radius-centre) <= .002:
            return 'Band'+str(j), FOOT_Z - .05*(radius-centre+.002)
    spoke = round(atan2(y, x)/PITCH)
    a = spoke*PITCH
    if .0225 <= x*cos(a)+y*sin(a) <= .1055 and abs(y*cos(a)-x*sin(a)) <= .001175:
        return 'Radial'+str(spoke%SPOKES), .0159
    return None

def solve(p, v_free, mass, rotor, com_height, dt):
    """Resolve closing velocity at the foot, with a swept normal gap test.

    The basket is guided upright (PhysX locks roll and pitch). Use the
    measured substrate motion. A sticking point travels a chord per step
    instead of creeping outward on the tangent. Return the impulse as a
    force pair at the same contact point, before the native force step.
    """
    r, _, A, rv, w = rotor
    rel = A.T @ (p-r)
    if rel[2] < .015 or rel[2] > .099:
        return None
    site = patch(*rel[:2])
    if site is None:
        return None
    (part, height), sx, sy = site
    gap = rel[2] - height - SOCKET
    normal = A[:,2]
    closing = float((rv-v_free) @ normal)
    if gap < -TOL or closing <= 0. or gap > closing*dt:
        return None
    point = r + A @ np.array([sx, sy, height])
    arm = point - (r+com_height*normal)
    a = (w @ normal)*dt
    planar = p - (r+rel[2]*normal)
    surface_v = rv+((cos(a)-1)*planar + sin(a)*np.cross(normal, planar))/dt
    N = mass*closing/dt
    shear = (surface_v - v_free - closing*normal)*(mass/dt)
    shear *= min(1., min(SHEAR_LIMIT, TRACTION*N)/max(1.e-15, np.linalg.norm(shear)))
    force = N*normal+shear
    return dict(part=part, local_m=np.array([rel[0],rel[1],height+SOCKET]), point_m=point, gap_m=gap, normal_N=N,
                mass_kg=mass, free_m_s=v_free.copy(), bed_m_s=surface_v,
                leaf_N=force, rotor_N=-force, rotor_Nm=np.cross(arm,-force),
                height_m=height)

# The stock 32 wire panels have their inner faces at r=104 mm
# and two continuous rails. The rolled lip projects a further 2 mm.
WALL = .104
TOP = .106
TOL = .00025
PAD = .0035

def patch(x,y):
    """Find an actual rib under the finite petiole, including slot edges."""
    site=support(x,y)
    if site:return site,x,y
    # The centre of an open slot is never itself a load point.
    radius=hypot(x,y)
    if radius>WALL+PAD:return None
    angle=round(atan2(y,x)/PITCH)*PITCH
    c,s=cos(angle),sin(angle)
    cross=-s*x+c*y
    move=cross-max(-.00117,min(.00117,cross))
    sx,sy=x+s*move,y-c*move
    if abs(move)<=PAD and support(sx,sy):
        return support(sx,sy),sx,sy
    for edge in (FOOT_R,*(b+d for b in BANDS for d in (-.00199,.00199))):
        if abs(radius-edge)<=PAD:
            sx,sy=x*edge/radius,y*edge/radius
            if support(sx,sy):return support(sx,sy),sx,sy
    return None

def barrier(body,part,pose,com_height,point,n,gap,v,m,dt):
    """Unilateral swept contact. Normal points into the available space."""
    r,_,A,rv,w=pose
    rel=float((v-rv-np.cross(w,point-r))@n)
    if rel>=0 or gap+dt*rel>0:return None
    # Effective mass for a freely translating guide, free about its axis.
    arm=point-r-com_height*A[:,2]
    cross=np.cross(arm,n)
    M,I=(.256,.00195) if body=='rotor' else (.164,.00154)
    inv=1/m+1/M+cross[2]**2/I
    impulse=(-rel-min(0.,gap)*.18/dt)/inv
    force=n*(impulse/dt)
    v+=force*(dt/m)
    return dict(body=body,part=part,point_m=point,gap_m=gap,leaf_N=force,
                moment_Nm=np.cross(arm,-force),closing_m_s=-rel)

def cage(points,v,m,rotor,lid,com,dt):
    """Wet blade envelopes against the rotating cage, hub and spoke undersides.

    The lamina is wider than the wire spacing. Sample both material faces.
    Sweep in the normal direction relative to each moving tool, then send
    the reaction to that tool only. No axial load from an open cover.
    """
    r,_,A,rv,w=rotor
    q=(points-r)@A
    out=[]
    z=q[:,2]
    inside=(z>=.015)&(z<=TOP)
    if inside.any():
        # Tangent panels, with a narrower opening on the rolled rim.
        a=np.rint(np.arctan2(q[:,1],q[:,0])*(16/pi))*(pi/16)
        x,y=np.cos(a),np.sin(a)
        dist=q[:,0]*x+q[:,1]*y
        gaps=np.where(z>.102,.102,WALL)-dist
        j=np.argmin(np.where(inside,gaps,np.inf))
        n=-A@np.array([x[j],y[j],0.])
        gap=float(gaps[j])
        c=barrier('rotor','cage',rotor,com['rotor'],points[j]-gap*n,n,gap,v,m,dt)
        if c:out.append(c)
    b,_,B,bv,_=lid
    if b[2]-points[:,2].max() > max(0.,(v[2]-bv[2])*dt):return out
    f=(points-b)@B
    radius=np.hypot(f[:,0],f[:,1])
    a=np.rint(np.arctan2(f[:,1],f[:,0])*(16/pi))*(pi/16)
    side=abs(f[:,1]*np.cos(a)-f[:,0]*np.sin(a))
    h=np.where(radius<=.024,.001,np.where((side<=.0012)&(radius<.12),.0026,np.inf))
    h=np.where((radius>=.102)&(radius<=.108),.0006,h)
    gaps=h-f[:,2]
    j=np.argmin(gaps)
    if np.isfinite(gaps[j]):
        n=-B[:,2]
        c=barrier('lid','hub' if radius[j]<=.024 else 'spoke/lip',lid,com['lid'],
                  points[j]-gaps[j]*n,n,float(gaps[j]),v,m,dt)
        if c:out.append(c)
    return out

# Interval bounds for the two material faces. Evaluated once, per plant.
# No contacts are projected onto the bound. Ambiguous steps use the full grid.
def swept_limits(mesh):
    x=mesh.tip
    y=mesh.side+mesh.skew
    p=mesh.profile
    coef=np.zeros_like(x)
    i,j,k,l = np.s_[:,:-1,:-1],np.s_[:,1:,:-1],np.s_[:,1:,1:],np.s_[:,:-1,1:]
    # The weighted triangle area is linear in the curled transverse coordinates.
    for a,b,c in ((i,j,k),(i,k,l)):
        w=(p[a]+p[b]+p[c])/6.
        coef[c]+=(x[b]-x[a])*w
        coef[b]-=(x[c]-x[a])*w
        coef[a]+=(x[c]-x[b])*w
    taper=(.6-.4)/.62
    limit=.39*(.014+np.minimum(x,x*np.cos(.6*.76)))
    cup=y+taper*(y/(1+(y/limit)**6)**(1/6)-y)
    area=np.minimum(coef*y,coef*cup).sum(axis=(1,2),keepdims=True)
    assert area.min()>0.
    thick=mesh.volume/area*p
    dx=.005*np.sin(pi*mesh.t)-.002*mesh.t
    h=mesh.arch+mesh.relief
    lo=h+np.minimum(-.011*3.65*mesh.relief,0)+np.minimum(dx*taper,0)
    hi=h+np.maximum(-.011*3.65*mesh.relief,0)+np.maximum(dx*taper,0)
    u0=lo-hi[:,0:1,mesh.cols//2:mesh.cols//2+1]
    u1=np.maximum(hi-lo[:,0:1,mesh.cols//2:mesh.cols//2+1],np.maximum(-x*np.tan(.6*.76),0))+thick
    r=[];z=[]
    for b in range(12):
        a0=b*.05*.76;a1=(b+1)*.05*.76
        xlo=np.minimum(x*cos(a0),x*cos(a1))-np.maximum(u1*sin(a1),u1*sin(a0))
        xhi=np.maximum(x*cos(a0),x*cos(a1))-np.minimum(u0*sin(a0),u0*sin(a1))
        r.append(np.sqrt(np.maximum(xlo*xlo,xhi*xhi)+y*y).max((1,2))+1e-6)
        z.append((np.maximum(x*sin(a0),x*sin(a1))+np.maximum(u1*cos(a0),u1*cos(a1))).max((1,2))+1e-6)
    mesh.radial_hull=np.asarray(r)
    mesh.upper_hull=np.asarray(z)

def separated(mesh,i,food,p,v,rotor,lid,dt):
    """Bound every wall projection at end of swept step and the lid early-out."""
    if not (0.<=food.fold[i]<.6 and 0<=food.water[i]<=3.65):return False
    b=int(food.fold[i]*20)
    h=mesh.upper_hull[b,i]
    if lid[0][2]-p[2]-h<=max(0.,(v[2]-lid[3][2])*dt):return False
    o,_,A,rv,w=rotor
    x,y,z=p-o;wx,wy,wz=w
    # At the wall, (omega cross gap*n) dot n is zero. Thus the exact
    # swept test of the selected panel can be bounded in the rotor plane.
    ax=x+dt*(v[0]-rv[0]-wy*z+wz*y)
    ay=y+dt*(v[1]-rv[1]-wz*x+wx*z)
    az=z+dt*(v[2]-rv[2]-wx*y+wy*x)
    tilt=hypot(A[2,0],A[2,1])
    bound=mesh.radial_hull[b,i]*hypot(1.,dt*hypot(wx,wy,wz))
    bound+=h*(dt*hypot(wx,wy)+tilt)
    return hypot(ax,ay)+abs(az)*tilt+bound<.102-1e-7
