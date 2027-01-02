"""A level 5 ml steel teaspoon in the ungelled mixture. SI except grams and C."""
import numpy as np
from math import sin, cos, pi

R = .0136
STRETCH = 1.45
H = .0105
GAUGE = .00065
LIMIT_N = .65

def underside(x, y):
    return H * ((x/R)**2 + (y/(R*STRETCH))**2)**1.5

def shell():
    # The radial profile below is shared with the contact calculation.
    r = np.linspace(.00001, R, 24)
    inner = r[::-1] * (1-GAUGE/R)
    return [*zip(r, underside(r, 0)), (R-.00025, H+.0002),
            *zip(inner, GAUGE+(H-GAUGE)*(inner/(R-GAUGE))**3)]

def engage(b,c,dt):
    """Compliant normal and bounded viscous traction on the *moving* spoon.
    Advect the same finite jam parcels used by heat exchange and cut sections.
    """
    s=b.slab
    rel=c.p-b.paper.p
    out=b.spoon_tick
    xy=rel[:2]
    base=.00045+s.surface_height(xy)
    dz=base-rel[2]
    out['bottom_mm']=1000*rel[2]
    out['batter_depth_mm']=dz*1000
    if dz<=-.0034:return 0.
    if 'relief' not in out:
        F=s.fields()[0]
        out['relief']=.0034*np.tanh(F*3.6)
    relief=out['relief']
    q=s.fruit
    x,y=(q[:,:2]-xy).T
    near=(abs(x)<R)&(abs(y)<R*STRETCH)
    ix=np.flatnonzero(near)
    film=relief.ravel()[s.cell_ids(q[ix])]
    d=dz+film-underside(x[ix],y[ix])
    active=d>0
    ix=ix[active]
    depth=max(dz,d.max(initial=0.))
    if depth<=0:return 0.
    # Apparent stiffness in N/m and viscosity in N s/m are estimates.
    normal=min(LIMIT_N,max(0.,58.*depth-.23*c.v[2]))
    speed=float(np.linalg.norm(c.v[:2]))
    area=min(1.,depth/.005)**(2/3)
    drag=min(.38,1.9*speed*area)
    force=-c.v[:2]*(drag/max(speed,1e-12))
    c.v[:2]+=force*(dt/c.mass)
    work=drag*speed*dt
    if len(ix) and work:
        # Slip at the bowl, attenuated by burial and thinning at its rim.
        # The wake turns with the spoon. Dry and out-of-footprint parcels do not move.
        slip=.82*np.clip(d[active]/.005,0,1)*(1.-q[ix,4])
        step=dt*slip[:,None]*c.v[:2]
        q[ix,:2]+=step
        q[ix,4]+=(.83-q[ix,4])*np.linalg.norm(step,axis=1)*6.
        out['mass_path_g_mm']+=float(1000*q[ix,2]@np.linalg.norm(step,axis=1))
        out['peak_contact_g']=max(out['peak_contact_g'],float(q[ix,2].sum()))
    cell=s.cell_ids(xy[None,:])[0]
    s.base_heat.flat[cell]+=work/2.5
    out['normal_Ns']+=normal*dt
    out['reaction_xy_Ns']+=force*dt
    out['drag_J']+=work
    out['wet_path_mm']+=1000*dt*speed
    out['peak_N']=max(out['peak_N'],normal)
    out['peak_drag_N']=max(out['peak_drag_N'],drag)
    b.noise[4]+=dt*speed*area
    return normal

def tick_record():
    return dict(bottom_mm=None,batter_depth_mm=None,normal_Ns=0.,reaction_xy_Ns=np.zeros(2),
                drag_J=0.,wet_path_mm=0.,peak_N=0.,peak_drag_N=0.,mass_path_g_mm=0.,peak_contact_g=0.)
