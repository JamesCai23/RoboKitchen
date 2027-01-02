"""Metres, N, s. Shared geometry for the physical knife, contact and inspection."""
import numpy as np

PITCH = .0198
EDGE = np.array([-.188, 0., .188])
WIDTH = .0035
BEVEL = .011
RAIL = .046
SPAN = .0475
SLOPE = WIDTH / (2*BEVEL)
LAND = .0455
# The central edge works in deformable tissue up to the shoulder of
# the tallest vegetable. PhysX owns the back, heel, toe, rail and grips.
TIP = .040
PAD = .0018
SLOT = .0064
# Finite wet tissue contact distance including spatial discretization.
BAND = .00026
# Rigid tool mass, centre and principal inertias with the extended rail.
COM = np.array([0.,0.,.039])
INERTIA = [.00024,.0081,.0082]

def prism(x, y0=-SPAN, y1=SPAN, z0=0.):
    """Symmetric, hollow-free extrusion. Bottom width follows the grind."""
    w = WIDTH/2
    profile = [(-w, RAIL), (-w, BEVEL), (-SLOPE*z0,z0)]
    if z0: profile.append((SLOPE*z0,z0))
    profile += [(w,BEVEL), (w,RAIL)]
    if z0>=BEVEL:profile=[(-w,RAIL),(-w,z0),(w,z0),(w,RAIL)]
    n=len(profile)
    pts = [(x+u,y,z) for y in (y0,y1) for u,z in profile]
    faces=[tuple(range(n)), tuple(reversed(range(n,2*n)))]
    faces += [(i,n+i,n+(i+1)%n,(i+1)%n) for i in range(n)]
    return pts,faces

def candidates(xyz, edge):
    """Choose a physically reachable seam, never a phase or scheduled fracture."""
    i = int(np.argmin(abs(edge-xyz[0])))
    if abs(edge[i]-xyz[0])>.007 or abs(xyz[1])>SPAN or abs(xyz[2])>.076:
        return None
    return i

def support(vertices, sign):
    """Closest actual surface sample relative to an extruded bevel or flank.
    Cutter coordinates, positive gap away from steel. Section relief is included.
    """
    z=vertices[:,2]
    valid=(z>=0)&(z<=RAIL)&(np.abs(vertices[:,1])<=SPAN)
    if not np.any(valid): return None
    # Sample both flanks and the bevel. The separate full-stock bound in
    # inspect also covers triangles that straddle the shoulder.
    side=vertices[:,0]*sign
    g=side-np.minimum(SLOPE*z,WIDTH/2)
    g[~valid]=np.inf
    i=int(np.argmin(g))
    return float(g[i]),vertices[i],float(SLOPE if z[i]<BEVEL else 0.)

def unilateral(gap, slope, sign, closing, mass, h):
    """Implicit normal spring with approach damping, never traction.
    The normal to sign*x - w(z) is (sign,0,-w'). Reaction is -F
    at the identical world point, including when the edge is withdrawing.
    """
    if gap>=BAND: return np.zeros(3)
    k=1750.
    c=.95*np.sqrt(k*mass)
    force=(k*(BAND-gap)+c*max(0.,closing))/(1+h*(c+h*k)/mass)
    return np.array([sign,0.,-slope])*min(1.8,force)

def rail_margin(vertices):
    # Separating plane common to the entire rail and both grips. Use all
    # surface points, including points outside the rail footprint, as a bound.
    return RAIL-float(np.max(vertices[:,2]))

def strokes(food):
    # The two cucumbers are held in parallel within the edge span. Single
    # successive cuts let each side displace freely. Three tomatoes per pass.
    y=.5*(food[0].board[1]+food[10].board[1])
    for j in range(9):
        b=food[j]
        yield ('c'+str(j), b.board[0]+b.h, y)
    for row in range(4):
        b=food[20+6*row]
        yield (str(row+4), b.board[0]+b.h-EDGE[0], b.board[1])
