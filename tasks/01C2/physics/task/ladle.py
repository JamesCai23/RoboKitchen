"""Swept lower rim of the open-bottom ladle. Lengths in metres."""
import math
import numpy as np
from .interfaces import shell
from scipy.spatial import ConvexHull
from .lots import sites

A=np.array
# Inscribed bore of the 88-sided shell, and outer rolled lip incl. clearance.
INNER=.059*math.cos(math.pi/88)-.00024
OUTER=.0604+.00024

def geometry(b,j):
    points=shell(b,j)
    H=ConvexHull(points)
    # Interior diagonals of the triangulation are harmless in a convex slice.
    sides=np.concatenate([H.simplices[:,[0,1]],H.simplices[:,[1,2]],H.simplices[:,[2,0]]])
    sides=np.unique(np.sort(sides,axis=1),axis=0)
    return points[H.vertices],points[sides[:,0]],points[sides[:,1]]

def above(body,z):
    # Actual profile at the approaching knife edge, including triangle spans.
    p,a,c=body
    hit=p[:,2]>=z
    if not hit.any():return None
    if hit.all():return p[:,:2]
    k=(a[:,2]>=z)!=(c[:,2]>=z)
    x=a[k];y=c[k]
    t=(z-x[:,2])/(y[:,2]-x[:,2])
    return np.vstack((p[hit,:2],x[:,:2]+t[:,None]*(y-x)[:,:2]))

def wall_shift(x,pts,inside):
    d=math.hypot(*x)
    n=x/d if d>1e-8 else A([1.,0.])
    parallel=pts@n+d
    if inside:
        # Exact translation along the contact ray to put every vertex in bore.
        s=pts[:,0]*n[1]-pts[:,1]*n[0]
        gap=np.sqrt(np.maximum(0,INNER**2-s*s))-parallel
        return min(0.,gap.min())*n
    # A separating plane also excludes edges that straddle a tangent.
    return max(0.,OUTER-parallel.min())*n

class Rim:
 def prepare_dip(self):
    self.shells={j:geometry(self,j) for j in self.ids['pan']}
    self.swept={}
    self.rim_observation=[]
    self.wall_force=np.zeros(3)
 def dip_wall(self,h):
    a=self.active_pick
    lifting=self.tool=='ladle' and self.gate>=1 and self.clock=='lift'
    if not lifting and (not a or a['src']!='pan'):return
    # Interpolate the measured stroke, resolving the growing section before
    # the next 20 Hz control sample. The body stays on its first side.
    start=self.previous_grip[0]
    p=start+(self.p-start)*self.stroke_fraction-np.array(sites['pan'][:3])
    self.rim_observation=[]
    self.wall_force=np.zeros(3)
    for j in self.ids['pan']:
        body=self.shells[j]
        pts=body[0][:,:2] if a and a['closing'] else above(body,p[2]-.00043-self.Y[j])
        if pts is None:continue
        x=self.X[j]-p[:2]
        if j not in self.swept:
            # Which side did the leading cap enter? Bias a straddling cap
            # towards the available channel between the pan and the bore.
            r=math.hypot(*x)
            high=pts+x
            r2=np.sum(high*high,axis=1)
            inside=(r2.max()<INNER**2 or
                    (r2.min()<OUTER**2 and r<=.059))
            if abs(r-.060)>.005:inside=r<.060
            self.swept[j]=bool(inside)
        inside=self.swept[j]
        dq=wall_shift(x,pts,inside)
        if not inside:
            # At the pan boundary the reaction redirects the piece along
            # the wall instead of alternately pushing it through either tool.
            stop=.112 if j<20 else .125
            tentative=self.X[j]+dq
            if math.hypot(*tentative)>stop:
                pos=self.X[j].copy()
                # Find the nearest clear tangent on the circular pan wall.
                root=math.atan2(pos[1],pos[0])
                sign=1 if p[0]*pos[1]>p[1]*pos[0] else -1
                for step in range(161):
                    phi=root+sign*step*.005
                    edge=stop*A([math.cos(phi),math.sin(phi)])
                    nd=edge-p[:2]
                    if math.hypot(*wall_shift(nd,pts,False))<1e-9:
                        dq=edge-pos;break
        distance=math.hypot(*dq)
        if distance>1.e-9:
            # Inelastic wet contact. Sliding impulse dissipated against the
            # sauce/bed in this interval, with its reaction at the carriage.
            v=dq/h
            m=.001*(self.origin[j]-self.juice[j])
            J=m*v
            self.X[j]+=dq
            self.wall_force[:2]-=J/h
            self.wall_force[2]+=np.linalg.norm(J)/h*.22
            self.jolt+=math.hypot(*J)*.22
            self.record('rim_deflection',id=int(j),inside=inside,lip_z=p[2]-.00043,
                centre_before=x+p[:2],delta=dq,impulse_Ns=J,work_J=.5*m*float(v@v),
                grip_local=p.copy(),dt=h)
        self.rim_observation.append(self.wall_sample(j,p,pts,inside))
 def wall_sample(self,j,p,pts,inside):
    x=self.X[j] if j in self.ids['cup'] else self.X[j]-p[:2]
    rr=np.sqrt(np.sum((pts+x)**2,axis=1))
    lo=float((pts@(x/max(1.e-9,math.hypot(*x)))).min()+math.hypot(*x))
    return dict(id=int(j),inward=inside,r_min_bound=lo,r_max=rr.max(),com_r=math.hypot(*x),
                gap_m=INNER-rr.max() if inside else lo-OUTER)
 def lift_readback(self):
    p=self.p-A(sites['pan'][:3])
    rows=[]
    for j in self.ids['cup']:
        rows.append(self.wall_sample(j,p,self.shells[j][0][:,:2],True))
    for j in self.ids['pan']:
        pts=above(self.shells[j],p[2]-.00043-self.Y[j])
        if pts is not None:rows.append(self.wall_sample(j,p,pts,False))
    return rows
 def eligible(self,k,p):
    # Gate crossing requires the entire food footprint in the real opening.
    hit=[]
    for j in self.ids[k]:
        if not self.swept.get(j):continue
        P=self.shells[j][0]
        local=self.X[j]-p[:2]
        radii=np.sqrt(np.sum((P[:,:2]+local)**2,axis=1))
        high=self.Y[j]+P[:,2].max()
        low=self.Y[j]+P[:,2].min()
        dy=min(p[2]+self.scoopH,high)-max(p[2]-.00043,low)
        gap=INNER-radii.max()
        if gap>=-1.e-6 and dy>0:
            hit.append(dict(id=j,lot=self.idkeys[j][0],pan_xyz=[*self.X[j],self.Y[j]],
                         distances=[radii.min(),math.hypot(*local),radii.max()],
                         inside_m=gap,overlap_m=dy,grams=self.origin[j]-self.juice[j]))
    return hit
