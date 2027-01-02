"""Contact between a visible folded towel and the individual cut surfaces."""
import numpy as np
from .material import TOWEL

TARGET = np.array([.205, .128])
# Keep the working grid unchanged. Leave a 6 mm selvage outside its boundary.
HALF = TARGET+.006
FOLD = np.array([.010, .009, .0025])

def seat(w,i):
    # An overhanging corner of a flat cut can win argmin by nanometres.
    # Require the centre of mass and a lowest contact on the actual sheet.
    if np.any(abs(w.pose[i,:2]-TOWEL[:2])>=HALF):return np.inf
    pts=w.hull[i]@w.rot[i].T+(w.pose[i,:3]-TOWEL)
    bottom=pts[pts[:,2].argmin()]
    if np.all(abs(bottom[:2])<HALF):return bottom[2]
    return -footprint_top(w,i,TOWEL[:2],HALF,-1.)-TOWEL[2]

def footprint_top(w,i,xy,d=FOLD[:2],sign=1.):
    """Intersect the live hull with the fold's vertical prism.

    Its highest point is a hull vertex, an edge crossing the footprint,
    or an intersection of a vertical corner ray with a facet.
    """
    center = w.pose[i,:3]
    # Reflect the vertical coordinate for a lower support query.
    rotation=w.rot[i]*np.array([[1.],[1.],[sign]])
    verts = w.scene.parts[i]['hull'] @ rotation.T
    verts[:,:2]+=center[:2]
    verts[:,2]+=sign*center[2]
    h = w.scene.hulls[i]
    uv = verts[:,:2]-xy
    inside = (abs(uv) <= d).all(axis=1)
    top = verts[inside,2].max(initial=-np.inf)
    if top >= (w.high[i] if sign>0 else -w.low[i])-1e-8:return top
    edges = w.paper_edges[i]
    a,b = verts[edges[:,0]],verts[edges[:,1]]
    v = b-a
    for k in (0,1):
        for border in (xy[k]-d[k],xy[k]+d[k]):
            t = (border-a[:,k])/np.where(abs(v[:,k])>1e-12,v[:,k],np.inf)
            mask = ((t>0)&(t<1)&(abs(a[:,1-k]+v[:,1-k]*t-xy[1-k])<=d[1-k]))
            top = max(top,(a[mask,2]+t[mask]*v[mask,2]).max(initial=-np.inf))
    normals=h.equations[:,:3]@rotation.T
    z=normals[:,2]
    corners=xy-center[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*d
    rem=-h.equations[:,3]-corners@normals[:,:2].T
    heights=rem/np.where(abs(z)>1e-10,z,1.)
    hi=heights[:,z>1e-10].min(1)
    lo=heights[:,z< -1e-10].max(1)
    valid=(hi>=lo)&~(rem[:,abs(z)<=1e-10]<0).any(axis=1)
    return max(top,sign*center[2]+hi[valid].max(initial=-np.inf))

def sample(w):
    # No inference from an elapsed hold or a contact with a neighbour.
    base=np.zeros(len(w.pose))
    top=np.zeros_like(base)
    pad=w.at('blot')
    for j in np.flatnonzero((abs(w.low-TOWEL[2])<.0014)&
                            (np.abs(w.pose[:,:2]-TOWEL[:2])<HALF).all(1)):
        if abs(seat(w,j))>.0014:continue
        base[j]=max(0.,w.net[j,2]+w.fold_N[j])
        if w.fold_N[j]>.001 and abs(pad[2]-FOLD[2]-footprint_top(w,j,pad[:2]))<.0016:
            top[j]=w.fold_N[j]
    return base,top

class Blotter:
    def set_down(self,i):
        """Close the last few mm under grip. Transfer weight before opening."""
        w=self.w
        for _ in range(16):
            gap=seat(w,i)
            if w.grip!=i or not np.isfinite(gap):return False
            if abs(gap)<.0014 and self.base_N[i]>.04*w.massfood[i]*9.81:
                return True
            # Limit the downward stroke in case an adjacent piece bears first.
            dz=np.clip(gap+.0011,.00025,.003)
            goal=w.at('sticks').copy()
            goal[2]-=dz
            w.move('sticks',goal)
            yield
        w.break_reason='no normal under bite'
        return False

    def press(self,i):
        w=self.w
        m=self.m
        self.action='seat'
        for _ in range(10):
            if abs(seat(w,i))<.0014 and np.linalg.norm(w.vel[i,:3])<.035:break
            yield
        else:return False
        # Work over a fixed interior patch. Re-centre only with the fold raised.
        for fraction in (0.,.45,.8):
            self.action='fold_approach'
            center=w.pose[i,:3].copy()
            v=w.hull[i]@w.rot[i].T
            xy=center[:2]+fraction*v[v[:,2].argmax(),:2]
            yield from self.move('blot',np.r_[xy,TOWEL[2]+.082],.003)
            z=footprint_top(w,i,xy)
            if not np.isfinite(z):continue
            yield from self.move('blot',np.r_[xy,z+.009],.005)
            self.action='press'
            impulse=0.
            before=m.blotted[i]
            for _ in range(32):
                z=footprint_top(w,i,xy)
                if not np.isfinite(z) or abs(seat(w,i))>.0014:break
                # 16.8 N/m actuator. Unload on excessive reaction.
                error=np.clip((.145-self.fold_N[i])/16.8,-.001,.002)
                stroke=np.clip(.007+error,.002,.010)
                w.move('blot',np.r_[xy,z+FOLD[2]-stroke])
                yield
                impulse+=.05*self.fold_N[i]
                if (impulse>.022 and m.blotted[i]>before and
                    m.free[i]<max(2e-5,m.m[i]*.00065)):break
            self.action='unload'
            yield from self.move('blot',np.r_[xy,TOWEL[2]+.092],.006)
            if (impulse>.022 and m.blotted[i]>before and self.fold_N[i]==0 and
                    m.free[i]<max(2e-5,m.m[i]*.00065) and abs(seat(w,i))<.0014):
                self.action='rest'
                for _ in range(5):yield
                if abs(seat(w,i))>.0014 or w.grip is not None:return False
                self.paper_records[i]=dict(tick=self.tick,fold_Ns=impulse,water_kg=m.wicked[i],
                    gap_m=seat(w,i),film_kg=m.free[i],position=w.pose[i,:3].copy())
                print('PAPER_RELEASE',i,self.paper_records[i],flush=True)
                return True
        return False
