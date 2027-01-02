"""Hydrostatic volume and free surface in the actual tapered tumbler cavity."""
from math import pi
from functools import lru_cache
import numpy as np

# Inner surface from the flat floor through the transition to the rounded lip.
Z=np.array([.005,.007,.011,.100,.1034,.104])
R=np.array([.026,.029,.0306,.0338,.0344,.0348])

class Cavity:
    def __init__(self):
        self.heights=np.diff(Z);self.radial_change=np.diff(R)
        self.radial_gradient=np.gradient(R,Z)
        self.prefix=np.r_[0.,np.cumsum(1e6*pi*self.heights*(R[:-1]**2+R[1:]*R[:-1]+R[1:]**2)/3)]
        self.capacity=float(self.prefix[-1])
        x,w=np.polynomial.legendre.leggauss(8)
        self.gauss=(x+1.)/2;self.gauss_w=w/2
        # The manufactured bore is circular. The glass uses a 96-sided
        # inscribed shell. Circumscribe its liquid boundary on the same
        # tangent stations so the two interfaces cannot cross repeatedly.
        n=96;t=(np.arange(n)+.5)*2*pi/n
        radial=np.column_stack((np.cos(t),np.sin(t)))/np.cos(pi/n)
        self.points=np.vstack([np.column_stack((r*radial,np.full(n,z))) for r,z in zip(R,Z)])
        ring=np.arange(len(self.points));next_in_ring=ring//n*n+(ring+1)%n
        self.solid_points=np.vstack((self.points,[0.,0.,Z[0]],[0.,0.,Z[-1]]))
        j=ring[:-n];k=next_in_ring[:-n]
        center=len(ring)
        self.facets=np.vstack((np.stack((j,k,k+n),1),np.stack((j,k+n,j+n),1),
                               np.stack((np.full(n,center),next_in_ring[:n],ring[:n]),1),
                               np.stack((np.full(n,center+1),ring[-n:],next_in_ring[-n:]),1)))
        paired=np.stack((self.facets,np.roll(self.facets,-1,axis=1)),axis=2)
        self.solid_edges,inverse=np.unique(np.sort(paired,axis=2).reshape(-1,2),axis=0,return_inverse=True)
        self.facet_edges=inverse.reshape(self.facets.shape)
        self.clip_patterns={};self.cut_edge={}
        for mask in range(1,8):
            polygon=[]
            for i in range(3):
                present=bool(mask&(1<<i));following=bool(mask&(1<<((i+1)%3)))
                if present:polygon.append(i)
                if present!=following:polygon.append(3+i)
            self.clip_patterns[mask]=np.array([[polygon[0],polygon[i],polygon[i+1]] for i in range(1,len(polygon)-1)])
            if mask<7:
                self.cut_edge[mask]=next((b,a) for a,b in zip(polygon,polygon[1:]+polygon[:1]) if a>=3 and b>=3)
    def section_integrals(self,cz,h,moments=False):
        # Split every tapered section where the plane crosses either side.
        # This resolves arbitrarily narrow partially wet layers near vertical.
        sine=np.sqrt(max(0.,1.-cz*cz))
        d=self.heights;dr=self.radial_change
        def cut(side):
            slope=cz*d+side*sine*dr
            return np.clip(np.divide(h-cz*Z[:-1]-side*sine*R[:-1],slope,
                                     out=np.zeros_like(d),where=abs(slope)>1e-15),0.,1.)
        a=cut(-1.);b=cut(1.)
        edge=np.column_stack((np.zeros(len(d)),np.minimum(a,b),np.maximum(a,b),np.ones(len(d))))
        width=np.diff(edge,axis=1)
        t=edge[:,:-1,None]+width[:,:,None]*self.gauss
        z=Z[:-1,None,None]+d[:,None,None]*t
        r=R[:-1,None,None]+dr[:,None,None]*t
        weight=1.e6*d[:,None,None]*width[:,:,None]*self.gauss_w
        u=np.clip((h-cz*z)/np.maximum(1e-15,sine*r),-1.,1.)
        chord=np.sqrt(np.maximum(0.,1.-u*u))
        measure=(pi-np.arccos(u)+u*chord)*r*r*weight
        volume=float(measure.sum())
        if moments:
            return volume,float((measure*z).sum()),float((-2./3.*weight*(r*chord)**3).sum())
        return volume,float(2*(weight*r*chord).sum()/max(sine,1.e-15))

    def volume(self,cz,h):
        return self.section_integrals(cz,h)[0]

    def retained(self,cz):
        if cz<=0:return 0.
        h=cz*Z[-1]-np.sqrt(max(0.,1.-cz**2))*R[-1]
        return self.volume(cz,h)
    def level(self,up,ml):
        return self.level_for(float(up[2]),float(ml))
    @lru_cache(maxsize=12)
    def level_for(self,cz,ml):
        sine=np.sqrt(max(0.,1.-cz*cz))
        if sine<1.e-7:
            fill=float(np.clip(ml if cz>0 else self.capacity-ml,0,self.prefix[-1]))
            i=min(len(Z)-2,max(0,int(np.searchsorted(self.prefix,fill)-1)))
            slope=(R[i+1]-R[i])/(Z[i+1]-Z[i])
            rt=np.cbrt(R[i]**3+3*slope*(fill-self.prefix[i])*1e-6/pi)
            return float(cz*(Z[i]+(rt-R[i])/slope))
        lo=float(np.min(cz*Z-sine*R));hi=float(np.max(cz*Z+sine*R))
        h=lo+(hi-lo)*np.clip(ml/self.capacity,0.,1.)
        for _ in range(22):
            volume,derivative=self.section_integrals(cz,h)
            error=volume-ml
            if abs(error)<.0002 or hi-lo<1.e-7:break
            if error>0:hi=h
            else:lo=h
            new=h-error/derivative if derivative>1.e-8 else lo
            h=new if lo<new<hi else (lo+hi)/2
        return h
    def centroid(self,up,ml):
        level=self.level(up,ml)
        volume,vertical,horizontal=self.section_integrals(float(up[2]),level,True)
        if volume<1.e-10:return np.array([0.,0.,Z[0]])
        transverse=up[:2]*(horizontal/max(1.e-14,np.linalg.norm(up[:2])))
        return np.r_[transverse,vertical]/volume

    def closed_water(self,up,ml):
        """Clip the complete tapered cavity, including its floor, against gravity."""
        h=self.level(up,ml)
        # Account for the finite angular tessellation of the real optical mesh.
        projected=self.solid_points@up
        for attempt in range(4):
            solid=self.clipped_solid(up,h,projected)
            if solid is None:return None
            points,faces,nwalls,area,volume=solid
            if abs(ml-volume)<.0005 or area<1.e-12:break
            h=float(np.clip(h+(ml-volume)*1.e-6/area,projected.min()+1e-10,projected.max()-1e-10))
        used,flat=np.unique(faces,return_inverse=True)
        normal=np.zeros_like(points)
        length=np.linalg.norm(points[:,:2],axis=1)
        normal[:,:2]=points[:,:2]/np.maximum(length,1e-12)[:,None]
        normal[:,2]=-np.interp(points[:,2],Z,self.radial_gradient)
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        face_normals=normal[faces]
        wall_z=points[faces[:nwalls],2]
        face_normals[np.flatnonzero(wall_z.max(axis=1)<=Z[0]+1e-9)]=[0.,0.,-1.]
        face_normals[np.flatnonzero(wall_z.min(axis=1)>=Z[-1]-1e-9)]=[0.,0.,1.]
        face_normals[nwalls:]=up
        return points[used].astype('f'),flat.reshape(-1,3).astype('i'),face_normals.reshape(-1,3).astype('f')

    def clipped_solid(self,up,h,projected):
        distances=projected-h
        inside=distances<=0.
        ea,eb=self.solid_edges.T
        crossing=inside[ea]!=inside[eb]
        a,b=ea[crossing],eb[crossing]
        if not len(a):return None
        t=distances[a]/(distances[a]-distances[b])
        rim=self.solid_points[a]+t[:,None]*(self.solid_points[b]-self.solid_points[a])
        center=rim.mean(0)
        first=len(self.solid_points);rim_ids=np.arange(first,first+len(rim))
        transfer=np.zeros(len(crossing),dtype=int);transfer[crossing]=rim_ids
        indices=np.column_stack((self.facets,transfer[self.facet_edges]))
        mask=inside[self.facets]@np.array([1,2,4])
        parts=[indices[mask==code][:,pattern].reshape(-1,3) for code,pattern in self.clip_patterns.items()]
        border=np.vstack([indices[mask==code][:,edge] for code,edge in self.cut_edge.items()])
        walls=np.vstack(parts);cap=np.column_stack((np.full(len(border),first+len(rim)),border))
        points=np.vstack((self.solid_points,rim,center))
        tris=np.vstack((walls,cap))
        at,bt,ct=points[tris].transpose(1,0,2)
        volume=np.einsum('ij,ij->',at,np.cross(bt,ct))*1e6/6
        area=.5*float(np.cross(bt[len(walls):]-center,ct[len(walls):]-center).sum(0)@up)
        return points,tris,len(walls),area,volume
