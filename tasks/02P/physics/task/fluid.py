"""Hydrostatic cylinder quadrature, gravity-driven lip flux, ballistic transfer and thermal exchange."""
from math import pi,sin,cos,sqrt,atan2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.special import jv, jnp_zeros
from pxr import UsdGeom,Vt
from spec import *
HEIGHT=.112
class Basin:
    def __init__(self):
        self.r=R['jug'];self.h=HEIGHT-FLOOR['jug']
        self.x=np.linspace(-self.r,self.r,162)[1:-1]
        w=np.sqrt(self.r**2-self.x**2)
        self.area=w/w.sum()*pi*self.r**2*1e6
        self.capacity=self.h*self.area.sum()
    def solve(self,theta,ml):
        st=sin(theta);ct=cos(theta)
        if abs(st)<.0001:return ml*1e-6/(pi*self.r**2)
        if abs(ct)<1e-6:ct=1e-6 if ct>=0 else -1e-6
        lo=-abs(st)*self.r+min(ct*self.h,0.);hi=abs(st)*self.r+max(ct*self.h,0.)
        for _ in range(18):
            z=(lo+hi)*.5;vol=((z+self.x*st)/ct).clip(0,self.h)@self.area
            if ct<0:vol=self.capacity-vol
            if vol<ml:lo=z
            else:hi=z
        return .5*(lo+hi)
    def capacity_at_lip(self,theta):
        return (self.h-(self.r-self.x)*np.tan(theta)).clip(0,self.h)@self.area
    def discharge(self,theta,ml):
        if ml<=.35 or theta<.10:return 0.,0.
        if theta<1.56 and self.capacity_at_lip(theta)>=ml:return 0.,0.
        head=max(0.,self.solve(theta,ml)-(self.h*cos(theta)-self.r*sin(theta)))
        flux=.65*(2/3)*.043*sqrt(2*9.81)*head**1.5*1e6
        if theta>1.56:flux=max(flux,(ml-.35)*max(0.,-cos(theta))*32)
        return min(ml-.35,flux*H),head

class SurfaceModes:
    """Small-amplitude gravity/capillary modes of a cylindrical reservoir."""
    def __init__(self,radius):
        self.radius=radius
        # Real Neumann eigenfunctions have zero radial slope at the wall.
        self.order=np.repeat([0,1,1,2,2],3)
        self.sine=np.repeat([False,False,True,False,True],3)
        self.kn=np.concatenate([jnp_zeros(m,3) for m in (0,1,1,2,2)])/radius
        root=self.kn*radius
        self.area=pi*radius**2*(1-(self.order/root)**2)*jv(self.order,root)**2
        self.area[self.order>0]*=.5
        self.q=np.zeros(len(root));self.v=self.q.copy();self.age=0
    def basis(self,x,y):
        rho=np.hypot(x,y)[...,None];phi=np.arctan2(y,x)[...,None]*self.order
        return jv(self.order,rho*self.kn)*np.where(self.sine,np.sin(phi),np.cos(phi))
    def advance(self,depth,hits):
        if not hits and np.max(abs(self.q))+H*np.max(abs(self.v))<2e-7:
            if np.any(self.q):
                self.q[:]=0;self.v[:]=0;self.age+=1
            return
        depth_factor=self.kn*np.tanh(self.kn*depth)
        omega=np.sqrt((9.81+.072/1000*self.kn**2)*depth_factor)
        for x,y,impulse in hits:
            self.v-=impulse*self.basis(x,y)*depth_factor/(1000*self.area)
        phase=omega*H
        q,v=self.q,self.v
        decay=np.exp(-H*(2.8+.012*self.kn))
        self.q=decay*(q*np.cos(phase)+v*H*np.sinc(phase/pi))
        self.v=decay*(v*np.cos(phase)-q*omega*np.sin(phase))
        self.age+=1

class Liquid:
    def __init__(self):
        self.basin=Basin();self.ml={'jug':725.,'a':0.,'b':0.}
        self.water={'jug':18.4,'a':22.,'b':22.}
        self.temp={k:22.+i*.045 for i,k in enumerate(PATH)}
        self.waves={k:SurfaceModes(R[k]) for k in ('a','b')}
        self.outlet=None;self.landing=None
        self.drops=[];self.spill=0.;self.landed=[];self.impact={'a':0.,'b':0.};self.rate=0.
    def height(self,k):
        area=pi*R[k]**2 if k=='jug' else bore_section(k)[3]
        return FLOOR[k]+self.ml[k]*1e-6/area
    def step(self,P,A,V,W):
        p=P['jug'];rot=A['jug']
        theta=atan2(np.linalg.norm(rot[2,:2]),rot[2,2])
        # Lowest rim azimuth follows the actual quaternion, including off-axis disturbances.
        downhill=-rot[2,:2]/max(np.linalg.norm(rot[2,:2]),1e-10)
        m,head=self.basin.discharge(theta,self.ml['jug'])
        self.rate=m/H;self.impact={'a':0.,'b':0.}
        self.outlet=None;self.landing=None;hits={'a':[],'b':[]}
        if m:
            edge=rot@np.r_[R['jug']*downhill,HEIGHT]
            u=V['jug']+np.cross(W['jug'],edge)+rot@np.r_[downhill*.16*sqrt(2*9.81*head),0.]
            self.outlet=p+edge
            self.drops.append([p+edge,u,m,self.water['jug']]);self.ml['jug']-=m
        flying=[]
        for pos,u,m,temp in self.drops:
            old=pos.copy();pos+=u*H+[0,0,-4.905*H**2];u[2]-=9.81*H
            for k in ('a','b'):
                up=A[k][:,2];dist=(pos-P[k])@up-self.height(k);prev=(old-P[k])@up-self.height(k)
                if dist<=0<=prev:
                    impact=old+(pos-old)*prev/(prev-dist)
                    local=A[k].T@(impact-P[k])
                    if np.linalg.norm(local[:2])<=R[k]:
                        self.landing=impact
                        hits[k].append((*local[:2],m*.001*abs(u@up)))
                        self.water[k]=(self.water[k]*self.ml[k]+temp*m)/(self.ml[k]+m)
                        self.impact[k]+=m*.001*abs(u@up)/H;self.ml[k]+=m;break
            else:
                if pos[2]<=TOP:self.spill+=m;self.landed.append([*pos[:2],m])
                else:flying.append([pos,u,m,temp])
        self.drops=flying
        for k,wave in self.waves.items():
            wave.advance(self.height(k)-FLOOR[k],hits[k])
        for k in PATH:
            tw=self.temp[k];q=(22.-tw)*.48+(.035 if k in ('a','b') else 0.)
            if k in self.ml and self.ml[k]>.005:
                area=pi*R[k]**2+2*self.ml[k]*1e-6/R[k]
                energy=(tw-self.water[k])*area*88
                self.water[k]+=(energy+(22.-self.water[k])*pi*R[k]**2*8)*H/(4.18*self.ml[k]);q-=energy
            self.temp[k]+=q*H/(MASS[k]*(830 if k=='jug' else 500))
    def balance(self):
        return abs(725.-sum(self.ml.values())-self.spill-sum(d[2] for d in self.drops))
class PoolSurface:
    """An indexed, closed optical volume with a fixed machined window boundary."""
    def __init__(self,k):
        self.k=k
        _,directions,edge,self.area=bore_section(k)
        r=R[k];n=len(edge);self.n=n
        # The capillary profile resolves the contact line including the
        # prismatic patch. The steel and glass touch the same wet boundary.
        inset=np.r_[0.,.00023,.00065,.0014,.0026,.0045,.0075,.014,np.linspace(.021,r,17)[:-1]]
        ring=np.stack([edge*(1-d/r) for d in inset])
        top=np.vstack([ring.reshape(-1,2),[0.,0.]])
        top[:n]+=.000015*directions
        i=np.arange(n);j=(i+1)%n
        faces=[]
        for offset in range(0,len(top)-1-n,n):
            faces.extend([np.column_stack((offset+i,offset+j,offset+j+n)),
                          np.column_stack((offset+i,offset+j+n,offset+i+n))])
        start=len(top)-n-1
        faces.append(np.column_stack((start+i,start+j,np.full(n,len(top)-1))))
        tri=np.vstack(faces).astype('i')
        weights=np.zeros(len(top))
        a,b,c=top[tri].transpose(1,0,2)
        e,f=b-a,c-a
        weights3=np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0])/6
        np.add.at(weights,tri,weights3[:,None])
        self.optical_area=weights.sum()
        self.rise=np.r_[np.repeat(np.exp(-inset/.0027),n),np.exp(-r/.0027)]
        self.rise-=weights@self.rise/self.optical_area
        basis=SurfaceModes(r).basis(top[:,0],top[:,1])
        self.basis=basis-weights@basis/self.optical_area
        # Solids share their physical boundary. A 15 micrometre numerical
        # overlap on the glass and steel side prevents a spurious air film.
        bottom=len(top)
        self.points=np.zeros((bottom+n+1,3))
        self.points[:bottom,:2]=top
        self.points[bottom:bottom+n,:2]=self.points[:n,:2]
        self.points[bottom:,2]=FLOOR[k]-.000015
        self.facets=np.vstack([tri,np.column_stack((bottom+i,bottom+j,j)),
                               np.column_stack((bottom+i,j,i)),
                               np.column_stack((bottom+j,bottom+i,np.full(n,bottom+n)))])
        self.top=bottom
        self.authored=False
    def update(self,g,liquid):
        depth=liquid.ml[self.k]*1e-6/self.area
        wave=self.basis@liquid.waves[self.k].q
        wave*=min(1.,.65*depth/max(1.e-12,np.max(abs(wave))))
        # Keep the signed optical volume equal to the measured water charge,
        # including the tolerance at the solid interface.
        bottom=FLOOR[self.k]-min(.000015,.01*depth)
        self.points[self.top:,2]=bottom
        mean=bottom+liquid.ml[self.k]*1e-6/self.optical_area
        self.points[:self.top,2]=mean+min(.0017,.65*depth)*self.rise+wave
        xyz=self.points.astype('f')
        g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
        if not self.authored:
            g.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(self.facets),3,'i')))
            g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(self.facets.ravel().astype('i')))
            self.authored=True
        g.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((xyz.min(0),xyz.max(0)))))

class WaterMeshes:
    def __init__(self,stage):
        self.seen={};self.active={};self.allocated=set();self.pools={k:PoolSurface(k) for k in ('a','b')}
        self.mesh={k:UsdGeom.Mesh.Get(stage,PATH[k]+'/Water') for k in R}
        self.jet=UsdGeom.Mesh.Get(stage,'/World/Prep/Jet')
        a=np.arange(80)*2*pi/80;self.circle=np.column_stack((np.cos(a),np.sin(a)))
    def fixed_triangles(self,key,g,points,triangles,capacity):
        # Keep the RTX mesh topology resident. Unused capacity has zero area.
        # Only vertices of actual hydrostatic cells or ballistic parcels can
        # intersect a ray. Bounds are calculated from the occupied cells.
        if len(triangles)>capacity:raise RuntimeError('Liquid mesh capacity: '+key)
        actual=points[triangles].reshape(-1,3).astype('f')
        full=np.empty((3*capacity,3),'f');full[:len(actual)]=actual;full[len(actual):]=actual[-1]
        g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(full))
        if key not in self.allocated:
            g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(len(full),dtype='i')))
            g.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(capacity,3,'i')))
            self.allocated.add(key)
        g.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)],dtype='f')))
    def draw(self,F,A):
        for k,g in self.mesh.items():
            visible=F.ml[k]>=1e-7
            if self.active.get(k)!=visible:
                g.GetVisibilityAttr().Set('inherited' if visible else 'invisible');self.active[k]=visible
            if not visible:continue
            # An unchanged fill and orientation has exactly the same local geometry.
            state=(F.ml[k],*A[k][2]) if k=='jug' else (F.ml[k],F.waves[k].age)
            if self.seen.get(k)==state:continue
            self.seen[k]=state
            rad=R[k]-.00025;xy=rad*self.circle;floor=FLOOR[k];up=A[k][2]
            if k=='jug':
                theta=np.arccos(np.clip(up[2],-1,1))
                level=F.basin.solve(theta,F.ml[k])+floor*up[2]
                low=np.column_stack((xy,np.full(len(xy),floor)));high=low.copy();high[:,2]=HEIGHT
                corners=np.vstack((low,high));d=corners@up-level
                n=len(xy);i=np.arange(n)
                edges=np.vstack((np.column_stack((i,(i+1)%n)),np.column_stack((n+i,n+(i+1)%n)),np.column_stack((i,n+i))))
                a,b=edges.T;cross=d[a]*d[b]<0;a=a[cross];b=b[cross]
                cuts=corners[a]+(corners[b]-corners[a])*(d[a]/(d[a]-d[b]))[:,None]
                pts=np.vstack((corners[d<=0],cuts))
                hull=ConvexHull(pts);tri=hull.simplices.copy()
                normals=np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]])
                flip=(normals*hull.equations[:,:3]).sum(1)<0;tri[flip]=tri[flip,::-1]
                self.fixed_triangles('jug',g,pts,tri,384)
            else:
                self.pools[k].update(g,F)
        self.draw_jet(F.drops,F.outlet,F.landing)
    def draw_jet(self,drops,outlet,landing):
        visible=bool(drops)
        if self.active.get('jet')!=visible:
            self.jet.GetVisibilityAttr().Set('inherited' if visible else 'invisible');self.active['jet']=visible
        if not visible:return
        points=[];triangles=[]
        # Join the finite volumes of a coherent jet. At low flux, surface
        # tension contracts detached cells to drops of the recorded volume.
        ang=np.arange(12)*2*pi/12;c=np.cos(ang)[:,None];s=np.sin(ang)[:,None]
        cells=list(reversed(drops))
        for i,(p,v,m,temp) in enumerate(cells):
            speed=max(.025,np.linalg.norm(v));t=v/speed
            b=np.cross(t,[0,1,0]);b/=max(np.linalg.norm(b),1.e-8);a=np.cross(b,t)
            length=speed*H
            rad=sqrt(m*1e-6/(pi*length))
            weber=1000*speed**2*rad*2/.072
            if rad>.00065 and weber>1.:
                begin=(cells[i-1][0]+p)/2 if i else p-t*length*.5
                end=(cells[i+1][0]+p)/2 if i+1<len(cells) else p+t*length*.5
                if i==0 and outlet is not None:begin=outlet
                if i==len(cells)-1 and landing is not None:end=landing
                r=sqrt(m*1e-6/(pi*max(.0001,np.linalg.norm(end-begin))))
                # Halfway radii interpolate neighboring hydraulic sections.
                def other(j):
                    if not 0<=j<len(cells):return r
                    _,u,vol,_=cells[j]
                    return sqrt(vol*1e-6/(pi*max(.025,np.linalg.norm(u))*H))
                rings=[(begin,(other(i-1)+r)*.5),(p,r),(end,(r+other(i+1))*.5)]
            else:
                r=(m*1e-6*3/(4*pi))**(1/3)
                rings=[(p+t*r*z,r*sqrt(max(.001,1-z*z))) for z in (-1,-.70,0,.70,1)]
            off=sum(len(v) for v in points)
            for center,radius in rings:points.append(center+radius*(a*c+b*s))
            for j in range(len(rings)-1):
                u=off+12*j+np.arange(12);w=off+12*j+(np.arange(12)+1)%12
                triangles.extend((np.column_stack((u,w,w+12)),np.column_stack((u,w+12,u+12))))
        pts=np.vstack(points).astype('f');idx=np.vstack(triangles).astype('i')
        self.fixed_triangles('jet',self.jet,pts,idx,2048)
