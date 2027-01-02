"""Volume-preserving 08M optical surfaces, driven by the same wet inventories."""
from math import pi,sin,cos,sqrt,atan2,exp
import numpy as np
from .plant import R,H,FLOOR,POTS,G,TOP,DT

def normalise(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-14)

def weights(x,y,f):
    # Vertex quadrature for the triangulation of each annular strip.
    # Each triangle contributes its area times the mean of its vertices.
    area2=x*np.roll(y,-1)-y*np.roll(x,-1)
    left=np.roll(area2,1)
    a,b=f[:-1],f[1:]
    w=np.zeros((len(f),len(x)))
    w[:-1]=(a-b)*((a+b)*area2+a*left)/6.
    w[1:]+=(a-b)*((a+b)*left+b*area2)/6.
    return w

class FreeSurface:
    def __init__(self,k,n):
        self.k=k;self.r=R[k]-.00012;self.h=H[k]-FLOOR
        self.n=n
        self.f=(np.r_[1.,np.linspace(.9835,.0001,32)] if k in POTS else
                np.array([1.,.98,.945,.89,.77,.56,.32,.0001]))[:,None]
        self.round=self.footprint(-self.r)
        self.witness=None
    def footprint(self,xmin):
        r=self.r
        if xmin<=-r:
            az=2*pi*np.arange(self.n)/self.n
            center=0.
        else:
            limit=np.arccos(np.clip(xmin/r,-1.,1.))
            az=np.linspace(-limit,limit,self.n)
            center=(xmin+r)*.5
        dx=r*np.cos(az)-center;dy=r*np.sin(az)
        x=center+self.f*dx;y=self.f*dy
        w=weights(dx,dy,self.f)
        return x,y,w,(x*x+y*y)**10/r**20
    def impact_wave(self,x,y,w,fluid,z):
        # Reduced gravity-wave response to measured incoming packets. The
        # individual footprints and energy budget follow from mass and
        # downward momentum. The parcel centroids are in vessel coordinates.
        # The capillary length sets a lower spatial scale for this
        # reduced liquid boundary. Average the pressure footprint over
        # that width, with the same signed radial impulse. The original
        # narrow ring aliased the steepest portion of the contact wave.
        capillary_sq=.072/(1000.*G)
        wave=np.zeros_like(x)
        events=fluid.impacts[self.k]
        masses=fluid.impact_ml[self.k]
        assert len(events)==len(masses)
        energy=0.
        speed=min(.39,sqrt(G*z))
        for (ti,x0,y0,impulse),ml in zip(events,masses):
            age=max(0.,fluid.age-ti)
            mass=ml*.001
            down=impulse/mass
            jet=sqrt((ml*1.e-6/DT)/(pi*max(.1,down)))
            radius=.003+jet
            # Gravity and surface tension disperse the annular front.
            # Cap the initial displacement by its own kinetic head.
            amp=min(.0085,down**2/(2*G),impulse/(1000*pi*radius**2*1.8))
            energy+=.5*down*impulse*exp(-2*age/.115)
            dx=x-x0;dy=y-y0
            d=np.sqrt(dx*dx+dy*dy)
            if age<.15:
                near=d/radius
                phi=np.arctan2(dy,dx)
                # The inflow moves across the pool. The near rim steepens
                # on the short side and follows the changing contact centre.
                skew=(dx*x0+dy*y0)/(self.r*(d+.0001))
                rim=1.56+.14*skew+.08*np.sin(5*phi+280*x0)
                width=sqrt(.39**2+2.*capillary_sq/radius**2)
                crest=(1.+.22*np.cos(5*phi+280*x0)+.15*skew)*(.39/width)*np.exp(-((near-rim)/width)**2)
                spread=1.+2.*capillary_sq/radius**2
                wave+=amp*exp(-age/.030)*(crest-np.exp(-near**2/spread)/spread)
            if age>0.:
                width=.006+age*.017
                spread=sqrt(width**2+2.*capillary_sq)
                q=(d-speed*age-1.52*radius)/spread
                # Radial Gaussian-wave convolution, including the
                # reduction of the carrier at high spatial frequency.
                gain=width/spread*exp(-.5*2.15**2*capillary_sq/spread**2)
                wave+=.47*amp*gain*exp(-age/.115)*np.exp(-q*q)*np.cos(q*2.15*width/spread)
        wave-=np.sum(w*wave)/w.sum()
        # Zero integrated displacement, limited to 12% of the remaining
        # normal impact energy as gravitational potential. Leave clearance
        # at the rim and bed for the separately integrated contact line.
        potential=.5*1000*G*np.sum(w*wave**2)
        wave*=min(1.,sqrt(.12*energy/max(1.e-20,potential)),
                  min(.010,.53*z,.8*(self.h-z))/max(1.e-12,float(abs(wave).max())))
        self.response=dict(recent_ml=sum(masses),recent_Ns=sum(e[3]for e in events),
            incident_decayed_J=energy,raised_J=float(.5*1000*G*np.sum(w*wave**2)),
            displaced_net_ml=float(1.e6*np.sum(w*wave)),range_mm=float(1000*np.ptp(wave)))
        return wave
    def height(self,xy):
        # Interpolate along the two triangles per annulus sector with
        # the same diagonal as the volume quadrature. Resolve xy in the
        # (not orthogonal) basis of the two bounding radial directions.
        az=np.arctan2(xy[:,1],xy[:,0])*(self.n/(2*pi))
        j=np.floor(az).astype(int)
        angle=az-j
        delta=2*pi/self.n
        right=np.sin(delta*angle)
        radial=right+np.sin(delta*(1.-angle))
        r=np.clip(np.linalg.norm(xy,axis=1)*radial/(self.r*sin(delta)),self.f[-1,0],1.)
        i=np.searchsorted(-self.f[:,0],-r).clip(1,len(self.f)-1)
        outer,inner=self.f[i-1,0],self.f[i,0]
        u=(outer-r)/(outer-inner)
        beta=r*right/radial
        b1=np.minimum(u,beta/inner)
        b0=np.maximum(0.,(beta-u*inner)/outer)
        a,b=j%self.n,(j+1)%self.n
        z=self.levels
        return (1-u-b0)*z[i-1,a]+b0*z[i-1,b]+(u-b1)*z[i,a]+b1*z[i,b]
    def solve(self,fluid,angle):
        k=self.k
        v=fluid.v[k]*1.e-6
        r=self.r;h=self.h
        upright=abs(angle)<.008 or k in POTS
        self.response=None
        st,ct=sin(angle),cos(angle)
        x,y,w,cap=self.round
        if upright:
            z=v/w.sum()
            # Even the thin residue must supply its own raised contact line.
            rise=.00077*(cap-np.sum(cap*w)/w.sum())
            rise*=min(1.,.85*z/max(1.e-12,-rise.min()))
            if k in POTS:
                if fluid.impacts[k]:rise+=self.impact_wave(x,y,w,fluid,z)
            else:
                rise+=min(.0025,fluid.agitation[k])*(1-self.f**2)*np.sin(280*x+160*y+fluid.age*21)
            depth=z+rise
        else:
            z=fluid.basin[k].solve(angle,fluid.v[k])
            # Only the gravity-wetted circular segment is meshed. Preserve
            # the actual vertical wall even as the measure goes past vertical.
            if st>0.:
                xmin=(min(0.,ct*h)-z)/st
                if xmin>-r:
                    xmin=min(r-.000001,xmin)
                    for _ in range(8):
                        x,y,w,cap=self.footprint(xmin)
                        if w.sum()*h>=v:break
                        xmin=max(-r,r-1.4*(r-xmin))
            plane=(z+st*x)/(ct if abs(ct)>.0001 else (.0001 if ct>=0. else -.0001))
            depth=(plane if ct>=0. else h-plane).clip(0.,h)
            rise=.00077*cap+min(.0025,fluid.agitation[k])*(1-cap**.1)*np.sin(280*x+160*y+fluid.age*21)
            depth+=rise*((depth>0.)&(depth<h))
        # Use the actual faceted wetted area. Any capillary or wave volume
        # is borrowed from the bulk while clipped floor and rim stay fixed.
        depth=np.clip(depth,0.,h)
        for _ in range(5):
            residual=v-float(np.sum(w*depth))
            if abs(residual)<1.e-14:break
            free=(depth>0.)&(depth<h)
            area=np.sum(w*free)
            if area<=1.e-13:break
            depth=np.clip(depth+free*(residual/area),0.,h)
        volume=float(np.sum(w*depth))
        if abs(v-volume)>1.e-14:
            if volume>v:depth*=v/volume
            else:depth+=(h-depth)*((v-volume)/(h*w.sum()-volume))
        assert depth.min()>=-1.e-9 and depth.max()<=h+1.e-9
        free_z=FLOOR+(depth if ct>=0. else h-depth)
        self.levels=free_z
        sheet=np.stack((x,y,free_z),axis=-1)
        capface=sheet[[-1,0]].copy()
        capface[:,:,2]=FLOOR if ct>=0. else FLOOR+h
        # The rolled contact edge is part of the same wetted boundary.
        # Share the two seam rings exactly, with no coincident optical
        # faces on the side wall or at the first free-surface annulus.
        rim=sheet[0].copy()
        sign=1. if ct>=0 else -1.
        band=np.minimum(.00084,depth[0])
        below=rim.copy();below[:,2]-=sign*band
        edge=np.stack([below,rim,sheet[1]])
        body=np.concatenate((capface,below[None,:,:],sheet[1:]))
        if ct<0.:
            # After overturning, wind the facets outwards. Cycle the
            # rings so the join remains at body[2] -> body[3].
            body=np.roll(body[::-1],4-len(sheet),axis=0)
            edge=edge[::-1]
        real_depth=(free_z.astype('f').astype(float)-float(np.float32(FLOOR if ct>=0. else FLOOR+h)))*sign
        measured=float(np.sum(w*real_depth)*1e6)
        self.witness=dict(solved_ml=fluid.v[k],visible_body_ml=measured,
             max_depth_mm=float(np.max(depth)*1000),min_depth_mm=float(np.min(depth)*1000))
        if self.response:self.witness['impact_wave']=self.response
        assert abs(measured-fluid.v[k])<.001,(k,measured,fluid.v[k])
        return body.reshape(-1,3),edge.reshape(-1,3)

class PinchOff:
    """Capillary contraction of a cut-off, unstable thread in free fall."""
    def __init__(self,n=32,q=19):
        self.n=n
        self.q=q
        az=2*pi*np.arange(n)/n
        ang=np.linspace(-pi/2,pi/2,q)[:,None]
        radius=np.cos(ang);radius[[0,-1]]=0.
        self.xyz=np.stack((radius*np.cos(az),radius*np.sin(az),
                           np.broadcast_to(np.sin(ang),(q,n))),axis=-1)
        # Signed volume of the actual triangular tessellation, not that
        # of an infinite-resolution sphere. Each disconnected part has
        # two shared poles and no normals crossing from one drop to another.
        self.unit=self.volume(self.xyz)
        self.size=(q-2)*n+2
        self.faces=[]
        lo=self.size-2;hi=lo+1
        for j in range(n):
            nxt=(j+1)%n
            self.faces.append((lo,nxt,j))
            for k in range(q-3):
                a=k*n+j;b=k*n+nxt
                self.faces.append((a,b,b+n,a+n))
            self.faces.append((j+(q-3)*n,nxt+(q-3)*n,hi))
    def volume(self,p):
        a=p[:-1];b=np.roll(a,-1,axis=1);d=p[1:];c=np.roll(d,-1,axis=1)
        return float(np.sum(a*(np.cross(b,c)+np.cross(c,d)))/6.)
    def unstable(self,packets,elapsed):
        # Rayleigh-Plateau growth time and fastest wavelength for each
        # parcel's actual Q/v radius. The younger end is first in the list.
        if elapsed<=0.:return False
        for j,(_,v,ml,*_) in enumerate(packets):
            speed=max(.1,np.linalg.norm(v))
            r=sqrt(ml*1.e-6/(pi*speed*DT))
            if speed*DT<=9.02*r or elapsed+j*DT<2.92*sqrt(1000*r**3/.072):
                return False
        return True
    def solve(self,packets,elapsed,pool,base,A):
        parts=[];normals=[];faces=[];witness=[]
        for j,(p,v,ml,*_) in enumerate(packets):
            center=(p-base)@A
            scale=(ml*1.e-6/self.unit)**(1./3.)
            tension_s=sqrt(1000*scale**3/.072)
            initial=min(3.,max(1.,np.linalg.norm(v)*DT/(2.*scale)))
            ratio=1.+(initial-1.)*exp(-(elapsed+j*DT)/tension_s)
            radial=scale*ratio**(-1./3.)
            shape=self.xyz*np.array([radial,radial,ratio*radial])
            # Where the leading drop touches a corrugated pool, lift both
            # surfaces of each vertical slice by the same distance. Its
            # thickness and mass are preserved until the transport step
            # catches it. A distant airborne drop stays at its solved pose.
            if (np.linalg.norm(center[:2])+radial<pool.r and
                    center[2]<pool.levels.max()+ratio*radial):
                xy=shape[:,:,:2]+center[:2]
                surface=pool.height(xy.reshape(-1,2)).reshape(self.q,self.n)
                gap=center[2]-abs(shape[:,:,2])-surface
                shape[:,:,2]+=np.maximum(.000015-gap,0.)
            points=(shape+center)@A.T+base
            around=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1)
            normal=normalise(np.cross(around,np.gradient(points,axis=0)))
            normal[0]=normalise(normal[1].mean(axis=0))
            normal[-1]=normalise(normal[-2].mean(axis=0))
            def compact(v):
                return np.concatenate((v[1:-1].reshape(-1,3),v[[0,-1],0]))
            parts.append(compact(points))
            normals.append(compact(normal))
            faces.extend([[j*self.size+k for k in face]for face in self.faces])
            visible=self.volume(points.astype('f').astype(float)-p)*1.e6
            assert abs(visible-ml)<.001
            witness.append(dict(ml=ml,visible_ml=visible,aspect=ratio,
                capillary_s=tension_s,age_since_cutoff_s=elapsed,relaxation_s=elapsed+j*DT))
        return np.concatenate(parts),np.concatenate(normals),faces,witness

class Caps:
    """Pinned, slightly asymmetric sessile droplets on the island stone."""
    def __init__(self,n=68):
        self.n=n
        self.f=np.array([1.,.979,.955,.927,.898,.844,.78,.693,.595,.488,.37,.26,.16,.08,0.])[:,None]
        self.h=np.array([0.,.019,.045,.084,.132,.229,.343,.481,.613,.743,.858,.933,.976,.994,1.])[:,None]
        self.phi=2*pi*np.arange(n)/n
        self.q=len(self.f)+2
        self.last=None
        self.witness=[]
    def solve(self,route):
        signature=tuple(tuple(p[:3])for p in route)
        if signature==self.last:return None
        self.last=signature
        self.witness=[]
        if not signature:return np.empty((0,3)),np.empty((0,3))
        pools=np.asarray(signature)
        distance=np.linalg.norm(pools[None,:,:2]-pools[:,None,:2],axis=2)
        np.fill_diagonal(distance,np.inf)
        scales=.48*distance.min(axis=1)
        # Solve all visible footprints in one batch. The area weights
        # use the same oriented triangles as the individual cap solver.
        cx,cy,ml=pools.T
        phase=(203*cx+301*cy)[:,None]
        a=self.phi[None,:]
        stretch=1.09+.085*np.sin(phase)
        radial=1.+.085*np.sin(3*a+phase)+.055*np.cos(5*a-phase*.64)+.017*np.sin(9*a+phase*.38)
        phi=1.7*np.sin(phase*.91)
        u=radial*np.cos(a)*stretch;v=radial*np.sin(a)/stretch
        x=u*np.cos(phi)-v*np.sin(phi);y=u*np.sin(phi)+v*np.cos(phi)
        area2=(x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1))[:,None,:]
        left=np.roll(area2,1,axis=2)
        low,high=self.f[:-1],self.f[1:]
        w=np.zeros((len(pools),len(self.f),self.n))
        w[:,:-1]=(low-high)*((low+high)*area2+low*left)/6.
        w[:,1:]+=(low-high)*((low+high)*left+high*area2)/6.
        dome=self.h*(1.+.07*self.f*np.cos(a-phi)[:,None,:]+.025*self.f*np.sin(4*a+phase)[:,None,:])
        unit=np.sum(w*dome,axis=(1,2))
        ratio=.246+.061*np.sin(phase[:,0]*1.7)
        radius=np.minimum((ml*1.e-6/(unit*ratio))**(1./3.),scales/np.max(np.hypot(x,y),axis=1))
        height=ml*1.e-6/(unit*radius**2)
        grid=np.stack((cx[:,None,None]+radius[:,None,None]*self.f*x[:,None,:],
                       cy[:,None,None]+radius[:,None,None]*self.f*y[:,None,:],
                       TOP+.000009+height[:,None,None]*dome),axis=-1)
        ng=normalise(np.cross(np.roll(grid,-1,axis=2)-np.roll(grid,1,axis=2),np.gradient(grid,axis=1)))
        ng[:,-1]=[0.,0.,1.]
        self.witness=np.column_stack((cx,cy,ml,1000*radius,1000*height,unit*radius**2*height*1.e6)).tolist()
        # Give the refracted ray a real, flat exit at the stone. Share
        # the perimeter exactly while keeping the two sets of normals apart.
        bottom=grid[:,[0,0]].copy()
        bottom[:,0,:,:2]=pools[:,None,:2]
        down=np.zeros_like(bottom);down[:,:,:,2]=-1.
        grid=np.concatenate((bottom,grid),axis=1)
        ng=np.concatenate((down,ng),axis=1)
        return grid.reshape(-1,3),ng.reshape(-1,3)
