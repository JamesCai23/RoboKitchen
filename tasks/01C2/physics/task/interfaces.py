"""Contact geometry in metres. Both the ladle and the prep bowl sample
the edible surfaces used for USD and the temperature raster."""
import math
import numpy as np
from scipy.spatial import ConvexHull
from .lots import sites

A=np.array
def shell(b,j):
    from .surfaces import Scene
    s=Scene(b)
    if j<20:s.chicken(j,np.zeros(3),b.rot[j])
    else:s.veg(b.idkeys[j][0],j,np.zeros(3),b.rot[j])
    return np.concatenate([part[0] for group in s.groups.values() for part in group])

def bowl_inner(r,h):
    return [(r,h-.001),(.959*r,.65*h),(.87*r,h*.247),(.78*r,.001),(.78*r*.90,0),(0,0)]

def tilt(a):
    c=math.cos(a);s=math.sin(a)
    return A([[1.,0.,0.],[0.,c,-s],[0.,s,c]])

class Interfaces:
 def prep_meat(self):
    self.glaze=np.zeros(self.N)
    self.rolling={}
    self.wet_velocity=np.zeros((20,3))
    self.mouth={}
    self.swept={}
    self.bowl_contact=[]
    # Loose crosswise cuts on the board side of the bowl. Relax the pile
    # against its real faceted base at reset with the same wet constraints.
    rng=np.random.default_rng(511)
    r,h=sites['chicken'][3:]
    a=(np.arange(48)+.5)*math.pi/24
    planes=[];limit=[]
    profile=bowl_inner(r,h)
    for (ro,zo),(ri,zi) in zip(profile,profile[1:]):
        if zi==zo:continue
        slope=(ro-ri)*math.cos(math.pi/48)/(zo-zi)
        scale=math.hypot(1,slope)
        for t in a:
            planes.append([math.cos(t)/scale,math.sin(t)/scale,-slope/scale])
            limit.append((ri*math.cos(math.pi/48)-slope*zi)/scale)
    planes.append([0,0,-1]);limit.append(0.)
    self.planes=A(planes)
    self.bounds=[];self.rawshape=[]
    self.lobes=[];self.radii=[]
    for j in range(20):
        x,y=(j%2-.5)*.070,(j%10//2-2)*.032
        theta=(j//10)*1.04+rng.uniform(-.24,.24)
        self.rot[j]=theta
        self.X[j]=tilt_z(theta)@A([x,y])+rng.normal(0,.003,2)
        self.Y[j]=.026*(j//10)
        P=shell(self,j)
        hull=P[ConvexHull(P).vertices]
        self.rawshape.append(hull)
        self.bounds.append(A(limit)-(hull@self.planes.T).max(0))
        along=A([math.cos(theta),math.sin(theta),0.])
        extent=P@along
        # Three load-bearing lobes, compressed slightly by neighbouring cuts.
        offsets=[];radii=[]
        for t in (.23,.50,.77):
            loc=extent.min()+t*np.ptp(extent)
            part=P[np.abs(extent-loc)<.008]
            centre=(part.min(0)+part.max(0))/2
            offsets.append(centre+along*(loc-centre@along))
            radii.append(min(.014,max(.009,.46*np.ptp(part[:,2]))))
        self.lobes.append(offsets);self.radii.append(radii)
    self.bounds=A(self.bounds)-.00008
    self.lobes=A(self.lobes);self.radii=A(self.radii)
    for i in range(55):self.settle(np.arange(20),.005,0.,0.,np.zeros(3))
    self.wet_velocity.fill(0.);self.V[:20]=0.
 def settle(self,ids,dt,angle,omega,acc):
    q=np.column_stack((self.X[ids],self.Y[ids]))
    old=q.copy();v=self.wet_velocity[ids]
    # Moving-frame gravity, grip acceleration and centrifugal acceleration.
    g=(A([0,0,-9.81])-acc)@tilt(angle)
    v+=dt*g
    v[:,1:]+=dt*omega**2*(q[:,1:]+self.lobes[ids,1,1:])
    # Viscous sliding of wet cuts and static adhesion at small slopes.
    speed=np.linalg.norm(v[:,:2],axis=1)
    v[:,:2]*=np.maximum(0,1-dt*.23*max(0,-g[2])/(speed+.000001))[:,None]
    v*=math.exp(-dt*21.)
    q+=dt*v
    radii=self.radii[ids].ravel()
    ii=np.repeat(np.arange(len(ids)),3)
    u,w=np.triu_indices(len(ii),1)
    diff=ii[u]!=ii[w];u,w=u[diff],w[diff]
    rest=radii[u]+radii[w]
    bounds=self.bounds[ids]
    reaction=np.zeros_like(v)
    for it in range(5):
        if it<3:
            centres=(q[:,None]+self.lobes[ids]).reshape(-1,3)
            d=centres[u]-centres[w]
            r2=np.sum(d*d,axis=1)
            hit=r2<rest**2
            scale=.21*(rest[hit]/np.sqrt(r2[hit]+1.e-13)-1)
            dx=d[hit]*scale[:,None]
            np.add.at(q,ii[u[hit]],dx)
            np.add.at(q,ii[w[hit]],-dx)
        gap=q@self.planes.T-bounds
        j=gap.argmax(1)
        move=np.maximum(0,gap[np.arange(len(ids)),j])[:,None]*self.planes[j]
        q-=move;reaction-=move
    self.X[ids]=q[:,:2];self.Y[ids]=q[:,2]
    self.wet_velocity[ids]=(q-old)/dt
    self.V[ids]=self.wet_velocity[ids,:2]
    return reaction*self.origin[ids,None]*.001/dt
 def slide_bowl(self,h,sub):
    if self.attached!='chicken' or not self.destination:return
    p0,v0,theta=self.previous_grip
    omega=(self.angle-theta)/.05
    dt=h/5
    for i in range(5):
        f=(sub*5+i+1)/10
        p=p0+f*(self.p-p0);angle=theta+f*(self.angle-theta)
        self.free_meat(dt)
        ids=A(self.ids['chicken'])
        if not len(ids):continue
        impulse=self.settle(ids,dt,angle,omega,(self.v-v0)/.05)
        self.slide_work+=float(np.sum(np.linalg.norm(impulse,axis=1)*np.linalg.norm(self.wet_velocity[ids],axis=1)))
        self.bowl_J+=impulse.sum(0)
        for j in ids[self.Y[ids]>=self.height+.001]:
            # Last point of the strip clears the rim. Preserve the mesh frame
            # and the transport velocity, including the rotating grip.
            local=A([*self.X[j],self.Y[j]])
            spin=omega*A([0.,-local[2],local[1]])
            q=p+tilt(angle)@local
            v=v0+f*(self.v-v0)+tilt(angle)@(self.wet_velocity[j]+spin)
            m=self.origin[j]
            self.ids['chicken'].remove(j)
            self.box['chicken']['chicken']-=m
            self.load-=.001*m
            self.flow+=m/h
            self.rolling[j]=[angle,omega]
            self.flying.append((q,v,dict(chicken=m),[int(j)],self.T['chicken'],self.destination))
            self.record('bowl_exit',id=int(j),seconds=self.t+f*.05,point=q.copy(),velocity=v.copy(),
                angle=angle,grip=p,local=local,lip_m=self.height,radius_m=self.radius,
                max_r_m=np.linalg.norm(self.rawshape[j][:,:2]+local[:2],axis=1).max(),
                wall_gap_m=(self.bounds[j]-self.planes@local).min(),g=m)
 def free_meat(self,dt):
    others=[]
    for packet in self.flying:
        q,v,d,ids,T,k=packet
        if not ids or ids[0] not in self.rolling:
            others.append(packet);continue
        j=ids[0];roll=self.rolling[j]
        roll[0]+=dt*roll[1]
        q+=dt*v;q[2]-=.5*dt*dt*9.81;v[2]-=dt*9.81
        depth=-(self.rawshape[j]@tilt(roll[0])[2]).min()
        if q[2]-depth>sites[k][2]+self.level(k):
            others.append(packet);continue
        xy=q[:2]-A(sites[k][:2])
        clear=sites[k][3]-np.linalg.norm(xy)
        self.minClear=min(self.minClear,clear)
        self.deposit(k if clear>0 else 'loss',d,ids,T,xy,v[2])
        self.X[j]=xy;self.Y[j]=depth+self.level(k)
        self.V[j]=.42*v[:2]
        roll[1]*=.24
    self.flying=others
 def settle_roll(self,h):
    for j in list(self.rolling):
        if j not in self.ids['pan']:continue
        a,w=self.rolling[j]
        # Damped rolling contact with the pan floor after first touchdown.
        w+=h*(-216*a-24*w);a+=h*w
        self.Y[j]=-(self.rawshape[j]@tilt(a)[2]).min()
        self.rolling[j]=[a,w]
        if abs(a)<.003 and abs(w)<.04:
            del self.rolling[j]

def tilt_z(a):
    c=math.cos(a);s=math.sin(a)
    return A([[c,-s],[s,c]])
