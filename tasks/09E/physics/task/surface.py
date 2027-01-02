"""Conservative linear free-surface waves in the pot's circular cavity."""
import numpy as np
from scipy.ndimage import correlate
class Waves:
    def __init__(self,radius=.182,bins=41):
        self.r=radius;self.n=bins;self.dx=2*radius/(bins-1)
        u=np.linspace(-radius,radius,bins,dtype=np.float32)
        self.x,self.y=np.meshgrid(u,u)
        self.inside=self.x**2+self.y**2<=radius**2
        self.h=np.zeros_like(self.x)
        self.u=np.zeros((bins,bins-1),np.float32);self.v=np.zeros((bins-1,bins),np.float32)
        self.xface=self.inside[:,:-1]&self.inside[:,1:]
        self.yface=self.inside[:-1,:]&self.inside[1:,:]
        self.ux=np.zeros_like(self.h);self.vy=np.zeros_like(self.h)
        self.neighbours=np.array([[0,1,0],[1,0,1],[0,1,0]],dtype=np.float32)
        self.degree=correlate(self.inside.astype('f'),self.neighbours,mode='constant')
        self.scratch=np.empty_like(self.h)
        self.last=None;self.capillary=self.h.copy()
        from .wave_native import grid
        self.native=grid(self)
    def grid(self,xy):
        return np.clip((xy+self.r)/self.dx,0,self.n-1.0001)
    def weights(self,xy):
        uv=self.grid(xy)
        ij=uv.astype(np.int32)
        dx,dy=(uv-ij).T
        i,j=ij.T
        return (j*self.n+i,(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy)
    def field_at(self,field,weights):
        origin,a,b,c,d=weights
        plane=field.ravel()
        return a*plane[origin]+b*plane[origin+1]+c*plane[origin+self.n]+d*plane[origin+self.n+1]
    def interpolate(self,weights,contact=False):
        return self.field_at(self.h+self.capillary if contact else self.h,weights)
    def velocity(self,xy):
        weights=self.weights(xy)
        return np.column_stack((self.field_at(self.ux,weights),self.field_at(self.vy,weights)))
    def sample(self,xy,contact=False):
        return self.interpolate(self.weights(xy),contact)
    def laplacian(self,field):
        correlate(field,self.neighbours,output=self.scratch,mode='constant')
        return (self.scratch-self.degree*field)*self.inside
    def distribute(self,xy,displaced):
        field=np.zeros_like(self.h)
        uv=self.grid(xy);ij=uv.astype(np.int32);dx,dy=(uv-ij).T;i,j=ij.T
        dh=displaced/self.dx**2
        for a,b,weight in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
            np.add.at(field,(j+b,i+a),weight*dh)
        # The pot wall reflects the column source. Each interior face exchanges
        # equal and opposite heights, including cells on the circular boundary.
        field*=self.inside
        for _ in range(3):
            field+=.125*self.laplacian(field)
        return field
    def pulse(self,xy,volume):
        if self.native is not None:return self.native.advance(xy,volume,0.,0.,1)
        field=self.distribute(xy,volume)
        field[self.inside]-=field[self.inside].mean()
        self.h+=field
    def step(self,xy,displaced,depth,dt):
        if self.native is not None:return self.native.advance(xy,displaced,depth,dt)
        field=self.distribute(xy,displaced)
        if self.last is not None:
            impulse=(field-self.last)*self.inside
            impulse[self.inside]-=impulse[self.inside].mean()
            self.h+=impulse
        self.last=field
        depth=max(.006,min(.096,depth))
        sub=max(1,int(np.ceil(dt*np.sqrt(9.81*depth)/(.60*self.dx))))
        step=dt/sub
        friction=np.exp(-3.1*step)
        for _ in range(sub):
            # Staggered face velocities carry equal and opposite flux between
            # adjacent columns. Closed faces reflect pressure at the pot wall.
            self.u*=friction;self.v*=friction
            self.u-=9.81*(step/self.dx)*np.diff(self.h,axis=1)*self.xface
            self.v-=9.81*(step/self.dx)*np.diff(self.h,axis=0)*self.yface
            qx=self.u*(step*depth/self.dx);qy=self.v*(step*depth/self.dx)
            self.h[:,:-1]-=qx;self.h[:,1:]+=qx
            self.h[:-1,:]-=qy;self.h[1:,:]+=qy
        self.ux.fill(0);self.vy.fill(0)
        self.ux[:,:-1]+=.5*self.u;self.ux[:,1:]+=.5*self.u
        self.vy[:-1,:]+=.5*self.v;self.vy[1:,:]+=.5*self.v
        self.capillary=np.minimum(.0019,.17*field)
