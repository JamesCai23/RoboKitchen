"""Volume and heat transport in the thin film on the actual butcher blocks."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Vt
from .scene import ROOM,TOP,points

class CounterFilm:
    def __init__(self,stage,material,opacity):
        self.opacity=opacity
        self.surface=None
        self.appearance={}
        self.sampling=None
        cache=UsdGeom.BBoxCache(0.,['default','proxy','guide','render'])
        bounds=[]
        for p in stage.Traverse():
            if '/Servery/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI):
                b=cache.ComputeWorldBound(p).ComputeAlignedRange()
                if abs(b.GetMax()[2]-TOP)<.0005:
                    bounds.append(np.array([b.GetMin(),b.GetMax()])[:,:2])
        if len(bounds)!=4:raise ValueError('Four native block supports required')
        bounds=np.array(bounds);self.dx=.006
        self.origin=bounds[:,0,:].min(0)-2*self.dx
        hi=bounds[:,1,:].max(0)+2*self.dx
        nx,ny=np.ceil((hi-self.origin)/self.dx).astype(int)
        self.y,self.x=np.mgrid[:ny,:nx]*self.dx
        self.x+=self.origin[0];self.y+=self.origin[1]
        self.support=np.zeros((ny,nx),bool)
        for lo,hi in bounds:
            self.support|=(self.x>=lo[0])&(self.x<=hi[0])&(self.y>=lo[1])&(self.y<=hi[1])
        self.bed=.00005*np.sin(self.x*76+self.y*17)+.000035*np.sin(self.y*165+self.x*20)
        self.ml=np.zeros((ny,nx));self.heat=self.ml.copy();self.total=0.;self.flux_memory=None
        self.mesh=UsdGeom.Mesh.Define(stage,'/Service/WetCounter')
        self.mesh.CreateSubdivisionSchemeAttr('none');self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.SetNormalsInterpolation('vertex')
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        self.mesh.MakeInvisible()

    def window(self,margin):
        j,i=np.nonzero(self.ml>1e-12)
        if not len(i):return None
        return (slice(max(0,j.min()-margin),min(self.ml.shape[0],j.max()+margin+1)),
                slice(max(0,i.min()-margin),min(self.ml.shape[1],i.max()+margin+1)))

    def deposit(self,xy,velocity,amount,temp,obstacles=()):
        i,j=np.rint((xy-self.origin)/self.dx).astype(int)
        if not (0<=j<self.ml.shape[0] and 0<=i<self.ml.shape[1] and self.support[j,i]):
            return False
        # Initial contact patch depends on the falling parcel volume, lateral
        # momentum and impact speed. Subsequent spreading uses hydraulic head.
        r=(amount*1e-6*.75/np.pi)**(1/3)
        width=max(self.dx*.48,min(.025,r*(1.0+.35*abs(velocity[2]))))
        n=int(np.ceil(3.2*width/self.dx))
        box=(slice(max(0,j-n),min(self.ml.shape[0],j+n+1)),slice(max(0,i-n),min(self.ml.shape[1],i+n+1)))
        delta=np.stack((self.x[box]-xy[0],self.y[box]-xy[1]),axis=-1)
        speed=np.linalg.norm(velocity[:2])
        direction=velocity[:2]/max(speed,.001)
        parallel=delta@direction
        d2=(delta*delta).sum(-1)-parallel**2*(1.-1./(1.+min(2.,speed))**2)
        weight=np.exp(-d2/(2*width**2))*self.support[box]
        for centre,radius in obstacles:
            weight*=((self.x[box]-centre[0])**2+(self.y[box]-centre[1])**2>=radius**2)
        if weight.sum()<=1e-12:
            # A trapped contact film remains part of the physical counter ledger.
            self.ml[j,i]+=amount;self.heat[j,i]+=amount*temp;self.total+=amount
            return True
        m=amount*weight/weight.sum()
        self.ml[box]+=m;self.heat[box]+=m*temp;self.total+=amount
        return True

    def step(self,dt,pot,bowls):
        if self.total<=1e-10:return
        from .wave_native import film
        if film(self,dt,pot,bowls):return
        box=self.window(2)
        if box is None:return
        m=self.ml[box];energy=self.heat[box]
        x=self.x[box];y=self.y[box];h=m*(1e-6/self.dx**2)
        bed=self.bed[box];head=h+bed
        mobile=self.support[box].copy()
        for xy,r in [(pot,.176),*((b,.065) for b in bowls)]:
            mobile&=((x-xy[0])**2+(y-xy[1])**2>r*r)
        temperature=np.divide(energy,m,out=np.full_like(m,ROOM),where=m>1e-15)
        dm=np.zeros_like(m);de=np.zeros_like(m)
        for a,b in [((slice(None),slice(None,-1)),(slice(None),slice(1,None))),
                    ((slice(None,-1),slice(None)),(slice(1,None),slice(None)))]:
            d=head[a]-head[b]
            upstream=np.where(d>=0,h[a],h[b])
            drive=np.sign(d)*np.maximum(0.,abs(d)-.00013)
            q=(1030.*9.81/(3*.0038))*upstream**3*drive*dt*1e6
            q=np.minimum(np.maximum(q,-.22*m[b]),.22*m[a])*(mobile[a]&mobile[b])
            heat=q*np.where(q>=0,temperature[a],temperature[b])
            dm[a]-=q;dm[b]+=q;de[a]-=heat;de[b]+=heat
        m+=dm;energy+=de
        energy-=dt*.020*m*(temperature-ROOM)

    def soak(self,position,rotation,capacity,rate,dt):
        if self.total<1e-10 or capacity<=0:return 0.,ROOM
        i,j=np.rint((position[:2]-self.origin)/self.dx).astype(int)
        box=(slice(max(0,j-10),min(self.ml.shape[0],j+11)),slice(max(0,i-10),min(self.ml.shape[1],i+11)))
        m=self.ml[box];energy=self.heat[box]
        if not m.size:return 0.,ROOM
        dx=self.x[box]-position[0];dy=self.y[box]-position[1];dz=TOP-position[2]
        coordinates=[dx*rotation[0,k]+dy*rotation[1,k]+dz*rotation[2,k] for k in range(3)]
        coverage=np.clip((.037-abs(coordinates[0]))/self.dx+.5,0,1)*np.clip((.031-abs(coordinates[1]))/self.dx+.5,0,1)
        coverage*=abs(coordinates[2])<.012
        available=np.sum(m*coverage)
        if available<1e-12:return 0.,ROOM
        amount=min(available,rate*dt,capacity)
        fraction=coverage*(amount/available)
        temp=np.sum(energy*fraction)/amount
        m*=1.-fraction;energy*=1.-fraction;self.total=max(0.,self.total-amount)
        return amount,float(temp)

    def targets(self):
        if self.total<.0001:return []
        j,i=np.unravel_index(self.ml.argmax(),self.ml.shape)
        return [[self.x[j,i],self.y[j,i],self.total,self.heat[j,i]/max(self.ml[j,i],1e-12)]]

    def temperature(self,xy):
        # Sample heat and mass with the same footprint as the reconstructed cap.
        origin,spacing,h,energy=self.surface
        ji=((xy-origin)/spacing).T[::-1]
        m=map_coordinates(h,ji,order=1,mode='nearest')
        q=map_coordinates(energy,ji,order=1,mode='nearest')
        return np.divide(q,m,out=np.full_like(q,np.nan),where=m>1e-12)

    def publish(self):
        self.surface=None
        self.appearance={}
        box=self.window(4) if self.total>1e-10 else None
        if box is None:
            return clear_film(self.mesh)
        # Spread a trace over the local grain. Integrate to the actual cell
        # inventory after clipping to the boards. The 6 mm solver stays intact.
        trace=np.clip(1.-self.total/1.5,0.,1.)
        sigma=(.59+.23*trace,.59+.49*trace)
        ny,nx=self.ml[box].shape
        scale=4
        step=self.dx/scale
        # Only immutable wood shape, coordinates and sampling are reusable.
        # Reconstruct current wet mass and heat independently on every exposure.
        if self.sampling is None or self.sampling[0]!=box:
            grid=np.indices(((ny-1)*scale+1,(nx-1)*scale+1),dtype=float)/scale
            origin=np.array([self.x[box][0,0],self.y[box][0,0]])
            x=origin[0]+step*scale*grid[1]
            y=origin[1]+step*scale*grid[0]
            wet=map_coordinates(self.support[box],grid,order=0)
            relief=map_coordinates(self.bed[box],grid,order=1)
            grain=(.24*relief/.000085+.14*np.sin(575*y+75*x+np.sin(292*x))+
                   .08*np.sin(827*x-195*y))
            self.sampling=(box,grid,origin,x,y,wet,grain)
        _,grid,origin,x,y,wet,grain=self.sampling
        pin=1.-trace*grain
        def reconstruct(field):
            from .wave_native import sample_wet
            filtered=gaussian_filter(field[box],sigma)
            samples=sample_wet(filtered,pin,wet)
            return samples if samples is not None else map_coordinates(filtered,grid,order=1)*pin*wet
        m=reconstruct(self.ml)
        if m.sum()<=0:
            return clear_film(self.mesh)
        factor=self.ml[box].sum()*1e-6/(step**2*m.sum())
        h=m*factor
        # Effective optical path of the wet portion in metres. A shallow film
        # retains a steelike glint but transmits the butcher block's grain.
        depth=(h*h).sum()/h.sum()
        alpha=float(.055+.58*(-np.expm1(-depth/.00082)))
        self.opacity.Set(alpha)
        if publish_film(self.mesh,x,y,h,TOP,(step,step),threshold=.000008):
            self.surface=(origin,step,h,reconstruct(self.heat)*factor)
        j,i=np.unravel_index(h.argmax(),h.shape)
        self.appearance=dict(max_um=float(h.max()*1e6),opacity=alpha,
                             peak_xy=[x[j,i],y[j,i]],visible=self.surface is not None,
                             reconstructed_ml=float(h.sum()*step**2*1e6))

def clear_film(mesh):
    mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray())
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray())
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray())
    mesh.GetPointsAttr().Set(Vt.Vec3fArray())
    mesh.GetExtentAttr().Set(points(np.zeros((2,3))))
    return False

def publish_film(mesh,x,y,h,bed,spacing,threshold=.000018):
    """Clip the physical free surface at the wetting line and publish normals."""
    level=bed+threshold
    from .optics635 import film
    native=film(mesh,x,y,h,bed,spacing,level)
    if native is not None:return native or clear_film(mesh)
    active=(bed+h)>level
    cells=active[:-1,:-1]|active[:-1,1:]|active[1:,1:]|active[1:,:-1]
    if not cells.any():return clear_film(mesh)
    j,i=np.nonzero(cells)
    # Evaluate gradient and 3D points on all four corners of each wet cell.
    # The neighbours still include the full dry border, as in np.gradient.
    J=np.stack((j,j,j+1,j+1));I=np.stack((i,i+1,i+1,i))
    if any(np.ndim(step) for step in spacing):
        # The sink includes its exact boundary coordinates. Its final cell
        # may have half width, so retain the original nonuniform derivative.
        yr,xr=np.gradient(h,*spacing)
        dy,dx=yr[J,I],xr[J,I]
    else:
        lo=np.maximum(J-1,0);hi=np.minimum(J+1,len(h)-1)
        dy=(h[hi,I]-h[lo,I])/(spacing[0]*(hi-lo))
        lo=np.maximum(I-1,0);hi=np.minimum(I+1,h.shape[1]-1)
        dx=(h[J,hi]-h[J,lo])/(spacing[1]*(hi-lo))
    normal=np.stack((-dx,-dy,np.ones_like(dx)),axis=-1)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    xyz=np.stack((x[J,I],y[J,I],bed+h[J,I]),axis=-1)
    a,b,c,d=np.concatenate((xyz,normal),axis=2)
    faces=np.concatenate((np.stack((a,b,c),axis=1),np.stack((a,c,d),axis=1)))
    wet=faces[:,:,2]>level
    present=wet.any(1);faces=faces[present];wet=wet[present]
    if not len(faces):return clear_film(mesh)
    previous=np.roll(faces,1,axis=1);before=np.roll(wet,1,axis=1)
    cross=wet!=before;difference=faces[:,:,2]-previous[:,:,2]
    t=np.divide(level-previous[:,:,2],difference,out=np.zeros_like(difference),where=cross)
    edge=previous+t[:,:,None]*(faces-previous)
    keep=np.stack((cross,wet),axis=2)
    vertices=np.stack((edge,faces),axis=2)[keep]
    counts=keep.sum((1,2)).astype(np.int32)
    xyz=vertices[:,:3];norm=vertices[:,3:]
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(len(vertices),dtype=np.int32)))
    mesh.GetPointsAttr().Set(points(xyz));mesh.GetNormalsAttr().Set(points(norm))
    mesh.GetExtentAttr().Set(points([xyz.min(0),xyz.max(0)]))
    mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    return True
