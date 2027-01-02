"""Coupled egg discharge and bowl material points in bowl-local metres."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .design import LOTS, BOWL, wires

WIRES=wires().reshape(-1,3)
TAGS=('Flour','White0','White1','Milk','BatchOil','Salt','Yolk0','Yolk1')
PALETTE=np.array([[.88,.79,.615],[.77,.63,.32],[.84,.71,.43],[.92,.91,.831],
                  [.75,.52,.095],[.98,.95,.92],[1.,.305,.008],[.98,.375,.012]])
def lot(tag):
    return 'Eggs' if tag.startswith(('Yolk','White')) else tag

def rotate(a,pts):
    c,s=np.cos(a),np.sin(a)
    return pts@np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])

class Egg:
    def __init__(self,i):
        self.i=i
        self.y=(-.026,.026)[i]
        self.total=(55.8,58.2)[i]
        self.yolk=(17.6,18.4)[i]
        self.white=self.total-self.yolk
        self.shell=(6.5,6.8)[i]
        self.offset=np.array([0.,self.y,.027])
        self.radius=(.75*self.yolk*1e-6/(np.pi*1.03))**(1/3)
        self.white_tag='White'+str(i)
        self.tag='Yolk'+str(i)
        self.state='shell'
        self.alpha=self.omega=self.work=self.force=self.split_work=0.
        self.contact_J=self.drag=0.
        self.broken=False
        self.at=None
        self.xy=np.zeros(2)
        self.speed=np.zeros(2)
        self.blob=self.yolk
        self.white_origin=None
        self.membrane=True

    def advance(self,m,dt):
        handle=m.b['Eggs']
        b=m.b['Bowl']
        # Each shell sees one half of the paired grip's measured compression.
        # No position, recipe phase, or wall time can open the seam.
        self.force=float(np.clip(m.shell_force,0.,5.))
        if not self.broken and self.force<=0:return
        if not self.broken:
            compliance=.00010*self.force
            self.split_work=.5*compliance*self.force
            if self.split_work<(0.00086 if not self.i else .00103):return
            self.broken=True
            m.event.append(('shell_split_'+str(self.i),m.t))
            m.signal['crack']+=self.split_work
        # Same 16 mm lever and implicit bearing as the original carrier.
        # Opposing jaw forces are applied by the robot to the PhysX grip.
        torque=.016*self.force-.006*self.alpha
        # Implicit viscous bearing, bounded torque, no kinematic angle assignment.
        inertia=3.3e-5
        self.omega=(inertia*self.omega+dt*torque)/(inertia+.0105*dt)
        self.alpha+=dt*self.omega
        if self.alpha<0. or self.alpha>1.31:
            self.alpha=max(0.,min(self.alpha,1.31))
            self.omega=0.
        self.work+=2*dt*.016*self.force*self.omega
        gap=.044*math.sin(self.alpha)
        centre=handle.p+rotate(handle.a,self.offset)
        self.white_origin=centre+np.array([0,0,-.021])
        if self.white>0 and gap>.004:
            # Viscous neck caps the free-fall discharge at high aperture.
            rate=1.033e6*.010*min(.016,gap-.004)*math.sqrt(2*9.81*.023)
            g=min(self.white,dt*rate)
            self.white-=g
            m.left['Eggs']-=g
            offset=(-1 if self.i else 1)*.006
            m.flight.append([self.white_tag,g,self.white_origin+[offset,0,0],handle.v+[.006,0.,-.23]])
        if self.state=='shell' and gap>2*self.radius+.001:
            m.left['Eggs']-=self.yolk
            self.state='flight'
            m.flight.append([self.tag,self.yolk,centre.copy(),handle.v.copy()])
            m.event.append(('yolk_drop_'+str(self.i),m.t))
        if abs(m.left['Eggs'])<1.e-10:m.left['Eggs']=0.

    def position(self,m):
        if self.state=='shell':
            h=m.b['Eggs']
            return h.p+rotate(h.a,self.offset)
        if self.state=='flight':
            return next(p for key,g,p,v in m.flight if key==self.tag)
        if self.state=='spilled':
            return self.spilled_position
        # A compliant yolk rests in the surface of the slurry. Hydrostatic
        # support flattens the landed membrane before a wire pierces it.
        return m.b['Bowl'].p+np.r_[self.xy,.003+m.depth()-.002]

    def log(self,m):
        k=self.i
        marker=m.slurry.amount(self.tag)
        white=m.slurry.amount(self.white_tag)
        air=sum(g for tag,g,p,v in m.flight if tag in (self.tag,self.white_tag))
        held=self.white+(self.yolk if self.state=='shell' else 0.)
        intact=self.blob if self.state=='bowl' else 0.
        picked=sum(m.slurry.picked.get(tag,0.) for tag in (self.tag,self.white_tag))
        return dict(id=k,issued_g=self.total,shell_g=self.shell,split=self.broken,
                    seam_work_J=self.split_work,opening_rad=self.alpha,force_per_half_N=self.force,
                    grip_work_J=self.work,location=self.state,centre_m=self.position(m).tolist() if self.blob and self.state!='spilled' else None,
                    yolk_membrane=self.membrane,wire_work_J=self.contact_J,held_g=held,
                    airborne_g=air,white_in_bowl_g=white,intact_yolk_g=intact,
                    dispersed_yolk_g=marker,picked_g=picked,balance_g=self.total-held-air-intact-white-marker-picked)

class BowlMaterial:
    def __init__(self):
        self.rng=np.random.default_rng(7047)
        self.xy=np.empty((0,2))
        self.mass=np.empty(0)
        self.ids=np.empty(0,int)
        self.picked={}
        self.spin=self.work=self.distance=self.shear=0.
        self.drag=np.zeros(3)
        self.wet_count=0
        self.wake=np.zeros(2)
        self.contact=np.zeros(2)
        self.vortex=0.
        self.points=WIRES
        self.outflow=0.

    def amount(self,tag):
        return self.mass[self.ids==TAGS.index(tag)].sum()

    def add(self,m,tag,g,xy,spread=None):
        if tag.startswith('Yolk') and spread is None:
            e=m.eggs[int(tag[-1])]
            e.at=m.t
            e.state='bowl'
            e.xy=xy.copy()
            m.event.append(('yolk_land_'+str(e.i),m.t))
            return
        # Kernel sites carry extensive mass throughout advection and sampling.
        count=max(2,math.ceil(g/.20))
        width={'Flour':.023,'Milk':.032,'BatchOil':.017,'Salt':.009}.get(tag,.014)
        if spread is not None:width=spread
        pts=xy+self.rng.normal(size=(count,2))*width
        r=np.sqrt(.026**2+.118*(.003+m.depth()))-.001
        pts*=np.minimum(1.,r/np.maximum(1.e-8,np.linalg.norm(pts,axis=1)))[:,None]
        self.xy=np.vstack([self.xy,pts])
        self.mass=np.r_[self.mass,np.full(count,g/count)]
        self.ids=np.r_[self.ids,np.full(count,TAGS.index(tag),int)]

    def scoop(self,f):
        if not f:return
        lost=f*self.mass
        self.mass-=lost
        for tag,g in zip(TAGS,np.bincount(self.ids,weights=lost,minlength=len(TAGS))):
            self.picked[tag]=self.picked.get(tag,0.)+g

    def motion(self,m,w,b,level,dt):
        self.wet_count=0
        self.drag[:]=0.
        self.wake*=math.exp(-dt*5.)
        self.spin*=math.exp(-dt*2.35)
        self.vortex*=math.exp(-dt*3.1)
        if not len(self.mass):return
        centre=w.p-b.p
        speed=0.
        if np.linalg.norm(centre[:2])<.118 and w.p[2]-.004<level:
            wire=rotate(w.a,WIRES)+centre
            self.points=wire[(wire[:,2]<=level-b.p[2])&(wire[:,2]>.003)&
                        ((wire[:,0]**2+wire[:,1]**2)<.026**2+.118*wire[:,2])]
            self.wet_count=len(self.points)
        if self.wet_count:
            self.contact=self.points[:,:2].mean(axis=0)
            wet=min(1.,self.wet_count/130.)
            velocity=w.v-b.v
            speed=float(np.linalg.norm(velocity[:2]))
            # Projected wire drag with return load at the submerged centroid.
            self.drag=-wet*(.075+.11*np.linalg.norm(velocity))*velocity
            self.work-=dt*float(self.drag@velocity)
            loc=b.p+self.points.mean(axis=0)
            w.force(self.drag,loc)
            b.force(-self.drag)
            self.distance+=dt*speed
            self.shear+=dt*speed*wet
            m.signal['whisk']=wet*speed
            torque=self.contact[0]*velocity[1]-self.contact[1]*velocity[0]
            self.spin+=dt*wet*265*torque
            self.vortex+=dt*wet*speed*3.
            self.wake+=dt*wet*velocity[:2]*5.
        if np.linalg.norm(self.wake)<.00005 and abs(self.spin)<.00005:return
        limit=np.sqrt(.026**2+.118*(level-b.p[2]))-.0007
        def flow(xy):
            r2=(xy**2).sum(axis=1)
            delta=xy-self.contact
            influence=np.exp(-(delta**2).sum(axis=1)/.0013)
            vortex=self.spin*(1.45-.75*r2/limit**2)
            # Entrained wake plus slower bulk rotation with radial shear.
            return np.c_[-xy[:,1]*vortex,xy[:,0]*vortex]+influence[:,None]*self.wake*.44
        for e in m.eggs:
            if e.state!='bowl' or not e.blob:continue
            e.speed+=dt*8*(flow(e.xy[None])[0]-e.speed)
            e.xy+=dt*e.speed
            e.xy*=min(1.,(limit-.018)/max(1.e-7,np.linalg.norm(e.xy)))
            if not self.wet_count:continue
            delta=self.points-np.r_[e.xy,level-b.p[2]-.002]
            hit=(delta[:,0]**2+delta[:,1]**2+2.4*delta[:,2]**2)<.021**2
            if not hit.any():continue
            rel=np.linalg.norm(w.v[:2]-e.speed)
            force=min(.048,.003*hit.sum())*min(1.,rel/.20)
            work=dt*force*rel
            e.contact_J+=work
            if e.membrane and e.contact_J>.00021:
                e.membrane=False
                m.event.append(('pierce_'+str(e.i),m.t))
            if not e.membrane and work:
                dm=min(e.blob,work*14700.)
                e.blob-=dm
                self.add(m,e.tag,dm,e.xy,.008)
        self.xy+=dt*flow(self.xy)
        dist=np.linalg.norm(self.xy,axis=1)
        # No flux through the bowl. Reflect material points at the wall.
        self.xy*=np.minimum(1.,2*limit/np.maximum(dist,1.e-9)-1.)[:,None]

    def log(self):
        return dict(wire_points=self.wet_count,wire_drag_N=self.drag.tolist(),work_J=self.work,
                    shear_distance_m=self.shear,entrained_rad_s=self.spin,
                    material_g=self.mass.sum(),count=len(self.mass),
                    centroid_m=(np.average(self.xy,axis=0,weights=self.mass).tolist() if len(self.mass) else None),
                    withdrawals_g=self.picked)

    def surface(self,m,xy):
        # Smooth material point density and composition on the actual surface.
        # A wire wake draws a trough with a moving raised leading edge.
        size=97
        scale=(size-1)/.178
        def ij(points):return (size-1)/2+scale*points
        # Keep the expensive convolution only while each of its inputs is
        # bitwise unchanged. The wire trough and vortex below always evolve.
        inputs=(self.xy,self.ids,self.mass,xy)
        old=getattr(self,'convolved',None)
        if old is not None and all(np.array_equal(a,b) for a,b in zip(old[0],inputs)):
            samples,density=old[1:]
        else:
            indices=np.clip(np.rint(ij(self.xy)).astype(int),0,size-1)
            key=(self.ids*size+indices[:,0])*size+indices[:,1]
            mass=np.bincount(key,self.mass,minlength=len(TAGS)*size**2).reshape(len(TAGS),size,size)
            kernel=gaussian_filter(mass,(0,2.55,2.55))
            grid=ij(xy).T
            samples=np.array([map_coordinates(ch,grid,order=1) for ch in kernel])
            density=samples.sum(axis=0)
            self.convolved=([a.copy() for a in inputs],samples,density)
        # Reuse only composition terms computed from the exact same material
        # points, densities and mix ratio. Dynamic wake, spin and geometry
        # continue to use this step's updated physical state.
        static=getattr(self,'surface_composition',None)
        if static is None or static[0] is not samples or static[1]!=m.mix:
            avg=np.bincount(self.ids,self.mass,minlength=len(TAGS))
            bg=avg/avg.sum()
            # Micro-mixed fraction comes from integrated immersed-wire shear.
            dissolved=m.mix
            comp=(samples+.003*bg[:,None])/(density+.003)
            comp=(1-dissolved)*comp.T+dissolved*bg
            color=comp@PALETTE
            flour=comp[:,0]
            yolk=comp[:,-2:].sum(axis=1)
            x,y=xy.T
            r=np.hypot(x,y)
            u=r/max(1e-6,r.max())
            detail=np.sin(321*x-613*y)*np.sin(733*x+427*y)+.42*np.sin(1602*x-941*y)
            height=(.0035*flour+.002*yolk+.003*np.tanh(6*density))*(1-dissolved)
            height+=detail*(.00029*flour*(1-dissolved)+.000048)
            color+=detail[:,None]*(.003+.028*flour[:,None]*(1-dissolved))
            rough=np.clip(.19+.47*flour*(1-dissolved)-.07*yolk+.013*detail,.12,.78)
            self.surface_composition=(samples,m.mix,height,u,np.clip(color,0.,1.),rough)
        _,_,baseline,u,color,rough=self.surface_composition
        height=baseline.copy()
        height+=.0027*self.vortex*(2*u**2-1)
        delta=xy-self.contact
        d2=(delta**2).sum(axis=1)
        height+=np.exp(-d2/.00085)*(.63*(delta@self.wake)-.008*np.linalg.norm(self.wake))
        height-=np.average(height,weights=u)
        height=height*(1-u**12)+.00058*u**21
        return height,color,rough
