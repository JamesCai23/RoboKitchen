"""Vented jug, gravitational efflux, ballistic delivery and conservative local grain heat/uptake."""
import numpy as np
import broth

from scipy.spatial.transform import Rotation
from plan import RIM


ROOM=21.0
class Stock:
    def __init__(self,k):
        self.prev_lip=None;self.attached=False
        self.jug=.2;self.pool=0.;self.spill=0.;self.vapour=0.; self.drops=[]
        self.jug_t=93.;self.pool_t=ROOM
        self.temp=np.full(len(k.food),ROOM);self.water=np.zeros(len(k.food));self.wall_t=ROOM
        self.lid_t=ROOM; self.absorb_rate=0.;self.flow=0.;self.hit=0.
        self.mass=np.array([x["kg"] for x in k.food]);self.grain=np.array([f["lot"]=="couscous" for f in k.food])
        self.reserve=.0309;self.loss=0.;self.glaze=np.zeros(len(k.food));self.pesto_drops=[];self.pesto_events=[]
        if hasattr(k,'s'):self.make_surface(k)
        self.lip=np.c_[.038*np.cos(np.arange(64)*np.pi/32),.038*np.sin(np.arange(64)*np.pi/32),np.full(64,.103)]
        # Equal-area quadrature over the actual jug footprint handles its changing free surface.
        a=np.arange(192)*2.3999632297;r=.038*np.sqrt((np.arange(192)+.5)/192)
        self.disk=np.c_[r*np.cos(a),r*np.sin(a),np.zeros(len(a))]
        self.local_liquid_height=.004
        self.hydro=np.zeros(15)  # incident N, site m, load N, lateral COM m, relative velocity m/s
    def make_surface(self,k):
        from pxr import UsdGeom as G
        from geometry import vec
        self.surfaces={}
        self.drawn={}
        for name in ("jug","bowl","pestocup"):
            path="/World/Stock_"+name
            self.surfaces[name]=k.mesh(path,[(0,0,0)]*65,[(0,i+1,(i+1)%64+1) for i in range(64)],"pesto" if name=="pestocup" else "stock")
        self.stream=k.mesh("/World/Stock_stream",[(0,0,0)]*3,[(0,1,2)],"broth")
        self.stream.MakeInvisible()
        self.jet=G.Points.Define(k.s,"/World/Pesto_flow")
        self.jet.CreateDisplayColorAttr([vec((.09,.17,.012))])
    def dress(self,dt,tools,p):
        cup=tools["pestocup"];R=Rotation.from_quat(cup[3:]);b=tools["bowl"]
        tilt=R.as_matrix()[2,2]
        if self.reserve>0 and tilt<.68:
            lip=cup[:3]+R.apply([.037,0,.043])
            mass=min(self.reserve,.093*dt*(.68-tilt))
            self.reserve-=mass
            velocity=np.array([.087,0.,-.08])
            self.pesto_drops.append([lip,velocity,mass])
            # Copy before the ballistic integrator mutates both vectors.
            self.pesto_events.append(('lip',float(mass),lip.tolist(),velocity.tolist()))
        flying=[]
        for pos,v,m in self.pesto_drops:
            v[2]-=9.81*dt;pos+=v*dt
            d=np.linalg.norm(p[:,:2]-pos[:2],axis=1)
            near=(d<.019)&(p[:,2]+.007>=pos[2])
            if np.any(near):
                w=np.exp(np.minimum(0.,(p[:,2]-max(p[near,2]))/.005)-(d/.012)**2)*near
                self.glaze+=m*w/w.sum()
                self.pesto_events.append(('adhere',float(m),pos.tolist(),v.tolist()))
            elif pos[2]<b[2]+.004:self.loss+=m
            else:flying.append([pos,v,m])
        self.pesto_drops=flying
    def local(self,pose,p):
        return Rotation.from_quat(pose[3:]).inv().apply(p-pose[:3])
    def contained(self,pose,p,name):
        loc=self.local(pose,p);r0,r1,h=RIM[name]
        r=r0+(r1-r0)*np.clip((loc[:,2]-.004)/(h-.004),0,1)
        return (np.linalg.norm(loc[:,:2],axis=1)<r+.0005)&(loc[:,2]>-.005)&(loc[:,2]<h+.003)
    def jug_level(self,j):
        rot=Rotation.from_quat(j[3:]);disk=rot.apply(self.disk)+j[:3]
        c=rot.as_matrix()[2,2];base=disk[:,2]+.004*c; top=disk[:,2]+.103*c
        lo=min(base.min(),top.min());hi=max(base.max(),top.max())
        fill=self.jug/(1000*np.pi*.038**2)
        for _ in range(20):
            mid=(lo+hi)/2
            depth=np.clip((mid-np.minimum(base,top))/max(abs(c),.00001),0,.099)
            if depth.mean()<fill:lo=mid
            else:hi=mid
        return (lo+hi)/2
    def bed_level(self,bowlmass):
        # Solve the frustum volume, including displaced solid material below the water line.
        r0,r1,h=RIM['bowl'];v=(self.pool/1000+bowlmass/1410)
        lo,hi=.004,h
        for _ in range(16):
            mid=(lo+hi)/2;rr=r0+(r1-r0)*(mid-.004)/(h-.004)
            if np.pi*(mid-.004)*(rr*rr+rr*r0+r0*r0)/3<v:lo=mid
            else:hi=mid
        return (lo+hi)/2
    def step(self,dt,tools,p,covered):
        j,b=tools["jug"],tools["bowl"]
        self.hydro[:6]=0.
        self.pesto_events=[]
        self.flow=self.hit=0.;self.jug_t=ROOM+(self.jug_t-ROOM)*np.exp(-dt/960)
        if self.jug>1.e-10 or self.drops:
            grains=self.contained(b,p,"bowl")&self.grain
            broth.flow(self,dt,j,b,self.mass[grains].sum())
        if self.reserve>0 or self.pesto_drops:self.dress(dt,tools,p)
        inside=self.contained(b,p,"bowl")
        wet=inside&self.grain;cm=self.mass*(np.where(self.grain,1600.,3300.))+self.water*4182
        self.temp+=(ROOM-self.temp)*(-np.expm1(-dt*np.where(inside,.00075 if covered else .0023,.00065)))
        self.absorb_rate=0.
        if self.pool>1e-11 and wet.any():
            level=self.bed_level(self.mass[wet].sum())
            local=self.local(b,p[wet]); depth=np.maximum(0,level-local[:,2]+.006)
            cap=np.maximum(0,2.12*self.mass[wet]-self.water[wet])
            uptake=cap*(1-np.exp(-dt*(.010+.006*np.clip((self.pool_t-ROOM)/60,0,1))))*np.clip((depth+.0025)/.005,0,1)
            uptake*=min(1,self.pool/max(uptake.sum(),1e-16))
            self.temp[wet]=(self.temp[wet]*cm[wet]+self.pool_t*4182*uptake)/(cm[wet]+4182*uptake)
            self.water[wet]+=uptake;self.pool-=uptake.sum();self.absorb_rate=uptake.sum()/dt
            film=np.minimum(self.pool,dt*max(self.pool_t-ROOM,0)*(1.0e-8 if covered else 9e-8))
            self.pool-=film;self.vapour+=film
            conduct=np.minimum(.003*dt, .3*self.pool*4182/max(wet.sum(),1))*(self.pool_t-self.temp[wet])
            self.temp[wet]+=conduct/cm[wet]
            if self.pool>1e-10:self.pool_t-=conduct.sum()/(4182*self.pool)
            q=(self.pool_t-self.wall_t)*min(.38*dt,.2*self.pool*4182)
            self.wall_t+=q/360;self.pool_t-=q/max(4182*self.pool,1e-9)
        if wet.any():
            q=(self.temp[wet]-self.wall_t)*.0007*dt;self.temp[wet]-=q/cm[wet];self.wall_t+=q.sum()/360
        self.wall_t+=(ROOM-self.wall_t)*dt*.0008
        self.lid_t+=((self.wall_t-self.lid_t)*.0018 if covered else (ROOM-self.lid_t)*.002)*dt
    def draw(self,tools,p):
        from pxr import Vt
        # Reissue a disappearing jet once, then leave the empty USD
        # attributes alone. Visible packets always get their measured shape.
        if self.pesto_drops or self.drawn.get("jet",True):
            self.jet.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([d[0] for d in self.pesto_drops],dtype="f").reshape(-1,3)))
            self.jet.GetWidthsAttr().Set([2*(3*d[2]/(4120*np.pi))**(1/3) for d in self.pesto_drops])
            self.drawn["jet"]=bool(self.pesto_drops)
        for name,amount in [("jug",self.jug),("bowl",self.pool),("pestocup",self.reserve)]:
            m=self.surfaces[name];pose=tools[name]
            if amount<.00008:
                if self.drawn.get(name,True) is not None:m.MakeInvisible()
                self.drawn[name]=None
                continue
            # Only the bowl also responds to displaced grains and slosh.
            key=(amount,pose.tobytes())
            if name!="bowl" and self.drawn.get(name)==key:continue
            if self.drawn.get(name) is None:m.MakeVisible()
            self.drawn[name]=key
            rot=Rotation.from_quat(pose[3:])
            r0,r1,h=RIM[name];theta=np.arange(64)*np.pi/32
            if name=="jug":
                level=self.jug_level(pose)
                # Intersect a world-horizontal plane with the tilted cylindrical volume.
                circle=np.c_[r0*np.cos(theta),r0*np.sin(theta),np.zeros(64)]
                a=(rot.apply(circle)+pose[:3])[:,2];nz=rot.as_matrix()[2,2]
                circle[:,2]=np.clip((level-a)/(nz if abs(nz)>1e-6 else 1e-6),.004,h)
            else:
                mask=self.contained(pose,p,name)&self.grain
                level=self.bed_level(self.mass[mask].sum()) if name=="bowl" else .004+amount/(1030*np.pi*.025**2);r=r0+(r1-r0)*(level-.004)/(h-.004)
                circle=np.c_[r*np.cos(theta),r*np.sin(theta),np.full(64,level)]
                if name=="bowl":
                    # A linear depth gradient through a circular section has
                    # first moment slope*r^2/(4*depth). Keep the edge wet.
                    shift=rot.inv().apply(self.hydro[9:12])
                    depth=amount/(1000*np.pi*r*r)
                    dz=circle[:,:2]@shift[:2]*(4*depth/r**2)
                    circle[:,2]+=dz*min(1.,.93*depth/max(1.e-10,abs(dz).max()))
                    circle[:,:2]*=((r0+(r1-r0)*(circle[:,2]-.004)/(h-.004))/r)[:,None]
            pts=rot.apply(circle)+pose[:3]
            m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([pts.mean(0),*pts],dtype='f')))
        if self.drops or self.drawn.get("stream",True):
            broth.draw(self)
            self.drawn["stream"]=bool(self.drops)
    def balance(self):
        return dict(jug_g=1000*self.jug,free_broth_g=1000*self.pool,absorbed_g=1000*self.water.sum(),
                    airborne_g=1000*sum(d[2] for d in self.drops),spilled_g=1000*self.spill,evaporated_g=1000*self.vapour)
