from spec import *
from scene import Kitchen,ROOT,pts,grid_faces
from material import Material
from trim import Trim
from crumb import Bread
from pxr import UsdUtils,Vt,Sdf,UsdGeom
from concurrent.futures import ThreadPoolExecutor
import placement, time
import json

class Task:
    def read(self):
        self.pose=self.bodies.get_transforms()[self.order].astype(float)
        self.p=self.pose[:,:3]
        self.rotation=Rotation.from_quat(self.pose[:,3:])
        self.r=self.rotation.as_matrix()
        self.vel=self.bodies.get_velocities()[self.order].astype(float)
        if not np.isfinite(self.p).all():raise FloatingPointError('invalid native transforms')
    def step(self,render_done=None):
        h=DT/12
        self.reaction=self.mat.advance(self.t,DT,self.p,self.r,self.vel,self.art)
        mass=self.mat.mass_kg()
        requested=np.asarray(mass[self.unorder,None],np.float32)
        if self.mass_last is None or not np.array_equal(requested,self.mass_last):
            self.bodies.set_masses(requested,self.indices)
            self.mass_last=requested
        targetrot=Rotation.from_euler('xyz',self.angles)
        bonds=[(a,b,d,k,j) for a,b,d,k,j in self.links
            if (k=='halves' and not self.mat.final[j].all())
            or (k=='layer' and (self.mat.cut[j].mean()<.90 or self.mat.adhesion[j]>.70))
            or (k=='trim' and not self.trim.freed(j))]
        if bonds:
            aa=np.array([b[0] for b in bonds]);bb=np.array([b[1] for b in bonds]);offset=np.array([b[2] for b in bonds])
            # Filling thickness is measured deposited volume per interface.
            for j,b in enumerate(bonds):
                if b[3]=='layer' and self.mat.adhesion[b[4]]>.70:
                    density=1.08 if b[4]==1 else 1.29
                    offset[j,2]+=min(.0015,self.mat.spread[2*b[4]:2*b[4]+2].sum()*1e-6/density/(W*L))
        self.plate_load=0.
        self.trim.reset_tick()
        prev_N=self.normal
        self.tool_force=np.zeros(3)
        # A lateral fixture guides the stack. In the paddle normal direction
        # only gravity (or, during inversion, a retaining clamp) loads the steel.
        # All lift force must come from PhysX contact with the blade.
        if self.turner_load:
            orientation=Rotation.from_euler('xyz',FLIP if self.side else IDENT)
            local=(START[:8]-BOARD-xyz(0,0,2*H))@orientation.as_matrix().T
            local[:,2]+=.0013+2*H
        knife=K['serrated']
        cutting=self.phase in ('cut_service','clear_cut') or self.phase.startswith('trim_')
        up=xyz(0,0,G)
        # These are the same twelve actuator setpoints. Only the inputs
        # constant over this control are batched. Feedback stays at 240 Hz.
        alpha=np.arange(1,13,dtype=float)/12
        paddles=self.last_turn*(1-alpha[:,None])+alpha[:,None]*self.target[TURN]
        rolls=self.last_roll*(1-alpha)+alpha*self.angles[TURN,0]
        paddle_rot=Rotation.from_rotvec(rolls[:,None]*[1.,0.,0.])
        self.physx_seconds=self.render_wait=0.
        for sub in range(12):
            if sub:self.read()
            rot=self.rotation
            inverse=rot.inv()
            err=(targetrot*inverse).as_rotvec()
            f=mass[:,None]*((self.target-self.p)*1100-self.vel[:,:3]*65+up)
            f[TURN]=mass[TURN]*((paddles[sub]-self.p[TURN])*3800-self.vel[TURN,:3]*115+up)
            err[TURN]=(paddle_rot[sub]*inverse[TURN]).as_rotvec()
            if self.turner_load:
                arm=local@self.r[TURN].T
                normal=self.r[TURN,:,2]
                lateral=3800*(arm+self.p[TURN]-self.p[:8])+110*(
                    self.vel[TURN,:3]+np.cross(self.vel[TURN,3:],arm)-self.vel[:8,:3])
                lateral-=np.outer(lateral@normal,normal)
                f[:8]=mass[:8,None]*(lateral+up-G*normal)
                alignment=rot[TURN]*orientation
                err[:8]=(alignment*inverse[:8]).as_rotvec()
            if cutting:
                f[knife]=mass[knife]*((self.target[knife]-self.p[knife])*3600-self.vel[knife,:3]*110+up)
            accel=err*2400-self.vel[:,3:]*94
            if self.turner_load:
                omega=self.vel[TURN,3:]
                accel[:8]=err[:8]*3300-(self.vel[:8,3:]-omega)*108
            torque=rot.apply(INERTIA*inverse.apply(accel))
            f=cap(f,18.)*self.hold[:,None];torque=cap(torque,.18)*self.hold[:,None]
            self.force=f.copy();self.torque=torque.copy()
            self.work+=h*np.sum(f*self.vel[:,:3]+torque*self.vel[:,3:])
            f+=self.reaction
            self.trim.substep(self,f,h,mass[knife])
            # A unilateral plate stop at the actual lowest serration. The
            # plate is a fixed support. Limit the load and never write a pose.
            if self.r[knife,2,0]>.975 and np.linalg.norm(self.p[knife,:2]-PLATE[:2])<.04:
                tip=self.p[knife,2]-TOOTH*self.r[knife,2,0]+np.min(TOOTH_Y[1::2]*self.r[knife,2,1])
                if tip<PLATE[2]:
                    normal=min(5.,max(0.,9000.*(PLATE[2]-tip)-22.*self.vel[knife,2]))
                    f[knife,2]+=normal
                    self.plate_load+=normal/12
                    self.mat.emit('steel_plate',normal*abs(self.vel[knife,1])/12)
            if bonds:
                arm=np.einsum('nij,nj->ni',self.r[aa],offset)
                tension=cap((self.p[aa]+arm-self.p[bb])*34+(self.vel[aa,:3]+np.cross(self.vel[aa,3:],arm)-self.vel[bb,:3])*.16,4.)
                np.add.at(f,bb,tension);np.add.at(f,aa,-tension)
                np.add.at(torque,aa,-np.cross(arm,tension))
                serr=(rot[aa]*inverse[bb]).as_rotvec()
                torsion=cap(serr*.009+(self.vel[aa,3:]-self.vel[bb,3:])*.000045,.025)
                np.add.at(torque,bb,torsion);np.add.at(torque,aa,-torsion)
            self.bodies.apply_forces_and_torques_at_position(
                np.ascontiguousarray(f[self.unorder],np.float32),np.ascontiguousarray(torque[self.unorder],np.float32),
                np.ascontiguousarray(self.p[self.unorder],np.float32),self.indices,True)
            # The direct tensor integrator doesn't publish to the stage.
            # Serialize only the final scene fetch with Kit. It can overlap
            # readback from the completed drawable, never a scene traversal.
            if render_done is not None and sub==11:
                fence=time.monotonic()
                render_done.wait()
                self.render_wait=time.monotonic()-fence
            submitted=time.monotonic()
            # Direct CPU PhysX for the interior steps (09C4 repair106).
            # Feedback and tool contact are sampled after every integration.
            if sub<11 and self.tensor_step is not None:
                if self.tensor_step(h) is False:raise RuntimeError('PhysX step failed')
                self.n_tensor+=1
            else:
                self.sim.simulate(h,self.t+sub*h);self.sim.fetch_results()
                self.n_scene+=1
            self.physx_seconds+=time.monotonic()-submitted
            self.tool_force+=np.asarray(self.tool_sensor.get_net_contact_forces(h)).reshape(-1,3)[0]/12
        self.last_turn=self.target[TURN].copy();self.last_roll=self.angles[TURN,0]
        self.t+=DT;self.tick+=1;self.read()
        if self.contact_view is not None:
            self.support=np.asarray(self.contact_view.get_net_contact_forces(h)).reshape(-1,3)[:,2].copy()
        self.loaded=np.linalg.norm(self.force,axis=1)
        blade_R=self.r[TURN]
        relative=(self.p[:8]-self.p[TURN])@blade_R
        radii=np.einsum('nij,nj->ni',abs(blade_R.T@self.r[:8]),SIZE[:8]/2)
        self.gap=float(np.min(relative[:,2]-radii[:,2])-.0013)
        self.clearance=float(.059-np.max(relative[:,0]+radii[:,0]))
        self.normal=float(-self.tool_force@blade_R[:,2])
        # A loaded turner radiates from changes in bearing load, blade/crumb
        # slip, and flexural excitation under angular motion. No action cues.
        if self.turner_load:
            ids=slice(6,8) if self.side else slice(0,2)
            v=self.vel[ids,:3].mean(0)-self.vel[TURN,:3]-np.cross(
                self.vel[TURN,3:],self.p[ids].mean(0)-self.p[TURN])
            slip=np.linalg.norm(v@blade_R[:,:2])
            self.mat.emit('steel',abs(self.normal-prev_N)*.024)
            self.mat.emit('rub',max(0.,self.normal)*(.38*slip+.002*np.linalg.norm(self.vel[TURN,3:])))
    def publication_error(self,pose):
        # Read the authored Quatf directly. Gf's transformation matrix can
        # round small real rotations to identity when the scalar rounds to 1.
        translations=np.array([x.GetLocalTransformation().ExtractTranslation() for x in self.xforms])
        quats=[attr.Get() for attr in self.orients]
        published=Rotation.from_quat([(*q.GetImaginary(),q.GetReal()) for q in quats]).as_matrix()
        orientation=Rotation.from_quat(pose[:,3:]).as_matrix()
        angle_error=float(np.max(abs(published-orientation)))
        if not np.isfinite(translations).all() or not np.isfinite(angle_error) or not np.isfinite(pose).all():
            raise RuntimeError(('nonfinite body transform',self.tick))
        return float(np.max(abs(translations-pose[:,:3]))),angle_error
    def sync(self):
        # Enable only the explicit physics -> USD publication. Leaving auto
        # writeback on after a retry serializes every later exposure.
        self.bread.prepare(self.tick,self.mat)
        usd=self.unpublished[1]
        if not getattr(self,'needs_usd_setting',False):
            self.engine.update_transformations(False,True,False)
            error,rotation=self.publication_error(self.pose)
            self.needs_usd_setting=error>2.e-6 or rotation>2.e-5
        if self.needs_usd_setting:
            previous=self.settings.get_as_bool(usd)
            self.settings.set_bool(usd,True)
            try:
                self.engine.update_transformations(False,True,False)
            finally:
                self.settings.set_bool(usd,previous)
            error,rotation=self.publication_error(self.pose)
            if error>2.e-6 or rotation>2.e-5:
                raise RuntimeError(('unpublished PhysX actors',self.tick,error,rotation))
        with Sdf.ChangeBlock():self.sync_surfaces()
        self.sim.flush_changes()
        return error,rotation
    def independent(self):
        return self.tensor_step is not None and not any(self.settings.get_as_bool(k) for k in self.unpublished)
    def changed(self,key,value):
        if self._stock.get(key)==value:return False
        self._stock[key]=value
        return True
    def sync_surfaces(self):
        m=self.mat
        # The bath worker sees only material arrays. Join before advancing.
        bath_job=None
        if m.bath_h>0:
            b=m.phase_bath
            key=(m.bath_h,tuple(m.bath.values()),m.mixing,b.shear_m,b.travel,b.wake.tobytes(),
                 b.intact.tobytes(),b.broken.tobytes(),b.land.tobytes())
            if self.changed('bath',key):
                bath_job=self.surfaces.submit(b.surface,self.art.bath_xy,m,self.art.feedpos)
        for j,(g,base,profile) in self.art.paste_mesh.items():
            if not self.changed(('blade',j),m.blade[j]):continue
            q=base.copy()
            q[:,2]-=profile*m.blade[j]*1.e-6/DENSITY[j]
            g.GetPointsAttr().Set(pts(q))
            g.GetVisibilityAttr().Set('inherited' if m.blade[j]>.0001 else 'invisible')
        for (i,key),(g,p,sgn) in self.art.fill.items():
            spread=key=='spread'
            data=m.spread[i] if spread else m.cream[i,int(sgn>0)]
            total=data.sum();cache=(i,key)
            if total<1e-5:
                if self.changed(('visible',cache),False):g.GetVisibilityAttr().Set('invisible')
                continue
            # Paste thickness and occupied cells live in material space.
            # Rigid motion can compress this grid, but cannot change its rim.
            if self.changed(('deposit',cache),data.tobytes()):
                density=(1.08 if i//2==1 else 1.29) if spread else 1.30
                height=data.ravel()*1e-6/(density*W*.5*L/961)
                mask=height[self.grid].mean(1)>.000025
                self.film_grid[cache]=(height,mask)
            height,mask=self.film_grid[cache]
            visible=bool(mask.any())
            if self.changed(('visible',cache),visible):
                g.GetVisibilityAttr().Set('inherited' if visible else 'invisible')
            if not visible:continue
            base=p.copy()
            if spread:
                sep=np.dot(self.p[i+2]-self.p[i],self.r[i,:,2])-H
                # Small voids in the aerated crumb allow a meniscus at the edges.
                compress=np.maximum(0.,height-max(0.,sep))*.5*m.adhesion[i//2]
                base[:,2]-=compress
                base[:,0]*=1.004
                base[:,1]*=.998
            q=base.copy();q[:,2]+=sgn*height
            if self.changed(('topology',cache),mask.tobytes()):
                faces=self.grid[mask]
                if sgn<0:faces=faces[:,::-1]
                # Retain the ordered perimeter of all occupied cells.
                edges=np.stack((faces,np.roll(faces,-1,axis=1)),axis=-1).reshape(-1,2)
                code=edges.min(1)*len(q)+edges.max(1)
                _,index,cnt=np.unique(code,return_index=True,return_counts=True)
                rim=edges[index[cnt==1]]
                faces=np.vstack([faces,np.column_stack([rim,rim[:,::-1]+len(q)])])
                g.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),4,np.int32)))
                g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.flatten().astype(np.int32)))
            points=np.vstack([q,base]).astype(np.float32)
            if self.changed(('points',cache),points.tobytes()):
                g.GetPointsAttr().Set(pts(points))
        bath=self.art.bath
        if self.changed('bowl_active',m.bath_h>0):bath.GetVisibilityAttr().Set('inherited' if m.bath_h>0 else 'invisible')
        if bath_job is not None:
            surface,colors=bath_job.result()
            bath.GetPointsAttr().Set(pts(surface));bath.GetDisplayColorAttr().Set(pts(colors))
        for k,(g,tr,scale,base,radius) in self.art.stock.items():
            if k=='oil':mass=m.oil;density=.92
            else:
                lot={'jam':'red_jam','nut':'peanut_butter'}.get(k,k);mass=m.source[lot];density={'jam':1.29,'nut':1.08}.get(k,1.)
            if not self.changed(k,mass):continue
            h=mass*1e-6/(density*np.pi*radius**2)
            g.GetVisibilityAttr().Set('inherited' if mass>.002 else 'invisible')
            tr.Set(tuple(base+xyz(0,0,h)));scale.Set((1.,1.,1.))
        self.sync_flows()
        self.mesh_counts=self.bread.publish(self.tick)
    def sync_flows(self):
        m=self.mat
        for k in self.art.jets:
            if k=='drizzle':
                q=[a[0] for a in m.airborne]
                if q:q.append(self.p[K['nozzle']]+self.r[K['nozzle']]@xyz(0,0,-.053))
                # The falling thread narrows as gravity accelerates the dose.
                diam=[np.sqrt(4.*mass*1.e-6/(1.30*np.pi*DT*max(.35,abs(speed))))
                      for _,speed,mass in m.airborne]
                self.art.line(k,q,diam+[.0039])
            elif k.startswith('trail'):
                # Film overflowing an edge drains down the actual cut-half surface.
                j,h=map(int,k[5:].split('_'));i=(0 if self.r[0,2,2]<0 else 6)+j
                sign=1 if self.r[i,2,2]>0 else -1
                amount=m.cream_runs[i,h]
                if amount<.002:self.art.line(k,[],0);continue
                coord=m.run_position[i,h]
                out=xyz(0,2*h-1) if h<2 else xyz(1-2*j)
                vec=xyz(coord,(2*h-1)*L/2,sign*H/2) if h<2 else xyz((1-2*j)*W/4,coord,sign*H/2)
                top=self.p[i]+self.r[i]@vec
                normal=self.r[i]@out
                tang=np.cross(xyz(0,0,1),normal)
                # Pendant volume sets the streak length. The meniscus
                # curves over the lip, then tracks the local crumb.
                u=np.linspace(0.,1.,21)
                phase=coord*471.+i*1.73+h
                width=(.00385+.00068*np.sin(phase))*min(1.,(amount/.105)**.33)
                width*=1.+.13*np.sin(phase+8*u)+.08*np.sin(19*u+phase*.7)-.20*u+.46*np.exp(-((1-u)/.078)**2)
                length=min(4*H-.001,amount*1e-6/(1.30*np.pi*np.mean((width/2)**2)*.76))
                trail=np.empty((len(u)+2,3))
                trail[0]=top-.0011*normal+xyz(0,0,.0007)
                trail[1]=top+.0002*normal
                drop=u*length
                drift=.00112*(np.sin(drop*149+phase)-np.sin(phase))+.00038*np.sin(373*drop)
                trail[2:]=top+normal*.00072+tang*drift[:,None]
                trail[2:,2]-=drop
                # Normalize the tapered profile to the mass actually debited.
                ds=np.linalg.norm(np.diff(trail,axis=0),axis=1)
                width=np.r_[width[0]*1.25,width[0]*1.15,width]
                volume=.76*np.pi/12.*np.sum(ds*(width[:-1]**2+width[:-1]*width[1:]+width[1:]**2))
                self.art.line(k,trail,width*np.sqrt(amount*1.e-6/(1.30*volume)))
            elif k in m.flow:self.art.line(k,m.flow[k],.0012+.0008*min(3,m.flow_rate[k]**.4))
            else:self.art.line(k,[],0)
    def temperature(self,path):
        while path and path!='/':
            if path in self.art.paths:
                label=self.art.paths[path]
                if label=='pan':return self.mat.pan
                if label.startswith('cream'):return self.mat.cream_temperature[int(label[5:])]
                if ':' in label:
                    name,axis,sign=label.split(':')
                    return self.mat.temps[K[name],int(axis)*2+int(int(sign)>0)]
                if label in FOOD:return None
                return 21.
            path=path.rpartition('/')[0]
        return None
