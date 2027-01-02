import os
sweep=None
move_loaded=None
loaded_tick=None
import math
import numpy as np
from scipy.spatial.transform import Rotation
from material import *
import utensils as tools
from surface import probe_depth
from pocket import Inserts, HALF_SPAN


class Batch:
    """Native rigid-body carriers, cohesive interfaces and reduced flexible constituents."""
    def __init__(self,scene,variant):
        self.scene=scene
        self.variant=variant
        self.t=0.
        self.food=Food()
        self.joints=[]
        joints=getattr(scene,'cpu_bonds',None)
        if joints is None:
            from pxr import Gf, Sdf, UsdPhysics
            for axis,pairs in enumerate((((0,1),(2,3)),((0,2),(1,3)))):
                for i,j in pairs:
                    joint=UsdPhysics.FixedJoint.Define(scene.s,f'/World/{scene.prefix}Bond{i}{j}')
                    joint.CreateBody0Rel().SetTargets([Sdf.Path(scene.bodies[2*i])])
                    joint.CreateBody1Rel().SetTargets([Sdf.Path(scene.bodies[2*j])])
                    delta=(OFF[j]-OFF[i])/2
                    joint.CreateLocalPos0Attr(Gf.Vec3f(*delta))
                    joint.CreateLocalPos1Attr(Gf.Vec3f(*-delta))
                    self.joints.append((axis,i,j,joint))
            self.hinges=[]
            self.hinge_broken=np.zeros(4,dtype=bool)
            self.wedge_force=np.zeros(4)
            for i in range(4):
                joint=UsdPhysics.FixedJoint.Define(scene.s,f'/World/{scene.prefix}Hinge{i}')
                for j,(rel,anchor) in enumerate(((joint.CreateBody0Rel(),joint.CreateLocalPos0Attr()),
                                                (joint.CreateBody1Rel(),joint.CreateLocalPos1Attr()))):
                    rel.SetTargets([Sdf.Path(scene.bodies[2*i+j])])
                    anchor.Set(Gf.Vec3f(0,0,-SZ/2))
                self.hinges.append(joint)
        else:
            self.joints=joints
            self.hinge_broken=np.zeros(4,dtype=bool)
            self.wedge_force=np.zeros(4)
        self.pos=BOARD+OFF+HALF
        self.vel=np.zeros((4,6));self.angle=np.zeros(4)
        self.force=np.zeros((4,3));self.torque=np.zeros((4,3))
        self.work=np.zeros(4);self.contact=np.zeros((4,3))
        self.mask=np.zeros(4,dtype=bool);self.target=self.pos.copy();self.theta=np.zeros(4)
        self.knife=Handle(KNIFE_REST,.16,5.5)
        self.blade=KNIFE_REST.copy();self.knife_yaw=0.;self.load=self.fracture=0.
        self.tips=[Handle(PARK+[0,.012*j,.03],.009,1.85) for j in range(2)]
        self.tip_target=[h.p.copy() for h in self.tips]
        self.cup_home={k:np.array([1.999+.06*j,-.400,.956]) for j,k in enumerate(ISSUE)}
        self.cups={k:Handle(p,.044+ISSUE[k]/1000,1.7) for k,p in self.cup_home.items()}
        self.cup_tilts={k:0. for k in ISSUE}
        self.cup_name='potato_starch'
        self.cup_at=self.cup_home[self.cup_name].copy()
        self.pinch_N=np.zeros(4)
        self.nori=[Handle(p,.0007,.038) for p in NORI]
        self.cheese=[Handle(p,.009,.31) for p in CHEESE]
        self.paper=Handle(BOARD+[0,0,.0003],.003,.17)
        self.paper_goal=self.paper.p.copy()
        self.nori_goal=[p.copy() for p in NORI]
        self.cheese_goal=[None for _ in CHEESE]
        self.pad_load=np.zeros(4)
        self.pad_origin=np.array([1.680,-.705,1.159])
        self.pad_open=.043
        self.pad_points=np.zeros((2,3))
        self.pad_compression=0.
        self.wrap=[Bend() for _ in range(4)];self.fold=[Bend() for _ in range(4)]

        self.paper_bend=Bend();self.paper_q=0.
        self.wrap_q=np.zeros(4);self.fold_q=np.zeros(4)
        self.slit=np.zeros(4);self.gap=np.zeros(4);self.overlap=np.zeros(4)
        self.seated=np.zeros(4,dtype=bool);self.seam=np.zeros(4,dtype=bool)
        self.press=np.zeros(4)
        self.cuts=set();self.mode=None;self.gate=None
        self.bind_paper=False;self.door=0.;self.door_target=0.
        self.mw=False;self.burner=False
        self.action='reset';self.piece=None;self.probe=None
        self.pad_contact()
        self.sear_seconds=np.zeros((4,2));self.wave_seconds=0.
        self.exposed_force=0.;self.gripping=False
        self.solve=None
        self.inserts=Inserts()
        self.under=np.zeros(4,bool)
        self.normals=np.zeros(4)
        self.pan_touch=np.zeros(4,bool)
        self.drive_sticks=False
        self.tip_load=np.zeros(2)
        self.jaw_reaction=np.zeros((2,3))
        self.dose_floor=0.
        self.pressure_work=0.
        self.probe_displacement=0.
        self.prev_target=self.target.copy()
        self.prev_theta=self.theta.copy()
        self.grip_limits=np.zeros(4)
        self.handed=self.order_y=1.
        self.probe_pitch=0.
        self.tip_rate=460.
        self.probe_peak=0.
        self.nori_fibres=np.zeros((3,len(NORI_CELLS)),bool)
        self.nori_work=np.zeros(3)
        self.carrier=np.full(4,.075)
        self.pinch_peak=np.zeros(4)
        self.max_height=np.zeros(4)
        self.min_floor=np.full(4,np.inf)
        self.min_curd=np.full(4,np.inf)
        self.pan_checks=np.zeros(4,int)
        self.seal_peak=np.zeros(4)
        self.peak_draw=0.
        self.swept=np.full((2,2),np.inf)
        self.rest=False

    def check_sweep(self,points):
        if sweep is not None:return sweep(self,points)
        axes=tools.axes(self)
        self.swept[0]=np.minimum(self.swept[0],tools.steel_margin(points,axes).min(axis=1))
        self.swept[1]=np.minimum(self.swept[1],tools.neighbour_margin(self,points,axes))


    def attach(self,solver=None):
        self.solve=solver
        self.view=self.solve.view.create_rigid_body_view(f'/World/{self.scene.prefix}*Leaf*')
        if self.view.count!=8:raise RuntimeError(f'Expected eight native curd leaves, got {self.view.count}')
        paths=list(self.view.prim_paths)
        self.order=np.array([paths.index(p) for p in self.scene.bodies])
        self.indices=np.arange(8,dtype=np.int32)
        self.reverse=np.argsort(self.order)
        self.raw_inertia=self.view.get_inertias().copy()
        if hasattr(self.solve,'bind'):self.solve.bind(self)
        self.read()

    def mass_update(self):
        # Recompute both native leaf masses and inertia from retained water.
        # Scale the original principal tensor for distributed moisture loss.
        kg=self.food.tofu_kg()
        if np.max(abs(kg-self.carrier))<1.e-8:return
        mass=np.ascontiguousarray(np.repeat(kg*.5,2)[self.reverse,None],dtype=np.float32)
        self.view.set_masses(mass,self.indices)
        scale=(mass/.0375).reshape((8,)+(1,)*(self.raw_inertia.ndim-1))
        self.view.set_inertias(np.ascontiguousarray(self.raw_inertia*scale,dtype=np.float32),self.indices)
        self.carrier=self.view.get_masses().reshape(-1)[self.order].reshape(4,2).sum(axis=1).astype(float)

    def read(self):
        tf=self.solve.tf if hasattr(self.solve,'tf') else self.view.get_transforms()
        vel=self.solve.vel if hasattr(self.solve,'vel') else self.view.get_velocities()
        x=tf[self.order].reshape(4,2,7)
        self.leaves=x[:,:,:3].astype(float)-self.scene.offset
        self.pos=self.leaves.mean(axis=1)
        self.rot=Rotation.from_quat(x[:,0,3:7])
        mx=self.rot.as_matrix()
        self.angle=np.arctan2(mx[:,2,1],mx[:,2,2])
        self.vel=vel[self.order].reshape(4,2,6).mean(axis=1).astype(float)

    def cut(self):
        self.load=0.;self.fracture=0.;self.wedge_force[:]=0.
        if self.mode is None:return
        kind,i=self.mode
        p=self.knife.p
        if kind=='quarter':
            axis=i
            centre=self.pos.mean(axis=0)
            top=centre[2]+SZ/2
            aligned=abs(p[axis]-centre[axis])<.0026 and abs(p[1-axis]-centre[1-axis])<.022
        elif kind=='slit':
            centre=self.pos[i]
            top=centre[2]+SZ/2
            frame=self.rot[i]
            local=frame.inv().apply(p-centre)
            # Slit using a clear portion of the ground edge. Require coverage
            # of both endpoints rather than centring the tip over a neighbour.
            aligned=(abs(local[1])<.0014 and local[0]+BLADE[0]<-SX/2 and
                     local[0]+BLADE[1]>SX/2 and
                     frame.as_matrix()[2,2]>.998 and frame.as_matrix()[0,0]>.998
                     and abs(centre[2]-BOARD[2]-SZ/2)<.001 and
                     all(('quarter',j) in self.cuts for j in range(2)))
            top=SZ/2
            p=local
        else:
            centre=(NORI[0]+NORI[-1])/2 if kind=='nori' else (CHEESE[i*2]+CHEESE[i*2+1])/2
            top=centre[2]+.00325
            if kind=='nori':
                centre=(NORI[i]+NORI[i+1])/2
                top=centre[2]+.00018
                aligned=abs(p[0]-centre[0])<.0008 and abs(p[1]-centre[1])<.101
            else:
                aligned=abs(p[1]-centre[1])<.0025 and abs(p[0]-centre[0])<.015
        if not aligned:return
        self.load=min(1.8,max(0.,(top-p[2])*90.))
        if kind=='slit':
            prev=self.slit[i]
            self.slit[i]=max(prev,min(SZ,max(0.,top-p[2])))
            self.fracture=self.load*(self.slit[i]-prev)
            if self.slit[i]>=SZ-.0002 and not self.hinge_broken[i]:
                self.hinges[i].CreateJointEnabledAttr(False)
                self.hinge_broken[i]=True
            self.wedge_force[i]=min(.25,self.load*.17) if self.hinge_broken[i] else 0.
        elif kind=='quarter' and p[2] < top-SZ+.0015 and ('quarter',i) not in self.cuts:
            for axis,_,_,joint in self.joints:
                if axis==i:joint.CreateJointEnabledAttr(False)
            self.cuts.add((kind,i));self.fracture=.002*self.load
        elif kind=='nori':
            # The straight ground edge in geometry.py spans these coordinates.
            along=NORI_CELLS+centre[1]-p[1]
            reach=(along>=BLADE[0]) & (along<=BLADE[1])
            if p[2]<=centre[2]-.00018 and self.load>.025:
                new=reach & ~self.nori_fibres[i]
                self.nori_fibres[i]|=new
                self.fracture=self.load*.00036*new.mean()
                self.nori_work[i]+=self.fracture
                if self.nori_fibres[i].all():self.cuts.add(self.mode)
        elif kind=='cheese' and p[2]<=COUNTER+.000025 and self.knife.reaction>0.:
            if self.mode not in self.cuts:self.fracture=.0003*self.load
            self.cuts.add(self.mode)

    def pad_contact(self):
        # Massless opposed fixture. Open jaws travel unloaded. Compressed
        # silicone faces share the crease translation under sticking contact.
        # A pair of 1 kN/m springs supplies the measured traction limit.
        self.pad_load[:]=0.
        i=self.piece
        self.pad_compression=0.
        if i is not None and self.cheese_goal[i] is not None:
            h=self.cheese[i]
            delta=h.p-self.pad_origin
            if np.linalg.norm(delta[1:])<.0003 and ('cheese',i//2) in self.cuts:
                self.pad_compression=max(0.,HALF_SPAN-self.pad_open-abs(delta[0]))
                self.pad_load[i]=min(.15,1000.*self.pad_compression)
        self.pad_points[:]=self.pad_origin+[0.,0.,.001625]
        self.pad_points[:,0]+=np.array([-1.,1.])*(self.pad_open+self.pad_compression)

    def sheets(self,acc):
        self.door+=np.clip(self.door_target-self.door,-4.,4.)
        self.paper_bend.advance(self.paper_q)
        paper_target=self.pos.mean(axis=0)-HALF-[0,0,.00035] if self.bind_paper else self.paper_goal
        self.paper.advance(paper_target,.926,stiffness=390.)
        self.pad_contact()
        for i in range(4):
            before=self.cheese[i].p.copy() if self.pad_load[i]>0. else None
            self.inserts.cheese_step(self,i,acc[i])
            if before is not None:
                displacement=self.cheese[i].p-before
                self.pad_origin+=displacement
                self.pad_points+=displacement
            self.inserts.band_step(self,i,acc[i])
        self.inserts.flow_step(self)
        self.exposed_force=0.
        if self.probe is not None:
            i=self.probe
            # The two tips meet the exposed plies just beyond the cut end.
            local=self.rot[i].inv().apply(np.array([h.p for h in self.tips])-self.cheese[i].p)
            # A Kelvin element in series with the tip actuators. Displaced
            # material flows laterally and descends towards the plate.
            wet=self.food.melt[i]
            half=self.inserts.end_width[i]
            both=(self.seated[i] and np.all(abs(local[:,0]+.0351)<.0035)
                  and np.all(abs(local[:,2]-self.inserts.lobe_z[i])<.0055)
                  and local[0,1]*local[1,1]<0)
            penetration=np.clip(probe_depth(self,i,local),0.,half*.75) if both else 0.
            self.exposed_force=min(.25,penetration*(92.-69.*wet))
            self.pressure_work+=2*self.exposed_force*max(0.,penetration-self.probe_displacement)
            self.probe_displacement=penetration
            self.probe_peak=max(self.probe_peak,self.exposed_force)
            self.pinch_peak[i]=max(self.pinch_peak[i],penetration)
        else:self.probe_displacement=0.
        self.inserts.draw_step(self)
        self.peak_draw=max(self.peak_draw,float(self.inserts.draw.max()))
        self.seal_peak=np.maximum(self.seal_peak,self.inserts.lap_force)

    def integrate(self):
        # Feed back measured orientation at the physics rate. Holding a damping
        # torque for 50 ms injected energy into the small free portions.
        dt=DT/12
        if self.rest:
            # Sparse replay only. Static normal balance on the last measured
            # flat contacts. No motion, grips or changing support boundaries.
            # Re-evaluate the payload every 50 ms as moisture transfers.
            self.carrier=self.food.tofu_kg()
        else:
            self.mass_update()
        reverse=self.reverse
        active=self.mask.any() or self.drive_sticks
        old_v=self.vel[:,:3].copy()
        self.contact[:]=-self.inserts.support
        self.contact[:,2]-=9.81*(.0007*self.seam+sum(self.food.adhered.values())*.001)
        self.contact[:,2]+=self.inserts.preload-self.inserts.crease_contact
        self.contact[:,2]+=self.inserts.floor_load-self.inserts.draw_force
        if self.mode and self.mode[0]=='slit':self.contact[self.mode[1],2]-=self.load*.055
        if self.mode and self.mode[0]=='quarter':self.contact[:,2]-=self.load*.055/4.
        avg=np.zeros_like(self.force)
        turn=np.zeros_like(self.force)
        normal=np.zeros(4)
        work=np.zeros(4)
        self.pinch_N[:]=0.
        self.grip_limits[:]=0.
        self.tip_load[:]=0.
        self.jaw_reaction[:]=0.
        self.force[:]=0.
        self.torque[:]=0.
        single=(not self.rest and move_loaded is not None and self.drive_sticks and
                self.piece is not None and self.mask.sum()==int(self.mask[self.piece]) and
                not self.wedge_force.any())
        if single:yield from loaded_tick(self,self.piece,dt,avg,turn,normal,work)
        for n in range(0 if self.rest or single else 12):
            if active:
                if n:self.read()
                u=(n+1)/12
                intent=self.prev_target+(self.target-self.prev_target)*u
                angle=self.prev_theta+(self.theta-self.prev_theta)*u
                self.pinch_N[:]=0.
                if self.drive_sticks:
                    self.check_sweep(np.array([h.p for h in self.tips]))
                    tools.stick_contact(self,self.piece,dt)
                axes=np.zeros_like(intent)
                axes[:,0]=angle
                error=(Rotation.from_rotvec(axes)*self.rot.inv()).as_rotvec()
                for i in np.flatnonzero(self.mask):
                    force=self.carrier[i]*(625.*(intent[i]-self.pos[i])-50.*self.vel[i,:3]+[0.,0.,9.81])-self.contact[i]
                    torque=.009*error[i]-.000725*self.vel[i,3:]
                    limit=2.65
                    rotational=.011
                    if self.drive_sticks and i==self.piece:
                        limit=min(limit,2*.84*self.pinch_N[i])
                        rotational=min(rotational,SY*.68*self.pinch_N[i])
                    self.grip_limits[i]=limit
                    self.force[i]=cap(force,limit)
                    self.torque[i]=cap(torque,rotational)
                if self.drive_sticks:(move_loaded or tools.move_loaded)(self,self.piece,dt)
                work+=dt*np.sum(self.force*self.vel[:,:3]+self.torque*self.vel[:,3:],axis=1)
                avg+=self.force/12
                turn+=self.torque/12
                normal+=self.pinch_N/12
            if n==0 or active:
                leaf_f=np.repeat(((self.force+self.contact)/2)[:,None,:],2,axis=1)
                inward=self.rot.as_matrix()[:,:,1]*(self.pinch_N-self.wedge_force)[:,None]
                leaf_f[:,0]+=inward
                leaf_f[:,1]-=inward
                total=np.ascontiguousarray(leaf_f.reshape(8,3)[reverse],dtype=np.float32)
                torq=np.ascontiguousarray(np.repeat(self.torque/2,2,axis=0)[reverse],dtype=np.float32)
            self.view.apply_forces_and_torques_at_position(total,torq,None,self.indices,True)
            yield n
        if not self.rest:self.read()
        self.force=avg
        self.torque=turn
        self.work+=work
        self.pinch_N=normal
        self.prev_target=self.target.copy()
        self.prev_theta=self.theta.copy()
        accel=(self.vel[:,:3]-old_v)/DT
        # Residual normal impulse from measured momentum balance on both leaves.
        self.normals=np.maximum(0.,self.carrier*(accel[:,2]+9.81)-self.force[:,2]-self.contact[:,2])
        up=self.rot.as_matrix()[:,2,2]
        self.pan_touch=((np.linalg.norm(self.pos[:,:2]-PAN[:2],axis=1)<.085)&
                        (np.abs(self.pos[:,2]-PAN[2]-SZ/2)<.00095)&
                        (np.abs(up)>.997)&(self.normals>.2))
        return accel

    def advance(self):
        stop=COUNTER if self.mode and self.mode[0]=='cheese' else .925
        self.knife.advance(self.blade,stop,external=np.array([0.,0.,self.load*.055]))
        self.cut()
        self.swept.fill(np.inf)
        if not self.drive_sticks:
            sample=np.empty((2,8,3)) if self.gripping or self.action in (
                'approach_cheese','probe_exposed_cheese','engage_band','withdraw_tips','stable_release') else None
            for j,(tip,goal) in enumerate(zip(self.tips,self.tip_target)):
                if self.probe is None:
                    tip.advance(goal,.926,stiffness=self.tip_rate,samples=None if sample is None else sample[j])
                else:
                    side=(2*j-1)*self.order_y
                    reaction=self.rot[self.probe].apply([0.,side*self.exposed_force,0.])
                    tip.advance(goal,PLATE[2]+.0017,stiffness=12500.,external=reaction,samples=sample[j])
            if sample is not None and not self.rest:
                for points in sample.transpose(1,0,2):self.check_sweep(points)
        for name,h in self.cups.items():
            h.mass=.044+self.food.remaining[name]*.001
            h.advance(self.cup_at if name==self.cup_name else self.cup_home[name],.956,stiffness=415.)
            target_angle=99. if self.gate==name else 0.
            self.cup_tilts[name]+=np.clip(target_angle-self.cup_tilts[name],-28.,28.)
        accel=yield from self.integrate()
        self.sheets(accel)
        if self.gate and abs(self.cup_tilts[self.gate])>50. and np.linalg.norm(self.cups[self.gate].p-self.cup_at)<.004:
            self.food.emit(self.gate,self.cups[self.gate].p,self.dose_floor)
            self.cups[self.gate].mass=.044+self.food.remaining[self.gate]*.001
        self.food.fall(self.pos,self.rot,self.seam)
        paper_touch=float(self.bind_paper and self.paper_bend.q>2.75 and np.linalg.norm(self.paper.p-(self.pos.mean(axis=0)-HALF))<.009)
        self.food.heat(self.pos,self.angle,paper_touch,self.seated,self.mw and self.door<2.,self.burner,self.pan_touch)
        if self.food.microwave:self.wave_seconds+=DT
        if self.burner:
            for i in np.flatnonzero(self.pan_touch):
                self.sear_seconds[i,int(math.cos(self.angle[i])<0)]+=DT
        self.t+=DT
        if self.action=='lift_section':
            self.max_height=np.maximum(self.max_height,self.pos[:,2]-PLATE[2]-SZ/2)

    def mass_report(self):
        load=self.normals*1000/9.81
        expected=self.food.tofu_kg()*1000+self.seated*9.+self.seam*.7+sum(self.food.adhered.values())
        return dict(native_curd_g=self.carrier*1000,tofu_remaining_g=self.food.tofu_kg()*1000,
                    paper_g=self.food.paper_g,tofu_vapour_g=self.food.vapour_g,
                    cheese_g=[h.mass*1000 for h in self.cheese],strip_g=[h.mass*1000 for h in self.nori],
                    supported_g=load,retained_g=expected,residual_g=load-expected,
                    tofu_unexplained_g=300.-self.food.tofu_kg().sum()*1000-self.food.paper_g-self.food.vapour_g,
                    glaze_to_plate_g=self.food.plate_film,
                    cup_gross_g={k:h.mass*1000 for k,h in self.cups.items()},
                    skillet_liquid_load_N=sum(self.food.pan.values())*.00981,
                    supported_with_runoff_g=load.sum()+self.food.plate_film.sum())

    def observation(self):
        directions=tools.axes(self)
        tips=np.array([h.p for h in self.tips])
        steel=tools.steel_margin(tips,directions)
        knife=tools.knife_margin(self.knife.p,self.pos,self.mode[1]) if self.mode and self.mode[0]=='slit' else None
        neighbours=tools.neighbour_margin(self,tips,directions)
        swept=np.minimum(self.swept,np.stack((steel.min(axis=1),neighbours)))
        return dict(**self.inserts.observe(),static_equilibrium=self.rest,
                    swept_steel_lower_m=swept[0],swept_neighbour_lower_m=swept[1],
                    tip_reactions_N=self.jaw_reaction,neighbour_lower_m=neighbours,
                    shaft_direction=directions,shaft_clearance_lower_m=steel.min(axis=1),
                    shaft_at_78mm_lower_m=steel[:,78],knife_neighbour_lower_m=knife,
                    tip_handle_N=[h.force for h in self.tips],tip_work_J=[h.work for h in self.tips],
                    tips_local_m=None if self.piece is None else self.rot[self.piece].inv().apply(tips-self.pos[self.piece]),
                    mass=self.mass_report(),nori_severed_m=self.nori_fibres.sum(axis=1)*.001,
                    nori_fracture_J=self.nori_work,lap_peak_N=self.seal_peak,
                    sauce_C=self.food.sauce_C,solids_g=self.food.solids,
                    sauce_concentration=self.food.concentration(),boil_g_s=self.food.boil_rate,
                    coating_g=self.food.face_sauce,coating_solids_g=self.food.face_solids,
                    peak_probe_N=self.probe_peak,peak_pinch_m=self.pinch_peak,
                    max_lift_m=self.max_height,peak_draw_m=self.peak_draw,
                    inverted_samples=self.pan_checks,
                    pan_cheese_clearance_min_m=[None if not np.isfinite(g) else g for g in self.min_floor],
                    pan_curd_clearance_min_m=[None if not np.isfinite(g) else g for g in self.min_curd],
                    support_N=self.normals.tolist(),pan_contact=self.pan_touch.tolist(),
                    grip_limit_N=self.grip_limits.tolist(),tip_normal_N=self.tip_load.tolist(),
                    probe_work_J=self.pressure_work,probe_indentation_m=self.probe_displacement,
                    nori_force_N=[h.force if not self.seam[j] else 0. for j,h in enumerate(self.nori)],
                    cheese_force_N=[h.force if not self.seated[j] else 0. for j,h in enumerate(self.cheese)],
                    cheese_pad_normal_N=self.pad_load,cheese_work_J=[h.work for h in self.cheese],
                    pad_faces_m=self.pad_points,pad_compression_m=self.pad_compression,
                    pad_gap_command_m=2*self.pad_open,pad_tangent_reaction_N=-self.inserts.pad_impulse/DT,
                    cheese_speed_m_s=[h.v for h in self.cheese],
                    blade_stop_N=self.knife.reaction,
                    fold_rad=[h.q for h in self.fold],curd_quat_xyzw=self.rot.as_quat().tolist(),
                    starch_g=self.food.adhered['potato_starch'].tolist(),hiss_g_s=self.food.hiss,
                    action=self.action,piece=self.piece,sim_s=self.t,centres_m=self.pos.tolist(),
                    velocities=self.vel.tolist(),roll_rad=self.angle.tolist(),grip_N=self.force.tolist(),
                    grip_Nm=self.torque.tolist(),chopstick_normal_N=self.pinch_N.tolist(),grip_work_J=self.work.tolist(),reaction_to_curd_N=self.contact.tolist(),
                    blade_m=self.knife.p.tolist(),blade_N=self.load,fracture_J=self.fracture,
                    blade_handle_N=self.knife.force,blade_work_J=self.knife.work,cut_interfaces=sorted(self.cuts),
                    slit_m=self.slit.tolist(),hinge_broken=self.hinge_broken.tolist(),leaf_origins_m=self.leaves.tolist(),gap_m=self.gap.tolist(),slit_support_N=self.press.tolist(),
                    cheese_m=[h.p.tolist() for h in self.cheese],retained=self.seated.tolist(),
                    nori_m=[h.p.tolist() for h in self.nori],overlap_m=self.overlap.tolist(),
                    wrap_closed=self.seam.tolist(),band_angle_rad=[h.q for h in self.wrap],
                    sheet_torque_Nm=[h.torque for h in self.wrap],chopstick_tip_m=[h.p.tolist() for h in self.tips],
                    exposed_pressure_N=float(self.exposed_force),tofu_water_g=self.food.water.tolist(),
                    paper_water_g=self.food.paper_g,steam_g=self.food.vapour_g,paper_C=self.food.paper_C,
                    thermal_C=self.food.T.tolist(),pan_C=self.food.pan_C,liquid_g=self.food.pan,
                    brown=self.food.brown.tolist(),melt=self.food.melt.tolist(),microwave_W=self.food.microwave,
                    microwave_s=self.wave_seconds,sear_contact_s=self.sear_seconds.tolist(),dispense_g_s=self.food.flux)
