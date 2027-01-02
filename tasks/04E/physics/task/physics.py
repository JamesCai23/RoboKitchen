import numpy as np
from scipy.spatial.transform import Rotation as R
from .produce import *
from .bridges import init_bridges
from .accelerate import Forces
from .contact import cut
from .rest import COM


def limit(v,cap):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*np.minimum(1,np.asarray(cap).reshape(-1,1)/np.maximum(n,1e-12))


class Mechanism:
    """PhysX owns all 21 free bodies. Cohesive bridges and cutting tractions are reciprocal."""
    def __init__(self,sim,stage_id,layout,case):
        import omni.physics.tensors as tensors
        self.sim=sim
        self.case=case
        self.tv=tensors.create_simulation_view('numpy',stage_id)
        self.tv.set_subspace_roots('/')
        self.view=self.tv.create_rigid_body_view(ROOT+'/Bodies/*')
        actual=[s.rsplit('/',1)[1] for s in self.view.prim_paths]
        self.idx=np.array([actual.index(i) for i in layout['ids']],np.int32)
        self.native_order=np.argsort(self.idx)
        self.all_idx=np.arange(len(self.idx),dtype=np.uint32)
        self.initialize(layout)

    def initialize(self,layout):
        self.wood=layout['wood']
        self.ids=layout['ids']
        self.off=layout['offsets']
        self.mass=layout['masses']
        self.inertia=layout['inertias']
        self.curves=layout['curvature']; self.widths=layout['thickness']
        self.service_skin=layout['service_skin']
        self.support_impulse=np.zeros(len(self.ids))
        self.read()
        self.target=self.pos.copy()
        self.target[-1]-=self.rot[-1].apply(COM)
        self.bearing=np.zeros(len(self.ids),bool)
        self.wood_impulse=np.zeros(6)
        self.pitch=np.zeros(len(self.ids))
        self.enabled=np.ones(len(self.ids),bool)
        self.enabled[18:20]=False
        self.t=0.;self.tick=0
        self.temp=np.array([291.95+.10*(i%3) if i<9 else 292.55+.07*(i%3)
                            for i in range(20)]+[ROOM_K-.35])
        # Each longitudinal bridge contains independently loaded elements at the lip, waist and heel.
        self.a=[];self.b=[];self.anchor=[];self.seams=[];self.kind=[]
        for c in range(2):
            for k in range(8):
                self.a.append(c*9+(k-1)%8); self.b.append(c*9+k); self.kind.append('wall')
                ts,ds=np.meshgrid(np.linspace(.004,.996,11),[.15,.8])
                p=wall(c,angle(c,k),ts.flatten(),ds.flatten())
                self.anchor.append(p.mean(0));self.seams.append(p)
            for k,a in zip((5,6,7),RIB_ANGLES):
                self.a.append(c*9+8);self.b.append(c*9+k);self.kind.append('rib')
                self.anchor.append(wall(c,a,.68,1));self.seams.append(np.zeros((22,3)))
            self.a.append(c*9+8);self.b.append(18+c);self.kind.append('seed')
            self.anchor.append(self.off[18+c]);self.seams.append(np.zeros((22,3)))
        self.a=np.array(self.a);self.b=np.array(self.b);self.kind=np.array(self.kind)
        self.anchor=np.array(self.anchor);self.seams=np.array(self.seams)
        self.left=self.anchor-self.off[self.a];self.right=self.anchor-self.off[self.b]
        self.active=np.ones(len(self.a),bool)
        self.damage=np.zeros((len(self.a),22))
        self.w=np.zeros_like(self.damage)
        self.events=[];self.last_cut=0.;self.tick_peak=0.
        self.drive_log=[];self.audio_events=[];self.tissue_work=0.
        self.max_speed=0.; self.contact_paths=[]
        self.pending=None
        init_bridges(self)
        self.read()
        self.worker=Forces(self)
        self.air_time=np.where(np.arange(len(self.ids))==20,450.,310.)

    def read(self):
        raw=self.view.get_transforms()[self.idx]
        self.pos=raw[:,:3].astype(float)
        self.rot=R.from_quat(raw[:,3:])
        vel=self.view.get_velocities()[self.idx]
        self.vel=vel[:,:3].astype(float); self.omega=vel[:,3:].astype(float)

    def cut_points(self,link):
        return .5*sum(self.rot[i].apply(self.seams[link]-self.off[i])+self.pos[i]
                      for i in (self.a[link],self.b[link]))

    def substep(self):
        # The previous completed PhysX fetch is current until self.advance.
        # The controller changes targets only, with no intervening solve.
        q=self.rot
        F,Tau=self.worker.grip_forces()
        Fext=F.copy(); Text=Tau.copy()
        self.external=Fext
        cut(self,F,Tau)
        self.worker.bridges()
        wood=self.wood.solve(self.pos[-1],q[-1],self.vel[-1],self.omega[-1],F[-1],Tau[-1])
        F[-1]+=wood[:3]/H
        Tau[-1]+=wood[3:]/H
        self.wood_impulse+=wood
        if self.wood.row['onset_J']:
            self.audio_events.append((self.t+H,'impact',self.wood.row['onset_J'],self.pos[-1,0]))
        # Convection and conduction to the contacted support use actual surface proximity.
        self.temp+=(ROOM_K-self.temp)*H/self.air_time
        prev=self.vel.copy()
        self.advance(F,Tau)
        self.t+=H
        self.read()
        # Momentum residual is the measured PhysX resultant from collision constraints.
        residual=self.mass[:,None]*(self.vel-prev)-H*(F+self.mass[:,None]*[0,0,-9.81])
        # Residual excludes the explicitly applied contact. Count it once.
        self.support_impulse+=residual[:,2]
        self.support_impulse[-1]+=wood[2]
        normal=np.maximum(0,residual[:,2])
        impact=np.maximum(0,-prev[:,2])*normal
        fresh=(impact>2e-7)&(prev[:,2]<-.025)&~self.bearing
        self.bearing=normal>self.mass*9.81*H*.02
        for i in np.flatnonzero(fresh):
            self.audio_events.append((self.t,'impact',float(impact[i]),self.pos[i,0]))
        normal[-1]+=wood[2]
        self.wood.row['after_gap_m']=self.wood.gap(self.pos[-1],self.rot[-1])
        self.wood.row['native_residual_Ns']=residual[-1]
        supported=(normal>self.mass*9.81*H*.25)
        self.temp+=supported*(ROOM_K-self.temp)*H/125.
        self.drive_log.append([self.t,Fext.tolist(),Text.tolist(),self.pos.tolist(),residual.tolist(),
                               float(np.sum(Fext*self.vel+Text*self.omega)*H),self.last_cut,
                               dict(knife_board=self.wood.row,contacts=self.contact,extension_m=self.gap.tolist(),traction_N=self.force.tolist(),
                                    lip_gap_m=self.lip_gap.tolist(),active=self.active.tolist())])

    def advance(self,F,Tau):
        self.view.apply_forces_and_torques_at_position(np.ascontiguousarray(F[self.native_order],dtype='f'),
            np.ascontiguousarray(Tau[self.native_order],dtype='f'),None,self.all_idx,True)
        self.sim.simulate(H,self.t)
        self.sim.fetch_results()

    def observation(self):
        core_ids=[8,17]
        core_held=[bool(self.active[c*12+8:c*12+11].any()) for c in range(2)]
        strips=[];zones=[[[],[]],[[],[]]];scrap=0.;total=0.;food_seeds=0;core_food=0.
        for c in range(2):
            for k in range(8):
                i=c*9+k
                free=not(self.active[c*12+k] or self.active[c*12+(k+1)%8])
                if free: strips.append(self.ids[i])
                for n,p in enumerate(PLATES):
                    x,y,z=self.pos[i]-p
                    if free and abs(x)<.123 and abs(y)<.11 and -.002<z<.045:
                        zones[n][int(y>0)].append(self.ids[i])
            for i in (core_ids[c],18+c):
                x,y,z=self.pos[i]-BOWL
                total+=self.mass[i]
                if np.hypot(x,y)<.076 and -.002<z<.079: scrap+=self.mass[i]
                for p in PLATES:
                    x,y,z=self.pos[i]-p
                    if abs(x)<.127 and abs(y)<.116 and -.002<z<.065:
                        food_seeds+=(SEEDS[c]-1 if i==core_ids[c] else 1)
                        if i==core_ids[c]:core_food+=1000*self.mass[i]
        return dict(tick=self.tick,sim_s=self.t,whole_count=sum(bool(self.active[c*12:c*12+8].all()) for c in range(2)),
                    opened_lobes=sum(2 for c in range(2) if not self.active[c*12] and not self.active[c*12+4]),
                    attached_cores=sum(core_held),attached_ribs_g=float((self.active&(self.kind=='rib')).sum()*.78),
                    bridges_live=self.active.tolist(),intact_lip_gap_peak_mm=1000*self.tick_gap,
                    max_intact_lip_gap_mm=1000*self.max_gap,peak_extension_mm=1000*self.peak_gap,
                    traction_N=self.force.tolist(),seed_count=sum(SEEDS),knife_N=self.tick_peak,joined_cuts=int(self.active[self.kind=='wall'].sum()),
                    strip_count=len(strips),zones=zones,food_seeds=food_seeds,core_on_food_g=core_food,
                    scrap_capture_pct=100*scrap/total,min_curvature_deg=min(self.curves),max_wall_mm=max(self.widths),
                    max_food_speed_m_s=float(np.linalg.norm(self.vel[:-1],axis=1).max()),
                    collision_z_N=self.support_impulse/.05,velocity_m_s=self.vel,omega_rad_s=self.omega,
                    temp_K=self.temp.tolist(),body_pos=self.pos.tolist(),quats_xyzw=self.rot.as_quat().tolist(),
                    mass_kg=self.mass.tolist(),balance_error_g=1000*abs(self.mass[:-1].sum()-self.view.get_masses()[self.idx[:-1]].sum()),
                    knife_board=dict(min_gap_m=self.wood.gap(self.pos[-1],self.rot[-1]),
                        impulse=self.wood_impulse.copy(),onsets=self.wood.onsets,
                        contacts=self.wood.row.get('points',[]),enabled=bool(self.enabled[-1])),
                    fixture_ids=[self.ids[i] for i in np.flatnonzero(self.enabled)],events=len(self.events))
