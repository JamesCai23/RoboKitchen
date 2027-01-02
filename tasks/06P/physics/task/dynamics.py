"""Native rigid contacts, cohesive stock, bounded external grips and observations."""
import math
import numpy as np
import omni.physics.tensors as tensors
import omni.physx
from pxr import UsdUtils, UsdPhysics, PhysxSchema
from .geometry import ACT, BOARD, BOWLS, BAYS, PRIOR, REAR, SEATS, TRAY, Z

from .occupancy import COIN,FLORET
from .layout import HANDLE_A,HANDLE_B,ratios_ok

SUBSTEPS=6
HZ=20*SUBSTEPS
DT=1/HZ
DRY_MATERIAL_CP=3800.
def clip(v,limit):
    return v*min(1.,limit/max(1.e-12,np.linalg.norm(v)))
def local(q,v):
    return v+2*np.cross(-q[:3], np.cross(-q[:3],v)+q[3]*v)
def lerp(a,b,u):
    u=min(1.,max(0.,u))
    return a+(b-a)*(u*u*(3-2*u))

class Dynamics:
    def __init__(self,k):
        self.k=k
        scene=UsdPhysics.Scene.Define(k.s,'/World/TaskPhysics')
        scene.CreateGravityDirectionAttr((0,0,-1))
        scene.CreateGravityMagnitudeAttr(9.81)
        ps=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        ps.CreateEnableGPUDynamicsAttr(False)
        ps.CreateBroadphaseTypeAttr('MBP')
        ps.CreateSolverTypeAttr('TGS')
        ps.CreateTimeStepsPerSecondAttr(HZ)
        ps.CreateEnableCCDAttr(True)
        self.options=dict(hz=ps.GetTimeStepsPerSecondAttr().Get(),
                          gpu_dynamics=ps.GetEnableGPUDynamicsAttr().Get(),
                          broadphase=str(ps.GetBroadphaseTypeAttr().Get()),
                          solver=str(ps.GetSolverTypeAttr().Get()),
                          ccd=ps.GetEnableCCDAttr().Get(),
                          tensor_backend='numpy')
        assert self.options==dict(hz=HZ,gpu_dynamics=False,broadphase='MBP',solver='TGS',ccd=True,tensor_backend='numpy')
        # Stock pairs use cohesive traction instead of rigid edge rejection.
        # Keep rigid board/rest contacts and separately track the swept grip.
        knife=k.s.GetPrimAtPath(ACT+'/knife')
        UsdPhysics.FilteredPairsAPI.Apply(knife).CreateFilteredPairsRel().SetTargets([ACT+'/'+n for n in k.joints])
        self.engine=omni.physx.get_physx_interface()
        self.sim=omni.physx.get_physx_simulation_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(k.s).ToLongInt()
        self.engine.set_thread_count(0)
        self.sim.attach_stage(self.sid)
        self.sim.simulate(.000001,0.)
        self.sim.fetch_results()
        self.sv=tensors.create_simulation_view('numpy',self.sid)
        self.view=self.sv.create_rigid_body_view(ACT+'/*')
        self.names=[str(p).split('/')[-1] for p in self.view.prim_paths]
        assert set(self.names)==set(k.bodies), (self.names,set(k.bodies)-set(self.names))
        self.ix={n:i for i,n in enumerate(self.names)}
        assert self.view.count == len(self.ix)
        self.m=self.view.get_masses().reshape(-1).copy()
        self.I=np.array([k.bodies[n][1] for n in self.names])
        # One exact filter owner per view. Compound colliders may generate
        # multiple sensor rows and multiple columns for the same actor.
        # filter_paths is path metadata, not the width of a force tensor.
        self.filter_names=['bowl_a','bowl_b','tray','prior']
        self.contacts=[]
        self.contact_map={}
        for target in self.filter_names:
            cv=self.sv.create_rigid_contact_view(ACT+'/*',[ACT+'/'+target])
            paths=[str(p) for p in cv.sensor_paths]
            owners=[p.removeprefix(ACT+'/').split('/')[0] for p in paths]
            rows=np.array([self.ix[n] for n in owners],dtype=np.intp)
            if len(rows)!=cv.sensor_count or not cv.filter_count or set(owners)!=set(self.names):
                raise RuntimeError((target,cv.sensor_count,cv.filter_count,paths))
            self.contacts.append((cv,rows))
            self.contact_map[target]=dict(sensor_paths=paths,actor_indices=rows.tolist(),
                                          filter_root=ACT+'/'+target,shape=[cv.sensor_count,cv.filter_count,3])
        # Separate read-only observer for the affected actor pair. Do not
        # double count this contact in the support, heat or sound equations.
        cv=self.sv.create_rigid_contact_view(ACT+'/*',[ACT+'/'+COIN])
        self.coin_view=cv
        self.sprig_rows=np.array([str(path).removeprefix(ACT+'/').split('/')[0]==FLORET
                                   for path in cv.sensor_paths],bool)
        self.contact_map[COIN]=dict(sensor=FLORET,filter_root=ACT+'/'+COIN,
            sensor_rows=np.flatnonzero(self.sprig_rows).tolist(),shape=[cv.sensor_count,cv.filter_count,3])
        self.peak_pair_N=0.
        self.f=np.zeros((self.view.count,3),np.float32)
        self.tau=self.f.copy()
        self.cforces=self.f.copy()
        self.mean_net=np.zeros_like(self.f,dtype=float)
        self.pair=np.zeros((len(self.names),len(self.filter_names),3))
        self.temps=np.array([k.temps[n] for n in self.names])
        self.core=self.temps.copy()
        self.temp_initial=self.temps.copy()
        self.broken=set()
        self.depth={}
        self.work={}
        self.last_cut={}
        self.events=[]
        self.delivered=set()
        self.t=0.
        self.tick=0
        self.grips={}
        self.previous_goals={}
        self.last_impact=np.full(len(self.names),-1.)
        self.clearance_min={}
        self.clearance={}
        self.stock_ids=np.array([self.ix[n] for n in k.stock_envelope])
        self.stock_r=np.array(list(k.stock_envelope.values()))
        self.load_ids={}
        self.cutting=None
        self.extra=None
        self.start_prior=None
        self.extrema={'shift_mm':0.,'tilt_deg':0.,'spill_count':0}
        self.read()
        self.start_prior=local(self.q('tray'),self.p('prior')-self.p('tray'))
        self.tray_floor=self.p('tray')[2]
        self.marks={}
        self.hold={k:0 for k in ('portion','balance','carry','released')}
        self.impulse=np.zeros(len(self.names))
        self.last_cf=self.cforces.copy()

    def read(self):
        self.pose=self.view.get_transforms().copy()
        self.velocity=self.view.get_velocities().copy()

    def p(self,n):return self.pose[self.ix[n],:3].astype(float)
    def q(self,n):return self.pose[self.ix[n],3:].astype(float)
    def v(self,n):return self.velocity[self.ix[n],:3]
    def aim(self,n,p,carried=0.,omega=32.,limit=28.,torquelimit=2.):
        self.grips[n]=(np.array(p),carried,omega,limit,torquelimit)

    def handle_clearance(self):
        # Lower bound using the live handle capsule and containing spheres
        # fitted to the vertices of each entire skin section, including tips.
        q=self.q('knife')
        axis=np.stack([HANDLE_A,HANDLE_B])
        a,b=self.p('knife')+axis+2*np.cross(q[:3],np.cross(q[:3],axis)+q[3]*axis)
        v=b-a
        delta=self.pose[self.stock_ids,:3]-a
        closest=np.clip(delta@v/(v@v),0.,1.)
        gaps=(np.linalg.norm(delta-closest[:,None]*v,axis=1)-self.stock_r-.0081)*1000
        for index in (0,1):
            lot='cucumber'+str(index+1)
            offset=10*index
            which=offset+int(np.argmin(gaps[offset:offset+10]))
            gap=float(gaps[which])
            if gap<self.clearance.get(lot,1e6):
                self.clearance[lot]=gap
            if gap<self.clearance_min.get(lot,{}).get('mm',1e6):
                self.clearance_min[lot]=dict(mm=gap,tick=self.tick+1,sub=self.sub,
                    nearest=self.names[self.stock_ids[which]],axis_m=[a.tolist(),b.tolist()])

    def cut(self,n):
        meta=self.k.pieces[n]
        q=self.q(n)
        v=meta['seam']-self.k.orig[n]
        seam=self.p(n)+v+2*np.cross(q[:3],np.cross(q[:3],v)+q[3]*v)
        radius=meta['radius']
        edge=self.p('knife')
        # A trimmed branch presents a round neck. A coin has a continuous skin
        # and needs a complete stroke through the flesh between both epidermises.
        if abs(edge[0]-seam[0])>.002 or abs(edge[1]-seam[1])+radius>.022:return
        if abs(self.q('knife')[3])<.999:return
        penetration=float(np.clip(seam[2]+radius-edge[2],0,2*radius))
        speed=max(0.,-self.v('knife')[2])
        last=self.depth.get(n,0.)
        delta=max(0.,penetration-last)
        if not delta or speed<.0001:return
        fraction=penetration/(2*radius)
        resistance=(.27+.54*(abs(fraction-.5)>.41) if meta['kind']=='coin' else .27)*(1+min(speed,.6))
        self.f[self.ix['knife'],2]+=resistance
        self.f[self.ix[n],2]-=resistance
        self.tau[self.ix[n]]+=np.cross(edge-self.p(n),-resistance*Z)
        self.depth[n]=max(last,penetration)
        self.work[n]=self.work.get(n,0.)+resistance*delta
        self.events.append(('slice',self.ix[n],resistance*delta,self.sub))
        self.temps[self.ix[n]]+=.65*resistance*delta/(self.m[self.ix[n]]*DRY_MATERIAL_CP*.22)
        if fraction>=.975 and self.work[n]>.18*2*radius:
            self.k.joints[n].GetJointEnabledAttr().Set(False)
            self.broken.add(n)
            self.last_cut[n]=dict(t=self.t,depth_m=penetration,work_J=self.work[n],edge_m=edge.tolist(),
                seam_m=seam.tolist(),grip_N=self.loads['knife']['force_N'],
                handle_adjacent_min_mm=self.clearance.copy())
            self.events.append(('fracture',self.ix[n],self.work[n],self.sub))

    def step(self):
        self.events=[]
        self.impulse.fill(0)
        self.mean_net.fill(0)
        self.loads={}
        self.clearance={}
        init={n:self.previous_goals.get(n,self.p(n)) for n in self.grips}
        for n in self.grips:
            if n in ('bowl_a','bowl_b','tray'):
                items=[n] if n!='tray' else [b for b in ('bowl_a','bowl_b') if self.pair[self.ix[b],2,2]>.1]
                ids=[self.ix[x] for x in sorted(self.delivered) if any(self.inside(x,b) for b in items)]
                if n=='tray':ids+=[self.ix[b] for b in items+['prior']]
                self.load_ids[n]=np.asarray(ids,dtype=int)
        sum_pairs=np.zeros_like(self.pair)
        self.sprig_force=np.zeros((SUBSTEPS,3))
        for sub in range(SUBSTEPS):
            self.sub=sub
            self.f.fill(0)
            self.tau.fill(0)
            for n,(goal,carried,w,lim,tl) in self.grips.items():
                goal=init[n]+(goal-init[n])*((sub+1)/SUBSTEPS)
                i=self.ix[n]
                q=self.pose[i,3:]
                mass=self.m[i]+carried
                a=w*w*(goal-self.pose[i,:3])-2*w*self.velocity[i,:3]+9.81*Z
                self.f[i]=clip(mass*a,lim)
                # Quaternion-vector small-angle error about the level grip frame.
                error=-2*q[:3]*np.sign(q[3])
                inertia=self.I[i]
                torque=inertia*(w*w*error-2*w*self.velocity[i,3:])
                if n in self.load_ids:
                    ids=self.load_ids[n]
                    moment=np.sum((self.pose[ids,:3]-self.pose[i,:3])*self.m[ids,None],axis=0)
                    torque+=np.cross(moment,self.f[i]/mass)
                # Translate the grip wrench to the centre of mass for tensor
                # application. Limit the couple in the physical grip frame.
                arm=np.zeros(3)
                if n=='knife':
                    r=(HANDLE_A+HANDLE_B)*.5
                    arm=r+2*np.cross(q[:3],np.cross(q[:3],r)+q[3]*r)
                moment=np.cross(arm,self.f[i])
                couple=clip(torque-moment,tl)
                self.tau[i]=couple+moment
                data=self.loads.setdefault(n,{'peak_N':0.,'peak_Nm':0.,'work_J':0.,'force_limit_N':lim,'torque_limit_Nm':tl})
                data['peak_N']=max(data['peak_N'],float(np.linalg.norm(self.f[i])))
                data['peak_Nm']=max(data['peak_Nm'],float(np.linalg.norm(couple)))
                data['work_J']+=float(self.f[i]@self.velocity[i,:3]+self.tau[i]@self.velocity[i,3:])*DT
                data['target_m']=goal.tolist()
                data['point_m']=(self.p(n)+arm).tolist()
                data['reaction_N']=(-self.f[i]).tolist()
                data['couple_Nm']=couple.tolist()
                data['force_N']=self.f[i].tolist()
                data['torque_Nm']=self.tau[i].tolist()
            if self.cutting and self.cutting not in self.broken:self.cut(self.cutting)
            if self.extra:
                n,force=self.extra
                self.f[self.ix[n]]+=force
                self.loads[n]={'source':'lateral bump','force_N':force.tolist(),'force_limit_N':float(np.linalg.norm(force)),'point_m':self.p(n).tolist()}
            # PhysX indexes full rigid-view tensors even for a sparse selection.
            active=np.flatnonzero(np.any(self.f,axis=1)|np.any(self.tau,axis=1)).astype(np.uint32)
            if active.size:
                self.view.apply_forces_and_torques_at_position(self.f,self.tau,None,active,True)
            self.sim.simulate(DT,self.t)
            self.sim.fetch_results()
            self.t+=DT
            before=self.velocity[:,:3]
            self.read()
            if 'knife' in self.grips:
                self.handle_clearance()
            self.cforces.fill(0)
            # The net includes all counterparties, so read it exactly once.
            cv,rows=self.contacts[0]
            net=cv.get_net_contact_forces(DT).reshape(cv.sensor_count,3)
            np.add.at(self.cforces,rows,net)
            self.mean_net+=self.cforces/SUBSTEPS
            self.pair.fill(0)
            for j,(cv,rows) in enumerate(self.contacts):
                matrix=cv.get_contact_force_matrix(DT).reshape(cv.sensor_count,cv.filter_count,3)
                np.add.at(self.pair[:,j],rows,matrix.sum(axis=1))
            sum_pairs+=self.pair
            if FLORET in self.broken:
                cv=self.coin_view
                matrix=cv.get_contact_force_matrix(DT).reshape(cv.sensor_count,cv.filter_count,3)
                self.sprig_force[sub]=matrix[self.sprig_rows].sum(axis=(0,1))
                self.peak_pair_N=max(self.peak_pair_N,float(np.linalg.norm(self.sprig_force[sub])))
            step_change=np.maximum(0,np.linalg.norm(self.cforces,axis=1)-np.linalg.norm(self.last_cf,axis=1))
            # A vibrating contact manifold can exchange impulses without
            # impact. Require positive incoming normal speed and new loading.
            force_len=np.linalg.norm(self.cforces,axis=1)
            approach=-np.sum(before*self.cforces,axis=1)/np.maximum(1.e-7,force_len)
            rising=step_change>.42*force_len
            onset=(step_change*DT>1.8e-4)&(approach>.023)&rising&(self.t-self.last_impact>.025)
            self.last_cf=self.cforces.copy()
            for i in np.flatnonzero(onset):
                self.last_impact[i]=self.t
                self.events.append(('impact',int(i),float(step_change[i]*DT),sub))
            self.impulse+=np.linalg.norm(self.cforces,axis=1)*DT
            # Heat transfer between exposed surface, internal core, room and actual
            # supporting bodies. Two finite heat capacities per moving body.
            surface_C=np.maximum(.3,self.m*DRY_MATERIAL_CP*.22)
            interface=.18*(self.core-self.temps)
            heat=.038*(22.-self.temps)+interface
            for j,target in enumerate(self.filter_names):
                f=np.linalg.norm(self.pair[:,j],axis=1)
                ti=self.ix[target]
                transfer=.14*np.minimum(1.,f/.8)*(self.temps[ti]-self.temps)
                # The reverse contact is seen again when both actors are filters.
                for actor in set(self.filter_names):transfer[self.ix[actor]]*=.5
                heat+=transfer
                heat[ti]-=transfer.sum()
            static_load=np.maximum(0.,np.linalg.norm(self.cforces,axis=1)-np.linalg.norm(self.pair,axis=2).sum(axis=1))
            heat+=.10*np.minimum(1.,static_load/.45)*(21.7-self.temps)
            self.temps+=heat*DT/surface_C
            self.core-=interface*DT/(self.m*DRY_MATERIAL_CP*.78)
        self.previous_goals={n:g[0] for n,g in self.grips.items()}
        self.pair=sum_pairs/SUBSTEPS
        self.tick+=1

    def food_mass(self,bowl):
        if bowl not in ('bowl_a','bowl_b'):return 0.
        return sum(self.m[self.ix[n]] for n in self.delivered if self.inside(n,bowl))

    def inside(self,n,b):
        d=local(self.q(b),self.p(n)-self.p(b))
        r=np.interp(d[2],[0,.008,.019,.050,.081],[.034,.051,.067,.082,.083])
        return -.002<d[2]<.092 and np.linalg.norm(d[:2])<r+.001

    def observe(self):
        bowls=('bowl_a','bowl_b')
        groups={b:{'coin':[],'floret':[]} for b in bowls}
        for n in self.broken:
            for b in bowls:
                if self.inside(n,b):groups[b][self.k.pieces[n]['kind']].append(n)
        inside=set(n for groups_b in groups.values() for items in groups_b.values() for n in items)
        prior=local(self.q('tray'),self.p('prior')-self.p('tray'))
        shift=float(np.linalg.norm(prior-self.start_prior)*1000)
        q=self.q('tray')
        tilt=math.degrees(math.acos(float(np.clip(1-2*(q[0]**2+q[1]**2),-1,1))))
        seats=[]
        for b in bowls:
            d=local(q,self.p(b)-self.p('tray'))
            supported=self.pair[self.ix[b],[j for j,v in enumerate(self.filter_names) if v=='tray'],2].sum()
            if abs(d[0])<.235 and abs(d[1])<.092 and -.004<d[2]<.018 and abs(supported)>.1:seats.append(b)
        payload=['tray','prior']+seats+[n for b in seats for group in groups[b].values() for n in group]
        com=sum(self.p(n)*self.m[self.ix[n]] for n in payload)/sum(self.m[self.ix[n]] for n in payload)
        offset=local(q,com-self.p('tray'))
        margin=float(min(.252-abs(offset[0]),.117-abs(offset[1]))*1000)
        spill=len(self.delivered-inside)
        for k,val in [('shift_mm',shift),('tilt_deg',tilt),('spill_count',spill)]:self.extrema[k]=max(self.extrema[k],val)
        errors=[float(np.linalg.norm(self.p(b)[:2]-BAYS[i,:2])*1000) for i,b in enumerate(bowls)]
        cnt=[[len(groups[b][kind]) for kind in ('floret','coin')] for b in bowls]
        joined=len(self.k.pieces)-len(self.broken)
        lift=float(1000*(self.p('tray')[2]-self.tray_floor))
        safe=self.extrema['spill_count']==0 and self.extrema['shift_mm']<=5 and self.extrema['tilt_deg']<=10
        complete=not joined and len(inside)==36 and ratios_ok(cnt)
        crit={'portion':not joined and len(inside)==36,
              'balance':'portion' in self.marks and complete and len(seats)==2 and margin>=15 and safe,
              'carry':'balance' in self.marks and len(seats)==2 and lift>=30 and safe,
              'released':'carry' in self.marks and complete and safe and max(errors)<=15 and
              all(self.mean_net[self.ix[b],2]>.5 for b in bowls) and
              all(np.linalg.norm(self.v(b))<.008 and abs(self.p(b)[2]-BAYS[i,2])<.005 for i,b in enumerate(bowls)) and not self.grips}
        for key,debt in zip(crit,(2,2,8,20)):
            self.hold[key]=self.hold[key]+1 if crit[key] else 0
            if self.hold[key]>=debt:self.marks.setdefault(key,self.tick)
        return dict(tick=self.tick,sim_s=self.t,peak_target_contact_N=self.peak_pair_N,joined=joined,groups=groups,ratios=cnt,seated=seats,
                    handle_clearance_mm=self.clearance,com_margin_mm=margin,tray_lift_mm=lift,existing_shift_mm=shift,tray_tilt_deg=tilt,
                    spilled=spill,bay_offset_mm=errors,threshold_ticks=self.marks.copy(),extrema=self.extrema.copy())
