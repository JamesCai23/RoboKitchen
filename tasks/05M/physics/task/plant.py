import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics as P,PhysicsSchemaTools as T
import carb
from .spec import *

def limit(v,n):
    return v*min(1.,n/max(1.e-12,float(np.linalg.norm(v))))

def poses(eng):
    rows=[]
    for k in ALL:
        d=eng.get_rigidbody_transformation(PATHS[k])
        if not d.get('ret_val'):raise RuntimeError('Absent PhysX actor '+k)
        p,q=d['position'],d['rotation']
        rows.append([*p[:],*q[:]])
    return np.array(rows)

class Plant:
    def __init__(self,stage,sid,sim,eng,contacts):
        from .appliance import Machine
        from .fluid import Liquid
        from .wet import Wet
        self.liquid=Liquid(stage);self.wet=Wet(stage)
        self.machine=Machine(stage)
        from .heat import ShellHeat
        self.heat=ShellHeat(self.machine.profiles);self.lip_C=np.full(2,ROOM)
        self.lip_capacity=[830.*P.MassAPI(stage.GetPrimAtPath(PATHS[k+'Lip'])).GetMassAttr().Get() for k in BODIES[:2]]
        self.stage,self.sid,self.sim,self.eng,self.contacts=stage,sid,sim,eng,contacts
        self.p=poses(eng);self.R=Rotation.from_quat(self.p[:,3:]);self.axes=self.R.as_matrix()
        self.machine.measure_clearance(self.p,self.axes[:8,2,2])
        self.v=np.zeros((len(ALL),3));self.w=self.v.copy()
        self.ids=[T.sdfPathToInt(PATHS[k]) for k in ALL]
        self.actor_indices={PATHS[k]:i for i,k in enumerate(ALL)}
        from .mechanism import Handles
        self.handles=Handles()
        self.targets={k:0. for k in HINGES}
        self.soil=np.array([.128,.139]);self.rinse=np.zeros(2);self.water=np.zeros(2)
        self.film=np.zeros(2);self.temp=np.full(8,ROOM)
        self.drain=self.spill=self.supply=self.pump=self.pump_total=0.
        from .rims import RimBonds
        self.rim=RimBonds(stage);self.broken=self.rim.broken;self.n=0;self.contacts_now=[]
        self.support={k:set() for k in BODIES};self.work=0.
        self.angles=np.zeros(3);self.jet=0.;self.hit=np.zeros(2);self.dumped=np.zeros(2)
        self.J=np.zeros(len(ALL));self.loads=[]
        self.grip_points=[];self.grip_normals=[];self.traction=[];self.inertia=[];self.dry_centres=[]
        for i in range(8):
            pieces=[BODIES[i]]+([BODIES[i]+'Lip'] if i<2 else [])
            solid=[]
            for piece in pieces:
                api=P.MassAPI(stage.GetPrimAtPath(PATHS[piece]))
                q=api.GetPrincipalAxesAttr().Get()
                axes=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
                inertia=(axes*np.asarray(api.GetDiagonalInertiaAttr().Get()))@axes.T
                solid.append((float(api.GetMassAttr().Get()),np.asarray(api.GetCenterOfMassAttr().Get()),inertia))
            center=sum(m*p for m,p,_ in solid)/sum(m for m,_,_ in solid)
            tensor=np.zeros((3,3))
            for m,p,inertia in solid:
                d=p-center;tensor+=inertia+m*((d@d)*np.eye(3)-np.outer(d,d))
            self.inertia.append(tensor)
            self.dry_centres.append(center)
            rad=(.0337 if i<2 else .048 if i<6 else .087)
            z=HEIGHT[i]*.45 if i<6 else .0123
            points=np.array([[rad*math.cos(a),rad*math.sin(a),z] for a in (0.,2*pi/3,4*pi/3)])
            levers=points-center
            wrench=np.zeros((6,9))
            for j,arm in enumerate(levers):
                wrench[:3,3*j:3*j+3]=np.eye(3)
                wrench[3:,3*j:3*j+3]=np.cross(arm,np.eye(3)).T
            normals=points.copy();normals[:,2]=0;normals/=np.linalg.norm(normals,axis=1,keepdims=True)
            self.grip_points.append(points);self.grip_normals.append(normals);self.traction.append(np.linalg.pinv(wrench))
    def apply(self,i,pos,f):
        if f@f>100.**2:raise ValueError('external force exceeds 100 N')
        self.sim.apply_force_at_pos(self.sid,self.ids[i],carb.Float3(*f),carb.Float3(*pos),'Force')
        self.loads.append([i,pos.tolist(),f.tolist()])
    def force(self,i,f,local):
        pos=self.p[i,:3]+self.axes[i]@local
        if f@f>22.**2:raise ValueError('grip force outside envelope')
        self.apply(i,pos,f)
    def pre(self,cmd):
        self.loads=[]
        self.handles.step(self,cmd['drives'])
        for i,strikes in self.machine.pump.strikes.items():
            for pt,force in strikes:self.apply(i,pt,force)
        spin=cmd.get('spin',False) or self.machine.flow>0
        self.free_probe_torque=0.
        if spin:
            tau=self.machine.pump.torque
            if cmd.get('spin',False):
                manual=float(np.clip((4.0-self.w[ARM_I,2])*.0018,-.009,.009))
                tau+=manual
                if not cmd['grips']:self.free_probe_torque=manual
            off=np.array([.11,0.,0.])
            for sign in (-1,1):
                dx=self.R[ARM_I].apply(off*sign);point=ARM+dx;force=np.cross([0.,0.,tau],dx)/(.11**2*2)
                self.sim.apply_force_at_pos(self.sid,self.ids[ARM_I],carb.Float3(*force),carb.Float3(*point),'Force')
                self.loads.append([ARM_I,point.tolist(),force.tolist()])
        for i in range(2):
            weight=(self.water[i]+self.film[i])*.00981
            if weight>1.e-6:self.force(i,np.array([0.,0.,-weight]),self.liquid.center[i])
            if i in self.liquid.impacts:
                point,force=self.liquid.impacts[i]
                self.force(i,force,point)
        for i,dest,angle in cmd['grips']:
            r=self.R[i];axes=self.axes[i]
            mass=MASS[i]
            target=Rotation.from_rotvec([math.radians(angle),0,0])
            err=np.asarray(dest)-self.p[i,:3]
            acc=limit(21*(limit(9*err,.50)-self.v[i]),3.5)
            f=mass*(acc+[0,0,9.81*(1.-cmd.get('weight_on_rack',0.))])
            if i<2:f[2]+=(self.water[i]+self.film[i])*.00981
            rotvec=(target*r.inv()).as_rotvec()
            torque=self.inertia[i]@(axes.T@(150*rotvec-22*self.w[i]))
            if i<2:
                weight=(self.water[i]+self.film[i])*.00981
                arm=self.liquid.center[i]-self.dry_centres[i]
                gravity_torque=np.cross(arm,-weight*axes[2])
                torque-=gravity_torque
            tau=limit(torque,.12)
            tractions=(self.traction[i]@np.concatenate((axes.T@f,tau))).reshape(3,3)
            # Three compliant finger loads meet the dry/wet Coulomb bound.
            normal=self.grip_normals[i]
            radial=(tractions*normal).sum(1)
            friction=.44 if i>1 or self.film[i]<.02 else .29
            preload=max(1.,float(np.max(radial+np.linalg.norm(tractions-radial[:,None]*normal,axis=1)/friction)))
            preload=min(preload,9.)
            fingers=tractions-preload*normal
            fn=np.maximum(0.,-np.einsum('ij,ij->i',fingers,normal))
            tangents=fingers+fn[:,None]*normal
            scales=np.minimum(1.,friction*fn/np.maximum(1.e-12,np.linalg.norm(tangents,axis=1)))
            world_forces=(tangents*scales[:,None]-fn[:,None]*normal)@axes.T
            points=self.grip_points[i]@axes.T+self.p[i,:3]
            for pt,force in zip(points,world_forces):
                if force@force>22.**2:raise ValueError('grip force outside envelope')
                self.apply(i,pt,force)
    def post(self):
        previous_pose,previous_v,previous_w=self.p,self.v,self.w
        p=poses(self.eng);r=Rotation.from_quat(p[:,3:])
        self.v=(p[:,:3]-self.p[:,:3])/H;self.w=(r*self.R.inv()).as_rotvec()/H
        if self.loads:
            ids,points,forces=zip(*self.loads)
            idx=np.asarray(ids)
            # Fetched linear velocities in this record are finite differences of
            # actor origins. Resolve work at the actual world application point.
            velocity=self.v[idx]+np.cross(self.w[idx],np.asarray(points)-self.p[idx,:3])
            self.work+=float(np.einsum('ij,ij->',np.asarray(forces),velocity))*H
        self.R,self.p=r,p;self.axes=r.as_matrix();self.n+=1
        self.angles=np.rad2deg([2*math.atan2(p[8,4],p[8,6]),2*math.atan2(p[9,4],p[9,6]),2*math.atan2(p[10,3],p[10,6])])
        self.contacts_now,groups=self.contacts.read()
        self.native_groups=groups
        from .contacts import contact_fields
        sums,self.support,glass,arm,seal=contact_fields(self.contacts_now,groups,self.actor_indices)
        self.J[:]=sums
        native_breaks=self.contacts.read_breaks()
        bond=self.rim.update(self,previous_pose,previous_v,previous_w,native_breaks,glass)
        a=time.monotonic_ns()
        self.machine.update(self,arm,seal)
        b=time.monotonic_ns()
        self.liquid.step(self)
        self.heat.step(self.temp)
        self.post_sample=[b-a,time.monotonic_ns()-b,*self.machine.pump.cost]
        for event in self.rim.events:
            i=event['glass']
            self.lip_C[i]=self.heat.C[i,self.heat.nodes(i,np.array([[0.,-.034,.102]]))[0]]
        self.lip_C+=np.where(self.broken,(ROOM-self.lip_C)*(-math.expm1(-H/310.)),0.)
        return dict(n=self.n,pose=p,loads=self.loads,contacts=self.contacts_now,J=self.J.copy(),work_J=self.work,
                    rim_gap_m_angle_rad=bond,joint_breaks=native_breaks,fracture_events=self.rim.events,
                    separated_rims=self.rim.separated.copy(),
                    film_regions_ml=self.liquid.coating.copy(),rim_beads_ml=self.liquid.edge_ml.copy(),
                    rim_beads_C=self.liquid.edge_C.copy(),rim_dissolved_g=self.liquid.edge_soil.copy(),
                    residue_regions_g=self.liquid.residue.copy(),fluid_events=self.liquid.events,dissolved_g=self.liquid.dissolved.copy(),soil_to_waste_g=self.liquid.soil_waste,
                    handles=self.handles.trace,pump_head_m=self.machine.pump.head,sump_ml=self.machine.pump.sump,circulated_ml=self.machine.circulated,
                    machine_water_events=self.machine.pump.events,machine_inlet_ml=self.machine.pump.inlet,
                    nozzle_exit_ml=self.machine.pump.outlet_step.copy(),nozzle_total_ml=self.machine.pump.outlet_total.copy(),
                    machine_in_flight_ml=float(self.machine.pump.ml.sum()),return_pan_C=self.machine.pump.pan.degrees.copy(),
                    jet_contact_ml=self.machine.pump.rinsed.copy(),sump_return_ml=self.machine.pump.returned_ml,
                    pump=self.machine.flow,latch=self.machine.latch,seal_normal_impulse_Ns=seal,flow=self.jet,hit=self.hit.copy(),dumped=self.dumped.copy(),soil=self.soil.copy(),
                    water=self.water.copy(),film=self.film.copy(),drained=self.drain,spill=self.spill,T_C=self.temp.copy())
    def fields(self):
        result=dict(zip(BODIES,self.temp))
        result.update(WaterStream0=SUPPLY,WaterStream1=self.liquid.cup_C[0],WaterStream2=self.liquid.cup_C[1])
        for i,k in enumerate(BODIES[:2]):
            result[k+'/Water']=result[k+'/Film']=self.liquid.cup_C[i]
            result[k+'Lip']=self.lip_C[i] if self.broken[i] else self.temp[i]
            for n,degree in enumerate(self.liquid.edge_C[i]):result[k+'/RimWater/Bead'+str(n)]=degree
        for i in range(3):result['WaterStream'+str(i)+'Surface']=result['WaterStream'+str(i)]
        from .wash_pan import PAN_NAMES
        result.update(zip(PAN_NAMES,self.machine.pump.pan.degrees))
        result['MachineJets']=self.machine.pump.temp
        result['WashIndicator']=self.machine.pilot_C
        return result
    def reading(self):
        z=self.axes[:,:,2]
        tilt=np.rad2deg(np.arccos(np.clip(z[:2,2],-1.,1.)))
        return dict(upper_items=len(self.machine.upper),lower_items=len(self.machine.lower),mat_items=sorted(self.machine.mat),
                    arm_clearance_mm=self.machine.clearance,arm_limiting_geometry=self.machine.limiter,arm_sweep_deg=math.degrees(self.machine.sweep),arm_contact=self.machine.arm_contact,latch=self.machine.latch,
                    released_arm_stall=self.machine.stall,arm_probe=self.machine.probe_measurement,
                    glass_in_machine=self.machine.glass_inside,glasses_dirty=int(sum(self.soil>.02)),
                    bowls_unloaded=4-len(self.machine.upper),plates_unloaded=2-len(self.machine.lower),
                    machine_flow_ml_s=self.machine.flow,min_glass_rinse_ml=float(min(self.rinse)),max_glass_soil_g=float(max(self.soil)),min_glass_tilt_deg=float(min(tilt)),
                    door_deg=float(abs(self.angles[1])),cycle_angle_error_deg=float(abs(72-self.angles[2])),fractured_rims=int(self.broken.sum()),separated_rims=int(self.rim.separated.sum()),
                    puddle_ml=self.spill,water_ml=self.water.tolist(),mat_water_ml=float(self.liquid.ml[self.liquid.on_mat].sum()),wash_pilot=self.machine.pilot)
