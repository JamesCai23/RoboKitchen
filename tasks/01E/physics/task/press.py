"""Force-controlled folding jig. The only poses here are native readbacks.

Each jog bends a crease between its two adjacent links. The toggle spring
over the binding stores energy as the seam approaches the over-centre point.
After closure it takes the load with all external couples withdrawn.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from spec import BASE, DY, SLOT, SPINE, WALL_STOP, SIDE_STOP, LOOP_STOP, SPINE_STOP, BAND, TAB, INSET

class Press:
    def __init__(self, plant):
        self.p=plant
        self.keys=['front0','back0','left0','right0','front_strap0','back_strap0','base_leaf']
        self.parent=['base','base_leaf','base','base','front1','back1','base']
        self.axis=[0,0,1,1,0,0,0]
        self.sign=np.array([-1,1,1,-1,1,-1,1])
        self.limit=np.radians([WALL_STOP]*2+[SIDE_STOP]*2+[LOOP_STOP]*2+[SPINE_STOP])
        self.pin=np.array([[0,-DY,.003],[0,DY,.003],[-.151,-.009,.003],[.151,-.009,.003],
                           [-.085,-TAB,BAND/2-INSET],[-.085,TAB,BAND/2-INSET],[0,0,SPINE]])
        self.drag=np.array([.024,.024,.012,.012,.010,.010,.046])
        self.kp=np.array([.74,.74,.39,.39,.29,.29,1.28])
        self.cap=np.array([.19,.19,.095,.095,.092,.092,.35])
        self.snap=np.array([.074,.074,.036,.036,.030,.030,.123])
        self.end_zone=np.radians([24,24,24,24,40,40,36])
        self.advance=0.
        self.turn=0.
        self.compressed=0.
        self.squeezed=0.
        self.passive=np.zeros(7)
        self.active=np.zeros(7)
        self.work=0.
        self.sample={}
        self.status='open'

    def angles(self):
        p=self.p
        rel=(Rotation.from_quat([p.q[k] for k in self.parent]).inv()*
             Rotation.from_quat([p.q[k] for k in self.keys])).as_quat()
        a=2*np.arctan2(rel[range(7),self.axis],rel[:,3])*self.sign
        return (a+np.pi)%(2*np.pi)-np.pi

    def before(self,cmd):
        p=self.p
        self.sample={}
        if cmd not in ('fold','stow','released'):return
        if p.bagmass()>5.:raise ValueError('Cannot press a loaded bag')
        q=self.angles()
        self.start=q
        axis=np.asarray([p.axes[k][:,i] for k,i in zip(self.parent,self.axis)])*self.sign[:,None]
        pins=np.array([p.p[k]+p.axes[k]@r for k,r in zip(self.parent,self.pin)])
        # The uphill half of the cam must be crossed by the jig.
        x=np.clip((q-self.limit)/self.end_zone+1.,0.,1.)
        # The final few degrees seat against a preloaded stop. Extend the cam
        # by a quarter period so the crest is outside the allowed joint travel.
        self.passive=-self.snap*np.sin(1.5*np.pi*x)
        self.active=np.zeros(7)
        force=0.
        if cmd=='fold':
            # Both end gussets follow the same inward angle as the broad hems.
            # Limit lead relative to the slowest actual seam under load.
            follow=float(np.min(q[:6]/self.limit[:6]))
            self.advance=min(1.,self.advance+.89*p.dt,max(self.advance,follow+.135))
            self.status='turn handles and tuck gussets'
            closed=np.min(q[:6]/self.limit[:6])>.926 and p.topheight()<39.
            self.compressed=self.compressed+p.dt if closed else 0.
            if self.compressed>=.085:
                p.turn_floor=True
            if p.turn_floor:
                self.status='turn spine'
                self.turn=min(1.,self.turn+.72*p.dt,max(self.turn,q[6]/self.limit[6]+.095))
            # Bounded opposing couples are applied to actual native links.
            target=self.limit*np.r_[np.repeat(self.advance,6),self.turn]
            lead=np.r_[np.repeat(.89 if self.advance<1. else 0.,6),
                       .72 if p.turn_floor and self.turn<1. else 0.]
            self.active=np.clip(self.kp*(target-q)+self.drag*lead*self.limit,
                                -self.cap,self.cap)
            if not p.turn_floor:
                # The two creasing pads press directly on the top selvedges.
                force=.48*float(np.clip((min(q[:2])/self.limit[0]-.77)/.18,0.,1.))
                for side in ('front1','back1'):
                    p.force(side,[0.,0.,-force],p.p[side]+p.axes[side][:,2]*(BAND/2-.002),
                            .48,'creasing finger')
            else:
                # Hold the lower edge against the table as the upper leaf turns.
                p.force('base',[0.,0.,-2.9],p.p['base']+p.axes['base']@[0,-.092,.003],3.,'fold floor edge')
                # Stop pulling on the upper edge as it meets the lower layer.
                # Put the load through its back face and measure the closure.
                factor=float(np.clip((q[-1]-math.radians(150))/math.radians(22),0.,1.))
                if factor:
                    self.status='press parcel'
                    force=1.2*factor
                    for s in (-1.,1.):
                        p.force('base_leaf',[0.,0.,-force],
                                p.p['base_leaf']+p.axes['base_leaf']@[s*.086,.077,-.003],1.2,'creasing finger')
                    if factor>.99 and p.topheight()<44.7:self.squeezed+=p.dt
                    else:self.squeezed=0.
        else:
            self.status='drawer transfer' if cmd=='stow' else 'released'
        moment=self.active+self.passive
        self.couples=[]
        for a,m,k,parent in zip(axis,moment,self.keys,self.parent):
            self.couples.append((p.sid,p.ids[k],p.F3(*(a*m))))
            self.couples.append((p.sid,p.ids[parent],p.F3(*(-a*m))))
        self.apply_couples()
        self.sample=dict(operation=self.status,links=self.keys,reaction_on=self.parent,
                         axis=axis.tolist(),fulcrum_m=pins.tolist(),angle_deg=np.degrees(q).tolist(),
                         jig_Nm=self.active.tolist(),limit_Nm=self.cap.tolist(),spring_Nm=self.passive.tolist(),
                         pad_N_each=force,compressed_s=self.compressed,pressed_s=self.squeezed)

    def apply_couples(self):
        torque=self.p.sim.apply_torque
        for args in self.couples:torque(*args)

    def after(self):
        if not self.sample:return 0.
        dq=(self.angles()-self.start+np.pi)%(2*np.pi)-np.pi
        work=self.active*dq
        self.sample.update(jig_work_J=work.tolist(),spring_work_J=(self.passive*dq).tolist())
        self.work+=float(work.sum())
        self.p.totalwork+=float(work.sum())
        return float(abs(work).sum())

    def transfer(self):
        p=self.p
        axis=p.axes['base']
        # Carry the lower insert on four palm pads. Resolve the mass centre
        # of both leaves, all webbing links and every textile node.
        masses=np.array([p.mass_kg[k] for k in p.fabric_keys])
        centers=np.asarray([p.p[k]+p.axes[k]@p.local_com[k] for k in p.fabric_keys])
        com=masses@centers
        for panel in p.gussets.panels:com+=panel['mass']@panel['xyz']
        com/=p.fabric_mass
        origin=p.p['base']
        center=origin+axis@[0,-.5*DY,-.003]
        slot=np.array(SLOT)+[0,DY*.5,0]
        p.carry_target=[np.array(BASE)+[0,0,.127],slot+[0,0,.131],slot+[0,0,.014]][p.stowleg]
        # Approach with zero terminal velocity. Keep the fingers inside the lip.
        delta=p.carry_target-origin
        wanted=6.*delta
        speed=(.29,.415,.185)[p.stowleg]
        wanted*=min(1.,speed/max(1.e-7,np.linalg.norm(wanted)))
        v=p.v['base']
        p.carry_velocity+=(v-p.carry_velocity)*(1.-math.exp(-p.dt/.019))
        accel=np.clip(15.*(wanted-p.carry_velocity),-2.4,2.4)
        lift=p.fabric_mass*(accel+[0,0,9.81])
        change=lift-p.carry_force
        p.carry_force+=change*min(1.,15.*p.dt/max(1e-8,np.linalg.norm(change)))
        # Counteract the offset of the grasp from the measured centre of mass.
        error=Rotation.from_matrix(axis).as_rotvec()
        torque=np.cross(com-center,p.carry_force)-np.array([.37,.93,.95])*error-np.array([.019,.067,.071])*p.omega['base']
        torque=np.clip(torque,-.070,.070)
        local=axis.T@torque
        for sx in (-1.,1.):
            for sy in (-1.,1.):
                arm=axis@[sx*.106,sy*.039,0.]
                correction=[0.,sx*local[2]/.106,sy*local[0]/.039-sx*local[1]/.106]
                f=.25*(p.carry_force+axis@correction)
                p.force('base',f,center+arm,1.6,'carry fabric floor')
        self.sample.update(leg=p.stowleg,com_m=com.tolist(),target_m=p.carry_target.tolist())
