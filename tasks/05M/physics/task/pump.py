"""A filling sump, motor, nozzle orifices and recirculating wash parcels."""
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from .spec import *
from .narrow import refine, alternatives
from .arm_contact import ArmSweep, behind_arm

class SprayContactError(RuntimeError):
    """A parcel failed to resolve against this case's native scene."""

class Pump:
    def __init__(self):
        self.speed=self.flow=self.sump=self.inlet=self.transit=self.torque=0.
        self.temp=ROOM;self.head=0.
        self.pt=np.zeros((2048,3));self.v=self.pt.copy();self.ml=np.zeros(len(self.pt));self.C=np.full(len(self.pt),ROOM)
        self.cursor=0;self.strikes={};self.issued=0
        self.serial=np.zeros(len(self.ml),dtype='u4')
        self.tail=self.pt.copy();self.age=np.zeros(len(self.ml));self.port=np.zeros(len(self.ml),dtype='i')
        self.threaded=np.zeros(len(self.ml),bool);self.rinsed=np.zeros(8);self.returned_ml=0.
        from .wash_pan import ReturnPan
        self.pan=ReturnPan();self.pan_time=np.full(len(self.ml),-1.)
        self.leaving_pan=np.zeros(len(self.ml),bool)
        self.splashed=np.zeros(len(self.ml),bool);self.dishes=np.zeros(len(self.ml),dtype=np.uint16)
        self.events=[];self.query=None
        self.surfaces={}
        self.arm=None
        self.refinements=self.pins=0
        self.port_pending=np.zeros(len(self.ml),bool)
        self.outlet_step=np.zeros(4);self.outlet_total=np.zeros(4);self.passages=[]
        theta=np.arange(NOZZLE_WALL_SECTORS)*2*pi/NOZZLE_WALL_SECTORS
        flat=np.column_stack((np.cos(theta),np.sin(theta),np.zeros(len(theta))))
        radial=[]
        for direction in NOZZLE_DIRS:
            axis=np.cross([0.,0.,1.],direction)
            tilt=Rotation.from_rotvec(axis*(math.acos(direction[2])/np.linalg.norm(axis)))
            radial.append(tilt.apply(flat))
        self.port_side_normals=np.asarray(radial)
        self.break_age=math.sqrt(997.*.0011**3/.072)*math.log(1./.05)/.343
    def receive(self,i,point,velocity,fraction):
        ml=self.ml[i]
        self.events.append(('sump_return',int(self.serial[i]),point.tolist(),float(ml),float(self.C[i]),velocity.tolist(),float(fraction)))
        self.temp=(self.sump*self.temp+ml*self.C[i])/(self.sump+ml)
        self.sump+=ml;self.returned_ml+=ml
        self.ml[i]=0.;self.pan_time[i]=-1.;self.pt[i]=point

    def fly(self,L,i,interval,first_hit=None):
        from .wash_pan import CENTER, HALF_SLOT, LIP, RECEIVER, Y_MIN, Y_MAX, PAN_NAMES
        if interval<=1.e-9:return
        pos=self.pt[i].copy();velocity=self.v[i].copy();remaining=float(interval)
        gravity=np.array([0.,0.,-9.81]);acceleration=gravity;support=None
        radius=math.cbrt(3*self.ml[i]*1.e-6/(4*pi))
        overlaps=0
        contacted=set()
        for bounce in range(24):
            travel=velocity*remaining+.5*acceleration*remaining**2
            length=float(np.linalg.norm(travel))
            if self.leaving_pan[i] and abs(pos[0]-CENTER)+radius<HALF_SLOT and pos[2]<LIP-radius:
                self.leaving_pan[i]=False
            finite=(self.splashed[i] or not self.port_pending[i]) and not self.leaving_pan[i]
            probe_radius=radius if self.splashed[i] or self.age[i]>self.break_age else NOZZLE_RADIUS*math.cos(pi/NOZZLE_WALL_SECTORS)
            arm_hit=None
            if self.arm.nearby(pos[2],pos[2]+travel[2],probe_radius,abs(acceleration[2])*remaining**2/8):
                arm_hit=self.arm.first(pos,velocity,acceleration,remaining,probe_radius if finite else 0.)
            if length<1.e-10 and arm_hit is None:
                if support is not None:
                    owner,collider,point=support
                    reaction=.001*self.ml[i]*(gravity-acceleration)*remaining
                    if owner is not None:self.reactions.setdefault(owner,[]).append((i,point,reaction))
                    self.events.append(('surface_load',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),reaction.tolist(),1.))
                velocity+=acceleration*remaining
                pos+=travel
                break
            direction=travel/max(length,1.e-15)
            if length<1.e-10:
                native={'hit':False}
            elif bounce==0 and first_hit is not None:
                native=first_hit
            elif finite:
                native=self.query.sweep_sphere_closest(probe_radius,pos.tolist(),direction.tolist(),length,True)
            else:
                native=self.query.raycast_closest(pos.tolist(),direction.tolist(),length,True)
            native=behind_arm(self.query,native,pos,direction,length,probe_radius if finite else 0.)
            if finite and native['hit'] and native['distance']<.00025:
                self.refinements+=1
                native=refine(self,L,native,pos,velocity,acceleration,remaining,probe_radius,travel)
            hit=bool(native['hit']);distance=float(native['distance']) if hit else length
            fraction=float(np.clip(distance/length,0.,1.)) if hit else 1.
            elapsed=fraction*remaining
            if hit and 0.<fraction<1.:
                # The sweep returns distance along its chord. Solve the
                # projected trajectory for the elapsed flight at that distance.
                forward=float(velocity@direction)
                speed_at_hit=math.sqrt(max(0.,forward**2+2.*float(acceleration@direction)*distance))
                if speed_at_hit+forward>1.e-12:
                    elapsed=min(remaining,2.*distance/(speed_at_hit+forward))
            if hit and 'elapsed' in native:elapsed=native['elapsed']
            if arm_hit is not None and (not hit or arm_hit['elapsed']<=elapsed):
                native=arm_hit;hit=True
                elapsed=native['elapsed'];distance=native['distance']
            if not 0.<=elapsed<=remaining or not np.isfinite(elapsed):
                raise SprayContactError(f'Invalid flight time {elapsed} of {remaining}')
            collected=False
            if travel[2]<0 and pos[2]>=RECEIVER>=pos[2]+travel[2]:
                height=pos[2]-RECEIVER
                speed_down=math.sqrt(max(0.,velocity[2]**2-2.*acceleration[2]*height))
                if velocity[2]>0. and acceleration[2]<0.:
                    arrives=(velocity[2]+speed_down)/-acceleration[2]
                else:
                    arrives=2.*height/max(1.e-12,speed_down-velocity[2])
                if arrives<=elapsed:
                    section=pos+arrives*velocity+.5*acceleration*arrives**2
                    if abs(section[0]-CENTER)<HALF_SLOT and Y_MIN<=section[1]<=Y_MAX:
                        elapsed=arrives;collected=True
            fraction=elapsed/remaining
            if self.port_pending[i]:
                stop=pos+velocity*elapsed+.5*acceleration*elapsed**2;end_age=remaining-elapsed
                self.passages.append((i,int(self.serial[i]),float(self.ml[i]),pos.copy(),stop,remaining,end_age,acceleration))
            if support is not None:
                owner,collider,point=support
                reaction=.001*self.ml[i]*(gravity-acceleration)*elapsed
                if owner is not None:self.reactions.setdefault(owner,[]).append((i,point,reaction))
                self.events.append(('surface_load',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),reaction.tolist(),1.-(1.-fraction)*remaining/H))
            if collected:
                self.receive(i,section,velocity+acceleration*elapsed,1.-(remaining-elapsed)/H);return
            if not hit:
                pos+=travel;velocity+=acceleration*remaining
                break
            velocity+=acceleration*(fraction*remaining)
            acceleration=gravity;support=None
            remaining*=1.-fraction
            point=np.asarray(native['position'],dtype=float);normal=np.asarray(native['normal'],dtype=float)
            collider=str(native['collision']);name=collider.removeprefix('/World/')
            overlaps=overlaps+1 if distance<.00025 else 0
            if 'elapsed' not in native:
                if finite and distance<.000002:
                    raise SprayContactError(f'Unsupported overlap collider {collider} at {pos}')
                if normal@direction>0:normal=-normal
            owner=L.actor_indices.get(str(native['rigidBody']))
            if 'surface_v' in native:
                surface_velocity=native['surface_v']
            else:
                surface_velocity=np.zeros(3) if owner is None else L.v[owner]+np.cross(L.w[owner],point-L.p[owner,:3])
            if owner==ARM_I:
                self.events.append(('arm_surface',int(self.serial[i]),collider,point.tolist(),
                                    normal.tolist(),surface_velocity.tolist(),native['gap'],1.-remaining/H))
            if native.get('elapsed')==0.:
                self.events.append(('overlap_surface',int(self.serial[i]),collider,point.tolist(),
                                    normal.tolist(),surface_velocity.tolist(),native['gap'],1.-remaining/H,
                                    pos.tolist(),float(probe_radius if finite else 0.),velocity.tolist()))
            relative=velocity-surface_velocity
            speed_n=float(relative@normal)
            tangent=relative-speed_n*normal
            landing=name in PAN_NAMES and normal[2]>.8
            restitution=0. if landing else .09
            change=-(1.+restitution)*min(0.,speed_n)*normal-.38*tangent
            outgoing=velocity+change
            next_center=point+normal*(radius+.00010)
            if owner!=ARM_I and not landing and normal[2]>0 and remaining>1.e-6:
                away=float((outgoing-surface_velocity)@normal)
                normal_g=float(gravity@normal)
                if -1.e-9<=away<-normal_g*remaining:
                    sliding=outgoing-away*normal
                    tangent_g=gravity-normal_g*normal
                    end=next_center+sliding*remaining+.5*tangent_g*remaining**2
                    witness=self.query.raycast_closest(end.tolist(),(-normal).tolist(),radius+.00065,True)
                    if witness['hit'] and str(witness['collision'])==collider and np.asarray(witness['normal'])@normal>.88:
                        outgoing=sliding;acceleration=tangent_g;support=(owner,collider,point)
            impulse=.001*self.ml[i]*(velocity-outgoing)
            velocity=outgoing;self.splashed[i]=True
            if landing:
                self.events.append(('pan_impact',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),impulse.tolist(),1.-remaining/H))
                self.pan_time[i]=remaining;self.pt[i]=point;self.v[i]=velocity
                return
            if owner is not None:
                self.reactions.setdefault(owner,[]).append((i,point,impulse))
                dish=owner if owner<8 else owner-12 if owner in (12,13) else None
                if dish is not None and owner not in contacted:
                    # Chattering support contacts do not create fresh water
                    # or repeatedly equilibrate the same parcel in one step.
                    contacted.add(owner)
                    dish_bit=1<<dish
                    if not int(self.dishes[i]) & dish_bit:
                        self.rinsed[dish]+=self.ml[i];self.dishes[i]|=dish_bit
                    if owner>=12 and L.broken[dish]:
                        liquid_cap=4.18*self.ml[i];lip_cap=L.lip_capacity[dish]
                        heat=.21*(self.C[i]-L.lip_C[dish])*liquid_cap/(1.+.21*liquid_cap/lip_cap)
                        L.lip_C[dish]+=heat/lip_cap;self.C[i]-=heat/liquid_cap
                    else:self.exchange.setdefault(dish,[]).append((i,point))
            self.events.append(('jet_contact',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),impulse.tolist(),1.-remaining/H))
            pos=next_center
            if remaining<=1.e-10:break
            # Wet contact line between closely spaced solids. Test the
            # post-impact Weber number and available surface tension before
            # a no-slip constraint. Keep the parcel live at this contact,
            # integrate the remaining support impulse and re-query next step.
            if owner==ARM_I and finite and bounce>=2:
                # A wet drop can follow a moving surface only if capillarity
                # can carry both the slip and the centripetal load. Account
                # for the change of world momentum over the rest of the step.
                mass=.001*self.ml[i]
                lever=native['lever']+radius*normal
                slip=velocity-self.arm.linear-self.arm.W@lever
                weber=997.*2*radius*float(slip@slip)/.072
                load=gravity-self.arm.W@(self.arm.W@lever)
                unsupported=load-min(0.,float(load@normal))*normal
                if weber<=2. and mass*math.hypot(*unsupported)<=2*pi*radius*.072:
                    final_lever=Rotation.from_rotvec(remaining*self.arm.w).apply(lever)
                    final_v=self.arm.linear+self.arm.W@final_lever
                    reaction=mass*(velocity+remaining*gravity-final_v)
                    self.reactions.setdefault(owner,[]).append((i,point,reaction))
                    self.events.append(('wet_pin',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),
                                        reaction.tolist(),remaining,weber,normal.tolist()))
                    self.pins+=1
                    pos=self.arm.origin+final_lever;velocity=final_v
                    break
            elif owner!=ARM_I and overlaps>=3 and finite:
                mass=.001*self.ml[i]
                slip=velocity-surface_velocity
                weber=997.*2*radius*float(slip@slip)/.072
                unsupported=gravity-min(0.,float(gravity@normal))*normal
                if weber<=2. and mass*np.linalg.norm(unsupported)<=2*pi*radius*.072:
                    self.pins+=1
                    reaction=mass*(slip+remaining*gravity)
                    if owner is not None:self.reactions.setdefault(owner,[]).append((i,point,reaction))
                    self.events.append(('wet_pin',int(self.serial[i]),collider,point.tolist(),float(self.ml[i]),
                                        reaction.tolist(),remaining,weber,normal.tolist()))
                    pos=point+radius*normal
                    velocity=surface_velocity
                    break
        else:
            raise SprayContactError(f'Unresolved spray contacts for parcel {self.serial[i]} at {pos} on {collider}, '
                                    f'normal {normal}, velocity {velocity}, last sweep {distance} m, {remaining} s remaining')
        self.pt[i]=pos;self.v[i]=velocity
        if pos[2]<RECEIVER-.004 and self.ml[i]>0:
            raise SprayContactError(f'Machine parcel {self.serial[i]} below its pickup without collection at {pos}')

    def prepare(self, L):
        """Build the signed hull set before reset, never before an unfinished fetch."""
        from . import _wash
        self.arm = ArmSweep(L)
        self.fast_arm = _wash.Arm(self.arm)
        from pxr import Usd, UsdPhysics, UsdGeom
        from .narrow import build
        import omni.physx
        self.query=omni.physx.get_physx_scene_query_interface()
        self.sections=_wash.Sections()
        self.initial_contacts=0
        for root in ('washer','LowerTines',*BODIES[2:]):
            base='/World/'+root
            owner=L.actor_indices.get(base)
            for prim in Usd.PrimRange(L.stage.GetPrimAtPath(base)):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
                if prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.MeshCollisionAPI):continue
                path=str(prim.GetPath())
                sample=build(L,path,owner)
                if not any(hasattr(sample,k) for k in ('analytic','convex','box')):continue
                self.surfaces[path,owner]=sample
                self.sections.add(path,-1 if owner is None else owner,sample)

        # Freeze the authored collision sections before the first control.
        # For a moving door only its rigid-local surface is cached. The same
        # current pose, velocity, sweep and narrow.refine branches stay live.
        from .wash_pan import PAN_NAMES,THROAT_NAMES
        for root in ('washer','washerDoor','WashSideLight','Strike','WashSump',*PAN_NAMES,*THROAT_NAMES):
            base='/World/'+root
            owner=L.actor_indices.get(base)
            parent=L.stage.GetPrimAtPath(base)
            if not parent:continue
            for prim in Usd.PrimRange(parent):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
                path=str(prim.GetPath())
                if (path,owner) not in self.surfaces:
                    self.surfaces[path,owner]=build(L,path,owner)
        self.loaded_surfaces=len(self.surfaces)
        self.late_surfaces=[]

    def advance_flight(self,L,active,dt):
        from . import _wash
        if self.arm is None:
            self.prepare(L)
        self.arm.fetch(L)
        _wash.advance(self.fast_arm,self,L,active,dt,refine,behind_arm,alternatives)

    def read_outlets(self,L):
        if not self.passages:return
        items,serial,volumes,start,stop,age0,age1,accel=zip(*self.passages)
        accel=np.asarray(accel)
        serial=np.asarray(serial);volumes=np.asarray(volumes)
        items=np.asarray(items);port=self.port[items]
        start=np.asarray(start);stop=np.asarray(stop)
        age0=np.asarray(age0);age1=np.asarray(age1)
        span=age0-age1
        def section(f):
            age=age0-f*span
            point=start+f[:,None]*(stop-start)
            point-=.5*accel*(span**2*f*(1.-f))[:,None]
            rigid=Rotation.from_rotvec(-age[:,None]*L.w[ARM_I])*L.R[ARM_I]
            center=L.p[ARM_I,:3]-age[:,None]*L.v[ARM_I]
            local=rigid.inv().apply(point-center)-NOZZLE_LIPS[port]
            distance=np.einsum('ij,ij->i',local,NOZZLE_DIRS[port])
            return distance,local,point
        lo=np.zeros(len(items));hi=np.ones(len(items))
        da=section(lo)[0];db=section(hi)[0]
        crossed=(da<=0)&(db>0)
        if not np.any(crossed):return
        items,serial,volumes,port,start,stop,age0,age1,span,lo,hi,da,db,accel=(a[crossed] for a in
            (items,serial,volumes,port,start,stop,age0,age1,span,lo,hi,da,db,accel))
        # Interpolate the actual finite flight against the outlet plane on the
        # moving native arm. Keep a bracket around each outward crossing.
        for _ in range(12):
            f=lo+(hi-lo)*(-da)/(db-da)
            d,local,point=section(f)
            if np.max(abs(d))<1.e-8:break
            below=d<=0
            lo=np.where(below,f,lo);da=np.where(below,d,da)
            hi=np.where(below,hi,f);db=np.where(below,db,d)
        if np.max(abs(d))>1.e-7:raise ArithmeticError('Outlet crossing did not converge')
        sides=np.einsum('nsi,ni->ns',self.port_side_normals[port],local)
        inside=sides.max(axis=1)<=NOZZLE_MOUTH_RADIUS*math.cos(pi/NOZZLE_WALL_SECTORS)
        when=1.-(age0-f*span)/H
        for j in np.flatnonzero(inside):
            i,k=items[j],port[j]
            if not self.port_pending[i]:continue
            self.port_pending[i]=False
            ml=volumes[j]
            self.outlet_step[k]+=ml;self.outlet_total[k]+=ml
            self.events.append(('nozzle_exit',int(serial[j]),int(k),point[j].tolist(),float(ml),float(when[j])))

    def advance(self,L,enabled):
        self.cost=[0]*3
        self.events=[];self.passages=[];self.outlet_step[:]=0.
        # Pressure-switch fill. The empty sump primes before the impeller draws.
        incoming=min(71.*H,max(0.,112.-self.sump-self.ml.sum())) if enabled else 0.
        if incoming:
            self.temp=(self.temp*self.sump+SUPPLY*incoming)/(self.sump+incoming)
            self.sump+=incoming;self.inlet+=incoming
        drive=1. if enabled and self.sump>14 else 0.
        self.speed+=(drive-self.speed)*(-math.expm1(-H/.10))
        # Shut-off head varies with impeller speed squared. The four nozzle
        # orifices discharge into the cabinet at atmospheric pressure.
        self.head=.70*self.speed**2*min(1.,self.sump/22.)
        speed=.81*math.sqrt(2*9.81*self.head)
        self.flow=min(self.sump/H,4*NOZZLE_AREA*speed*1.e6)
        issue=self.flow*H
        self.torque=0.
        fresh=[]
        if issue>1.e-6:
            self.sump-=issue
            for age in (H,.5*H):
                R=Rotation.from_rotvec(-age*L.w[ARM_I])*L.R[ARM_I]
                offsets=R.apply(NOZZLE_FEEDS)
                idx=(self.cursor+np.arange(4))%len(self.ml)
                if np.any(self.ml[idx]>0):raise RuntimeError('wash nozzle parcel buffer full')
                self.cursor=(self.cursor+4)%len(self.ml)
                self.port_pending[idx]=True
                self.serial[idx]=self.issued+np.arange(1,5);self.issued+=4
                self.ml[idx]=issue/8;self.C[idx]=self.temp;self.age[idx]=0.;self.port[idx]=np.arange(4)
                self.splashed[idx]=False;self.leaving_pan[idx]=False;self.dishes[idx]=0;self.pan_time[idx]=-1.
                self.pt[idx]=L.p[ARM_I,:3]-age*L.v[ARM_I]+offsets
                self.v[idx]=R.apply(NOZZLE_DIRS)*speed+L.v[ARM_I]+np.cross(L.w[ARM_I],offsets)
                for i in idx:
                    self.events.append(('machine_emit',int(self.serial[i]),int(self.port[i]),self.pt[i].tolist(),self.v[i].tolist(),float(self.ml[i]),float(self.C[i]),1.-age/H))
                fresh.append((idx,age))
            self.torque=-np.cross(NOZZLE_LIPS,NOZZLE_DIRS)[:,2].sum()*speed*self.flow*.001/4
        self.strikes={}
        active=np.flatnonzero(self.ml>0)
        if not len(active):return
        dt=np.full(len(active),H)
        for idx,age in fresh:dt[np.searchsorted(active,idx)]=age
        if self.query is None:
            import omni.physx
            self.query=omni.physx.get_physx_scene_query_interface()
        self.reactions={};self.exchange={};self.age[active]+=dt
        a=time.monotonic_ns()
        self.advance_flight(L,active,dt)
        b=time.monotonic_ns()
        for owner,samples in self.exchange.items():
            indices,points=zip(*samples);ids=np.asarray(indices)
            local=(np.asarray(points)-L.p[owner,:3])@L.axes[owner]
            # Repeated collisions by the same parcel exchange in temporal order.
            if len(np.unique(ids))==len(ids):
                self.C[ids]=L.heat.spray(owner,local,self.ml[ids],self.C[ids])
            else:
                from . import _wash
                nodes=L.heat.nodes(owner,local)
                _wash.ordered_transfer(ids,nodes,self.ml,self.C,L.heat.C[owner],L.heat.capacity[owner])
                L.heat.active[owner]=True
        for owner,samples in self.reactions.items():
            # Keep every force point so that opposing moments cannot cancel at
            # a synthetic centre of pressure. The next native step consumes it.
            self.strikes[owner]=[(pt,j/H) for _,pt,j in samples]
        c=time.monotonic_ns()
        self.pan.advance(L,self,H)
        self.read_outlets(L)
        self.cost=[b-a,c-b,time.monotonic_ns()-c]
        self.threaded[:]=False
        jet=active[(self.ml[active]>0)&~self.splashed[active]&(self.age[active]<=self.break_age)]
        self.threaded[jet]=True
        self.tail[jet]=self.pt[jet]-self.v[jet]*(.5*H)
        self.tail[jet,2]-=.5*9.81*(.5*H)**2
        for port in range(4):
            elems=jet[self.port[jet]==port]
            if not len(elems):continue
            elems=elems[np.argsort(self.serial[elems])]
            adjacent=np.diff(self.serial[elems])==4
            self.tail[elems[:-1][adjacent]]=self.pt[elems[1:][adjacent]]
            if self.age[elems[-1]]<=.5*H:
                self.tail[elems[-1]]=L.p[ARM_I,:3]+L.axes[ARM_I]@NOZZLE_LIPS[port]
        if (not np.isfinite(self.ml).all() or not np.isfinite(self.sump) or self.sump < -1.e-10
                or np.any(self.ml<0) or not np.isfinite(self.pt[active]).all()
                or not np.isfinite(self.v[active]).all() or not np.isfinite(self.C[active]).all()
                or abs(self.inlet-self.sump-self.ml.sum())>1e-5):
            raise ArithmeticError('Machine hydraulic balance or nonfinite spray state')
