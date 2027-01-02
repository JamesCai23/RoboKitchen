"""Native body reads, bounded external grasp wrench, measured contact graph."""
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import PhysicsSchemaTools
import carb
from .spec import *
from .fluids import Fluids

def xyz(value):
    return [value[0],value[1],value[2]]

class Contacts:
    def __init__(self,sim):
        self.paths={};self.events=[];self.error=None;self.cost_ns=0
        self.sub=sim.subscribe_contact_report_events(self.receive)
    def receive(self,headers,data):
        t=time.monotonic_ns()
        try:
            for h in headers:
                if not h.num_contact_data:continue
                paths=[]
                for idx in (h.actor0,h.actor1,h.collider0,h.collider1):
                    if idx not in self.paths:self.paths[idx]=str(PhysicsSchemaTools.intToSdfPath(idx)) if idx else ''
                    paths.append(self.paths[idx])
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[i]
                    self.events.append([*paths,xyz(d.position),xyz(d.normal),xyz(d.impulse),float(d.separation)])
        except Exception as e:self.error=e
        finally:self.cost_ns+=time.monotonic_ns()-t
    def take(self):
        if self.error:raise self.error
        e,self.events=self.events,[];return e

def limited(v,maxnorm):
    return v*min(1.,maxnorm/max(1e-10,np.linalg.norm(v)))

class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        self.sid,self.sim,self.eng,self.meter=sid,sim,eng,meter
        self.ids={k:PhysicsSchemaTools.sdfPathToInt(p) for k,p in PATHS.items()}
        self.paths={v:k for k,v in PATHS.items()}
        import omni.physics.tensors as tensors
        self.sim_view=tensors.create_simulation_view('numpy',sid)
        self.body_view=self.sim_view.create_rigid_body_view(list(PATHS.values()))
        body_paths=list(self.body_view.prim_paths)
        if set(body_paths)!=set(PATHS.values()):raise RuntimeError('incomplete native body view '+str(body_paths))
        self.order=np.array([body_paths.index(p) for p in PATHS.values()],dtype=np.intp)
        self.body_index=dict(zip(PATHS,self.order))
        self.base_mass=np.array(self.body_view.get_masses(),copy=True)
        self.base_inertia=np.array(self.body_view.get_inertias(),copy=True)
        self.native_mass=self.base_mass.copy()
        self.centroids=np.asarray(self.body_view.get_coms())[:,:3].copy()
        self.p={};self.q={};self.R={};self.v={};self.w={}
        self.n=0;self.read()
        for k,path in PATHS.items():
            data=eng.get_rigidbody_transformation(path)
            if not data['ret_val'] or math.dist(xyz(data['position']),self.p[k])>1.e-5:
                raise RuntimeError('native view origin mismatch '+path)
        self.f=Fluids(stage);self.f.update_head(self)
        self.forces=[];self.work=0.;self.pairs=set();self.cracked=set()
        self.seats=[0.,0.];self.seals=[False,False];self.rebound=0.;self.min_closed=None
        self.contact_roles={};self.rail_load=[0.,0.];self.seal_load=[0.,0.]
    def read(self):
        arr=np.asarray(self.body_view.get_transforms())[self.order].astype(float)
        mats=Rotation.from_quat(arr[:,3:]).as_matrix()
        if self.p:
            velocities=(arr[:,:3]-self.last_positions)/STEP
            spin=Rotation.from_matrix(mats@self.last_mats.transpose(0,2,1)).as_rotvec()/STEP
        else:
            velocities=np.zeros((len(arr),3));spin=velocities.copy()
        self.last_state=arr;self.last_positions=arr[:,:3];self.last_mats=mats
        self.p=dict(zip(PATHS,arr[:,:3]));self.q=dict(zip(PATHS,arr[:,3:]));self.R=dict(zip(PATHS,mats))
        self.v=dict(zip(PATHS,velocities));self.w=dict(zip(PATHS,spin))
    def update_masses(self):
        # Native actors include their carried material. Removing a parcel reduces
        # the emitter mass while catching or absorbing it loads the receiving body.
        f=self.f
        delta={'Leaker':.00103*(f.stock+f.neck-790.),'Shelf':.00103*(f.milk-7.4)+.001*f.water,
               'Catch':.00103*f.pan,'Cloth':.00103*f.abs_milk+.001*f.abs_water}
        delta.update({k:.00103*ml for k,(ml,_) in f.soil.items()})
        indices=[]
        for k,dm in delta.items():
            i=self.body_index[k];actual=self.base_mass[i,0]+dm
            if abs(actual-self.native_mass[i,0])>.000015:
                self.native_mass[i,0]=actual;indices.append(i)
        if indices:
            ix=np.array(indices,dtype=np.uint32)
            self.body_view.set_masses(self.native_mass,ix)
            self.body_view.set_inertias(self.base_inertia*(self.native_mass/self.base_mass),ix)

    def angle(self,k):
        r=self.R[k];return math.degrees(math.atan2(r[1,0],r[0,0]))
    def force(self,k,f,at,source='grip',cap=95.):
        if np.linalg.norm(f)>cap+1.e-8:raise RuntimeError('wrench over cap '+k)
        self.sim.apply_force_at_pos(self.sid,self.ids[k],carb.Float3(*f),carb.Float3(*at),'Force')
        self.forces.append([k,at.tolist(),f.tolist(),(self.R[k].T@(at-self.p[k])).tolist(),source,cap])
    def pre(self,cmd):
        self.forces=[]
        for body,at,f,label in self.f.transfers:
            self.force(body,f,at,label,1.5)
        k=cmd.get('body')
        if k:
            p=self.p[k];v=self.v[k];r=self.R[k];delta=np.array(cmd['goal'])-p
            index=self.body_index[k];m=float(self.native_mass[index,0])
            intrinsic=self.base_inertia[index].reshape(3,3).astype(float)*(m/self.base_mass[index,0])
            com=self.centroids[index].astype(float)
            if k=='Holder':
                for i,e in enumerate(EGGS):
                    arm=r.T@(self.p[e]-p)
                    if np.linalg.norm(arm-[*CUPS[i],.039])>.032:continue
                    dm=MASS[e];offset=arm-com
                    intrinsic+=m*dm/(m+dm)*(np.dot(offset,offset)*np.eye(3)-np.outer(offset,offset))
                    com=(m*com+dm*arm)/(m+dm);m+=dm
            speed=.32 if k=='Holder' else .55
            acc=limited(24*(limited(delta*8,speed)-v),2.0 if k=='Holder' else 4.8)
            F=m*(acc+[0,0,9.81])
            if cmd.get('press'):
                F[2]-=3.
                # Both edge grips overcome measured sliding resistance while
                # the cloth stays in contact with the real supported pane.
                length=np.linalg.norm(delta[:2])
                friction=min(2.8,.47*self.f.surface.press_N)
                F[:2]+=friction*delta[:2]/max(.022,length)
            hx,hy,zgrip={'Holder':(.093,.061,.025),'Shelf':(.272,.238,0.),
                         'Cloth':(.097,.131,.008)}.get(k,(.0365,.0365,-.012))
            center=p+r[:,2]*zgrip
            # Backward-Euler angular spring, using the measured inertia and
            # support points. Both force couples act on the physical perimeter.
            kp,kd=320.,32.
            rotation=r.T@Rotation.from_matrix(r).as_rotvec()
            alpha=(-kp*rotation-(kd+kp*STEP)*(r.T@self.w[k]))/(1+kd*STEP+kp*STEP**2)
            torque=r@(intrinsic@alpha)-np.cross(center-(p+r@com),F)
            torque=limited(torque,1.8);t=r.T@torque
            grip=min(35.,2.+np.linalg.norm(F)/1.3)
            self.force(k,F*.5-grip*r[:,0],center+r[:,0]*hx)
            self.force(k,F*.5+grip*r[:,0],center-r[:,0]*hx)
            for axis,half,load in [(0,hx,np.array([0,t[2],-t[1]])/(2*hx)),(1,hy,np.array([0,0,t[0]])/(2*hy))]:
                self.force(k,r@load,center+r[:,axis]*half);self.force(k,-r@load,center-r[:,axis]*half)
        if 'cart_y' in cmd:
            err=cmd['cart_y']-self.p['Catch'][1]
            speed=float(np.clip(4*err,-.26,.26));velocity=self.v['Catch'][1]
            force=float(np.clip((MASS['Catch']+MASS['Leaker'])*9*(speed-velocity)+12*speed,-8.,8.))
            self.force('Catch',np.array([0,force,0]),self.p['Catch'],'pan_slide',8.)
        for k,target,arm,stiff,damp,cap in [('Chiller',cmd.get('door'),.53,8.,4.,5.),('WaterValve',cmd.get('valve'),.020,.013,.0013,.007)]:
            a=math.radians(self.angle(k))
            # Permanent seal magnet only operates near the stationary strike.
            magnet=-3.6*math.exp(-max(0,abs(a))/.012) if k=='Chiller' else 0.
            vec=-arm*self.R[k][:,0];at=self.p[k]+vec
            tangent=np.cross([0,0,1],vec)/arm**2
            if abs(magnet)>1.e-7:self.force(k,magnet*tangent,at,'seal_magnet',3.6/arm)
            if target is not None:
                torque=np.clip(stiff*(math.radians(target)-a)-damp*self.w[k][2],-cap,cap)
                self.force(k,torque*tangent,at,'handle' if k=='Chiller' else 'tap_grip',cap/arm)
    def roles(self,a,b,c,d):
        # Collider roles stay constant for the lifetime of this native scene.
        key=(c,d)
        if key in self.contact_roles:return self.contact_roles[key]
        a=self.paths.get(a,a);b=self.paths.get(b,b)
        def region(body,collider):
            if body in self.f.capacity:return body
            return next((k for k in self.f.static_mass if collider.startswith('/World/'+k+'/')),None)
        ma,mb=region(a,c),region(b,d)
        pair=tuple(sorted((ma,mb))) if ma and mb and ma!=mb else None
        paths=(c,d);actors=(a,b)
        rail=next((j for j,side in enumerate(('Left','Right')) if 'Shelf' in actors
                   and any('/Rail'+side+'/Seat' in path for path in paths)),None)
        seal=next((j for j,side in enumerate(('Latch','Hinge')) if any('Seal'+side in path for path in paths)
                   and any('Strike'+side in path for path in paths)),None)
        support=None
        for k in actors:
            if k not in ('Leaker','Intact','Holder'):continue
            if any('/Catch/Pan' in v for v in paths):support=(k,'catch')
            if any('/Temporary/Pan' in v for v in paths):support=(k,'temp')
        roles=tuple(k for k in actors if k in MASS),pair,rail,seal,support
        self.contact_roles[key]=roles
        return roles

    def post(self):
        self.n+=1;self.read();events=self.meter.take();self.seats=[0.,0.]
        self.rail_load=[0.,0.];self.seal_load=[0.,0.]
        pairs=set();impacts={};self.support=set();cloth_contacts=[]
        for a,b,c,d,point,normal,imp,sep in events:
            active,pair,rail,seal,support=self.roles(a,b,c,d)
            jmag=math.hypot(*imp)
            for k in active:
                if k in EGGS and jmag>.14:self.cracked.add(k)
                impacts[k]=impacts.get(k,0.)+jmag
            normal_load=abs(sum(x*y for x,y in zip(normal,imp)))/STEP
            if normal_load<.0001:continue
            if pair:pairs.add(pair)
            if pair==('Cloth','Shelf'):cloth_contacts.append((point,normal_load))
            if support:self.support.add(support)
            if rail is not None:self.rail_load[rail]+=abs(imp[2])/STEP
            if seal is not None:self.seal_load[seal]+=normal_load
        for j,load in enumerate(self.rail_load):
            if load>.01:
                y=self.p['Shelf'][1]+self.R['Shelf'][1,0]*(-.262,.262)[j]
                self.seats[j]=1000*max(0,min(2.601,y+.241)-max(2.113,y-.241))
        self.seals=[f>.005 for f in self.seal_load]
        self.pairs=pairs;self.f.step(self,pairs,cloth_contacts)
        a=self.angle('Chiller')
        if any(self.seals) and a<2 and self.min_closed is None:self.min_closed=a
        if self.min_closed is not None:self.min_closed=min(a,self.min_closed);self.rebound=max(self.rebound,a-self.min_closed)
        for load in self.forces:
            k,at,f,local=load[:4]
            energy=float(np.dot(f,self.p[k]+self.R[k]@local-at))
            self.work+=energy;load.append(energy)
        return dict(step=self.n,forces=self.forces,contacts=events,impacts=impacts,q=self.f.q,hits=self.f.hits)
    def values(self):
        p=self.p;f=self.f
        ok=lambda a,b:tuple(sorted((a,b))) in self.pairs
        seats={}
        for k in EGGS:
            if not ok('Holder',k):continue
            local=self.R['Holder'].T@(p[k]-p['Holder'])
            gaps=np.linalg.norm(CUPS-local[:2],axis=1);slot=int(gaps.argmin())
            if .020<local[2]<.067 and gaps[slot]<.023 and slot not in seats:seats[slot]=k
        self.cup_occupancy=seats;eggs=len(seats)
        temp=getattr(self,'support',set());margin=catch_margin((self.R['Catch'].T@(p['Leaker']-p['Catch']))[:2],.037)
        gaps=[]
        for x,pad in [(-.597,'StrikeLatch'),(.003,'StrikeHinge')]:
            point=p['Chiller']+self.R['Chiller']@np.array([x,.0435,0])
            gaps.append(max(0.,p[pad][1]-.00075-point[1])*1000)
        return dict(shelf_milk_ml=f.milk,leak_ml_s=f.rate,leaker_tray_margin_mm=margin*1000 if ('Leaker','catch') in temp else min(0.,margin*1000),
                    temporary_eggs=eggs if ('Holder','temp') in temp else 0,temporary_cartons=int(('Intact','temp') in temp),
                    shelf_extension_mm=1000*(SHELF[1]-p['Shelf'][1]),spill_captured_ml=f.pan,rinse_ml=f.rinse,
                    rail_left_mm=self.seats[0],rail_right_mm=self.seats[1],shelf_water_ml=f.water,
                    shelf_cartons=int(ok('Shelf','Intact'))+int(ok('Shelf','Leaker')),shelf_eggs=eggs if ok('Shelf','Holder') else 0,
                    door_deg=abs(self.angle('Chiller')),gasket_gap_mm=max(gaps),rebound_deg=self.rebound,
                    egg_milk_ml=f.eggs,egg_cracks=len(self.cracked),escaped_milk_ml=f.escaped)
