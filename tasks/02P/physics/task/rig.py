"""Native actor feedback and loads. One control policy, no transformation authoring."""
from spec import *
from scipy.spatial.transform import Rotation
from pxr import PhysicsSchemaTools
import carb
from fluid import Liquid
import time,math
def triple(v):return [v[0],v[1],v[2]]

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as T
        self.paths={};self.cvt=T.intToSdfPath
        self.events=[]
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        start=time.monotonic_ns()
        try:
            for h in headers:
                if not h.num_contact_data:continue
                pair=[self.path(x) for x in (h.actor0,h.actor1,h.collider0,h.collider1)]
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[i]
                    self.events.append([*pair,triple(d.position),triple(d.normal),triple(d.impulse),float(d.separation)])
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-start
    def read(self):
        if self.error:raise self.error
        e,self.events=self.events,[]
        return e

def limit(v,maximum):
    n=np.linalg.norm(v)
    return v if n<=maximum else v*(maximum/n)
class Plant:
    def __init__(self,stage,sid,sim,eng):
        self.sid=sid;self.sim=sim;self.eng=eng;self.contact=Contacts(sim)
        self.body_names={p:k for k,p in PATH.items()}
        self.ids={k:PhysicsSchemaTools.sdfPathToInt(p) for k,p in PATH.items()}
        self.F=Liquid();self.P={};self.Q={};self.A={};self.V={};self.W={};self.n=0
        self.fluid_m={k:0. for k in R};self.work=0.;self.pairs=set()
        # The native mass and inertial tensor include contained water at each fill level.
        import omni.physics.tensors as tensors
        self.tensors=tensors.create_simulation_view('numpy',stage_id=sid)
        self.motion=self.tensors.create_rigid_body_view(list(PATH.values()))
        self.keys=[self.body_names[p] for p in self.motion.prim_paths]
        if set(self.keys)!=set(PATH):raise RuntimeError('Incomplete native rigid body tensor')
        self.com_z=COM.copy()
        self.views={k:self.tensors.create_rigid_body_view(PATH[k]) for k in R}
        self.index=np.array([0],'i')
        from pxr import UsdGeom
        self.fit={}
        for k in ('a','b'):
            rim=UsdGeom.Mesh.Get(stage,PATH[k]+'/BasketSeat')
            points=np.array(rim.GetPointsAttr().Get());inner=np.linalg.norm(points[:,:2],axis=1).min()
            basket=UsdGeom.Mesh.Get(stage,PATH['i'+k]+'/SteamPlate')
            points=np.array(basket.GetPointsAttr().Get());edge=np.linalg.norm(points[:,:2],axis=1).max()
            # Nominal overlap of the punched plate on the visible ledge is 5 mm.
            self.fit[k]=abs(edge-inner-.005)
        self.weigh();self.read()
    def weigh(self):
        for k,b in self.views.items():
            m=self.F.ml[k]*.001
            if abs(m-self.fluid_m[k])<.00005:continue
            dry=MASS[k];r=R[k];d=self.F.height(k)-FLOOR[k]
            water_c=FLOOR[k]+.5*d;center=(dry*COM[k]+m*water_c)/(dry+m)
            ixx=dry*r*r*.38+dry*(COM[k]-center)**2+m*((3*r*r+d*d)/12+(water_c-center)**2)
            izz=r*r*(dry*.52+m*.5)
            b.set_masses(np.array([[dry+m]],'f'),self.index)
            b.set_inertias(np.diag([ixx,ixx,izz]).astype('f').reshape(1,9),self.index)
            com=b.get_coms().copy();com[0,2]=center;b.set_coms(com,self.index)
            self.fluid_m[k]=m;self.com_z[k]=center
    def read(self):
        transforms=np.array(self.motion.get_transforms(),dtype=float)
        velocity=np.array(self.motion.get_velocities(),dtype=float)
        rotations=Rotation.from_quat(transforms[:,3:]).as_matrix()
        lever=rotations[:,:,2]*np.array([self.com_z[k] for k in self.keys])[:,None]
        origin_velocity=velocity[:,:3]-np.cross(velocity[:,3:],lever)
        for i,k in enumerate(self.keys):
            self.P[k],self.Q[k]=transforms[i,:3],transforms[i,3:]
            self.A[k],self.V[k],self.W[k]=rotations[i],origin_velocity[i],velocity[i,3:]
    def load(self,k,f,point):
        if np.linalg.norm(f)>65:raise ValueError('finger force cap')
        self.sim.apply_force_at_pos(self.sid,self.ids[k],carb.Float3(*f),carb.Float3(*point),'Force')
        self.loads.append([k,point.tolist(),f.tolist()])
        self.work+=H*f@(self.V[k]+np.cross(self.W[k],point-self.P[k]))
    def actuate(self,k,target,angle):
        rot=self.A[k];p=self.P[k];w=self.W[k];dry=MASS[k]
        water=self.fluid_m.get(k,0.);m=dry+water;r=R.get(k,R['a' if k.endswith('a') else 'b'])
        z=(COM[k]*dry+water*((self.F.height(k)+FLOOR[k])/2 if k in R else 0))/m
        c=np.array([0.,0.,z]);arm=rot@c
        desired=Rotation.from_rotvec([0,angle,0]).as_matrix()
        delta=target+desired@c-p-arm
        acc=limit(16*(limit(7.5*delta,.55)-self.V[k]-np.cross(w,arm)),5.)
        f=m*(acc+[0,0,9.81])
        err=Rotation.from_matrix(desired@rot.T).as_rotvec()
        angular=limit(225*err-28*w,24)
        inertia=np.array([.38,.38,.52])*dry*r*r+water*r*r*np.array([.54,.54,.5])
        tau=rot@(inertia*(rot.T@angular))
        grip=np.array(GRIP[k]);site=p+rot@grip
        # Wrench from opposed finger forces about two axes of the actual handle.
        moment=rot.T@(tau-np.cross(site-p-arm,f))
        self.load(k,f,site)
        if k=='jug':
            pads=[([0,0,.018],[moment[1]/.036,-moment[0]/.036,0]),
                  ([0,.004,0],[-moment[2]/.008,0,0])]
        else:
            pads=[([.017,0,0],[0,moment[2]/.034,-moment[1]/.034]),
                  ([0,.004,0],[0,0,moment[0]/.008])]
        for offset,pressure in pads:
            u=np.asarray(offset);local=np.asarray(pressure)
            self.load(k,rot@local,site+rot@u);self.load(k,-rot@local,site-rot@u)
    def step(self,cmd):
        begin=time.monotonic_ns();self.loads=[];self.weigh()
        if cmd:self.actuate(*cmd)
        for k,impact in self.F.impact.items():
            if impact:self.load(k,np.array([0.,0.,-impact]),self.P[k]+[0,0,self.F.height(k)])
        applied=time.monotonic_ns()
        self.sim.simulate(H,self.n*H);self.sim.fetch_results();fetched=time.monotonic_ns()
        self.n+=1;self.read();observed=time.monotonic_ns()
        events=self.contact.read()
        self.pairs={tuple(sorted(e[:2])) for e in events}
        self.F.step(self.P,self.A,self.V,self.W)
        bodies=self.body_names
        for e in events:
            first,second=(bodies.get(key) for key in e[:2])
            if not first and not second:continue
            # Pairwise contact conductance scales with compressive load and
            # uses a room-temperature reservoir for the bench or rack.
            temperature=lambda k:self.F.temp[k] if k else 22.
            heat=(temperature(second)-temperature(first))*min(1.8,.15*math.sqrt(math.hypot(*e[6])/H))*H
            for key,energy in ((first,heat),(second,-heat)):
                if key:self.F.temp[key]+=energy/(MASS[key]*(830 if key=='jug' else 500))
        return dict(profile_ns=[applied-begin,fetched-applied,observed-fetched,time.monotonic_ns()-observed],loads=self.loads,contacts=events,pour=self.F.rate,impact=self.F.impact.copy(),outlet_m=self.F.outlet,landing_m=self.F.landing,work_J=self.work)
    def observed(self):
        F=self.F
        vals=dict(water_a_ml=F.ml['a'],water_b_ml=F.ml['b'],jug_ml=F.ml['jug'],pour_ml_s=F.rate,
                  jug_slot_mm=np.linalg.norm(self.P['jug']-RACK)*1000,spill_ml=F.spill,balance_error_ml=F.balance())
        for k in ('a','b'):
            base=self.P[k];axis=self.A[k][:,2]
            for part,height,radius in [('i',SEAT,INSERT[k]),('l',LIP[k],R[k])]:
                obj=part+k;dp=self.P[obj]-base
                angle=np.arccos(np.clip(axis@self.A[obj][:,2],-1.,1.))
                offset=np.linalg.norm(dp-(dp@axis)*axis)
                gap=abs(dp@axis-height)+radius*np.sin(angle)
                # A separate body off the rim has no seating even at equal height.
                vals[('insert_' if part=='i' else 'lid_')+k+'_gap_mm']=1000*max(gap,offset-.001)
                if part=='l':vals['lid_'+k+'_tilt_deg']=np.degrees(np.arccos(np.clip(self.A[obj][2,2],-1.,1.)))
                else:
                    vals['match_error_'+k+'_mm']=1000*(offset+self.fit[k])
                    foot=(self.P[obj]-base)@axis-.66*radius*np.sin(angle)
                    vals['water_gap_'+k+'_mm']=1000*(foot-F.height(k))
        return vals
    def weighed(self):
        return dict(zip(self.keys,self.motion.get_masses().reshape(-1).astype(float)))
    def snapshot(self):
        return {k:[*self.P[k],*self.Q[k],*self.V[k],*self.W[k]] for k in PATH}
