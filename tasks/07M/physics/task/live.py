"""No simulator stepping here. World SI, actor orientation xyzw."""
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom,UsdPhysics
from .spec import *
from .scene import pt
from .surfaces import water_volume
from .control_heat import ControlHeat

def prepare(stage):
    from pxr import PhysxSchema as X
    for k in V+D:
        prim=stage.GetPrimAtPath(PATHS[k])
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        b=X.PhysxRigidBodyAPI.Apply(prim)
        b.CreateSleepThresholdAttr(0.)
        b.CreateSolverPositionIterationCountAttr(12)
        b.CreateSolverVelocityIterationCountAttr(4)
        b.CreateAngularDampingAttr(.12 if k in V else 2.)
        b.CreateLinearDampingAttr(0.)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI) and str(p.GetPath()).split('/')[2] in V+D+(RACK,'Waterfall','Flex'):
            a=X.PhysxCollisionAPI.Apply(p)
            a.CreateContactOffsetAttr(.0003)
            a.CreateRestOffsetAttr(0.)
    scene=X.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/Gravity'))
    scene.CreateTimeStepsPerSecondAttr(20*SUB)
    scene.CreateEnableGPUDynamicsAttr(False)
    scene.CreateBroadphaseTypeAttr('MBP')

def poses(eng):
    out=[]
    for k in V+D:
        d=eng.get_rigidbody_transformation(PATHS[k])
        if not d.get('ret_val'):raise RuntimeError(PATHS[k])
        p=d['position'];q=d['rotation']
        out.append((p[0],p[1],p[2],q[0],q[1],q[2],q[3]))
    return np.asarray(out)
def overlap(d,R,r):
    """Fraction of flux disk covered by a circular base."""
    if d>=R+r:return 0.
    if d<=abs(R-r):return min(1.,r*r/(R*R))
    a=(d*d+R*R-r*r)/(2*d)
    return (R*R*math.acos(a/R)+r*r*math.acos((d-a)/r)-d*math.sqrt(max(0.,R*R-a*a)))/(pi*R*R)

def bound(v,limit):
    n=math.sqrt(v@v)
    return v if n<=limit else v*(limit/n)

def triple(v):return [v[0],v[1],v[2]]

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as T
        self.paths={};self.cvt=T.intToSdfPath
        self.events=[];self.calls=0
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        self.calls+=1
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

class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        from pxr import PhysicsSchemaTools as T
        import carb
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.float3=carb.Float3
        self.keys=[T.sdfPathToInt(PATHS[k]) for k in V+D]
        self.pose=poses(eng)
        self.rot=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        self.vel=np.zeros((5,3));self.omega=self.vel.copy()
        self.T=np.full((3,3),TEMP)
        self.glass=np.full(2,TEMP)
        self.controls=ControlHeat()
        self.water=np.full(3,ML)
        self.slopes=np.zeros((3,2));self.srate=self.slopes.copy()
        self.seated=np.zeros((3,2),bool)
        self.W=np.zeros(2);self.J=self.W.copy()
        self.live_move=0.;self.anchor=[None,None]
        self.led=['Off','Off'];self.last={}
        self.coverage=self.W.copy()
        self.simulates=0;self.fetches=0;self.n=0;self.work=0.;self.air=0.
        self.loads=[];self.rack_contact=False
        self.volumes=tuple(UsdGeom.Mesh.Get(stage,PATHS[k]+'/Water') for k in V)
        self.ripple=np.zeros((3,2));self.ripple_rate=self.ripple.copy()
        self.emitter=[{m:stage.GetAttributeAtPath(f'/World/Indicator{j}/Source{m}.inputs:intensity')
                       for m in ('Pan','Align','Load')} for j in range(2)]
        self.exitance=[{m:stage.GetAttributeAtPath(f'/World/Finish/{m}{j}/Surface.inputs:emissiveColor')
                        for m in ('Pan','Align','Load')} for j in range(2)]
        self.published_water={}
        self.probes()
    def probes(self):
        self.dials=np.maximum(0,2*np.arctan2(self.pose[3:,5],self.pose[3:,6])/math.radians(102.))
        self.dist=np.linalg.norm(self.pose[:3,None,:2]-ZONES[None,:,:2],axis=-1)
        self.gap=max(abs(self.pose[0,2]-REJECT[2]),abs(self.pose[0,0]-REJECT[0])-.035,abs(self.pose[0,1]-REJECT[1])-.026)
    def values(self):
        return dict(wrong_on_zone=float(self.dist[0,0]<.045 and abs(self.pose[0,2]-.937)<.001),
                    other_offset_mm=self.dist[2,1]*1000,a_dial=self.dials[0],b_dial=self.dials[1],
                    a_offset_mm=self.dist[1,0]*1000,b_offset_mm=self.dist[2,1]*1000,
                    a_W=self.W[0],b_W=self.W[1],a_J=self.J[0],b_J=self.J[1],
                    wrong_rack_gap_mm=self.gap*1000,live_move_mm=self.live_move*1000,min_water_ml=self.water.min())
    def load(self,i,force,local):
        if force@force>80**2:raise RuntimeError('force cap')
        point=self.pose[i,:3]+self.rot[i]@local
        self.sim.apply_force_at_pos(self.sid,self.keys[i],self.float3(*force),self.float3(*point),'Force')
        self.loads.append([i,local,point,force])
    def pre(self,command):
        self.loads=[]
        # Paired tangential finger loads on the two actual 102 degree controls.
        for j,goal in enumerate(command['knobs']):
            if goal is None:continue
            i=j+3
            torque=np.clip(.012*math.radians(102)*(goal-self.dials[j])-.00102*self.omega[i,2],-.004,.004)
            f=self.rot[i,:,1]*(torque/.05)
            self.load(i,f,np.array([.025,0.,0.]))
            self.load(i,-f,np.array([-.025,0.,0.]))
        if command.get('carry') is None:return
        k,dest=command['carry'];i=V.index(k);R=self.rot[i]
        delta=np.asarray(dest)-self.pose[i,:3]
        # Speed envelope continuously brakes as the measured target gap closes.
        d=math.sqrt(delta@delta)
        vmax=min(.305,math.sqrt(1.12*d),7*d)
        acc=bound(16*(bound(delta*8,vmax)-self.vel[i]),.85)
        F=MASS[k]*(acc+[0,0,9.81])
        torque=bound(I[k]*(-850*Rotation.from_matrix(R).as_rotvec()-56*self.omega[i]),.32)
        L,z=DATA[k][-2:]
        grip=np.array([0.,-L+.046,z+.018])
        tau=R.T@torque-np.cross(grip-COM[k],R.T@F)
        # Equivalent of a six-axis hold, resolved into five bounded grip loads.
        if np.linalg.norm(tau)>5.0:raise RuntimeError('wrist moment limit')
        self.load(i,F,grip)
        for axis,arm,f in ((1,.033,np.array([-tau[2],0,tau[0]])/.066),(0,.010,np.array([0,0,-tau[1]])/.020)):
            u=np.zeros(3);u[axis]=arm
            self.load(i,R@f,grip+u);self.load(i,-R@f,grip-u)
    def post(self):
        self.n+=1
        c=self.meter.read()
        last=self.pose;lastR=self.rot;oldv=self.vel
        self.pose=poses(self.eng)
        self.rot=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        self.vel=(self.pose[:,:3]-last[:,:3])/H
        self.omega=Rotation.from_matrix(self.rot@lastR.transpose(0,2,1)).as_rotvec()/H
        wrench={}
        for load in self.loads:
            i,local,point,f=load
            com=last[i,:3]+(lastR[i]@COM[V[i]] if i<3 else 0)
            wrench.setdefault((V+D)[i],np.zeros(6))
            wren=wrench[(V+D)[i]]
            wren[:3]+=f
            v=point-com
            wren[3:]+=[v[1]*f[2]-v[2]*f[1],v[2]*f[0]-v[0]*f[2],v[0]*f[1]-v[1]*f[0]]
            dx=self.pose[i,:3]+self.rot[i]@local-point
            w=f@dx;self.work+=w;load.append(w)
        self.probes()
        self.seated[:]=False;self.rack_contact=False
        impulse=np.zeros(3)
        for e in c:
            for i,k in enumerate(V):
                if PATHS[k] not in e[:2]:continue
                if e[5][2]**2<.7 or e[7]>.00015:continue
                impulse[i]+=abs(e[6][2])
                if any('BlackGlass' in p for p in e[:4]):
                    self.seated[i,:]=(self.dist[i,:]<.18)&(abs(self.pose[i,2]-.937)<.001)
                if i==0 and any(RACK in p for p in e[:4]):self.rack_contact=True
        self.evolve((self.vel[:3]-oldv[:3])/H)
        return dict(step=self.n,pose=self.pose.tolist(),velocity=self.vel.tolist(),rad_s=self.omega.tolist(),
                    forces=self.loads,wrench_com=wrench,reaction={k:-v for k,v in wrench.items()},contacts=c,normal_Ns=impulse.tolist(),seated=self.seated.tolist(),
                    rack=self.rack_contact,values=self.values(),T_C=self.T.tolist(),glass_C=self.glass.tolist(),
                    cover=self.coverage.tolist(),led=list(self.led),ml=self.water.tolist(),slope=self.slopes.tolist(),ripple=self.ripple.tolist(),
                    work_J=self.work,air_J=self.air,controls=self.controls.ledger())
    def evolve(self,acc):
        power=np.zeros(3);self.W[:]=0.
        onglass={}
        for j,u in enumerate(self.dials):
            i=int(self.dist[:,j].argmin())
            k=V[i];d=self.dist[i,j]
            cover=overlap(d,.08,DATA[k][1])
            self.coverage[j]=cover
            seated=self.seated[i,j]
            if seated:onglass[i]=j
            if u<.01:
                self.anchor[j]=None;self.led[j]='Off';continue
            if self.anchor[j] is None:self.anchor[j]=(i,self.pose[i,:3].copy())
            idx,pos=self.anchor[j]
            self.live_move=max(self.live_move,np.linalg.norm(self.pose[idx,:3]-pos))
            if MATERIAL[k]['mu_r']<10 or cover<.1:self.led[j]='Pan'
            elif cover<.88 or not seated:self.led[j]='Align'
            else:
                self.led[j]='Load'
                self.W[j]=(2100.,1780.)[j]*min(1.,u)*.87*cover
                power[i]+=self.W[j]
        self.J+=self.W*H
        self.controls.step(self.led,H)
        for i,k in enumerate(V):
            r,b,h,m,L,z=DATA[k]
            # First antisymmetric gravity wave, Bessel root kR=1.841.
            wave=1.841/r;w2=9.81*wave*math.tanh(wave*depth(k,self.water[i]))
            target=-(self.rot[i].T@(acc[i]+[0,0,9.81]))[:2]/9.81
            self.srate[i]+=H*(w2*(target-self.slopes[i])-.48*math.sqrt(w2)*self.srate[i])
            self.slopes[i]+=H*self.srate[i]
            # Optical short-wave response to the same inertial forcing. The
            # second radial eigenmode is weaker and dissipates more rapidly.
            k2=5.3314/r
            w2b=(9.81*k2+.072/998*k2**3)*math.tanh(k2*depth(k,self.water[i]))
            self.ripple_rate[i]+=H*(w2b*(.18*target-self.ripple[i])-1.2*math.sqrt(w2b)*self.ripple_rate[i])
            self.ripple[i]+=H*self.ripple_rate[i]
            edge=np.linalg.norm(self.slopes[i])*r
            if edge+depth(k,self.water[i])+.008>h:raise RuntimeError('freeboard exhausted')
            t,s,a=self.T[i]
            cp=MATERIAL[k]['cp']
            bw=26*(t-a);wall=8*(t-s);wet=4*(s-a)
            glass=0.
            if i in onglass:
                j=onglass[i];glass=7*(t-self.glass[j]);self.glass[j]+=H*glass/290.
            cool=np.array([.22*(t-TEMP),.53*(s-TEMP),.44*(a-TEMP)])
            self.air+=H*sum(cool)
            q=np.array([power[i]-bw-wall-glass,wall-wet,bw+wet])-cool
            self.T[i]+=H*q/[m*cp*.46,m*cp*.54,self.water[i]*4.18]
        self.air+=H*.9*sum(self.glass-TEMP)
        self.glass-=H*.9*(self.glass-TEMP)/290
    def publish(self):
        # Mesh and LEDs are observations of integrated state, never body poses.
        for j,mode in enumerate(self.led):
            if self.last.get(j)!=mode:
                for symbol,source in self.emitter[j].items():
                    source.Set(2.8 if mode==symbol else 0.)
                    # Effective exit radiance of the opal light guide at its own
                    # measured circuit current; the diffuser and mask stay in place.
                    lit={'Pan':(1.,.22,.07),'Align':(1.,.52,.10),'Load':(.12,.72,.42)}
                    self.exitance[j][symbol].Set(lit[symbol] if mode==symbol else (0.,0.,0.))
                self.last[j]=mode
        for i,k in enumerate(V):
            v,n=water_volume(k,self.slopes[i],self.ripple[i],self.water[i])
            # Keep Hydra's acceleration structures when the actual float32
            # geometry is unchanged. Normals and bounds are compared separately.
            rad=DATA[k][0]+.0004
            extent=np.array([(-rad,-rad,v[:,2].min()),(rad,rad,v[:,2].max())],dtype='f')
            attrs=(self.volumes[i].GetPointsAttr(),self.volumes[i].GetNormalsAttr(),self.volumes[i].GetExtentAttr())
            for slot,(attr,value) in enumerate(zip(attrs,(v,n,extent))):
                value=np.ascontiguousarray(value,dtype='f')
                if (i,slot) not in self.published_water or not np.array_equal(value,self.published_water[i,slot]):
                    attr.Set(pt(value))
                    self.published_water[i,slot]=value
