class Appliances:
 def __init__(self,s):
    import omni.physx,omni.physics.tensors as tensors,carb
    from pxr import UsdUtils,PhysicsSchemaTools
    import numpy as np
    self.sim=omni.physx.get_physx_simulation_interface()
    self.eng=omni.physx.get_physx_interface()
    self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt()
    from pxr import UsdPhysics
    if [str(p.GetPath()) for p in s.Traverse() if p.IsA(UsdPhysics.Scene)]!=['/World/physics']:
        raise RuntimeError('Expected one kitchen PhysicsScene')
    self.scene_id=PhysicsSchemaTools.sdfPathToInt('/World/physics')
    self.eng.set_thread_count(0)
    self.sim.attach_stage(self.sid)
    self.sim.simulate(.00001,0.)
    self.sim.fetch_results()
    self.t=.00001
    self.view=tensors.create_simulation_view("numpy",self.sid)
    self.global_view=self.view.create_rigid_body_view('/World/*')
    initial=self.global_view.get_transforms().copy()
    vel=self.global_view.get_velocities().copy()
    print('PhysX global',initial.shape,vel.shape,flush=True)
    self.paths=['/World/FreshDoor','/World/BasinPaddle']
    self.key=[PhysicsSchemaTools.sdfPathToInt(n) for n in self.paths]
    self.angle=np.zeros(2)
    self.speed=np.zeros(2)
    self.substep=0
    self.hinge_trace=np.empty((12,6))
    self.tensor_steps=self.fetches=0
    self.tensor_tail=False
    self.vec=carb.Float3
    self.load=[]
    self.read()
 def read(self):
    for i,path in enumerate(self.paths):
        r=self.eng.get_rigidbody_transformation(path)
        if not r.get('ret_val'):raise RuntimeError(('PhysX actor unavailable',path))
        q=r['rotation']
        a=math.remainder(2*math.atan2(q[2-i],q[3]),math.tau)
        self.speed[i]=(a-self.angle[i])*240
        self.angle[i]=a
 def step(self,tau):
    self.substep+=1
    if self.substep%2:return
    self.load=[]
    for i in [0,1]:
        if abs(tau[i])<1.e-6:continue
        s,c=math.sin(self.angle[i]),math.cos(self.angle[i])
        a=float(tau[i])/(.09 if i else .30)
        if i:
            x=(.139+s*.09,-1.072,.993+c*.09)
            f=(c*a,0.,-s*a)
        else:
            x=(2.707-s*.30,-3.239+c*.30,.949)
            f=(-c*a,-s*a,0.)
        self.sim.apply_force_at_pos(self.sid,self.key[i],self.vec(*f),self.vec(*x),'Force')
        self.load.append([self.paths[i],x,f])
    # Same attached CPU scene throughout. Each force is followed by
    # exactly one 240 Hz step and a fresh read of both actor poses.
    if self.substep%24 or self.tensor_tail:
        if self.view.step(1/240) is False:
            raise RuntimeError('PhysX tensor step failed')
        self.tensor_steps+=1
    else:
        self.sim.simulate_scene(self.scene_id,1/240,self.t)
        self.sim.fetch_results_scene(self.scene_id)
        self.fetches+=1
    self.t+=1/240
    self.read()
    self.hinge_trace[(self.substep//2-1)%12]=(*tau,*self.angle,*self.speed)
