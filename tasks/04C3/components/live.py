"""Measured PhysX contacts coupled to the selected Batch. No scripted operator."""
from collections import defaultdict
from pathlib import Path
import math,json
import numpy as np
from pxr import UsdGeom as G,UsdPhysics as P
from scipy.spatial.transform import Rotation
from _rk04selected import model as m
from . import visual,scene,values,thermal,cutting,field,materials
from .acoustics import Ears

class Kitchen:
    def __init__(self,host):
        self.host=host
        self.robot_axes=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        self.stage=host.stage
        self.b=m.Batch()
        self.view=None
        self.ears=Ears()
        self.pcm=None
        self.mic=[]
        self.visibility_tick=-1
        self.active=False;self.pending=False;self.n=0
        self.actors={};self.problem=None
        self.combined=False
        self.pair_cache={};self.contact_routes={}
        self.batch=self.tensor=None
        self.unlocked=np.zeros(6,bool)
        self.first=np.zeros(6,bool);self.turned=np.zeros(6,bool)
        self.events=[];self.last_edge=None
        self.chopped=set();self.leaves=set()
        self.watts=0.;self.assist=0.;self.plate_N=np.zeros(6)
        self.pork=np.arange(6,12,dtype=int)
        self.stick_pos=np.zeros(3);self.scrub=m.M.copy()
        self.length=m.D
        self.forces=defaultdict(float);self.onion_done=False
    def setup(self,x):
        from . import points
        points.bind(self)
        self.X=x
        self.view=visual.View(self)
        scene.build(self)
        from .marks import badges
        badges(self)
        self.food=set(range(12))|set(self.flaps)|{m.SH,m.ON}
        self.utensils={m.SP,m.KN,m.SIEVE}|set(self.sticks)
        cfg=json.loads((Path(self.host.room)/'interaction.json').read_text())
        site=cfg['burners'][0]
        if np.linalg.norm(np.asarray(site['center'])[:2]-m.PAN[:2])>.0001:raise RuntimeError('wrong burner')
        self.watts_max=float(site['watts'])*.5
        self.host_ids={}
        if x:
            from pxr import PhysicsSchemaTools
            self.host_ids={j:PhysicsSchemaTools.sdfPathToInt(path) for j,path in enumerate(self.paths)}
    def open_view(self):
        if not hasattr(self.host,'sid'):return
        try:
            import omni.physics.tensors as api
            v=api.create_simulation_view("numpy",stage_id=self.host.sid)
            batch=v.create_rigid_body_view(self.paths)
            paths=batch.prim_paths
            mapping={p:j for j,p in enumerate(paths)}
            if len(paths)!=len(mapping):raise ValueError('duplicate view paths')
            self.order=np.array([mapping[p] for p in self.paths],np.intp)
            self.tensor=v;self.batch=batch
            self.crosschecks=13
        except Exception as exc:
            print('04C3 direct pose API',str(exc),flush=True)
    def sample(self,dt=None):
        if self.batch is not None:
            try:
                if not self.tensor.is_valid:raise RuntimeError('retired tensor view')
                data=np.asarray(self.batch.get_transforms()[self.order],float)
                if self.crosschecks:
                    p,q=self.direct()
                    if not np.array_equal(p,data[:,:3]) or not np.array_equal(q,data[:,3:]):
                        raise RuntimeError('pose reads differ')
                    self.crosschecks-=1
                    if not self.crosschecks:print('04C3 validated rigid view',len(self.paths),flush=True)
            except Exception as exc:
                print('04C3 direct pose fallback',str(exc),flush=True)
                self.batch=self.tensor=None
            else:
                self.ingest(data[:,:3],Rotation.from_quat(data[:,3:]).as_matrix(),dt)
                return
        p,q=self.direct()
        self.ingest(p,Rotation.from_quat(q).as_matrix(),dt)
    def direct(self):
        pos=[];rot=[]
        for path in self.paths:
            q=self.host.eng.get_rigidbody_transformation(path)
            if not q.get('ret_val'):raise RuntimeError('unattached rigid '+path)
            x=q['position'];a=q['rotation']
            pos.append((x[0],x[1],x[2]));rot.append((a[0],a[1],a[2],a[3]))
        return np.asarray(pos),np.asarray(rot)
    def ingest(self,p,r,dt):
        if dt:
            self.vel[:]=(p-self.pos)/dt
            dr=r@self.rot.transpose(0,2,1)
            self.spin[:,0]=dr[:,2,1]-dr[:,1,2]
            self.spin[:,1]=dr[:,0,2]-dr[:,2,0]
            self.spin[:,2]=dr[:,1,0]-dr[:,0,1]
            self.spin*=.5/dt
        b=self.b;self.rot[:]=r;self.pos[:]=p
        b.p[:]=p[:27];b.v[:]=self.vel[:27]
        b.p[6:12]=p[self.pork];b.v[6:12]=self.vel[self.pork]
        # Signed face load orientation from actual material normals, never time.
        b.angle[:]=np.arccos(np.clip(r[:6,2,2],-1.,1.))*np.where(r[:6,1,2]>0,-1.,1.)
        b.w[:]=(self.spin[:6]*r[:6,:,0]).sum(1)
        rel=r[:6].transpose(0,2,1)@r[self.flaps]
        previous=b.gap.copy()
        b.gap[:]=np.maximum(0.,-rel[:,0,2])*m.D*.46
        b.gap[~self.unlocked]=0.
        if dt:b.contact.rate[:]=(b.gap-previous)/dt
        if not np.isfinite(p).all():raise ValueError('physical state')
    def power(self):
        r=self.rot[self.knob]
        angle=math.degrees(math.atan2(r[2,1],r[2,2]))
        return self.watts_max*min(1.,angle/self.limit) if angle>=.045*self.limit else 0.
    def velocity(self,key,x):
        if not isinstance(key,(int,np.integer)):return np.zeros(3)
        a,b,c=self.spin[key]
        p,q,r=x-self.pos[key]
        return self.vel[key]+(b*r-c*q,c*p-a*r,a*q-b*p)
    def load(self,key,force,x):
        # A material contact load, never a robot command.
        if key>=self.knob:raise RuntimeError('force on host link forbidden')
        if not np.isfinite(force).all():raise RuntimeError('invalid contact load')
        import carb
        self.host.sim.apply_force_at_pos(self.host.sid,self.host_ids[int(key)],carb.Float3(*map(float,force)),
                 carb.Float3(*map(float,x)),'Force')
    def pair(self,a,b,force,x):
        # Coincident equal-and-opposite internal forces. Zero net force/torque.
        self.load(a,force,x);self.load(b,-np.asarray(force),x)
        if a in self.utensils or b in self.utensils:self.assist+=float(np.linalg.norm(force))/12
    def classify(self,i,j):
        from pxr import PhysicsSchemaTools
        for key in (i,j):
            if key not in self.actors:
                path=str(PhysicsSchemaTools.intToSdfPath(key))
                prefix=path
                while prefix and prefix not in self.lookup:prefix=prefix.rpartition('/')[0]
                self.actors[key]=(self.lookup.get(prefix,path),path,path.rsplit('/',1)[-1])
                if self.combined:self.host.actor_paths[key]=path
        a,pa,la=self.actors[i]
        b,pb,lb=self.actors[j]
        pair=touch=None
        if self.combined:
            if pa!=pb:pair=tuple(sorted((la,lb)))
            if pa=='/World/fridge' and pb.startswith('/World/robot_'):touch=lb
            if pb=='/World/fridge' and pa.startswith('/World/robot_'):touch=la
        task=(isinstance(a,int) and a<self.natives) or (isinstance(b,int) and b<self.natives)
        info=a,b,pair,touch,task
        self.pair_cache[i,j]=info
        return info

    def capture646(self,headers,data):
        if not self.pending and not self.combined:return
        h=self.host
        def resolve(i,j,unused_a,unused_b):
            a,b,pair,touch,task=self.classify(i,j)
            route=self.contact_routes.get((a,b)) or self.route(a,b)
            self.names646[i,j]=pair,touch,None,None,1.,task,len(self.routes646),route[2],route[3]
            self.routes646.append(route)
        try:
            block=self.reports.collect(headers,data,self.names646,resolve,
                h.hits if self.combined else None,h.touch if self.combined else None,
                self.fast_vector,self.pending,False)
            if block:self.blocks646.append(np.frombuffer(block,dtype=float).reshape(-1,12))
        except Exception as exc:self.problem=exc

    def observe(self,headers,data):
        if getattr(self,"reports",None) is not None:return self.capture646(headers,data)
        if not self.pending and not self.combined:return
        try:
            if self.combined:hits=self.host.hits
            if self.pending:append=self.hits.append
            pairs=self.pair_cache
            for h in headers:
                n=h.num_contact_data
                if not n:continue
                i,j=h.actor0,h.actor1
                a,b,pair,touch,wanted=pairs.get((i,j)) or self.classify(i,j)
                if touch:self.host.touch.add(touch)
                task=self.pending and wanted
                if task:route=self.contact_routes.get((a,b)) or self.route(a,b)
                if pair:total,position=hits.get(pair,(0.,None))
                elif not task:continue
                offset=h.contact_data_offset
                for index in range(offset,offset+n):
                    c=data[index];u=c.impulse
                    x,y,z=u.x,u.y,u.z
                    if pair:
                        val=math.sqrt(x*x+y*y+z*z)
                        replace=val>total or position is None
                        total+=val
                    used=task and (x or y or z)
                    if used or (pair and replace):
                        v=c.position;point=v.x,v.y,v.z
                        if pair and replace:position=point
                        if used:append((route,(x,y,z),point))
                if pair:hits[pair]=total,position
        except Exception as exc:self.problem=exc

    def route(self,j,k):
        # Only immutable body classification. No pose/constraint/load is retained.
        assists=0
        rub=None
        for body,other in ((j,k),(k,j)):
            assists+=int(body in self.food and (other in self.utensils or
                                                isinstance(other,int) and other>=self.natives))
            if (body==m.SP or body in self.sticks) and other in self.food:rub=body
        pair,reverse=(j,k),(k,j)
        route=(pair,reverse,j if isinstance(j,(int,np.integer)) else -1,
               k if isinstance(k,(int,np.integer)) else -1,assists,
               pair==(m.LID,'pan') or reverse==(m.LID,'pan'),rub,
               1810 if j in self.utensils or k in self.utensils else 622)
        self.contact_routes[pair]=route
        return route

    def velocities(self,keys,x):
        # Same cross product, no general-axis transpositions.
        a,b,c=self.spin[keys].T
        p,q,r=(x-self.pos[keys]).T
        t=np.empty_like(x)
        t[:,0]=b*r-c*q;t[:,1]=c*p-a*r;t[:,2]=a*q-b*p
        velocity=self.vel[keys]+t
        velocity[keys==-1]=0.
        return velocity

    def aggregate(self,dt):
        b=self.b
        forces=defaultdict(float);vertical=defaultdict(float)
        if getattr(self,'reports',None) is not None and self.blocks646:
            # Same matrix products and divisions as the reference. Never group,
            # reorder or collapse contact points before calculating support.
            records=np.concatenate(self.blocks646)
            x=records[:,6:9];J=records[:,3:6]
            self.reports.slip(records,self.pos,self.vel,self.spin)
            relative=records[:,9:12]
            records[:,1]=np.sqrt((J[:,None,:]@J[:,:,None])[:,0,0])
            records[:,2]=(relative[:,None,:]@J[:,:,None])[:,0,0]
            extra=[]
            self.assist,b.rattle=self.reports.pocket(records,self.routes646,forces,vertical,
                extra,self.assist,b.rattle,dt)
            for idx in extra:
                key,mag,signed=records[idx,:3]
                mag=float(mag);speed=max(0.,float(signed)/mag)
                rub,hz=self.routes646[int(key)][6:]
                if rub is not None:
                    tangential=math.sqrt(max(0.,float(relative[idx]@relative[idx])-(signed/mag)**2))
                    friction=mag*.35*tangential
                    if rub==m.SP:b.scrape+=friction
                    else:b.sticks.noise+=friction;self.stick_pos=x[idx].copy()
                if speed>.005 and mag*speed>1.e-8:
                    self.sounds.append((x[idx],self.n,hz,min(.5*mag*speed,.5*.075*speed*speed)))
        elif self.hits:
            routes,impulses,points=zip(*self.hits)
            x=np.asarray(points,dtype=float);J=np.asarray(impulses,dtype=float)
            left=np.fromiter((r[2] for r in routes),dtype=np.intp,count=len(routes))
            right=np.fromiter((r[3] for r in routes),dtype=np.intp,count=len(routes))
            relative=self.velocities(right,x)-self.velocities(left,x)
            lengths=np.sqrt((J[:,None,:]@J[:,:,None])[:,0,0]).tolist()
            normal=(relative[:,None,:]@J[:,:,None])[:,0,0]
            # Same order on both bodies, including vertically unloaded pairs.
            for idx,(route,mag,signed) in enumerate(zip(routes,lengths,normal.tolist())):
                if not mag:continue
                pair,reverse,_,_,assists,rattle,rub,hz=route
                speed=max(0.,signed/mag)
                f=mag/dt;fz=impulses[idx][2]/dt
                forces[pair]+=f;forces[reverse]+=f
                vertical[pair]+=max(0.,fz);vertical[reverse]+=max(0.,-fz)
                if assists:
                    self.assist+=mag/.05
                    if assists==2:self.assist+=mag/.05
                if rattle and speed>.001:b.rattle+=mag
                if rub is not None:
                    tangential=math.sqrt(max(0.,float(relative[idx]@relative[idx])-(normal[idx]/mag)**2))
                    friction=mag*.35*tangential
                    if rub==m.SP:b.scrape+=friction
                    else:b.sticks.noise+=friction;self.stick_pos=x[idx].copy()
                if speed>.005 and mag*speed>1.e-8:
                    self.sounds.append((x[idx],self.n,hz,min(.5*mag*speed,.5*.075*speed*speed)))
        self.forces=forces;self.vertical=vertical
        b.support.fill(0.)
        for (j,k),force in vertical.items():
            if isinstance(j,int) and j<27:b.support[j]+=force
        for i,j in enumerate(self.flaps):
            b.support[i]+=vertical[j,'pan']+vertical[j,'plate']+vertical[j,'board']
        pan=np.array([vertical[i,'pan']+vertical[j,'pan']for i,j in enumerate(self.flaps)])
        plate=np.array([vertical[i,'plate']+vertical[j,'plate']for i,j in enumerate(self.flaps)])
        self.plate_N+=plate/12
        b.inpan=pan>.001
        b.served=plate>.001
        aligned=np.linalg.norm(b.p[m.LID]-m.COVER)<.003 and self.rot[m.LID,2,2]>.998
        self.seated=bool(aligned and vertical[m.LID,'pan']>.01)
        self.contact_pan+=pan/12
        self.weight+=b.support/12
        self.covered+=int(self.seated)
        self.herb_load+=np.array([vertical[m.SH,i]+vertical[m.SH,j]+vertical[m.SH,int(self.pork[i])] for i,j in enumerate(self.flaps)])/12
    def start(self):
        if self.active or self.host.tick:raise RuntimeError('expected fresh kitchen')
        self.open_view()
        self.sample()
        if self.power():raise RuntimeError('hot at reset')
        self.active=True;self.publish()
    def before(self,dt):
        if not self.active or self.pending or self.n>=12 or abs(dt-1/240)>1.e-9:raise RuntimeError('step order')
        if not self.n:
            self.plate_N.fill(0.);self.weight=np.zeros(27);self.contact_pan=np.zeros(6)
            self.herb_load=np.zeros(6);self.assist=0.;self.sounds=[];self.mic=[];self.watts=0.;self.covered=0
            self.b.rattle=self.b.hit=self.b.scrape=self.b.splash=self.b.contact.scrub=self.b.sticks.noise=0.
            self.splash=self.mix
        self.pending=True;self.hits=[]
        if self.reports is not None:self.blocks646.clear()
        cutting.stroke(self,dt)
        materials.solve(self,dt)
        field.pour(self,dt)
        self.remass()
    def after(self,dt):
        if not self.pending or abs(dt-1/240)>1e-9:raise RuntimeError('unpaired fetch')
        self.pending=False
        if self.problem is not None:raise RuntimeError('contact report failed')from self.problem
        self.aggregate(dt)
        self.sample(dt)
        self.watts+=self.power()/12
        ix=self.lookup.get("/World/robot_base")
        if ix is not None:
            p=self.pos[ix];r=self.rot[ix]@self.robot_axes
        else:p,r=self.host.base_pose()
        self.mic.append((np.asarray(p)+r@np.array([.16,-.042,1.64]),r[:,1]))
        self.n+=1
    def remass(self):
        b=self.b;b.remass()
        identity=(*range(6),*self.pork.tolist(),*range(12,27))
        mass=dict(zip(identity,b.mass.tolist()))
        for i,j in enumerate(self.flaps):
            mass[i]*=.8;mass[j]=b.mass[i]*.2
        mass[m.SH]=(m.G['shiso']-.18)*.001
        for i,value in mass.items():
            if abs(self.previous_mass[i]-value)>1.e-8:
                self.masses[i].Set(float(value));self.previous_mass[i]=value
    def finish(self):
        if self.n!=12 or self.pending or self.host.tick!=self.b.t+1:raise RuntimeError('20 Hz timing')
        b=self.b
        b.support[:]=self.weight
        b.inpan[:]=self.contact_pan>.001
        b.served[:]=self.plate_N>.001
        b.herb_on=int(self.herb_load.argmax()) if self.herb_load.max()>.005 else -1
        b.garnished=bool(b.herb_on>=0 and b.leafcut>=20 and b.petiole)
        self.first|=b.inpan&(self.rot[:6,2,2]>.9)
        self.turned|=self.first&b.inpan&(self.rot[:6,2,2]<-.9)
        # Full material time. Only a seated and loaded lid contributes.
        b.heat=self.watts>0
        thermal.thermal(b,.05,self.covered==12,self.watts)
        b.t+=1;b.material_t=b.t*.05
        self.remass()
        self.pcm=self.ears.render(self)
        self.n=0
    def publish(self):
        if self.visibility_tick!=self.b.t:
            self.view.update()
            self.visibility_tick=self.b.t
    def measure(self):
        if not self.active:raise RuntimeError('no physical host')
        return values.physical(self)
