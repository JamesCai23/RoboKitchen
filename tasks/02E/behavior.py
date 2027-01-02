"""02E peel104. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math
import importlib
import sys
import shutil
from pathlib import Path
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, Usd, PhysicsSchemaTools as PS, Vt


class Touch:
    """Independent native contact channel. Neither task state nor force labels gate collection."""
    def __init__(self,sim):
        self.cache={}
        self.events=[]
        self.error=None
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('no PhysX contact stream')

    def path(self,key):
        if key not in self.cache:self.cache[key]=str(PS.intToSdfPath(key)) if key else ''
        return self.cache[key]

    def collect(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):continue
                u,v=self.path(h.collider0),self.path(h.collider1)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=points[i]
                    x=p.position
                    q=p.impulse
                    self.events.append((u,v,[x[0],x[1],x[2]],None,[q[0],q[1],q[2]],float(p.separation)))
        except Exception as e:self.error=e

    def take(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        return events

def interactions(rows,paths):
    # Preserve signed contact vectors for auditing. Count either collider
    # order once. Only contacts with the mobile robot contribute to assist_N.
    paths=tuple(paths)
    events=[]
    total=0.
    for row in rows:
        for contact in row['contacts']:
            a,b,pos,normal,impulse,gap=contact[-6:]
            if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):
                continue
            task=b if a.startswith('/World/robot_') else a
            if not any(task==p or task.startswith(p+'/') for p in paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    # Freeze this observation before the native solver mutates its arrays.
    if isinstance(data,dict):
        return {str(k):snapshot(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [snapshot(v) for v in data]
    if isinstance(data,np.ndarray):return snapshot(data.tolist())
    if isinstance(data,np.generic):data=data.item()
    if isinstance(data,float) and not math.isfinite(data):raise ValueError('nonfinite sensor reading')
    return data

def native(host):
    payload=Path(host.payload)

    task=payload/'task'
    src=task
    task=Path(host.root)/'material02'
    task.mkdir()
    for n in ('mechanics.py','ribbon.py','ribbon.cpp','record.py','kitchen.py','peel_display.py','material.npz','stock.json'):
        shutil.copy(src/n,task/n)
    if True:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_02E_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='02E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('mechanics')
        for p in host.stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                rb=P.RigidBodyAPI(p)
                if rb.GetKinematicEnabledAttr().Get() and rb.GetStartsAsleepAttr().Get():
                    rb.CreateStartsAsleepAttr(False)
        self.tick=self.n=0
        self.pending=False
        self.display=-1
        self.state=self.meter=self.touch=self.pcm=self.packet=None
        self.rows=[]
        self.hand=[]
        self.ears=[]

    def start(self):
        if self.state is not None:raise RuntimeError('repeated attach')
        self.touch=Touch(self.host.sim)
        self.attach()
        self.commit()

    def commit(self):
        self.contacts,self.assist=interactions(self.hand,self.paths)
        pkt=self.project()
        pkt.update(tick=self.tick,robot_contacts=self.contacts,assist_N=self.assist)
        if self.ears:pkt['ears_m']=self.ears
        self.packet=snapshot(pkt)

    def before(self,dt):
        if (self.host.tick!=self.tick or self.pending or self.state is None
                or len(self.rows)>=self.steps_per_tick or not math.isclose(dt,1/(20*self.steps_per_tick))):
            raise RuntimeError('bad control clock')
        self.pending=True
        self.passive(len(self.rows),dt)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        self.rows.append(self.observe(len(self.rows),dt))
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or self.n!=self.host.tick*self.steps_per_tick:
            raise RuntimeError('incomplete tick')
        self.tick=self.host.tick
        self.commit()
        pcm=self.listen()
        self.pcm=np.frombuffer(pcm,dtype='<i2').reshape(2400,2).copy()
        self.rows.clear()
        self.ears.clear()
        self.hand.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted sensor data')

    def measure(self):
        self.ready()
        return {'physical':self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.publish()
            self.display=self.tick

    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no complete audio interval')
        return self.pcm

    def close(self):
        if self.touch is not None:self.touch.sub=None
        if self.state is not None:self.release()
        self.touch=self.state=self.meter=None

    def install(self):
        from types import SimpleNamespace
        from pxr import PhysxSchema as X
        c=self.code
        self.kin=self.load('kitchen')
        self.record=self.load('record')
        self.display02=self.load('peel_display')
        self.load('ribbon').kernel()  # compile inside this private run only
        self.paths=list(self.display02.TOOLS)
        st=self.host.stage
        for name in self.paths:
            prim=st.GetPrimAtPath(name)
            if not prim or P.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing dynamic utensil')
            rb=X.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateDisableGravityAttr(True) # Drive accounts for tool weight
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateLinearDampingAttr(0.)
            rb.CreateAngularDampingAttr(0.)
            rb.CreateMaxAngularVelocityAttr(3600.)
        # PhysX cooks SDF proxies even when authored with collision off.
        # The native tissue and slotted-deck solver owns those contacts.
        # Deactivate only already-disabled hidden contact meshes and the
        # released hinge definitions, never the rendered skin or deck.
        for prim in list(st.Traverse()):
            p=str(prim.GetPath())
            if not p.startswith('/World/Prep/'):continue
            if prim.GetName() in ('ContactSurface','ShellContact'):
                if P.CollisionAPI(prim).GetCollisionEnabledAttr().Get():raise RuntimeError('unexpected active SDF')
                prim.SetActive(False)
            elif '/Hinges/' in p and prim.IsA(P.Joint):prim.SetActive(False)
        self.stock=d=c.Stock()
        self.vision=SimpleNamespace(s=st,food=[
              self.display02.xf(st.GetPrimAtPath(name),d.start[d.root[i]]+d.orig[i])
              for i,name in enumerate(d.ids)])
        self.sound=self.record.Acoustics()
        self.dims={i:np.ptp(d.cloud[i],axis=0)*1000 for i in range(len(d.ids)) if d.kind[i]!='peel'}
        K=d.knife
        K=K[(abs(K[:,1]+.00098994)<1.e-6)&(K[:,0]>=.018)&(K[:,0]<.104)&(K[:,2]<-.03)]
        self.edge=K[np.argsort(K[:,0])]
        self.jaws={}
        self.flying=[]
        self.seats={}
        self.contact_history={}
        self.banks={}
        self.slits={}
        self.sections={(r,t):d.section(r,t) for r in range(2) for t in range(12)}
        self.path_names={k:i for i,k in enumerate(d.ids)}
        self.saved_tool_points=None

    def attach(self):
        import omni.physics.tensors as tensors
        h=self.host
        h.sim.simulate(.000001,0.)
        h.sim.fetch_results()
        self.sv=tensors.create_simulation_view('numpy',h.sid)
        v=self.sv.create_rigid_body_view(self.paths)
        order=list(v.prim_paths)
        if set(order)!=set(self.paths) or v.count!=2:raise RuntimeError('tool binding')
        ii=np.array([order.index(path) for path in self.paths],dtype='u4')
        native_idx=np.arange(2,dtype='u4')
        c=self.code
        class Drive(c.Drive):
            def step(this,f,t,h):
                v.apply_forces_and_torques_at_position(f[ii].astype('f'),t[ii].astype('f'),None,native_idx,True)
            def fetch(this):
                obs=v.get_transforms()[ii]
                this.x=obs[:,:3].astype(float)
                this.q=c.Rotation.from_quat(obs[:,3:]).as_matrix()
                velocity=v.get_velocities()[ii].astype(float)
                this.v=velocity[:,:3]
                this.omega=velocity[:,3:]
        tool=Drive()
        tool.fetch()
        if (not np.allclose(v.get_masses().reshape(-1)[ii],c.MASS) or
                np.max(abs(tool.x-c.PARK))>.0001 or np.max(abs(tool.q-c.PARK_R))>.0001):
            raise RuntimeError('tool pose/mass mismatch')
        self.state=self.kin.Kitchen(self.stock,tool)
        self.touch.take()
        h.hits.clear()

    def pads(self):
        # Inner faces of the original two distal ALOHA finger collision
        # boxes (21.999 x 7.970 mm in their individual link frames).
        for side in ('fl','fr'):
            names=['robot_'+side+'_link'+n for n in ('7','8')]
            (p,r),(q,s)=[self.host.read(n) for n in names]
            a=p+r[:,1]*.000985
            b=q-s[:,1]*.000985
            axis=r[:,2]-s[:,2]
            axis/=np.linalg.norm(axis)
            yield side,names,(a+b)/2,r,float((b-a)@axis),axis,(a,b)

    def force_on_jaws(self,names,points,force):
        import carb
        for n,p in zip(names,points):
            key=PS.sdfPathToInt('/World/'+n)
            self.host.sim.apply_force_at_pos(self.host.sid,key,carb.Float3(*map(float,force/2)),
                                             carb.Float3(*map(float,p)),'Force')

    def passive(self,i,dt):
        k=self.state
        if i==0:
            k.reset_window()
            self.manip=[]
        k.hold=[]
        self.seats={}
        self.step_material(dt)

    def component(self,member):
        d=self.stock
        k=self.state
        live=set(range(len(d.ids)))-k.shed
        graph={i:set() for i in live}
        for j,link in enumerate(d.bonds):
            if j in k.fractured:continue
            a,b=[d.idx[link[n]] for n in ('left','right')]
            if a in graph and b in graph:
                graph[a].add(b)
                graph[b].add(a)
        reached={member}
        more=[member]
        while more:
            for j in graph[more.pop()]-reached:
                reached.add(j)
                more.append(j)
        return sorted(reached)

    def hit(self,centre,R,gap,axis):
        # Capture only when opposed fingertip pads touch both sides of
        # the actual tool handle or tissue cross-section. No tool API.
        k=self.state
        d=k.data
        a=k.drive
        for i in range(2):
            pos=a.q[i].T@(centre-a.x[i])
            x,y,z=pos
            if i==0:
                if not -.129<x<-.049:continue
                # Native utensil.Handle ring samples.
                ring=np.array([[-.132,.002,.007,.006],[-.126,.002,.012,.009],[-.113,.002,.014,.0093],
                      [-.093,.0015,.013,.009],[-.066,.001,.011,.008],[-.052,.001,.010,.007],[-.043,.001,.008,.006]])
                base,w,h=[np.interp(x,ring[:,0],r) for r in ring.T[1:]]
                z-=base-.35*x
                line=a.q[i].T@axis
                if abs(line[0])>.35 or (y/w)**2+(z/h)**2>1.:continue
                width=2*math.hypot(w*line[1],h*line[2])
                off=abs(y*line[1]+z*line[2])
            else:
                # Use the stock knife hull at this axial station.
                if x>=-.008:continue
                section=d.knife[abs(d.knife[:,0]-x)<.011]
                if len(section)<4 or abs(axis@a.q[i,:,0])>.4:continue
                sample=(section-pos)@a.q[i].T@R
                if np.max(sample[:,0])<-.011 or np.min(sample[:,0])>.011:continue
                if np.max(sample[:,1])<-.004 or np.min(sample[:,1])>.004:continue
                width=np.ptp(sample[:,2])
                off=abs(sample[:,2].max()+sample[:,2].min())*.5
            if width*.55<=gap and gap+2*off<=width+.00025:
                return 'tool',i,width,a.x[i],a.q[i]
        near=np.flatnonzero(np.linalg.norm(k.x-centre,axis=1)<.065)
        for i in near:
            if d.kind[i]=='peel' or i in k.shed:continue
            group=self.component(i)
            points=np.concatenate([d.cloud[j]@k.q[j].T+(k.x[j]-centre) for j in group])@R
            face=points[(abs(points[:,0])<=.011)&(abs(points[:,1])<=.004)]
            if len(face)<2:continue
            low,high=face[:,2].min(),face[:,2].max()
            if (high-low)*.55<=gap and low<-.5*gap+.00025 and high>.5*gap-.00025:
                g=self.kin.Island(k,group)
                return 'food',int(i),high-low,g.x,g.q
        return None

    def grips(self):
        k=self.state
        tool=food=None
        for side,names,p,R,gap,axis,pts in self.pads():
            if side not in self.jaws:
                hit=self.hit(p,R,gap,axis)
                if hit is None:continue
                kind,idx,width,x,q=hit
                if any(j[0]==kind for j in self.jaws.values()):continue
                self.jaws[side]=(kind,idx,width,R.T@(x-p),R.T@q,x.copy())
            kind,idx,width,offset,Q,old=self.jaws[side]
            target=p+R@offset
            if kind=='tool':
                x=k.drive.x[idx]
            else:
                group=self.component(idx)
                g=self.kin.Island(k,group)
                x=g.x
            if gap>width+.001 or np.linalg.norm(target-x)>.04 or gap<0:
                del self.jaws[side]
                if kind=='food':self.flying.append(g)
                continue
            feed=(target-old)/self.code.H
            self.jaws[side]=(kind,idx,width,offset,Q,target.copy())
            if kind=='tool':tool=(idx,target,R@Q,feed,names,pts)
            else:
                ids=set(group)
                self.flying=[g for g in self.flying if ids.isdisjoint(g.ids)]
                food=(g,target,R@Q,feed,names,pts)
        return tool,food

    def shelf(self,g):
        c=self.code
        k=self.state
        xy=g.x[:2]
        g.sole=None
        if np.all(xy>[.503,-.628]) and np.all(xy<[.745,-.284]):
            g.sole=g.base(g.q)
            return c.WOOD,-1
        for j in range(2):
            if abs(xy-c.TRAY[j,:2]).max()>.134:continue
            points=np.concatenate([(k.data.cloud[i]+loc)@g.q.T for i,loc in zip(g.ids,g.loc)])
            mask=k.shelf(points+g.x,j)
            if np.any(mask):
                g.sole=points[mask,2].min()
                return c.DECK,j
        return None,None

    def settle(self,dt):
        # Unassisted normal force for actual deck or board contacts only.
        k=self.state
        for g in self.flying:
            floor,j=self.shelf(g)
            normal=g.move(None,None,dt,held=False,floor=floor)
            if normal<=0 or len(g.ids)!=1 or j is None:continue
            idx=int(g.ids[0])
            try:bottom,count=k.firm(idx,j)
            except RuntimeError:continue
            if count>0 and abs(bottom)<.0002:
                self.seats[idx]=(('board','lower','upper')[j+1],normal)

    def peel(self,g,dt):
        # Kitchen.peel equations in the current stock frame, replacing
        # scripted strokes with relative edge travel from the two jaws.
        k=self.state
        c=self.code
        d=k.data
        a=k.drive
        r=int(d.root[g.ids[0]])
        if len(g.ids)!=len(k.material(r)):return np.zeros(3),0.
        edge=a.x[0]+a.q[0]@[-.0028,0.,-.00185]
        origin=g.x-g.q@g.center
        best=None
        for stripe in range(12):
            if k.strips[r,stripe]:continue
            ids,basis,rows=self.sections[r,stripe]
            q=g.q@basis.T
            if q[:,2]@a.q[0,:,2]<.90 or q[:,0]@a.q[0,:,0]<.94:continue
            local=q.T@(edge-origin)
            line=np.concatenate([rows[0]]+[x[1:] for x in rows[1:]])
            u=local[0]
            if u<line[0,0]-.0008 or u>line[-1,0]+.001:continue
            side,depth=[np.interp(u,line[:,0],p)-y for p,y in zip(line.T[1:],local[1:])]
            if abs(side)>.021 or abs(depth)>.006:continue
            distance=math.hypot(side,depth)
            if best is None or distance<best[0]:best=(distance,stripe,u,depth,q,ids,rows)
        if best is None:
            self.saved_tool_points=None
            return np.zeros(3),0.
        _,stripe,u,depth,q,ids,rows=best
        key=(r,stripe)
        v=a.v[0]-g.v
        pressure=max(0.,min(2.5,584.*depth-1.13*float(v@q[:,2])))
        shear=.17*pressure+.085 if pressure>.035 and v@q[:,0]>0 else 0.
        reaction=q[:,2]*pressure-q[:,0]*shear
        if key not in self.banks:
            bank=self.kin.Ribbon(d,ids,rows,origin,q,k.bed)
            self.banks[key]=(bank,np.zeros(8),np.zeros(8),np.zeros(8))
            k.skins.append(bank)
        bank,S,W,peak=self.banks[key]
        old=self.saved_tool_points
        self.saved_tool_points=key,u
        if old is None or old[0]!=key or shear<=0 or u<=old[1]:return reaction,pressure
        dx=u-old[1]
        seg=np.maximum(0.,np.minimum(u,bank.range[:,1])-np.maximum(old[1],bank.range[:,0]))
        S+=seg
        W+=shear*seg
        peak[seg>0]=np.maximum(peak[seg>0],pressure)
        k.warm(ids,shear*dx,0)
        k.shear+=shear*dx
        req=np.array([9.5*d.area[i] for i in ids])
        cover=S/np.ptp(bank.range,axis=1)
        if np.all((cover>=.91)&(W>=req)&(peak>=.05)):
            bank.open(bank.s[-1]+.005)
            k.shed.update(map(int,ids))
            k.strips[key]=True
        else:
            j=0
            while j<8 and min(W[j]/req[j],cover[j])>=.91:j+=1
            bank.open(min(u,bank.range[min(j,7),1],bank.s[-1]))
        return reaction,pressure

    def knife(self,dt):
        k=self.state
        c=self.code
        d=k.data
        a=k.drive
        P=self.edge@a.q[1].T+a.x[1]
        # The stock model uses seven measured samples across each bond.
        load=heat=stop=0.
        for j in d.cut:
            if j in k.fractured:continue
            b=d.bonds[j]
            i=d.idx[b['left']]
            q=k.q[i]
            origin=k.x[i]-q@d.orig[i]
            if np.linalg.norm(a.x[1]-origin)>.29:continue
            coord={'cross':0,'long_y':1,'long_z':2}[b['mode']]
            border=np.insert(np.array(b['boundary_m']).reshape(-1,2),coord,b['offset'],axis=1)@q.T+origin
            normal=int(abs(q[1,coord])>abs(q[0,coord]))
            if abs(q[2,coord])>.12:continue
            axis=1-normal
            ridge=P if P[-1,axis]>P[0,axis] else P[::-1]
            if np.any(np.diff(ridge[:,axis])<=0):continue
            span=border[:,axis]
            samples=span.min()+np.ptp(span)*np.linspace(.01,.99,7)
            z=np.interp(samples,ridge[:,axis],ridge[:,2])
            drift=abs(np.interp(samples,ridge[:,axis],ridge[:,normal])-border[:,normal].mean())
            match=(samples>=ridge[0,axis])&(samples<=ridge[-1,axis])&(drift<.00065)
            l,u=border[:,2].min(),border[:,2].max()
            thick=u-l
            if not match.any():
                self.slits.pop(j,None)
                continue
            far,delta,work=self.slits.get(j,(z.copy(),np.zeros_like(z),0.))
            moved=np.clip(np.minimum(u,far)-np.maximum(l,z),0.,None)*match
            delta+=moved
            force=1.16*b['cut_work_J']/thick
            load+=force*np.mean((z<=u)&(z>l)&match)
            heat+=force*moved.mean()
            work+=force*moved.mean()
            self.slits[j]=np.where(match,np.minimum(far,z),far),delta,work
            if match.all() and delta.min()>=.99*thick and work>=b['cut_work_J']:
                k.fractured.add(j)
                k.crack+=b['cut_work_J']
            if moved.any():k.warm(np.array([i,d.idx[b['right']]]),.61*force*moved.mean(),1)
            penetration=max(0.,l-.00129-z.mean())
            if penetration>0:stop=max(stop,min(4.4,1330.*penetration+4.5*max(0.,-a.v[1,2])))
        k.knife_action+=heat
        k.shear+=.19*heat
        return load,stop

    def step_material(self,dt):
        k=self.state
        k.grasp_N[:]=0.
        k.grasp_Nm[:]=0.
        k.normal_N=0.
        tool,food=self.grips()
        reaction=np.zeros(3)
        pressure=blade=stop=0.
        if tool and tool[0]==0 and food:
            reaction,pressure=self.peel(food[0],dt)
        else:self.saved_tool_points=None
        if tool and tool[0]==1:
            blade,stop=self.knife(dt)
            reaction=self.code.UP*(blade+stop)
        k.stage='skin' if pressure else 'cut' if blade else 'contact'
        k.contact_N=max(k.contact_N,pressure,blade+stop)
        self.settle(dt)
        if food:
            g,target,R,feed,names,pts=food
            floor,_=self.shelf(g)
            g.move(target,R,dt,feed,floor=floor,external=-reaction)
            self.force_on_jaws(names,pts,-k.grasp_N)
        if tool:
            i,target,R,feed,names,pts=tool
            k.update(i,target,R,feed,reaction)
            self.force_on_jaws(names,pts,-k.drive.command[i,0])
        else:k.update()
        # Additional previously detached ribbons keep integrating.
        for bank in k.skins[:-2]:
            if not bank.done:
                k.impact+=bank.step(dt)
                if bank.done:k.peeled_g+=1000*bank.mass
        peak=max(np.linalg.norm(k.grasp_N),np.linalg.norm(k.drive.command[:,0],axis=1).max())
        moment=max(np.linalg.norm(k.grasp_Nm),np.linalg.norm(k.drive.command[:,1],axis=1).max())
        self.manip.append((peak,moment,pressure,blade,stop))

    def observe(self,i,dt):
        k=self.state
        k.drive.fetch()
        if k.sub!=self.n or not math.isclose(k.drive.bus,self.n*dt):
            raise RuntimeError('tool or material clock drift')
        return dict(wrench=k.drive.wrench.copy(),command=k.drive.command.copy(),
                    supported={i:p[1] for i,p in self.seats.items()})

    def project(self):
        from collections import Counter
        c=self.code
        k=self.state
        d=k.data
        if k.tick!=self.tick:raise RuntimeError('clock drift')
        items={}
        counts=Counter()
        supports={w:0. for w in ('board','upper','lower')}
        kept=missing=0.
        for i,dims in self.dims.items():
            name=d.ids[i]
            zone,F=self.seats.get(i,('-',0.))
            if zone!='-':supports[zone]+=F
            if d.kind[i]=='trim':
                if zone=='board':kept+=1000*d.mass[i]
                else:missing+=1000*d.mass[i]
                continue
            items[name]=dict(kind=str(d.kind[i]),origin=d.parts[i]['root'],zone=zone,
                             support_N=F,mass_g=1000*d.mass[i],dims_mm=dims)
            counts[(str(d.kind[i]),zone)]+=1
        foreign=caught=shed=0.
        for r in k.skins:
            if r.free==len(r.pos) and all(i in k.shed for i in r.ids):shed+=1000*r.mass
            if r.done and np.linalg.norm(r.pos[:,:2],axis=1).max()<.1146 and r.pos[:,2].max()<.112:
                caught+=1000*r.mass
            world=r.pos+c.BOWL
            if any(np.any((abs(world[:,:2]-t[:2]).max(axis=1)<.143)&(world[:,2]>=t[2]-.003)) for t in c.TRAY):
                foreign+=1000*r.mass
        round_mm=[z[0] for i,z in self.dims.items() if d.kind[i]=='round']
        sticks=[z for i,z in self.dims.items() if d.kind[i]=='baton']
        if self.tick:
            peak,moment,peel,knife,stop=np.max(self.manip,axis=0)
            pressure=np.max([m[3]+m[4] for m in self.manip])
        else:
            peak=np.max(np.linalg.norm(k.drive.command[:,0],axis=1))
            moment=np.max(np.linalg.norm(k.drive.command[:,1],axis=1))
            peel=knife=stop=pressure=k.contact_N
        self.assist+=peak
        v=dict(stock_g=math.fsum(d.mass)*1000,carrot_count=len(set(d.root)),
               min_round_mm=min(round_mm),max_round_mm=max(round_mm),
               min_baton_length_mm=min(z[0] for z in sticks),max_baton_width_mm=max(max(z[1:]) for z in sticks),
               joined_cuts=len(d.cut)-len(k.fractured),lower_count=counts['round','lower'],
               upper_count=counts['baton','upper'],offcuts_missing_g=missing,offcuts_g=kept,knife_work_J=k.knife_action,
               peel_g=k.peeled_g,peel_on_food_g=foreign,scrap_g=caught,
               scrap_capture_pct=100*caught/max(k.peeled_g,.01),
               balance_error_g=abs(1000*math.fsum(d.mass[i] for i in range(len(d.mass)) if i not in k.shed)
                                   +shed-1000*math.fsum(d.mass)),
               assist_Nm=moment,peeler_N=peel,knife_N=pressure,knife_tissue_N=knife,knife_stop_N=stop)
        speed=float(np.linalg.norm(k.v[[i for i in self.dims if d.kind[i]!='trim']],axis=1).max())
        return dict(values=v,items=items,max_speed_m_s=speed,support_N=sum(supports.values()),contacts_N=supports,
                    tool_pose=k.drive.x,tool_velocity=k.drive.v,tool_rotation=k.drive.q,substeps=self.rows,
                    cuts=sorted(k.fractured),shed=sorted(k.shed),hands=list(self.jaws),
                    strip_state=[dict(indices=r.ids,free=r.free,rest=r.rest) for r in k.skins])

    def publish(self):self.stamps=self.record.sync(self.vision,self.state)
    def surface(self):
        self.ready()
        k=self.state
        out={name:k.T[j]+273.15 for j,name in enumerate(k.data.ids)}
        out.update({name+'/core':k.core[j]+273.15 for j,name in enumerate(k.data.ids)})
        out.update({p:273.15+k.metal[i] for i,p in enumerate(self.paths)})
        return out
    def listen(self):return self.sound.render(self.state)
    def release(self):self.sv=None
