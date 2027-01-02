"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09C3'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}

from pxr import UsdGeom as G,Vt
import shutil,json
def _check(valid,msg):
    if not valid:raise ValueError(msg)
def _lot601(lot, left_g):
    _check(-1e-7<=left_g<=lot['total_g']+1e-7,'source outside inventory')
    if abs(left_g-lot['total_g'])<1e-8:left_g=lot['total_g']
    amount=lot['issued']
    left=float(amount*(max(0.,left_g)/lot["total_g"]))
    return dict(unit=lot['unit'],issued=amount,remaining=left,used=amount-left)


def _service601(r,h,net):
    # Trace all currently loaded contact paths downwards. Nests have an
    # additional support envelope (Kitchen.solve). Exclude suspended cargo.
    nodes={int(k):x for k,x in r['station'].items()}
    kind=h['kind']
    served=[]
    chilli=green=crackers=0.
    carrying={j for x in nodes.values() for j in x[3]}
    coated=[]
    for k,group in enumerate(r['groups']):
        roots=({-8,-12},{-9,-13},{-11})[k]
        valid=set()
        for i in group:
            pending=[i];seen=set()
            while pending:
                j=pending.pop()
                if j in seen or j in roots:continue
                if j not in nodes or nodes[j][2]<=0 or not nodes[j][3]:break
                seen.add(j)
                pending.extend(nodes[j][3])
            else:valid.add(i)
        if k==2:
            crackers=sum(nodes[i][0] for i in valid if kind[i]==8)
            continue
        nests=[i for i in valid if kind[i]==7]
        beef=[i for i in valid if kind[i]==0]
        coated.append(sum(net[i] for i in beef if r['glaze'][i]>0))
        if not nests or not beef:continue
        served.append('bowl%d/'%k+','.join(h['ids'][i] for i in sorted(valid)))
        for i in valid:
            if not h['reserved'][i] or i in carrying:continue
            # Upward-facing garnish above the seated nest. Reject a
            # covered centre using all upper bodies and real lateral radii.
            _,z,_,_,(x,y),_,bottom=nodes[i]
            if z<=max(nodes[j][1] for j in nests):continue
            if any(nodes[j][1]>z and math.dist(nodes[j][4],(x,y))<nodes[j][5] for j in valid):continue
            if kind[i]==2:chilli+=nodes[i][0]
            if kind[i]==4:green+=nodes[i][0]
    return served,dict(noodle_bowls=len(served),cracker_dishes=int(crackers>0),crackers_g=crackers,
         min_coated_beef_g=float(min(coated)),red_chilli_on_top_g=chilli,green_onion_on_top_g=green)


def projector(h):
    m=np.asarray(h['reset_g'])
    ids=h['ids']
    _check(len(set(ids))==len(m)==224 and h['kind'][:36]==[0]*36,'layout')
    solids={k:[i for i,n in enumerate(ids) if n.startswith(k+'_')] for k in h['solid']}
    for k,v in solids.items():
        _check(abs(sum(m[v])-h['lots'][k]['total_g'])<1e-6,'issued '+k)
    used=set()
    char=np.zeros((2,3),bool)
    toss=0.
    cooked=np.zeros(36,bool)
    returned=set()
    while True:
        r=yield
        t=r['t']
        _check(abs(r['material']-t/20)<1e-6 and abs(r['err'])<1e-6,'clock or mass mismatch')
        if not t:
            _check(all(abs(h['lots'][k]['total_g']-v)<1e-8 for k,v in zip(h['liquid'],r['rem'])),'pre-used')
        # Contact.cpp stores actual force times velocity per substep
        # (including vertical station work and rotation), reset every tick.
        # Only credit positive net work on a driven, sauce-wet return.
        # The written toss follows a return to the pan after two minutes
        # of bubbling. Strips left in the sauce throughout did not return.
        if r['bubble']>=120-1e-6 and sum(r['sauce'])>0 and r['towel']>0:
            returned.update(i for i,x in enumerate(r['pan']) if x and not previous_pan[i])
            toss+=sum(max(0.,r['work'][i]) for i in returned
                      if r['glaze'][i]>0 and r['driven'][i] and r['pan'][i])
        previous_pan=r['pan']
        char|=np.asarray(r['garlic_T'])>160  # native scorch onset, conservative by region
        net=m[:36]-np.asarray(r['loss'])
        coat=np.array(r['coat'])
        cooked|=np.array(r['beef_core'])>73
        crisp=(np.array(r['brown'])>.60)&(np.array(r['crust'])>.79)&cooked
        used.update(r['moved'])
        used.update(i for i in r['pieces'] if 1<=h['kind'][i]<=6)
        used.update(np.flatnonzero(coat.sum(1)>0))
        lots={k.replace('_',' '):_lot601(h['lots'][k],v) for k,v in zip(h['liquid'],r['rem'])}
        for k,indices in solids.items():
            lot=h['lots'][k]
            if lot['unit']=='count':
                parents={int(ids[i][len(k)+1:].split('_')[0]) for i in indices if i in used}
                item=dict(unit='count',issued=lot['issued'],used=len(parents),remaining=lot['issued']-len(parents))
            else:item=_lot601(lot,sum(m[i] for i in indices if i not in used))
            lots[k.replace('_',' ')]=item
        served,v=_service601(r,h,net)
        v.update(cooked_beef_g=float(net[cooked].sum()),coated_beef_g=float(net[coat.sum(1)>0].sum()),
            cornflour_on_beef_g=float(coat[:,0].sum()),spice_on_beef_g=float(coat[:,1].sum()),
            crisp_beef_g=float(net[crisp].sum()),drain_paper_gain_g=r['towel'],oil_removed_g=r['waste'],
            vegetable_fry_s=r['veg'],charred_garlic_g=float(np.array(r['garlic_g'])[char].sum()),
            sauce_mix_J=r['whisk'],sauce_bubble_s=r['bubble'],return_toss_J=toss)
        support=r['load']
        if r['held'] or r['fork'] is not None:served=[]
        yield dict(tick=t,values=v,lots=lots,served_ids=served,min_support_N=support,
                   max_speed_m_s=r['speed'],assist_N=max(r['force'],abs(r['fork']) if r['fork'] is not None else r['force']))

def measurement(s,lib):
    dist,W,BOWL,DISH=lib.dist,lib.W,lib.BOWL,lib.DISH
    a=s.A;b=s.nodes;meat=s.beef;gar=s.kind==5
    drive=a[:,18]>0
    # Retain full support paths from the first possible station occupancy.
    groups=[np.flatnonzero(dist(a,c)<r) for c,r in zip([*BOWL,DISH],[.117,.117,.10])]
    active=np.concatenate(groups)
    loaded=b[:,:,5]>0
    speed=np.sqrt((a[:,3:5]**2).sum(1)+np.max(b[:,:,3]**2,1))
    return dict(t=s.tick,material=s.physical,dial=s.dial,wok=s.wok,oil=s.oil,rem=s.rem,loss=s.loss[meat].sum(1),
        beef_core=s.C[meat].min(1),crust=s.crust[meat].mean(1),brown=s.brown[meat].mean(1),
        garlic_T=s.T[gar],garlic_g=s.m0[gar,None]*s.weights-s.loss[gar],coat=s.coat[meat],
        glaze=s.glaze[meat].sum(1),work=a[meat,22],driven=drive[meat],pan=dist(a[meat],W)<.143,
        sauce=s.panmass,veg=s.stirsec,bubble=s.boil,whisk=s.mixwork,waste=s.waste,towel=s.towel,
        load=b[:,:,5].sum(1).min(),speed=speed.max(),force=np.linalg.norm(a[:,19:22],axis=1).max(),
        held=drive.sum(),fork=s.fork.load if s.fork else None,groups=groups,err=s.error(),
        pieces=np.flatnonzero(s.separated),moved=np.flatnonzero(np.linalg.norm(a[:,:2]-s.pose0[:,:2],axis=1)>.15),
        station={int(i):[a[i,6],b[i,:,2].max()+a[i,8],b[i,:,5].sum(),np.unique(b[i,loaded[i],6]).astype(int),
             a[i,:2],a[i,7]*a[i,12],b[i,:,2].min()-a[i,8]] for i in active})

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host
        tmp=Path(h.root)/'beef'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        # lots.ROOT searches for the selected references folder relative to
        # the payload. Bind explicitly when episode output is elsewhere.
        L=self.module('lots')
        sys.modules[self.pkg].__path__=[str(tmp)]
        L.D=tmp
        # Allow a gripped and severed item to settle back on its actual
        # cutting board after release, including outside the wok.
        source=tmp/'contact.cpp'
        t=source.read_text()
        before='b.base=-1;b.below=-1;'
        assert t.count(before)==1
        support='''
    if(o.kind>=1 && o.kind<=6){
      double xedge=max(0.,abs(x-.647)-.121),yedge=max(0.,abs(y-.128)-.119);
      if(xedge*xedge+yedge*yedge<=.019*.019){b.base=.935;b.below=-103;}
    }'''
        if os.environ.get("BEEF_LIB"):raise RuntimeError("an external kernel omits the cutting board")
        source.write_text(t.replace(before,before+support))
        self.lib=lib=self.module('kitchen')
        self.s=s=lib.Kitchen('robot')
        self.proj=projector(plain(dict(lots=s.lots,liquid=lib.LIQ,kind=s.kind,ids=s.id,solid=lib.names,
            reserved=s.reserve,reset_g=s.m0,support=s.support,weights=s.weights)))
        for name in ('BlueSkillet','Turner','Kettle'):
            h.stage.GetPrimAtPath('/World/'+name).SetActive(False)
        drive=P.DriveAPI.Apply(h.stage.GetPrimAtPath('/World/FrontLeft/Mount'),'angular')
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
        drive.CreateStiffnessAttr(24.)
        drive.CreateDampingAttr(.31)
        drive.CreateMaxForceAttr(7.)
        self.ign=h.stage.GetPrimAtPath('/World/Ignition0').GetAttribute('visibility')
        self.art=self.module('surfaces')
        self.make=self.art.make
        self._prepare_tools()
        self.meshes={}
        self.sound=self.subset('sensors',{'Audio'},dict(vars(lib),camera=self.microphones)).Audio()
        self.sync_display()
    def microphones(self,*a):
        _,u=self.host.base_pose()
        return self.ears().mean(axis=0),np.stack([-u[:,1],u[:,2],u[:,0]]),None
    def start(self):
        from pxr import PhysicsSchemaTools
        self.pads=tuple(tuple("robot_"+side+"_link"+n for n in "78") for side in ("fl","fr"))
        self.pad_ids={name:PhysicsSchemaTools.sdfPathToInt('/World/'+name) for pair in self.pads for name in pair}
        self.holds={}
        self.cup_grasps={}
        self.cup_contacts=[]
        self.loose=set()
        self.grip_rows=[]
        self.snapshot()
    def _tips(self,names):
        (p,A),(q,B)=(self.host.read(n)for n in names)
        return p+.000985*A[:,1],q-.000985*B[:,1]
    def _contact(self,side,p,q,claimed):
        # Contact is tested on live deformed ribbon nodes, in metres.
        # Pad span in Y/Z below denotes the compliant centre of each pad.
        s=self.s
        gap=math.dist(p,q)
        if gap<.0002 or gap>.034:return
        axis=(q-p)/gap
        if abs(axis[2])>.37:return
        mid=(p+q)*.5
        old=self.holds.get(side)
        ii=np.flatnonzero(s.separated & (np.abs(s.A[:,0]-mid[0])<s.A[:,9]+.036) & (np.abs(s.A[:,1]-mid[1])<s.A[:,9]+.036))
        if not len(ii):return
        centers=np.dstack((s.world(ii),s.nodes[ii,:,2]))
        delta=centers-mid
        ax=delta@axis
        along=np.abs(delta[:,:,1]*axis[0]-delta[:,:,0]*axis[1])
        above=np.maximum(0.,abs(delta[:,:,2])-.003)
        rad=s.A[ii,7,None]*s.A[ii,12,None]
        hh=s.A[ii,8,None]
        half=rad*np.sqrt(np.maximum(0,1-(above/hh)**2))
        depth=half-gap*.5-abs(ax)
        ok=(abs(ax)<gap*.5)&(along<.0045)&(depth>0.)
        candidates=np.argwhere(ok)
        if not len(candidates):return
        best=None
        for n,lobe in candidates:
            i=int(ii[n])
            if i in claimed:continue
            penalty=float(along[n,lobe]+.6*abs(ax[n,lobe])+.6*abs(delta[n,lobe,2]))
            if old is not None and i==old[0]:penalty-=.02
            if best is None or penalty<best[0]:best=(penalty,i,int(lobe),float(depth[n,lobe]))
        if best is None:return
        _,i,j,deep=best
        if not np.isfinite(deep) or deep<=0:return
        A=s.A[i]
        centre=np.r_[A[:2],s.nodes[i,j,2]]
        offset=centre-mid if old is None or old[0]!=i else old[1]
        goal=mid+offset
        if math.dist(goal,centre)>.017:return
        normal=min(5.,460*deep)
        # Bound the entire row's possible vertical reaction before engaging
        # the original 120 Hz solver. Allow sliding when friction is inadequate.
        mass=A[6]*.001
        if 2*.58*normal<mass*math.hypot(36.,29.):return
        # The kernel damps toward world zero by default. In a loaded
        # contact, damping is relative to the *measured* pad velocity.
        rel=mid-old[2] if old is not None and old[0]==i else np.zeros(3)
        velocity=np.clip(rel*120.,-.13,.13)
        target=goal+velocity*69./np.array([1400.,1400.,1300.])
        return i,j,offset,target,axis,normal,deep
    # The eight portion cups have a common tapered wall in surfaces.cup.
    # Grip and reaction use current finger poses, never a recipe trajectory.
    def _prepare_tools(self):
        s=self.s
        # Use the actual reset blade. Park a guided whisk over the jug at
        # its native dry clearance. No instrument writes or food edits.
        self.whisk_xyz=self.lib.JUG+np.array([.024,0.,.11])
        self.whisk_vel=np.zeros(3)
        self.impl={}
        self.impl_log=[]
        self.seam_work=np.zeros(26)
        self.blade_flat=False
        self.cells=[]
        for j in range(26):
            x=.551+.006*(j+1)
            ids=np.flatnonzero(s.veg & (abs(s.pose0[:,0]-(x-.003))<.001))
            z=self.lib.BOARD[2]
            tops=np.where(s.kind[ids]==self.lib.PEP,z+.089,
                    np.where(s.kind[ids]==self.lib.GING,s.pose0[ids,2]+2*s.h0[ids],z+2.1*s.r0[ids]))
            self.cells.append((x,ids,float(tops.max())))
        self.handles=[
            (np.array([0.,-.118,.035]),np.array([0.,-.186,.038]),.013, .30),
            (np.array([.048,0.,.1376]),np.array([.069,0.,.19724]),.012,.12)]
        self.guides=[(s.blade,s.bv),(self.whisk_xyz,self.whisk_vel)]
    def _tool_meshes(self):
        # Publish both physical tools even as the hands open. No late
        # appearance triggered by a demonstration stage.
        b=self.art.Batch()
        for name,p in (('flat' if self.blade_flat else 'knife',self.s.blade),('whisk',self.whisk_xyz)):
            proxy=types.SimpleNamespace(tool=(name,p,.023),fork=None,folding=None,jaws=None)
            self.art.tools(proxy,b)
        return {'Instrument_'+k:v for k,v in b.merge().items()}
    def _pinch_tool(self,side,p,q,taken):
        v=q-p;gap=np.linalg.norm(v)
        if not .001<gap<.031:return
        axis=v/gap;mid=(p+q)*.5
        old=self.impl.get(side)
        if old is None:
            for i,(a,b,r,mass) in enumerate(self.handles):
                if i in taken:continue
                x=self.guides[i][0]
                segment=b-a
                f=(mid-x-a)@segment/(segment@segment)
                if f<0 or f>1:continue
                u=segment/np.linalg.norm(segment)
                if abs(u@axis)>.42:continue
                radial=np.array([p,q])-(x+a)
                radial-=(radial@u)[:,None]*u
                if radial[0]@radial[1]>=0 or max(np.linalg.norm(radial,axis=1))>r:continue
                old=(i,mid-x,math.atan2(axis[2],axis[0]))
                break
        if old is None:return
        i,arm,zero=old
        if i in taken:return
        x,vel=self.guides[i]
        if math.dist(mid-arm,x)>.033:return
        depth=self.handles[i][2]-.5*gap
        if depth<=0:return
        N=min(10.,1150.*depth)
        if 2*.65*N<self.handles[i][3]*9.81:return
        roll=math.atan2(axis[2],axis[0])-zero
        return old,axis,mid-arm,N,abs(math.atan2(math.sin(roll),math.cos(roll)))
    def _edge(self,step,prev,accel,roll):
        # Re-evaluate the plane, physical stroke and board contact on
        # each substep. No program counter, elapsed duration or target id.
        s=self.s;x,y,z=s.blade
        self.blade_flat=roll>1.26
        flat=self.blade_flat
        j=int(round((x-.551)/.006))-1
        stop=self.lib.BOARD[2]
        aligned=False
        if flat:
            top=.951;stop=.9394
            aligned=abs(x-.752)<.00045 and abs(y-.139)<.028
        elif 0<=j<26:
            plane,ids,top=self.cells[j]
            yp=s.pose0[ids,1]
            aligned=(j not in s.cuts and roll<.18 and abs(x-plane)<.00045
                and np.all((yp>=y-.120)&(yp<=y+.119)))
        load=travel=0.
        if aligned:
            travel=max(0.,min(prev[2],top)-max(z,stop))
            if travel>0:
                load=(10. if flat else 4.3)+max(0.,-accel[2])*.066
                dw=load*travel
                s.knife_work+=dw;s.cut_force=max(s.cut_force,load)
                s.bv[2]+=min(-s.bv[2],load/(.30*240))
                if flat:
                    s.crush=min(1.,s.crush+dw/.104)
                    s.A[s.kind==self.lib.GAR,8]=.008-.0058*s.crush
                else:self.seam_work[j]+=dw
        if abs(x-self.lib.BOARD[0])<.14 and abs(y-self.lib.BOARD[1])<.138 and z<=stop:
            s.blade[2]=stop;s.bv[2]=max(0.,s.bv[2])
            if aligned and flat and s.crush>.95:s.separated[s.kind==self.lib.GAR]=True
            if aligned and not flat and self.seam_work[j]>.024:
                work=self.seam_work[j]
                s.cuts.append(j);s.snap+=work
                s.strokes.append(dict(tick=s.tick+1,substep=step,edge=s.blade.copy(),
                    plane=plane,depth=top-stop,work_J=work,rows=ids))
                s.separated[ids]=True
        return load,travel
    def _tool_step(self,j):
        import carb
        s=self.s
        taken=set()
        for side,names in enumerate(self.pads):
            if side in self.holds or side in self.cup_grasps:continue
            p,q=self._tips(names)
            grip=self._pinch_tool(side,p,q,taken)
            if grip is None:
                self.impl.pop(side,None)
                continue
            token,axis,goal,N,roll=grip
            i=token[0]
            self.impl[side]=token;taken.add(i)
            mass=self.handles[i][3]
            xyz,vel=self.guides[i];prev=xyz.copy()
            # Physical velocity controls viscous drag. The blade uses the
            # selected spring and acceleration cap with a friction limit.
            a=np.clip((goal-xyz)*4200.-114.*vel,-125.,125.)
            wet=False;drag=np.zeros(3);work=0.
            if i:
                jug=self.lib.JUG;depth=s.jugmass.sum()*.93e-6/(math.pi*.049**2)
                wet=bool(0.<=xyz[2]-jug[2]<depth and np.linalg.norm(xyz[:2]-jug[:2])+.023<.049)
                if wet:drag[:2]=-.8*vel[:2]
            F=mass*(a+[0.,0.,9.81])
            F*=min(1.,1.24*N/(np.linalg.norm(F)+1.e-12))
            a=(F+drag)/mass-[0.,0.,9.81]
            if wet:
                work=-drag@vel
                s.mixwork+=work/240.
                s.whisk=max(s.whisk,np.linalg.norm(vel[:2]))
            vel+=a/240.;xyz+=vel/240.
            if i:
                if math.dist(xyz[:2],jug[:2])<.049 and xyz[2]<jug[2]:
                    xyz[2]=jug[2];vel[2]=max(0.,vel[2])
                load=travel=0.
            else:load,travel=self._edge(j,prev,a,roll)
            reaction=(-.5*F-N*axis,-.5*F+N*axis)
            for key,t,L in zip(names,(p,q),reaction):
                self.host.sim.apply_force_at_pos(self.host.sid,self.pad_ids[key],
                   carb.Float3(*map(float,L)),carb.Float3(*map(float,t)),'Force')
            self.impl_log.append(dict(name=('blade','whisk')[i],substep=j,side=side,
                xyz=xyz.copy(),velocity=vel.copy(),pads=[p,q],roll=roll,reaction=reaction,input=F,
                edge_N=load,penetration_m=travel,wet=wet,viscous_W=work))
        for i,(_,v) in enumerate(self.guides):
            # The native tools are suspended. Brake at the actual release
            # position. No home snap or position reference drives the food.
            if i not in taken:v.fill(0.)


    def _pinch_cup(self,side,p,q,taken):
        s=self.s;lib=self.lib
        d=q-p;gap=np.linalg.norm(d)
        if gap<.008 or gap>.082:return
        axis=d/gap
        if abs(axis[1])>.65:return
        mid=(p+q)*.5
        old=self.cup_grasps.get(side)
        if old is None:
            for i,r in enumerate(lib.RADS):
                if i in taken or abs(s.pitch[i])>.08:continue
                if np.linalg.norm(s.cpos[i]-mid)>.061:continue
                u=(np.array([p,q])-s.cpos[i])@lib.pour.rotation(-s.pitch[i])
                if u[:,2].min()<.001 or u[:,2].max()>.051:continue
                if u[0,0]*u[1,0]>=0 or u[0,:2]@u[1,:2]>=0:continue
                radius=r+.001*(u[:,2]+.001)/.052
                if (np.linalg.norm(u[:,:2],axis=1)>radius).any():continue
                # chord at the actual approach depth, not the full diameter
                span=2*math.sqrt(max(0.,float(radius.mean()**2-u[:,1].mean()**2)))
                if gap>=span:continue
                old=(i,span,u.mean(0),math.atan2(axis[2],axis[0])-s.pitch[i])
                break
        if old is None:return
        i,span,local,zero=old
        compression=.5*(span-gap)
        if i in taken or compression<=0:return
        phi=math.atan2(axis[2],axis[0])-zero
        angle=np.clip(math.atan2(math.sin(phi),math.cos(phi)),0.,2.05)
        goal=mid-lib.pour.rotation(-angle)@local
        # Keep the original worktop height for contact with the cup base.
        goal[2]=max(goal[2],lib.CUPS[i][2])
        if np.linalg.norm(goal-s.cpos[i])>.038:return
        N=min(7.,compression*640.)
        if 2*.62*N < .25*9.81:return
        return old,axis,goal,angle,N,compression

    def _cup_substep(self,grasp,pts,j):
        # Same 240 Hz translational and rotary suspension as Kitchen.dose.
        # Friction capacity is checked before applying any drive force.
        s=self.s;lib=self.lib
        (i,span,local,zero),axis,goal,angle,N,depth=grasp
        accel=np.clip((goal-s.cpos[i])*2050-86*s.cv[i],-24,24)
        rot=np.clip(2450*(angle-s.pitch[i])-90*s.pv[i],-196,196)
        force=.25*(accel+[0.,0.,9.81])
        p,q=pts;mid=(p+q)*.5
        # Resolve the negative-Y tilt couple about the finger midpoint.
        torque=np.array([0.,-rot*.00058,0.])-np.cross(mid-s.cpos[i],force)
        couple=np.cross(torque,axis)/np.linalg.norm(q-p)
        pair=(-.5*force-N*axis+couple,-.5*force+N*axis-couple)
        for k,reaction in enumerate(pair):
            n=(2*k-1)*(axis@reaction)
            if n<=0 or np.linalg.norm(reaction-axis*(axis@reaction))>.62*n:return
        s.cv[i]+=accel/240;s.cpos[i]+=s.cv[i]/240
        s.pv[i]+=rot/240;s.pitch[i]+=s.pv[i]/240
        s.cupF=np.linalg.norm(force)
        s.cupJ+=(np.dot(force,s.cv[i])+rot*s.pv[i]*.00058)/240
        s.cup=(i,s.cpos[i].copy(),s.pitch[i])
        self.cup_contacts.append(dict(substep=j,lot=i,pads_m=pts,normal_N=N,forces_N=pair,
            drive_N=force,angular_accel=rot,compression_m=depth,position=s.cpos[i].copy(),
            pitch=s.pitch[i],measured_target=goal,grip_angle=angle))
        return pair

    def _release_cup(self,i,j):
        s=self.s;lib=self.lib
        if s.pitch[i]<=1.12 or s.rem[i]<=1e-10:return
        if i<2:
            dest=lib.MIX;z=lib.tumble.bed(s);r=.102
        elif i==2:
            dest=lib.W;z=s.bath[1];r=.131
        else:
            dest=lib.JUG;z=.001+s.jugmass.sum()*.93e-6/(math.pi*.049**2);r=.049
        lip=lib.pour.cup_lip(lib.RADS[i],.053)
        mass=min(s.rem[i],s.stock[i]/156)
        s.rem[i]-=mass
        edge=s.cpos[i]+lib.pour.rotation(-s.pitch[i])@lip
        if edge[2]<=dest[2]+z:
            # Below the receiving plane there is no ballistic interception.
            s.spilt[i]+=mass
            return
        lib.pour.emit(s,i,i,lip,s.cpos[i],-s.pitch[i],-s.pv[i],s.cv[i],mass,21.,
                       dest+[0.,0.,z],r,(j+.5)/240)

    def _cup_step(self,j):
        import carb
        s=self.s;active=set()
        for side,names in enumerate(self.pads):
            if side in self.holds or side in self.impl:continue
            pts=self._tips(names)
            grasp=self._pinch_cup(side,*pts,active)
            pair=None if grasp is None else self._cup_substep(grasp,pts,j)
            if pair is None:
                self.cup_grasps.pop(side,None)
                continue
            i=grasp[0][0]
            self.cup_grasps[side]=grasp[0]
            active.add(i)
            for name,x,F in zip(names,pts,pair):
                self.host.sim.apply_force_at_pos(self.host.sid,self.pad_ids[name],
                    carb.Float3(*map(float,F)),carb.Float3(*map(float,x)),'Force')
        self.loose.update(active)
        for i in list(self.loose):
            if i not in active:
                # Unpowered upright return. Outside the counter, no invisible support.
                p=s.cpos[i];v=s.cv[i];v[2]-=9.81/240;p+=v/240
                s.pitch[i]+=s.pv[i]/240
                if ((-2.339<p[0]<-.423 or .423<p[0]<2.339) and -.0365<p[1]<.6105 and p[2]<=self.lib.CUPS[i][2]):
                    p[2]=self.lib.CUPS[i][2]
                    v[:2]*=max(0.,1.-.43*abs(v[2])/max(np.linalg.norm(v[:2]),1.e-10))
                    v[2]=0.
                    s.pv[i]*=.50
                    if not v.any() and abs(s.pv[i])<1.e-7 and abs(s.pitch[i])<.08:self.loose.remove(i)
            self._release_cup(i,j)


    def _advance_food(self):
        import carb
        s=self.s
        self.grip_rows=[]
        self.cup_contacts=[]
        s.cupF=0.
        # One contact interval per two PhysX substeps with equal-and-opposite
        # impulses. The solver alone advances positions, velocities and work.
        for j in range(6):
            s.A[:,18]=0.
            coupling=[]
            claim=set()
            for side,names in enumerate(self.pads):
                if side in self.cup_grasps or side in self.impl:continue
                p,q=self._tips(names)
                contact=self._contact(side,p,q,claim)
                if contact is None:
                    self.holds.pop(side,None)
                    continue
                i,node,offset,goal,axis,N,depth=contact
                claim.add(i)
                s.free[i]=True
                self.holds[side]=(i,offset,(p+q)*.5)
                A=s.A[i]
                A[14:19]=[goal[0],goal[1],A[2],goal[2],1.]
                coupling.append((names,p,q,node,i,axis,N,depth))
            s.solve(1)
            loads=[]
            for names,p,q,node,i,axis,N,depth in coupling:
                F=s.A[i,19:22].copy()
                if np.linalg.norm(F)>2*.58*N+1e-8:raise RuntimeError("traction bound")
                pair=(-.5*F-N*axis,-.5*F+N*axis)
                for name,point,L in zip(names,(p,q),pair):
                    loads.append((self.pad_ids[name],carb.Float3(*map(float,L)),carb.Float3(*map(float,point))))
                self.grip_rows.append(dict(slot=j,id=s.id[i],index=i,node=node,pads=[p,q],forces_N=pair,applied_N=F,compression_m=depth,normal_N=N,xyz_m=[*s.A[i,:2],s.nodes[i,node,2]]))
            for l in (0,1):
                for handle,force,at in loads:
                    self.host.sim.apply_force_at_pos(self.host.sid,handle,force,at,'Force')
                self._cup_step(2*j+l)
                self._tool_step(2*j+l)
                self.host.sim.simulate(1/240,self.tick*.05+(j*2+l)/240)
                self.host.sim.fetch_results()
    def advance(self):
        from scipy.spatial.transform import Rotation
        s=self.s
        if s.grasp or s.fork:raise RuntimeError('demonstration driver active')
        s.tt=(self.tick+1)/20
        s.snap=s.fall=s.whisk=s.cut_force=0.
        s.cup=None
        s.A[:,22:25]=0
        self.impl_log=[]
        self._advance_food()
        q=Rotation.from_matrix(self.host.read('FrontLeft')[1]).as_quat()
        angle=(math.degrees(2*math.atan2(q[1],q[3]))+180)%360-180
        s.dial=max(0.,min(105.,angle))
        self.lib.complete_material(s,1)
        self.pcm=self.sound.emit(s)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.s.tick==self.tick
        self.snapshot()
    def snapshot(self):
        s=self.s
        next(self.proj)
        out=self.proj.send(plain(measurement(s,self.lib)))
        out.update(dial_deg=s.dial,power_W=s.watts,pan_C=s.wok,contacts=self.contacts())
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        out['pad_contact']=self.grip_rows
        out['assist_N']+=sum(2*x['normal_N'] for x in self.grip_rows)/6.
        out['vessel_contacts']=self.cup_contacts
        out['assist_N']+=sum(sum(np.linalg.norm(f)for f in x['forces_N'])for x in self.cup_contacts)/12.
        out.update(cup_m=s.cpos[:8],pitch_rad=s.pitch[:8],cup_remaining_g=s.rem,water_jug_g=s.jugmass,
            powder_g=s.powder,inflight_g=sum(row[3]for row in s.flow),spill_g=s.spilt,ledger_error_g=s.error())
        out.update(implements=self.impl_log,split=s.separated[s.veg],active_vegetable_ids=np.flatnonzero(s.veg & s.free),
            blade_m=s.blade,knife_work_J=s.knife_work,crush=s.crush,whisk_tip_m=self.whisk_xyz,
            coated_pair_g=s.coat[s.beef].sum(0))
        out['assist_N']+=sum(sum(np.linalg.norm(y) for y in x['reaction']) for x in self.impl_log)/12.
        self.packet=plain(out)
    def target_pose(self):return self.host.read('FrontLeft')[0]
    def sync_display(self):
        if self.tick==self.display:return
        # Populate topology and dynamic vertex attributes from the exact native
        # arrays. Compare current USD-precision values including each shape.
        from pxr import Sdf
        if not hasattr(self,'fields650'):
            self.fields650={}
            self.visible650=set()
            self.last_ign=None
            self.audit650=os.getenv("VALIDATE650")=="1"
        flag='inherited' if self.s.dial>1 else 'invisible'
        if flag!=self.last_ign:
            self.ign.Set(flag)
            self.last_ign=flag
        self.temperatures={'/World':273.15+self.s.room}
        groups=self.make(self.s)
        groups.update(self._tool_meshes())
        incoming=set(groups)
        for name in self.visible650-incoming:self.meshes[name].MakeInvisible()
        for name in incoming-self.visible650:
            if name in self.meshes:self.meshes[name].MakeVisible()
        self.visible650=incoming
        pending=[]
        for name,(p,f,c,T,ids) in groups.items():
            path='/World/Recipe/'+name
            if name not in self.meshes:
                node=self.meshes[name]=G.Mesh.Define(self.host.stage,path)
                node.CreateSubdivisionSchemeAttr('none')
                node.CreateDoubleSidedAttr(True)
                node.MakeVisible()
                attrs=(node.CreatePointsAttr(),node.CreateFaceVertexIndicesAttr(),node.CreateDisplayColorPrimvar('vertex'))
                self.fields650[name]=(attrs,node.CreateFaceVertexCountsAttr(),[None]*4)
            attrs,counts,previous=self.fields650[name]
            if len(f)!=previous[3]:
                pending.append((counts,Vt.IntArray(len(f),3)))
                previous[3]=len(f)
            for i,x in enumerate((np.ascontiguousarray(p,dtype='f'),np.ascontiguousarray(f,dtype='i').ravel(),
                                   np.ascontiguousarray(c,dtype='f'))):
                # Never use array identity here. Some native food buffers are reused in place.
                a=previous[i]
                if a is not None and a.shape==x.shape and np.array_equal(a.view('u4'),x.view('u4')):continue
                pending.append((attrs[i],(Vt.IntArray if i==1 else Vt.Vec3fArray).FromNumpy(x)))
                previous[i]=x.copy()
            if len(p):self.temperatures[path]=273.15+float(np.mean(T))
        if pending:
            with Sdf.ChangeBlock():
                for attr,data in pending:attr.Set(data)
        if self.audit650:
            for key,node in self.meshes.items():
                assert (node.ComputeVisibility()!='invisible')==(key in groups)
                if key not in groups:continue
                p,f,c,T,ids=groups[key]
                assert np.array_equal(np.asarray(node.GetPointsAttr().Get()),np.asarray(p,dtype='f'))
                assert np.array_equal(np.asarray(node.GetFaceVertexIndicesAttr().Get()),np.asarray(f,dtype='i').ravel())
                assert np.array_equal(np.asarray(node.GetFaceVertexCountsAttr().Get()),np.full(len(f),3))
                assert np.array_equal(np.asarray(node.GetDisplayColorPrimvar().Get()),np.asarray(c,dtype='f'))
            assert self.ign.Get()==flag
        self.display=self.tick
    def surface(self):return self.temperatures
