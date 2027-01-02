"""Free, torque-driven MuJoCo bodies with a cohesive-zone cutting law.
All dimensions crossing the MuJoCo boundary are SI. Geometry and servo targets use mm.
"""
import json,math
from collections import defaultdict
import numpy as np
import mujoco as mj
from .geometry import *
from .native import load
import ctypes as ct
collect=load('contact').collect
collect.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]
collect.restype=None
interval=load('contact').interval
interval.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*3
interval.restype=ct.c_int
servos=load('contact').servos
servos.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
servos.restype=None
section=load("contact").section
section.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
section.restype=None
load("contact").useTrays()
DT=.002
G=9.81
DENS=0.97e-6
def name(a):return 'g'+a[0] if isinstance(a,tuple) else a
def fmt(x):return ' '.join('%.10g'%v for v in np.ravel(x))
def box(x,d,ex=''):
    return f'<geom type="box" pos="{fmt(V(x)/1000)}" size="{fmt(V(d)/2000)}" {ex}/>'
# Stiff base under the soft stock. A 40 um constraint margin compensates
# for finite contact compliance at the floor, below the skin roughness.
def tapered_bin():
    # Actual bin section from geometry.vessel. Extrude straight wall sections
    # from the inside bend to the top rim over each flat region.
    meshes="";contact=box([0,0,1.5],[267,112,3],'priority="1" solimp=".972 .997 .0001" margin=".00004"')
    for axis,(width,length) in enumerate([(286.,131.),(131.,286.)]):
        for direction in [-1,1]:
            x=width/2
            verts=[]
            for z,dx in [(3,11),(4,9),(6,8),(52,5.5),(54,5),(55,4),(55,1),(52,.5),(3,6)]:
                for edge in [-1,1]:
                    p=[direction*(x-dx),edge*(length/2-17),z]
                    verts.append(p if not axis else [p[1],p[0],p[2]])
            label="scrap%d%d"%(axis,direction+1)
            meshes+=f'<mesh name="{label}" vertex="{fmt(V(verts)*.001)}"/>'
            contact+=f'<geom type="mesh" mesh="{label}"/>'
    return meshes,contact
def walls(w,d,h):
    return box([0,0,1.5],[w-19,d-19,3],'priority="1" user="10122026" solimp=".972 .997 .0001" margin=".00004"')+''.join(box([s*(w/2-6),0,h/2],[3,d-35,h])+box([0,s*(d/2-6),h/2],[w-35,3,h]) for s in [-1,1])
def bounds(pos,size):return box(pos,size,'contype="2" conaffinity="2"')
def split(group,seam):
    k=int(seam[1])-1
    if seam[2]=='x':
        x=stations(k)[int(seam[3])]
        left=[o for o in group if centre(o)[0]<x]
    elif seam[2]=='y':left=[o for o in group if o.endswith(('q1','q2'))]
    else:left=[o for o in group if o.endswith(('q2','q3'))]
    return tuple(left),tuple(o for o in group if o not in left)
@lru_cache(None)
def parts():return solids()
@lru_cache(None)
def centre(o):return parts()[o].center_mass
@lru_cache(None)
def body(g):
    ms=np.array([parts()[o].volume*DENS for o in g])
    z=np.array([centre(o) for o in g]); c=ms@z/ms.sum()
    inertia=sum((parts()[o].moment_inertia*DENS+m*(np.eye(3)*np.dot(r,r)-np.outer(r,r))) for o,r,m in zip(g,z-c,ms))*1e-6
    return ms.sum(),c,inertia
def tup(g):
    return [V(v) for v in g]
def knifeHull():
    return (box([-6,0,22],[96,1.85,44],'contype="2" conaffinity="2"')+
        ''.join(bounds([x,0,(z+h)/2],[w,t,h-z]) for x,z,h,w,t in [(49,.4,43,14,1.4),(64,1.7,41,16,1.3),(80,5,38,16,1),(94,12,34,12,.85),(104,17,29,8,.5),(110,21,24,6,.16),(-71,20,43,6,18),(-62,21,43,12,13),(-126,20,43,106,18),(-174,18,41,17,20)]))
@lru_cache(None)
def assets():
    r=''
    for o,m in parts().items():
        # use all extreme points in the supporting hull including every low point
        from scipy.spatial import ConvexHull
        p=m.vertices.copy()
        if "_r" in o or "_q" in o:
            for u in stations(int(o[1])-1):p[np.abs(p[:,0]-u)<.045,0]=u
        h=ConvexHull(p)
        r+=f'<mesh name="{o}" vertex="{fmt(p[h.vertices]*.001)}"/>'
    return r
@lru_cache(30)
def compile_world(groups):
    # contact bits: food 1, steel 2, fixtures 3. Metal/food is handled by the edge law.
    world=box([0,0,8],[515,340,16],'priority="2" solimp=".89 .99 .0004"')+box([385,0,10],[244,431,20])
    for j,c in enumerate([A,B]):
        world+=box(c-[0,0,2.5],[218,191,5],f'name="pad{j}"')
    world+=f'<body name="bin" pos="{fmt(BIN*.001)}">{tapered_bin()[1]}</body>'
    world+=f'<body name="block" pos="{fmt(BLOCK*.001)}">'+box([0,0,15],[90,80,30])+''.join(box([0,s*21.5,108.5],[90,37,157])+box([s*36,0,108.5],[17,6,157]) for s in (-1,1))+'</body>'
    world+=box([*WATER[:2],-160],[390,325,14])+box(WATER+[0,0,14],[26,26,28])
    def free(n,m,c,J,geoms):
        return f'<body name="{n}"><freejoint/><inertial mass="{m}" pos="{fmt(c*.001)}" fullinertia="{fmt(J[(0,1,2,0,0,1),(0,1,2,1,2,2)])}"/>{geoms}</body>'
    world+=free('knife',.174,V([-46,0,28]),np.diag([.000028,.00129,.00127]),knifeHull())
    for o,m in [('tub_a',.104),('tub_b',.097)]:
        world+=free(o,m,V([0,0,8]),np.diag([.00037,.00047,.00081]),walls(212,184,29))
    for g in groups:
        world+=free(name(g),*body(g),''.join(f'<geom type="mesh" name="{o}" mesh="{o}" contype="1" conaffinity="1" friction="0.53 0.003 0.003"/>' for o in g))
    return mj.MjModel.from_xml_string(f'''<mujoco><compiler inertiafromgeom="false" balanceinertia="true"/>
    <option timestep="{DT}" cone="elliptic" iterations="16" tolerance="1e-9" integrator="implicitfast"/>
    <default><geom friction=".72 .001 .0002" contype="3" conaffinity="3" solref=".004 1" solimp=".55 .9 .0006" condim="6"/></default>
    <asset>{assets()}{tapered_bin()[0]}</asset><worldbody>{world}</worldbody></mujoco>''')
@lru_cache(None)
def plane(seam):
    pp=[p for p in model() if p.seam==seam]
    axis='xyz'.index(seam[2])
    # all samples from one side, including perimeter
    pp=[p for p in pp if p.n[:,axis].mean()>0]
    p=np.vstack([p.p for p in pp])
    a=np.zeros(len(p));i=0
    for f in pp:
        x,y,z=f.p[f.f].transpose(1,0,2)
        w=np.linalg.norm(np.cross(y-x,z-x),axis=1)/6
        for ii in f.f.T:np.add.at(a,i+ii,w)
        i+=len(f.p)
    mat=anatomy(p,int(seam[1])-1)
    K=np.choose(mat-10,[320,117,340,185,77,150])
    bins=np.linspace(-25,25,251)
    # expected specific fracture work in J/m2
    return p,a,mat,K,float(a@K*1e-6)
@lru_cache(None)
def quadrature(s):
    p,a,_,k,E=plane(s)
    return next(g.owner for g in model() if g.seam==s),np.ascontiguousarray(np.column_stack((p,a,k)),dtype='d'),E
def ordered():
    for c in ['c1','c2']:
        yield c+'x1';yield c+'x8'
    for c in ['c1','c2']:
        for j in range(2,8):yield c+'x'+str(j)
        for t in ['y','zm','zp']:yield c+t
def initial():
    return tuple(tuple(o for o in parts() if o.startswith('c'+str(i))) for i in [1,2])
def refine(groups,s):
    a=next(g for g in groups if any(p.owner in g and p.seam==s for p in model()))
    l,r=split(a,s)
    assert l and r
    return tuple(g for g in groups if g!=a)+(l,r),a,l,r
def warm():
    g=initial();compile_world(g)
    for s in ordered():
        quadrature(s)
        g,*_=refine(g,s);compile_world(g)
def limited(x,maxval):
    return x*min(1.,maxval/(1.e-15+np.sqrt(x@x)))
def quat(R):return np.roll(Rotation.from_matrix(R).as_quat(),1)
def attitude(a,b):
    q=np.empty(4);r=np.empty(3)
    mj.mju_mat2Quat(q,(a@b.T).reshape(9));mj.mju_quat2Vel(r,q,1.)
    return r
def cross(a,b):
    out=np.empty(3);mj.mju_cross(out,a,b);return out
def low(g,R=I):return min((parts()[o].vertices@R[2]).min() for o in g)
class Host:
    def __init__(self):
        self.groups=initial();self.outlet=WATER.copy()
        self.broken={};self.work=defaultdict(float);self.tick=0
        self.target={};self.gravity=G
        self.temp={o:np.array([18.+.3*(o[1]=='2'),17.3+.3*(o[1]=='2'),17.+.3*(o[1]=='2')]) for o in parts()}
        self.temp.update({o:np.array([t,t,t],float) for o,t in [('knife',20.8),('tub_a',21.5),('tub_b',21.35),('board',21.4),('sink',20.6),('bin',21.2),('block',21.3)]})
        self.film=defaultdict(float);self.loss=defaultdict(float);self.vapour=0.;self.drain=0.;self.residue=0.;self.tap=0.;self.wash=defaultdict(float)
        self.tare=[None,None];self.loads=[0.,0.];self.raw=[0.,0.];self.pan_mass=[.104,.097]
        self.press=0.;self.strokes=[];self.loaded={};self.cut=None
        self.switch(self.groups)
        knife_R=rot('y',math.degrees(math.atan(8.92/181)))@rot('x',90)
        starts={'knife':(V([28,-97,16.-(points('knife')@knife_R[2]).min()]),knife_R),'tub_a':(A,I),'tub_b':(B,I)}
        for i,g in enumerate(self.groups):
            from scipy.spatial import ConvexHull
            vertices=np.vstack([parts()[o].vertices for o in g])
            cm=body(g)[1]
            faces=ConvexHull(vertices)
            candidate=np.flatnonzero(faces.equations[:,2]<-.9)
            for face in candidate[np.argsort(faces.equations[candidate,2])]:
                normal=-faces.equations[face,:3]
                a,b,c=vertices[faces.simplices[face]]
                l,r,_=np.linalg.solve(np.array([b-a,c-a,normal]).T,cm-a)
                if l>=0 and r>=0 and l+r<=1:break
            tangent=np.cross([0.,1.,0.],normal)
            tangent/=np.linalg.norm(tangent)
            R=rot('z',[-5,3][i])@V([tangent,np.cross(normal,tangent),normal])
            starts[name(g)]=(V([18-i*40,49+70*i,16-low(g,R)]),R)
        for n,(p,R) in starts.items():
            self.d.body(n).xfrc_applied[:]=0
            self.d.joint(self.m.body(n).jntadr[0]).qpos[:]=np.r_[p*.001,quat(R)]
        mj.mj_forward(self.m,self.d)
        self.start_mass=sum(body(g)[0] for g in self.groups)*1000
    def switch(self,groups):
        # Only topology changes here. Both children inherit the exact rigid transform
        # and twist about the SAME material origin. No positioning at service.
        m=compile_world(groups);d=mj.MjData(m)
        if hasattr(self,'d'):
            d.time=self.d.time
            for i in range(1,m.nbody):
                if not m.body_jntnum[i]:continue
                n=m.body(i).name
                src=self.ids[n[1:]] if n.startswith('g') else self.ids[n]
                j=m.body_jntadr[i];k=self.m.body_jntadr[src]
                d.joint(j).qpos[:]=self.d.joint(k).qpos
                d.joint(j).qvel[:]=self.d.joint(k).qvel
        self.m=m;self.d=d;self.groups=groups
        self.ids={o:m.body(name(g)).id for g in groups for o in g}
        self.ids.update({n:m.body(n).id for n in ['knife','tub_a','tub_b']})
        self.names=[m.body(i).name or 'worktop' for i in range(m.nbody)]
        self.gnames=[m.geom(i).name or self.names[m.geom_bodyid[i]] for i in range(m.ngeom)]
        self.pads=[m.geom(f'pad{i}').id for i in range(2)]
        self.labels=sorted(set(self.gnames))
        self.labelid=V([self.labels.index(n) for n in self.gnames],np.int32)
        assert len(self.labels)<=64 and self.pads[1]==1+self.pads[0]
        self.Q=m.body_iquat
        mj.mj_forward(m,d)
    def group(self,o):return next(g for g in self.groups if o in g)
    def pose(self,o):
        j=self.ids[o]
        return self.d.xpos[j]*1000,self.d.xmat[j].reshape(3,3).copy()
    def state(self):
        return {n:dict(p_mm=self.d.xpos[i]*1000,R=self.d.xmat[i].reshape(3,3).copy(),twist=self.d.cvel[i].copy(),com_mm=self.d.xipos[i]*1000,mass_kg=self.m.body_mass[i])
                for i,n in enumerate(self.names) if self.m.body_jntnum[i]}
    def servo_targets(self,goals):
        m,d=self.m,self.d
        n=len(goals)
        target=np.empty((25,n,18));bodies=np.empty((n,2),dtype=np.int32)
        rows=np.empty((25,n,10))
        names=[]
        for a,(o,u,T,p,R,rv,W) in enumerate(goals.values()):
            i=self.ids[o]
            names.append(o);bodies[a]=i,int(o=='knife')
            c=W@m.body_ipos[i]
            target[:,a,:3]=(u+(p-u)*(np.arange(1,26)[:,None]/25))*.001+c
            target[:,a,3:6]=(p-u)*.02+np.cross(rv*20,c)
            target[:,a,6:9]=rv*20
            target[:,a,9:]=W.reshape(25,9)
        return names,bodies,target,rows
    def free_interval(self,goals,pairs,loads,sub):
        m,d=self.m,self.d
        names,bodies,target,rows=self.servo_targets(goals)
        n=len(names)
        result=interval(m._address,d._address,self.labelid.ctypes.data,pairs.ctypes.data,self.pads[0],
               loads.ctypes.data,n,bodies.ctypes.data,target.ctypes.data,rows.ctypes.data)
        if result!=25 or not np.isfinite(rows).all():raise RuntimeError(('bad wrench',self.tick,result))
        if sub is not None:
            sub.extend([[(o,r[:3],r[3:6],r[6:9],r[9]) for o,r in zip(names,step)] for step in rows])
        for a,o in enumerate(names):
            r=rows[:,a]
            self.forces[o]=[r[:,3:6].mean(0),r[:,6:9].mean(0),r[:,9].sum(),np.linalg.norm(r[:,3:6],axis=1).max(),np.linalg.norm(r[:,6:9],axis=1).max(),r[-1,:3].copy()]
        self.offset=24
    def advance(self,cmd,before=None,after=None,wait_flow=None,batch=None):
        self.contacts={};self.forces={};self.events=[];self.press=0.;self.fractures=[]
        self.active=cmd.get('guide')
        self.jet=cmd.get('jet',0.)
        goals={}
        for o,(p,R) in cmd.get('drive',{}).items():
            i=self.ids[o]
            if i in goals:continue
            u,T=self.target.get(o,self.pose(o))
            rv=attitude(R,T)
            goals[i]=(o,u,T,p,R,rv,Rotation.from_rotvec(np.arange(1,26)[:,None]/25*rv).as_matrix()@T)
        self.target=cmd.get('drive',{}).copy()
        self.acted=list(self.target)
        loads=np.zeros(2); pairs=np.zeros((64,64,12))
        accelerated=(not self.active or self.active in self.broken) and (batch is not None or (before is None and after is None))
        if accelerated:self.free_interval(goals,pairs,loads,batch)
        fast_guided=not accelerated and batch is not None
        if fast_guided:names,bodies,target,rows=self.servo_targets(goals)
        for step in range(0 if accelerated else 25):
            self.offset=step
            self.wrench_log=[]
            d,m=self.d,self.m
            d.xfrc_applied[:]=0
            self.edge(cmd.get('guide'))
            if fast_guided:
                servos(m._address,d._address,len(names),bodies.ctypes.data,target[step].ctypes.data,rows[step].ctypes.data)
                for o,i,r in zip(names,bodies[:,0],rows[step]):
                    self.record(o,r[3:6],r[6:9],r[:3],d.cvel[i])
            for o,u,T,p,R,rv,trajectory in (() if fast_guided else goals.values()):
                i=self.ids[o]
                alpha=(step+1)/25
                xy=u+(p-u)*alpha
                W=trajectory[step]
                v=d.cvel[i];J=d.ximat[i].reshape(3,3)
                actual=d.xmat[i].reshape(3,3)
                c=W@m.body_ipos[i]
                spd=(p-u)*.02+cross(rv*20,c)
                kn=o=='knife'
                w=178. if kn else 150.
                ma=m.body_mass[i]
                f=limited(ma*((xy*.001+c-d.xipos[i])*w**2+(spd-v[3:])*(1.78*w)+V([0,0,G])),32 if kn else 220*ma)
                wr=198 if kn else 173
                ang=attitude(W,actual)*wr**2+(rv*20-v[:3])*wr*1.75
                tau=limited(J@(m.body_inertia[i]*(J.T@ang)),2.1 if kn else .36)
                d.xfrc_applied[i,:3]+=f;d.xfrc_applied[i,3:]+=tau
                self.record(o,f,tau,d.xipos[i],v)
            if before:before(self)
            mj.mj_step(m,d)
            if after:after(self)
            collect(d._address,self.labelid.ctypes.data,pairs.ctypes.data,step,self.pads[0],loads.ctypes.data)
            if self.cut:
                self.gather(pairs);pairs.fill(0);self.divide(self.cut,goals);self.cut=None
                if fast_guided:names,bodies,target,rows=self.servo_targets(goals)
        mj.mj_forward(self.m,self.d)
        self.gather(pairs)
        self.raw=loads/(25*G)*1000
        self.loaded=self.supports()
        if wait_flow:self.jet=wait_flow()
        self.thermal()
        for j in range(2):
            self.loads[j]=round(self.raw[j],1)
            if cmd.get('zero') and self.tare[j] is None and abs(self.loads[j]-self.pan_mass[j]*1000)<.3:
                self.tare[j]=self.loads[j]
        self.tick+=1
    def record(self,o,f,t,p,v):
        if getattr(self,"record_substeps",False):self.wrench_log.append((o,p.copy(),f.copy(),t.copy(),DT*(f@v[3:]+t@v[:3])))
        rec=self.forces.setdefault(o,[np.zeros(3),np.zeros(3),0.,0.,0.,None])
        rec[0]+=f*.04;rec[1]+=t*.04;rec[2]+=DT*(f@v[3:]+t@v[:3]);rec[3]=max(rec[3],math.sqrt(f@f));rec[4]=max(rec[4],math.sqrt(t@t));rec[5]=p.copy()
    def gather(self,pairs):
        for a,b in zip(*np.nonzero(pairs[:,:,0])):
            n1,n2=self.labels[a],self.labels[b]
            r=pairs[a,b]
            key=n1+'|'+n2
            if key in self.contacts:
                old=self.contacts[key]
                if old[2]>r[2]:
                    r[2]=old[2];r[4:7]=old[4];r[7:10]=old[5]
                r[:2]+=old[:2];r[10]=old[6];r[3]=min(r[3],old[3])
            self.contacts[key]=[*r[:4],r[4:7].copy(),r[7:10].copy(),*r[10:]]
        if 'knife|world' in self.contacts:self.press=max(self.press,20*self.contacts['knife|world'][0])
    def contact(self,a,b,p,N,S,gap,normal):
        key='|'.join(sorted([a,b]))
        rec=self.contacts.get(key)
        if rec is None:
            rec=self.contacts[key]=[0.,0.,0.,0.,None,None,self.offset,self.offset]
        rec[0]+=N*DT;rec[1]+=S*DT;rec[3]=min(rec[3],gap);rec[7]=self.offset
        if N>rec[2]:rec[2]=N;rec[4]=p.copy();rec[5]=normal.copy()
    def edge(self,s):
        if not s or s in self.broken:return
        o,samples,budget=quadrature(s)
        i,j=self.ids[o],self.ids['knife']
        P,R=self.pose(o); H,Q=self.pose('knife')
        # Blade normal relative to material and actual flat edge limits
        T=Q.T@R;axis='xyz'.index(s[2])
        if abs(T[1,axis])<.9995 or Q[2,2]<.999:return
        shift=Q.T@(P-H)
        row=np.empty(7)
        section(samples.ctypes.data,len(samples),T.ctypes.data,shift.ctypes.data,row.ctypes.data)
        left,right,lo,hi,offset,resist,centroid=row
        if offset>1.05 or left< -54.4 or right>44 or hi<=0 or lo>1.2:return
        # Work is dissipated only on virgin area swept on descent.
        h0=self.broken_depth.get(s,-100.) if hasattr(self,'broken_depth') else -100.
        if not hasattr(self,'broken_depth'):self.broken_depth={}
        h=hi
        friction=.48*min(1,h/2.)
        if h<h0-.04:resist=0.
        N=min(13.,resist+friction)
        hit=(H+Q[:,0]*centroid)*.001
        d=self.d
        direction=Q[:,2]
        # External counterhold through the cut line. Limit the unbalanced load
        # seen by the delicate stock to an additional 1.2 m/s². This is a force,
        # not an equality constraint. Both edge and support work are recorded.
        reaction=min(13.,max(0,N-self.m.body_mass[i]*1.2))*direction
        arm=hit-d.xipos[i]
        torque=cross(arm,reaction)
        d.xfrc_applied[i,:3]+=reaction
        d.xfrc_applied[i,3:]+=torque
        self.record('bear_'+s,reaction,torque,d.xipos[i],d.cvel[i])
        for ix,sg in [(i,-1),(j,1)]:
            f=direction*(sg*N)
            d.xfrc_applied[ix,:3]+=f
            d.xfrc_applied[ix,3:]+=cross(hit-d.xipos[ix],f)
        self.contact('edge',s,hit,N,friction,-h*.001,direction)
        self.press+=N*.04
        if h>h0:
            delta=h-max(h0,0)
            self.work[s]+=resist*delta*.001
            self.broken_depth[s]=h
            self.events.append(('shear',self.offset,hit,resist*delta))
        self.fractures.append([s,self.offset,lo,hi,N,self.work[s],budget,float(offset),float(T[1,axis])])
        if lo>=-.20 and self.work[s]>=.78*budget and N>.1:
            self.cut=s
    def divide(self,s,goals):
        g,old,l,r=refine(self.groups,s)
        self.broken[s]=[self.tick+1,self.offset,self.work[s],l,r]
        self.events.append(('break',self.offset,self.d.xpos[self.ids['knife']].copy(),self.work[s]))
        p,a,rg,K,E=plane(s)
        smeared=a.sum()*.000015
        self.residue+=smeared
        for side in (l,r):
            hit={p.owner for p in model() if p.seam==s and p.owner in side}
            for o in hit:
                self.loss[o]+=smeared/(2*len(hit))
                self.temp[o][1]+=.15*self.work[s]/(len(hit)*2*body((o,))[0]*3800)
        self.switch(g)
    def supports(self):
        q={}
        for key,c in self.contacts.items():
            if c[0]<1e-7 or c[7]<22:continue
            a,b=key.split('|')
            if a in parts():q.setdefault(a,[]).append(b)
            if b in parts():q.setdefault(b,[]).append(a)
        return q
    def thermal(self):
        dt=.05
        # intercepted 13.5 C jet, film drains and evaporates. Two-node flesh and rind plus core.
        if self.jet:
            ml=self.jet*dt; self.tap+=ml;dest=None
            for g in self.groups:
                p,R=self.pose(g[0])
                xyz=R.T@((self.outlet-p)*[1,1,0])
                if 0<p[2]<self.outlet[2]:
                    X=xyz[0];Y=xyz[1]
                    if stations(int(g[0][1])-1)[0]<=X<=stations(int(g[0][1])-1)[-1] and abs(Y)<17:
                        best=1e10
                        for o in g:
                            delta=(p+R@centre(o))-self.outlet
                            distance=delta[0]**2+delta[1]**2-.09*delta[2]
                            if distance<best:dest=o;best=distance
                        self.impact_z=p[2]+float(profile(X,pi/2,int(g[0][1])-1)[1])
                        break
            h,Q=self.pose('knife')
            local=Q.T@(self.outlet-h)
            if abs(Q[2,2])>.9 and -58<local[0]<114 and abs(local[1])<5 and h[2]<210:dest='knife';self.impact_z=h[2]+float(np.interp(local[0],[-58,35,79,114],[44,44,41,22]))
            self.intercept=dest;kept=0.
            if dest:
                intercepted=ml*min(1.,(.45 if dest=='knife' else .94))
                self.wash[dest]+=intercepted
                kept=min(intercepted*.009,max(0,.045-self.film[dest]))
                self.film[dest]+=kept
                self.temp[dest][0]+=(13.5-self.temp[dest][0])*(1-math.exp(-intercepted*(.009 if dest=='knife' else .043)))
                if dest=='knife':
                    loss=self.residue*(1-math.exp(-.065*intercepted))
                    self.drain+=loss;self.residue-=loss
            self.drain+=ml-kept
            self.temp['sink'][0]+=.0024*(13.5-self.temp['sink'][0])
            self.events.append(('flow',0,self.outlet*.001,self.jet*(1.25 if dest else .75)))
        for o,t in self.temp.items():
            if o in parts():
                mass=body((o,))[0]
                cs=mass*3800
                area=parts()[o].area*1e-6
                air=8*area*(21.6-t[0])
                surface,mid,core=t
                q=.47*area/.003*(mid-surface);q2=.47*area/.005*(core-mid)
                e=min(self.film[o],dt*area*.032)
                if o in self.loaded:
                    u=next((u for u in self.loaded[o] if u in self.temp), 'board')
                    flow=dt*.034*(self.temp[u][0]-surface)
                    self.temp[u][0]-=flow/450
                else:flow=0.
                t[0]+=((air+q)*dt+flow-e*2300)/(.18*cs)
                t[1]+=(q2-q)*dt/(.52*cs)
                t[2]-=q2*dt/(.30*cs)
            else:
                t[0]+=(21.6-t[0])*.00013
                e=min(self.film[o],dt*.00038)
            self.film[o]-=e;self.vapour+=e
