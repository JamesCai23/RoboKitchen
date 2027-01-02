"""Twin hand presses, force-limited handling and coupled contact solve (m, kg, s).
PhysX owns every dynamic transform in Kit. Euler is used only for the CPU preflight.
"""
from .orchard import *
from .channel import CoreContact, origins
import json,sys,math
from pathlib import Path
from functools import lru_cache
DT=1/240
G=9.81
PROBE_K=A([2750.,1850.,6220.,5300.])
def encode(o):
    return json.dumps(o,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist(),allow_nan=False)
def save(path,o):
    Path(path).write_text(encode(o)+'\n')
def limit(v,maximum):
    size=np.sqrt((v*v).sum(axis=1))
    return v*np.minimum(1,maximum/(size+1e-20))[:,None]

@lru_cache(None)
def inventory():
    items=[]
    for f in range(4):
        for j,geom in enumerate(fruit(f)):
            vol,c=volume(geom)
            rho=[810,920,850,959][f] if j<8 else 960
            items.append((names[f]+(('_w%d'%j if j<8 else '_plug%d'%(j-8)) if f<2 else ''),
                          geom,BASE[f],vol*rho,c,.026 if j<8 else .023))
    for k in range(2):
        items.append(('corer'+str(k),press(0),[X[k],.219,0],.185,A([0,0,.089]),.052))
    for k in range(2):
        items.append(('knife'+str(k),press(1+k),[X[k],-.18,0],.132,A([0,0,.012]),.043))
    for k in range(2):
        items.append(('lid'+str(k),cover(k),[BX[k],.134,-.007],.097,A([0,0,.003]),.098))
    items.append(('drawer',vessel(True),[DX,.106,-.016],.31,A([0,0,.026]),.092))
    return items
NW=np.r_[0:8,10:18]
PL=np.r_[8:10,18:20]
COR=np.r_[22:24]
KN=np.r_[24:26]
LID=np.r_[26:28]
DR=28
N=29
# Torque-controlled lower section resting fully against the tray.
def on_side(f,j):
    ang=angles(f)[j]
    r=A([np.cos(ang),np.sin(ang),0])
    return A([[0,0,1],r,[-r[1],r[0],0]])

class Task:
    def __init__(self,case='positive'):
        self.case=case
        self.tick=0
        self.ids=[r[0] for r in inventory()]
        self.mass=A([r[3] for r in inventory()])
        self.I=self.mass*A([r[5]**2 for r in inventory()])
        self.C=A([r[4] for r in inventory()])
        self.cloud=[np.concatenate([q.reshape(-1,3) for _,q,*_ in r[1]])-r[4] for r in inventory()]
        self.contact_points=[z[::5] for z in self.cloud]
        for i in NW:
            j=i%10
            q=on_side(i//10,j)[2]
            z=self.cloud[i]
            self.contact_points[i]=np.vstack((z[::10],z[(z@q).argmin()]))
        self.p=A([r[2] for r in inventory()])+self.C
        self.v=np.zeros_like(self.p)
        self.om=self.v.copy()
        self.rot=np.tile(np.eye(3),(N,1,1))
        self.reset=self.p.copy()
        self.cap=A([3.8]*20+[10.,10.]+[42.,42.,62.,62.]+[16.,16.,20.])
        self.temp=np.tile(A([18.5]*10+[17.3]*10+[17.8,18.1,20.8,20.7,21,21,21.2,21.3,21.7])[:,None],(1,4))
        self.temp[:22]+=A([.59,-.14,-.32,.16])
        self.evap=np.zeros(N)
        self.wet=np.zeros(N)
        self.input=self.mass[:22].sum()
        self.stage=[]
        self.damage=np.zeros((2,9))
        self.energy=np.zeros((2,9))
        self.severed=np.zeros((2,9),bool)
        self.extracted=np.zeros(2,bool)
        self.clips=np.zeros((2,2),bool)
        self.compression=np.zeros(4)
        self.indent=np.zeros(4)
        self.compliance=np.zeros(4)
        self.chosen=[]
        self.work=np.zeros(N)
        self.peak=np.zeros(N)
        self.peakT=np.zeros(N)
        self.peakContact=np.zeros(4)
        self.events=[]
        self.errors=[]
        self.support=np.zeros(N)
        self.taps=[]
        self.ordered={}
        self.counts=np.zeros(3,int)
        self.cut_load=np.zeros(4)
        self.channel=CoreContact(self)
        self.limits=[]
    def probe(self,name,t):
        # Four pairs of opposing pads, each pair closing under 3 N.
        K=PROBE_K
        load=3.0 if name=='compare' else 0.
        old=self.indent.copy()
        self.indent+=DT*(load-K*self.indent)/96.
        self.compression=K*self.indent
        if load:
            self.compliance=np.maximum(self.compliance,self.indent/load)
            if t<.15:self.sound('press',0,np.sum((self.indent-old)*load))
        if name=='select' and not self.chosen:
            for f in [0,1]:
                pair=[f,f+2]
                pick=pair[int(np.argmax(self.compliance[pair]))]
                if self.case=='wrong' and f==0:pick=f+2
                self.chosen.append(pick)
            if self.case=='wrong':
                # Same start, wrong routing of the apple corer to the hard fruit
                for label,n,ix,a,b,*_ in self.stage:
                    if 22 in ix:
                        for q in [a,b]:
                            if q[22,1]<.01:q[22,:2]=BASE[2,:2]
    def sound(self,kind,x,J):
        if J>1.e-8:self.taps.append((self.sub,kind,float(x),float(J)))
    def contacts(self,name,F):
        self.cut_load[:]=0
        for f in [0,1]:
            for k,tool in enumerate((22+f,24+f)):
                edge=self.p[tool]-self.C[tool]
                if np.linalg.norm(edge[:2]-BASE[f,:2])>.00065:continue
                if k and not self.extracted[f]: continue
                if not k and self.severed[f,0]:continue
                if edge[2]>H[f]+.008 or self.v[tool,2]>.015:continue
                for j in (range(1,9) if k else [0]):
                    if self.severed[f,j]:continue
                    height=H[f]+(.0035+.00075*np.cos(j*5+f) if k else 0.)
                    depth=height-edge[2]
                    if depth<=0:continue
                    # Rate-dependent cutting, higher fracture energy through skin
                    skin=depth<.0022 or edge[2]<.0014
                    length=.026 if k else 2*pi*R+2*R
                    toughness=(106 if f==0 else 82)*(1.75 if skin else 1.)*(1+.054*np.cos(2*j+f))
                    resistance=length*(toughness+90*max(0,-self.v[tool,2]))
                    drive=max(0,-F[tool,2]+self.mass[tool]*G)
                    normal=min(resistance,drive+self.mass[tool]*max(0,-self.v[tool,2])/DT/(8 if k else 1))
                    F[tool,2]+=normal
                    idx=f*10+((j-1)%8)
                    if k:
                        F[idx,2]-=.5*normal
                        F[f*10+(j-2)%8,2]-=.5*normal
                    else:F[f*10:f*10+10,2]-=normal*self.mass[f*10:f*10+10]/self.mass[f*10:f*10+10].sum()
                    self.cut_load[tool-22]+=normal
                    dd=max(0,min(depth,height)-self.damage[f,j])
                    if dd>0 and normal>.02:
                        work=normal*dd
                        self.energy[f,j]+=work
                        self.damage[f,j]+=dd
                        self.sound('slice' if k else 'bore',X[f],work)
                        affected=A([idx]) if k else np.arange(f*10,f*10+10)
                        self.temp[affected,1]+=work*.35/(len(affected)*self.mass[affected]*930)
                        self.temp[tool,3]+=work*.65/(self.mass[tool]*150)
                        self.wet[affected]+=dd*length*.003/len(affected)
                    if self.damage[f,j]>=height-.00008 and self.energy[f,j]>.70*length*height*(85 if f==0 else 68):
                        self.severed[f,j]=True
                        self.events.append([self.tick,'fracture',f,j,edge[2],self.energy[f,j]])
        self.peakContact=np.maximum(self.peakContact,self.cut_load)
    def thermal(self):
        T=self.temp
        # Exposed rind, flesh, internal tissue, support end. Lateral conduction.
        dT=(21.9-T)*A([.004,.0004,.0001,.002])
        flux=np.diff(T,axis=1)*.014
        dT[:,:3]+=flux
        dT[:,1:]-=flux
        dT[:,3]+=(self.support>0)*.019*(21.4-T[:,3])
        evap=self.wet*.014*.05
        self.evap+=evap
        self.wet-=evap
        dT[:,1]+=np.minimum(self.wet*3800,.018)*(21.9-T[:,1])-evap*2.4e6/(.05*self.mass*930)
        T+=.05*dT
    def substep(self,name,ix,goal,qref,engine):
        p,v,m,C=self.p,self.v,self.mass,self.C
        self.probe(name,(self.tick-4)*.05)
        active=np.zeros(N,bool)
        active[ix]=True
        # Force at COM, critically damped translational and rotational effort
        accel=105**2*(goal-p)-186*v
        accel[:,2]+=G
        if name=='separate':accel[PL,2]=-2.0
        # Only commanded axes carry a servo torque. Equal orientations
        # have exactly zero log rotation, with full damping still active.
        tau=np.zeros_like(p)
        if len(ix):
            rot=self.rot[ix]
            desired=qref[ix]
            error=0. if np.array_equal(desired,rot) else Rot.from_matrix(desired@rot.transpose(0,2,1)).as_rotvec()
            tau[ix]=limit(self.I[ix,None]*(3100*error-96*self.om[ix]),.096)
        F=limit(accel*m[:,None],self.cap)
        F[~active]=0
        # No transport through intact interfaces
        if name in ['open','fan','separate'] and not self.extracted.all():raise RuntimeError('core not extracted')
        if name in ['open','fan'] and not self.severed.all():raise RuntimeError(('incomplete fracture',self.damage,self.energy))
        self.external=F.copy()
        self.peak=np.maximum(self.peak,np.linalg.norm(self.external,axis=1))
        self.peakT=np.maximum(self.peakT,np.linalg.norm(tau,axis=1))
        self.work+=DT*((self.external*v).sum(1)+(tau*self.om).sum(1))
        self.contacts(name,F)
        if name in ('bore','pierce','extract','withdraw','deposit','strip','rack',
                    'rest_corer','separate','cores','channels','grip_knife','index','slice','finish_cut'):
            self.channel.act(self,F,tau,DT)
        # Hybrid complementarity: actual unilateral normals against the board,
        # bin floors, lid rim and runner. Native integrator takes the impulse as force.
        # Same force law, with a native specialization only on the flat board.
        fast=False
        if engine is not None and self.tick<229 and not active[DR]:
            normal=np.empty(N);friction=np.empty((N,2))
            fast=engine.board(self,F,normal,friction)
        if fast:
            self.clips[:]=False
            engine.board_steps+=1
        else:
            bottom=p[:,2]-C[:,2]
            floor=np.zeros(N)
            floor[26:]=-.016
            stick=np.zeros((N,2))
            in_box=(abs(abs(p[:,0])-.442)<.132)&(abs(p[:,1]-BY)<.106)
            floor[:22][in_box[:22]]=-.011
            if self.case=='included' and in_box[9] and p[9,2]<.087:
                heights=[]
                for h in (1,2):
                    surface=self.cloud[h]@self.rot[h].T+p[h]
                    near=surface[np.sum((surface[:,:2]-p[9,:2])**2,axis=1)<R*R]
                    if len(near):heights.append(near[:,2].max())
                if heights:floor[9]=max(heights)
            for i in NW:
                if abs(self.rot[i,2,2])<.999 and p[i,2]<.062:
                    bottom[i]=p[i,2]+(self.contact_points[i]@self.rot[i,2]).min()
            for i in [20,21]:
                if (abs(p[i,0]-p[DR,0])<.13 and abs(p[i,1]-p[DR,1])<.09):
                    floor[i]=p[DR,2]-C[DR,2]+.005
                    stick[i]=v[DR,:2]
            for j,i in enumerate(LID):
                b=int(p[i,0]>0)
                d=p[i,:2]-[BX[b],BY]
                if max(abs(d))<.003:
                    floor[i]=.030
                    gap=bottom[i]-floor[i]
                    if gap<.006 and v[i,2]<0 and not self.clips[j].all():
                        F[i,2]+=min(2.7,max(0,-F[i,2]))
                    if gap<.00015 and -F[i,2]>3:
                        for a,s in enumerate([-1,1]):
                            if abs(d[0]+s*.00012)<.001 and abs(d[1])<.003 and not self.clips[j,a]:
                                self.clips[j,a]=True
                                self.events.append([self.tick,'latch',j,a,b,-F[i,2]])
                                self.sound('snap',p[i,0],.011)
                    if self.clips[j].any() and F[i,2]>7:self.clips[j,:]=False
                else:
                    bottom[i]-=.009
                    self.clips[j,:]=False
            gap=bottom-floor
            predicted=v[:,2]+DT*(F[:,2]/m-G)
            normal=(np.maximum(0,-gap/DT-predicted)*m/DT)
            # Locked rim and rail support have dry and wet friction.
            F[:,2]+=normal
            slip=v[:,:2]+DT*F[:,:2]/m[:,None]-stick
            friction=limit(-slip*m[:,None]/DT,normal*np.where(self.wet>0,.34,.52))
        if name=='separate':
            for i in PL:
                work=max(0.,-friction[i]@v[i,:2])*DT
                self.sound('rub',p[i,0],work)
                self.temp[i,3]+=work*.5/(m[i]*930)
        if active[DR]:
            friction[DR]=limit(friction[DR:DR+1],np.array([.53]))[0]
            self.sound('rail',DX,np.linalg.norm(friction[DR])*abs(v[DR,1])*DT)
        F[:,:2]+=friction
        for i in [20,21]:
            if not fast and floor[i]<0:
                # two fruit and carriage share tangential impulse
                F[i,:2]-=.64*friction[i]
                F[DR,:2]-=.36*friction[i]
                friction[i]*=.36
        hits=np.where((normal>.01)&(v[:,2]<-.015))[0]
        for i in hits:self.sound('impact',p[i,0],.5*m[i]*v[i,2]**2)
        self.support=normal
        self.shear=friction
        if name in ('slice','finish_cut','knife_up'):
            self.cut_load[2:]+=normal[KN]
        # Isotropic effective inertia. Contact friction dissipates residual spin.
        tau-=self.om*self.I[:,None]*np.where(normal>0,90.,0.)[:,None]
        self.torque=tau
        self.net=F
        if engine is None:
            self.v+=DT*(F/m[:,None]-[0,0,G])
            self.p+=DT*self.v
            self.om+=DT*tau/self.I[:,None]
            self.rot=Rot.from_rotvec(self.om*DT).as_matrix()@self.rot
        else:engine.integrate(self,F,tau)
    def measure(self):
        p=self.p
        groups={}
        err=0.
        valid=0
        for j,x in enumerate(BX):
            for f in range(2):
                w=[]
                for i in range(f*10,f*10+8):
                    if abs(p[i,0]-x)>.132 or self.support[i]<=0.001:continue
                    z=self.cloud[i]@self.rot[i].T+p[i]
                    if (np.max(abs(z[:,0]-x-(f-.5)*.129))<.061 and np.max(abs(z[:,1]-BY))<.1007 and
                        z[:,2].max()<.030 and z[:,2].min()>=-.0112 and self.severed[f].all()):
                        w.append(self.ids[i])
                groups['box_'+'ab'[j]+'_'+['apple','pear'][f]]=w
            valid+=int(len(w)==4)
        groups['drawer']=[self.ids[i] for i in [20,21] if self.support[i]>0 and max(abs(p[i,:2]-p[DR,:2])/[.089,.049])<1 and p[i,2]<.06]
        values=dict(whole_count=int(2+sum(~self.severed[:,0])),selected_ripe_count=sum(f<2 for f in self.chosen),
            extracted_cores=self.extracted.sum(),joined_cuts=(~self.severed[:,1:]).sum(),
            wedge_count=sum(sum(s[1:]&np.roll(s[1:],-1))*int(s[0]) for s in self.severed),
            knife_N=self.cut_load[2:].sum(),corer_N=self.cut_load[:2].sum(),
            balance_error_g=abs((self.mass[:22]-self.evap[:22]).sum()+self.evap.sum()-self.input)*1000,
            core_on_food_g=sum(1000*self.mass[i] for i in PL if p[i,2]-self.C[i,2]<.030 and abs(abs(p[i,0])-.442)<.137 and abs(p[i,1]-BY)<.107),
            spare_cuts=sum(self.damage[f,0]>0 and self.chosen[f]>=2 for f in range(len(self.chosen))))
        for j,b in enumerate('ab'):
            seated=[i for i in LID if np.linalg.norm(p[i,:2]-[BX[j],BY])<.002]
            values['lid_'+b+'_clips']=sum(self.clips[i-26].sum() for i in seated)
            values['lid_'+b+'_gap_mm']=min([abs(p[i,2]-self.C[i,2]-.030)*1000 for i in seated]+[1000.])
        return dict(groups=groups,values=values)
    def summary(self):
        return dict(self.measure(),case=self.case,tick=self.tick,inputs_g=1000*self.mass[:22],ids=self.ids,chosen=self.chosen,
            compliance_mm_N=self.compliance*1000,peak_tool_N=self.peakContact,fracture_J=self.energy,depth_m=self.damage,
            peak_applied_N=self.peak,cap_N=self.cap,peak_applied_Nm=self.peakT,work_J=self.work,evap_g=1000*self.evap.sum(),
            events=self.events,peak_speed_at_end=np.linalg.norm(self.v,axis=1).max(),end_xyz=self.p,active_N=np.linalg.norm(self.external,axis=1).sum())
