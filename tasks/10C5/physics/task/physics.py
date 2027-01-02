"""Force-controlled ingredients and tools. PhysX owns all 44 translational degrees of freedom.
The blade interfaces, helical sheet coordinate and layer heat diffusion are reduced models.
"""
from math import cos, sin, pi
import numpy as np
from .model import *
from . import tissue

def ease(x):
    x=0. if x<0 else 1. if x>1 else x
    return x*x*(3-2*x)

def swing(start,end,u,lift=.065):
    u=ease(u)
    return start+(end-start)*u+Z*(lift*sin(pi*u))

def rotate_x(p,a):
    q=np.array(p,copy=True)
    q[...,1]=p[...,1]*cos(a)-p[...,2]*sin(a)
    q[...,2]=p[...,1]*sin(a)+p[...,2]*cos(a)
    return q

from .heat import Heat
from .crystals import Scatter,DRY
from .liquid import Liquid, WET

class Kitchen(Heat):
    def __init__(self,case='positive'):
        self.case=case
        self.names,self.reset,self.mass,self.height=portions()
        self.p=self.reset.copy(); self.v=np.zeros_like(self.p)
        self.rest=self.height.copy()
        self.wound=np.zeros(8); self.bond=np.zeros(8); self.angle=np.zeros(8)
        self.omega=np.zeros(8); self.turn_load=np.zeros(8)
        self.breakpoints=np.zeros(8); self.peeled=np.zeros(4)
        self.temp=np.full((8,12),AMBIENT); self.inside=np.full(8,AMBIENT)
        self.vegetable=np.full(24,AMBIENT); self.brown=np.zeros((8,12))
        self.moisture=self.mass[:8]*.72; self.evaporated=np.zeros(8)
        self.coat=np.zeros(8); self.panC=AMBIENT; self.sauce=0.; self.solids=0.
        self.sauce_vapor=0.; self.steam=0.; self.water=0.; self.drained=0.
        self.issued=np.zeros(8); self.grains=np.zeros((2,8)); self.oil=0.
        self.bowl=self.reset[DISH].copy(); self.stage='board'
        self.pan_on=False; self.micro_s=0.; self.hot_s=np.zeros(8)
        self.loaded=np.zeros(8,bool); self.plated=np.zeros(8,bool)
        # Paired nodes share the cut face until the blade expends its fracture energy.
        edges=[(32+j,8+2*j,0) for j in range(4)]+[(8+2*j,9+2*j,1) for j in range(4)]
        edges += [(16+i,17+i,2+i%4) for i in range(16) if i%4<3]
        edges += [(16+i,20+i,5+i//4) for i in range(12)]
        self.edges=np.asarray(edges)
        self.onboard=np.zeros(24,bool); self.wrap_press=np.zeros(8)
        self.applied=np.zeros_like(self.p); self.work=np.zeros(len(self.mass))
        self.normal=np.zeros(len(self.mass)); self.shear=0.; self.flow=0.;self.boil=0.
        self.action=None; self.trace_events=[]; self.spoon_tilt=0.; self.tool_rot=0.
        self.last_u=0.; self.contactN=0.; self.glaze_water_loss=0.
        self.attached=np.zeros((8,3),bool);self.pick=np.zeros((8,3),bool)
        self.peel_loss=np.zeros(24);self.cut_load=0.
        self.axis=np.zeros(8);self.rad=np.full(8,.0145)
        self.jaws={TONG:.019,STICKS:.020};self.thermal_reset()
        self.support_load=np.zeros(8);self.torque_work=np.zeros(8)
        self.seam_s=np.zeros(8);self.peak_N=np.zeros(8)
        self.catch=np.zeros(8,bool);self.grip_s=np.zeros(8)
        self.failure=[];self.basket_reaction=np.zeros(3)
        self.load_holds=np.zeros_like(self.p)
        self.grip_limit=0.;self.touch=False;self.tool_id=TONG
        self.closing=0.;self.rolling=False;self.knob=0.
        self.limits=np.r_[np.full(36,5.),np.full(8,28.)]
        self.blade=None
        self.blade_samples=[]
        self.scatter=Scatter()
        self.liquid=Liquid()
        self.expected=np.zeros_like(self.p)
        self.dest=self.reset.copy()
        self.force=np.zeros_like(self.p)
        self.reaction=np.zeros_like(self.p)
        self.dpan=np.empty(8)
        self.cs=np.empty(8)
        self.sn=np.empty(8)
        self.rest_delta=self.reset[self.edges[:,1]]-self.reset[self.edges[:,0]]
        self.contact_arrays=None
        self.last_angles=None
    def begin(self,a):
        self.action=a;self.start=self.p.copy();self.tool_rot=0.
        self.cut_work=0.;self.acquired=False;self.tool_id=TONG
        self.blade=None
        self.blade_samples=[]
        if a.name in ('trim','halve','length_cut'):
            joint={'trim':0,'halve':1,'length_cut':2+a.index}[a.name]
            self.blade_ids=self.edges[self.edges[:,2]==joint,:2].reshape(-1)
            self.tool_id=KNIFE
        elif a.name=='peel':self.tool_id=PEEL
        elif a.name in DOSES:self.tool_id=SPOON
        self.squeeze_work=0.;self.start_angle=self.angle.copy()
        self.max_grip=0.;self.min_error=10.;self.touched_s=0.
        self.initial_cup=self.cup.copy()
        self.jaw_normal=np.zeros(2);self.last_pair=np.zeros(3);self.action_impulse=np.zeros(3)
        self.max_pair=0.;self.transfer_work=0.;self.compression=0.
        self.min_solid_clearance=1.
        self.active_roll=7 if a.name in ('expose_end','return_roll') else a.index
        if a.name=='oil':self.pan_on=True
        if a.name=='plate':self.pan_on=False
        if a.name=='load_bowl':
            self.onboard[:8]=self.breakpoints[:2].min()>.99
            self.onboard[8:]=self.breakpoints[2:].min()>.99
        if a.name=='drain':self.stage='drained'
        if a.name=='fill':self.stage='fill'
        if a.name in ('wrap','squeeze'):
            j=a.index
            error=np.linalg.norm(self.p[IDS[j]]-self.p[j]-OFF[j],axis=1)
            self.attached[j]=self.pick[j] & (error<.003)
        if a.name in ('turn','lacquer') and a.index==0:self.turns+=1
    def finish(self):
        n,j=self.action.name,self.action.index
        if n=='squeeze':
            self.attached[j]&=self.bond[j]>.35
            if not self.attached[j].all():self.failure.append([j,'seam or core'])
        if n in ('seam_down','plate','turn','lacquer','expose_end') and self.touched_s<.05:
            if [self.active_roll,'missed '+n] not in self.failure:self.failure.append([self.active_roll,'missed '+n])
        if n in DOSES and self.issued[DOSES.index(n)]<.999*GRAMS[DOSES.index(n)]:
            self.failure.append([j,'short '+n])
        if n=='seam_down':self.loaded[j]=np.linalg.norm(self.p[j]-pan_slot(j))<.006
        if n=='plate':
            self.plated[j]=np.linalg.norm(self.p[j]-plate_slot(j))<.006
            if not self.plated[j]:self.failure.append([j,'short batch'])
        if n=='sear' and j==8:
            for i in PORK:
                if not self.attached[i].all():self.failure.append([int(i),'lost core'])
                if self.inner[i].min()<65:self.failure.append([int(i),'cold overlap'])
    def prep(self,dest,u,h):
        n,j=self.action.name,self.action.index;p,v=self.p,self.v
        if n in ('insert','microwave'):
            # Slide in from the open side.
            if n=='insert':path=[self.start[DISH],BOWL+[0,.232,.045],OVEN+[0,.232,.033],OVEN]
            dest[DISH]=OVEN
        elif n=='drain':
            path=[self.start[DISH],OVEN+[0,.232,.033],BOWL+[0,.232,.045],BOWL]
        if n in ('insert','drain'):
            progress=min(2.99999,u*(4 if n=='insert' else 5.5))
            t=int(progress);dest[DISH]=swing(path[t],path[t+1],progress-t,.002)
        if self.stage=='board':dest[SIEVE]=dest[DISH]+Z*.003
        else:
            dest[SIEVE]=swing(BOWL+.003*Z,DRAIN,(u-.63)/.25,0.) if n=='drain' else DRAIN
        if n in ('cover','insert','microwave'):
            dest[FILM]=dest[DISH]+Z*.056
            if n=='cover':dest[FILM]=swing(self.start[FILM],dest[FILM],u/.72,.035)
        if n=='drain':
            dest[FILM]=swing(dest[DISH]+Z*.056,self.reset[FILM],(u-.55)/.17,.035)
            gap=p[SIEVE,2]-p[DISH,2]-.006
            if gap>0 and np.linalg.norm(p[SIEVE,:2]-p[DISH,:2])<.012:
                dm=min(self.water,h*46*np.sqrt(gap/.07))
                self.water-=dm;self.drained+=dm;self.flow=dm/h
        if n=='peel':
            i=8+2*j
            base=p[i]+X*(-.047+.094*ease((u-.18)/.63))+Z*(RADII[j]-.00059)
            dest[PEEL]=base+Z*(.035*max(0,1-u/.21)+.038*max(0,(u-.87)/.13))
            offset=p[PEEL]-p[i];depth=RADII[j]-offset[2]
            if abs(offset[1])<.005 and abs(offset[0])<.049 and 0<depth<.004:
                self.contactN=min(2.3,depth*2400)
                self.shear=max(0,v[PEEL,0])*self.contactN*.54
                self.peeled[j]=min(1.,self.peeled[j]+max(0,v[PEEL,0])*h*min(1,self.contactN/.62)/.084)
                self.peel_loss[2*j]=self.peeled[j]*.39
                self.reaction[PEEL]=-X*min(.026,self.contactN*.04)
        if n in ('trim','halve','length_cut'):
            axis=0; idx=0 if n=='trim' else 1
            base=BOARD+[-.107-(.095 if n=='trim' else 0),.147,0]
            if n=='length_cut':
                idx=2+j;axis=1 if j<3 else 2
                base=BOARD+[.138,.147,0 if axis==1 else .0164]
                base[axis]+=((j%3)-1)*.008
            clear=.059*(1-ease((u-.22)/.44)+ease((u-.75)/.23))
            dest[KNIFE]=base+Z*clear;self.tool_rot=axis
            if axis==2:dest[KNIFE]=base+[0,clear-.019,0]
            q=p[KNIFE]-base
            if axis==2:
                overlap=.016-abs(q[1]);aligned=abs(q[0])<.043 and abs(q[2])<.004
            else:
                overlap=(.032 if axis==1 else .013)-q[2]
                aligned=abs(q[axis])<.006 and abs(q[1-axis])<.055
            # The supported slices are compliant in the cutting direction.
            d=1 if axis==2 else 2
            ids=self.blade_ids
            rest=self.reset[ids,d]-(9.81/23800 if d==2 else 0.)
            compression=rest-p[ids,d]
            overlap-=float(compression.mean())*(1 if axis!=2 or q[1]>=0 else -1)
            speed=float(v[ids,d].mean()-v[KNIFE,d])
            commanded=.016-abs(clear-.019) if axis==2 else (.032 if axis==1 else .013)-clear
            # Force assist follows the commanded stroke. Resistance is computed
            # independently from measured edge travel and relative velocity.
            assist=min(13.,max(0.,1650.*commanded)) if aligned else 0.
            if aligned and overlap>0:
                self.contactN=min(14.,2000*overlap)
                if self.breakpoints[idx]>=1 and speed<0:
                    self.contactN*=max(.08,1+speed*1.8)
                self.reaction[KNIFE,d]=self.contactN
                self.shear=self.contactN*max(0,speed)
                self.cut_work+=self.shear*h
                self.breakpoints[idx]=max(self.breakpoints[idx],min(1,self.cut_work/(.088 if axis==0 else .15)))
            self.blade=(d,assist,compression,overlap)
        if n in DOSES:self.dose(dest,u,h,DOSES.index(n))
    def dose(self,dest,u,h,k):
        if k in WET:
            self.liquid.measure(self,k,dest,u,h)
            return
        p=self.p
        cup=stock(k)+Z*.006
        if k<6:
            site=p[DISH]+Z*.088 if k==0 else HOB+Z*.082
        else:
            i=min(7,int(8*max(0,(u-.47)/.49)))
            order=[0,1,2,3,7,6,5,4]
            site=p[order[i]]+[0,.063,.082]
        if u<.235:dest[SPOON]=swing(self.start[SPOON],cup,u/.16,.078)
        else:dest[SPOON]=swing(cup,site,(u-.235)/(.21 if k>=6 else .47),.175)
        q=p[SPOON]-cup
        if np.linalg.norm(q[:2])<.0045 and -.004<q[2]<.008 and u<.26:
            dm=min(self.cup[k],h*GRAMS[k]*12)
            self.cup[k]-=dm;self.spoon_g+=dm
        tilt=.46 if k>=6 else .72
        self.spoon_tilt=1.47*ease((u-tilt)/.085)
        r=p[SPOON]-site
        if np.linalg.norm(r[:2])<(.13 if k>=6 else .042) and abs(r[2])<.03:
            dm=min(self.spoon_g,h*GRAMS[k]*(1.02 if k>=6 else 3.)*max(0,sin(self.spoon_tilt)-.12))
            self.spoon_g-=dm;self.issued[k]+=dm;self.flow=dm/h
            if dm>0:self.scatter.emit(self,k,dm)

    def gripper(self,dest,force,u,h):
        n,j=self.action.name,self.action.index;p,v=self.p,self.v
        if n in ('expose_end','return_roll'):j=7;self.tool_id=STICKS
        tool=self.tool_id
        lift=n in ('plate','seam_down','expose_end','return_roll')
        turn=n in ('turn','lacquer')
        if not (lift or turn or n in ('fill','wrap','squeeze')):return
        start=self.start[j].copy()
        if turn or n=='plate':start=pan_slot(j)
        if n=='expose_end':start=plate_slot(j)
        if n=='return_roll' and not self.plated[j]:start=self.start[STICKS].copy()
        end=start.copy()
        close=.235; release=.845
        span=.0147
        if lift:
            if n=='seam_down':end=pan_slot(j)
            elif n=='expose_end':end=plate_slot(j)+[-.018,.026,.093];release=2.
            else:end=plate_slot(j)
            if n=='plate' and self.case=='short_batch' and j==7:end=pan_slot(j)
            if n=='return_roll':close=-.1
        if turn:
            close=.255;release=.735
            if j==0: # first turn from the parking rack
                close=.32
        if n=='fill':
            start=p[SIEVE]+grip_station(j);span=.00665
            close=.225
        if n=='wrap':
            end[1]+=SHEET_L[j]
            close=.075;release=1.5;span=.0125
        if n=='squeeze':
            close=-.1;release=.70
        if self.case=='loose_seam' and n=='squeeze' and j==7:
            start[2]+=.039;end[2]+=.039
        if self.case=='grip_shortfall' and n=='seam_down' and j==7:
            start[0]+=.126;end[0]+=.126
        if u<close:
            target=swing(self.start[tool],start,u/max(.01,close-.064),.050 if turn else .076)
        elif u>release:
            target=end+Z*(.068*ease((u-release-.049)/(1-release-.049)))
        elif n=='wrap':
            target=swing(start,end,(u-.11)/.75,0.)
        else:
            target=swing(start,end,(u-max(0,close+.07))/(.79-max(0,close+.07)),.14 if n in ('seam_down','plate') else .085 if n=='fill' else 0.)
        if lift and n in ('seam_down','plate') and close<=u<=release:
            progress=(u-close-.07)/(.79-close-.07)
            target=start+(end-start)*ease((progress-.14)/.72)+Z*.144*(ease(progress/.18)-ease((progress-.82)/.18))
        dest[tool]=target
        self.closing=ease((u-close)/.055)*(1-ease((u-release)/.05))
        self.jaws[tool]=span+.0024-.0044*self.closing
        source=p[j]
        if n=='fill':
            source=p[SIEVE]+grip_station(j) if not self.acquired else p[IDS[j,0]]-self.fingers[0]
            span=.00665 if not self.acquired else self.stretch
        diff=p[tool]-source
        self.min_error=min(self.min_error,float(np.linalg.norm(diff)))
        self.compression=max(0.,span-self.jaws[tool])
        # Compliant pads press from opposing sides. No traction after axial or vertical escape.
        overlap=span-self.jaws[tool]-min(.0015,abs(diff[1])*.24)
        self.contactN=max(0.,min(3.35,overlap*1530))*max(0.,min(1.,(span*.81-abs(diff[2]))/.004))
        if n=="fill" and u>=.845:self.contactN=0.
        if abs(diff[0])>.021 or abs(diff[1])>.009:self.contactN=0.
        self.touch=self.contactN>.25
        self.grip_limit=1.19*self.contactN
        if self.touch:
            self.max_grip=max(self.max_grip,self.contactN);self.touched_s+=h
            self.grip_s[j]+=h;self.peak_N[j]=max(self.peak_N[j],self.contactN)
        if n=='fill':
            ids=IDS[j]
            if self.touch and not self.acquired:
                self.fingers=BASKET[ids-8]-grip_station(j)
                self.stretch=.00665
                self.pick[j]=(np.linalg.norm(p[ids]-source-self.fingers,axis=1)<.003)&self.onboard[ids-8]
                if j==7 and self.case=='missing_baton':self.pick[j,2]=False
                self.onboard[ids[self.pick[j]]-8]=False
                self.acquired=True
            if self.acquired and self.touch and u<.84:
                f=ease((u-.42)/.26);self.stretch=.00665+f*.00585
                self.jaws[tool]+=.00585*f
                self.fingers=(BASKET[ids-8]-grip_station(j))*(1-f)+OFF[j]*f
                # The lower baton moves alongside the stalk before the upper one descends.
                self.fingers[1:,1]+=.005*sin(pi*f)
                error=p[tool]+self.fingers-p[ids]
                F=self.mass[ids,None]*(5100*error+102*(v[tool]-v[ids])+Z*9.81)
                F*=self.pick[j,:,None]
                F*=min(1.,self.grip_limit/(1e-10+np.linalg.norm(F,axis=1).sum()))
                force[ids]+=F;self.reaction[tool]-=F.sum(0)
            return
        if not self.touch:return
        if turn:
            if self.bond[j]>.35:
                # Quasistatic torsional balance of the opposed, driven pads against rolling resistance.
                rolling=.00125+self.normal[j]*.001
                speed=(3.12 if n=='turn' else 4.8)+.35*sin(j*2.1+self.turns[j]*1.95)
                tau=min(self.grip_limit*.012,rolling+.0018*speed)
                self.turn_load[j]=tau
                self.omega[j]=max(0,tau-rolling)/.0018
                self.angle[j]+=h*self.omega[j]
                self.shear=tau*self.omega[j];self.torque_work[j]+=h*self.shear
            return
        if n=='squeeze':
            slack=SHEET_L[j]-self.wound[j]*R
            overlap=max(0.,self.wound[j]-2*pi)
            if slack<.003 and self.attached[j].all():
                self.bond[j]=min(1.,self.bond[j]+h*self.contactN*overlap*.36)
                self.squeeze_work+=self.contactN*h
            return
        if lift and (self.bond[j]<.35 or not self.attached[j].all()):return
        gross=self.mass[j]+self.mass[IDS[j][self.attached[j]]].sum()
        F=gross*(4300*diff+96*(v[tool]-v[j])+Z*9.81)
        if n=='wrap':
            F[2]=0.
            # No-slip rolling on the board. Contact displacement winds the free sheet.
            advance=min(SHEET_L[j],max(0,p[j,1]-self.start[j,1]))
            self.wound[j]=max(self.wound[j],advance/R)
            self.shear=abs(F[1]*v[j,1])
        F*=min(1.,self.grip_limit/(1e-12+np.linalg.norm(F)))
        force[j]+=F;self.reaction[tool]-=F

    def targets(self,u,h):
        n,j=self.action.name,self.action.index;p,v=self.p,self.v
        dest=self.dest; dest[:]=self.reset; force=self.force; force.fill(0.)
        self.reaction.fill(0.);self.contactN=self.flow=self.shear=self.spoon_tilt=0.
        self.turn_load.fill(0.);self.omega.fill(0.);self.touch=False;self.grip_limit=0.
        self.liquid.start_step()
        self.prep(dest,u,h)
        if self.liquid.flight:self.liquid.advance(self,h)
        if self.scatter.flying:self.scatter.advance(self,h,force)
        else:self.scatter.hit_rate=0.
        dest[TONG]=self.start[TONG]
        if n in ('plate','seam_down'):dest[TONG]=self.start[TONG]
        if n in ('sear','reduce') and np.linalg.norm(self.start[TONG]-HOB)>.04:
            dest[TONG]=swing(self.start[TONG],HOB+[0,0,.148],u/.65,.03)
        if n in ('oil','preheat'):dest[TONG]=swing(self.start[TONG],p[0]+Z*.088,u/.5,.03)
        if n in ('expose_end','return_roll','released'):
            dest[TONG]=swing(self.start[TONG],PLATE+[.19,.20,.17],u/.50,.046)
        self.gripper(dest,force,u,h)
        self.last_pair=-self.reaction[self.tool_id]
        self.action_impulse+=h*self.last_pair
        self.max_pair=max(self.max_pair,float(np.linalg.norm(self.last_pair)))
        self.transfer_work+=h*float(self.last_pair@v[self.tool_id])
        self.jaw_normal[:]=self.contactN
        if self.touch and n in ('turn','lacquer'):
            self.jaw_normal[0]-=self.turn_load[j]/.028
            self.jaw_normal[1]+=self.turn_load[j]/.028
        # Tool servos only. Transfer forces above act as equal/opposite contact pairs.
        if self.blade is None:d,assist=-1,0.
        else:d,assist,compression,overlap=self.blade
        if tissue.contact is not None:
            dpan=self.dpan
            if not (p.shape==v.shape==(44,3) and p.dtype==v.dtype==np.float64
                    and p.flags.c_contiguous and v.flags.c_contiguous):
                raise ValueError('Expected 44 contiguous float64 lot states')
            # Cache addresses, never values. Retain strong references and
            # rebind when any owner is replaced. PhysX inputs stay live.
            arrays=(force,self.mass,IDS,OFF,self.cs,self.sn,self.omega,self.bond,self.attached,
                    self.onboard,self.pick,self.rest,self.wound,LIMIT,BOARD,HOB,PLATE,self.normal,dpan,
                    self.limits,self.applied,self.work,p,v,dest,self.reaction,self.liquid.bowl_force,
                    self.edges,self.rest_delta,self.breakpoints,BASKET,self.basket_reaction)
            if self.contact_arrays is None or tuple(map(id,arrays))!=self.contact_ids:
                self.contact_arrays=arrays
                self.contact_ids=tuple(map(id,arrays))
                ptrs=tuple(x.ctypes.data for x in arrays)
                assert self.edges.shape==(32,3) and self.edges.dtype==np.int64
                self.contact_ptrs=ptrs[:19]
                self.limit_ptrs=ptrs[19:22]
                self.solver_ptrs=ptrs[22:24]+ptrs[:2]
                self.tool_ptrs=self.solver_ptrs+ptrs[24:27]
                self.joint_ptrs=self.solver_ptrs+ptrs[27:30]
                self.basket_ptrs=self.solver_ptrs+(ptrs[30],ptrs[9],ptrs[31])
            pos,vel=self.solver_ptrs[:2]
            actuator=tissue.servos(*self.tool_ptrs,d,assist)
        else:
            ctrl=self.mass[36:,None]*(2950*(dest[36:]-p[36:])-91*v[36:]+Z*9.81)
            if self.blade is not None:
                ctrl[KNIFE-36,d]=self.mass[KNIFE]*(16500*(dest[KNIFE,d]-p[KNIFE,d])-196*v[KNIFE,d]+9.81*Z[d])-assist
            ctrl=np.clip(ctrl,-self.mass[36:,None]*162,self.mass[36:,None]*162)
            actuator=ctrl[KNIFE-36,d]
            force[36:]=ctrl+self.reaction[36:]
            force[DISH]+=self.liquid.bowl_force
        # Vented lift insert carries cut portions in eight channels. Equal reaction
        # borne by the insert and by the bounded loading comb during initial loading.
        self.basket_reaction.fill(0.)
        if not self.onboard.any():
            pass
        elif tissue.contact is not None and n!='load_bowl':
            tissue.basket(*self.basket_ptrs,(self.mass[8:32]@self.onboard)*9.81)
        else:
            target=p[SIEVE]+BASKET
            if n=='load_bowl':
                f=ease((u-.04)/.8)
                target=self.start[VEG]+(target-self.start[VEG])*f+Z*.096*sin(pi*f)
            F=self.mass[VEG,None]*(6500*(target-p[VEG])+112*(v[SIEVE]-v[VEG])+9.81*Z)
            F*=self.onboard[:,None]*np.minimum(1,.85/(1e-12+np.linalg.norm(F,axis=1)))[:,None]
            force[VEG]+=F
            self.basket_reaction=-F.sum(0)
            if n!='load_bowl' or u>.91:
                force[SIEVE]+=self.basket_reaction+Z*(self.mass[VEG]@self.onboard*9.81)
        # Recess in the wrapping mat supports the core between pinch and winding.
        if n=="fill" and self.acquired and u>=.84:
            ids=IDS[j];good=(np.linalg.norm(p[ids]-p[j]-OFF[j],axis=1)<.003)&self.pick[j]
            self.attached[j]|=good
        # Coupled, force-limited normal and tangential response in meat coordinates.
        # Pressure carries dry constituents and the three wet inclusions; no pose correction.
        # Unsupported meat relaxes if the clamp never pressed the seam.
        loose=(self.bond<.35)&(self.wound>0)
        if n in ('wrap','squeeze'):loose[j]=False
        if loose.any():self.wound[loose]*=np.exp(-.91*h)
        # The Kit build fuses core, support and friction operations. A plain
        # Python import can still run the original NumPy implementation.
        if tissue.contact is None:
            dpan=self.numpy_contact(force,n,j,u)
        else:
            angles=self.angle.tobytes()
            if self.last_angles!=angles:
                np.cos(self.angle,out=self.cs);np.sin(self.angle,out=self.sn)
                self.seam_aligned=abs(np.sin(self.angle/2))<.19
                self.last_angles=angles
            tissue.contact(pos,vel,*self.contact_ptrs,
                j if n in ('fill','wrap','squeeze') else -1,
                j if n=='fill' and self.acquired and self.touch else -1,
                int(self.breakpoints[2:].min()>.99 and n!='length_cut'),
                int(self.case=='slipped_core' and n=='turn' and j==7 and u<.044))
        aligned=self.seam_aligned if tissue.contact is not None else abs(np.sin(self.angle/2))<.19
        touching=(self.normal[:8]>.04)&(dpan[:8]<.122)&aligned
        self.seam_s+=h*touching
        if self.breakpoints.min()<.999:
            if tissue.contact is not None:
                tissue.joints(*self.joint_ptrs,len(self.edges))
            else:
                left,right,cut=self.edges.T
                error=(p[right]-p[left])-self.rest_delta
                reduced=(self.mass[right]*self.mass[left])/(self.mass[right]+self.mass[left])
                joint=(1-self.breakpoints[cut,None])*reduced[:,None]*(2200*error+70*(v[right]-v[left]))
                np.add.at(force,left,joint);np.add.at(force,right,-joint)
        if self.blade is not None:
            # Additional backing stiffness at the board (vertical stroke)
            # or cutting fence (lateral stroke). Backward Euler handles
            # the small trim masses. No position or velocity correction.
            ids=self.blade_ids
            m=self.mass[ids]
            load=-self.contactN/len(ids)
            stiffness=6100.
            damp=1.6*np.sqrt(stiffness*m)+h*stiffness
            prior=force[ids,d]-9.81*m*Z[d]
            backing=(stiffness*compression-damp*(v[ids,d]+h*(prior+load)/m))/(1+h*damp/m)
            backing=np.clip(backing,0 if d==2 else -4.,4.)
            force[ids,d]+=load+backing
            if d==2:self.normal[ids]+=backing
            self.blade_samples.append(dict(axis=d,actors=ids.tolist(),depth_m=overlap,
                knife_N=self.reaction[KNIFE,d],actuator_N=actuator,
                cut_pair_N=[load]*len(ids),backing_N=backing.tolist(),
                deflection_m=compression.tolist(),work_J=self.cut_work,
                edge_m=p[KNIFE].tolist(),speed_m_s=v[KNIFE,d]))
            self.blade_samples=self.blade_samples[-12:]
        if tissue.contact is None:
            self.applied=force*np.minimum(1,self.limits/(np.linalg.norm(force,axis=1)+1e-12))[:,None]
            self.work+=np.sum(self.applied*v,axis=1)*h
        else:
            tissue.apply_limits(self.contact_ptrs[0],vel,*self.limit_ptrs,h)
        return self.applied

    def numpy_contact(self,force,n,j,u):
        p,v=self.p,self.v
        if self.attached.any():
            c=np.cos(self.angle)[:,None];s=np.sin(self.angle)[:,None]
            off=OFF.copy()
            off[:,:,1]=c*OFF[:,:,1]-s*OFF[:,:,2]
            off[:,:,2]=s*OFF[:,:,1]+c*OFF[:,:,2]
            target=p[:8,None,:]+off
            err=target-p[IDS]
            relative=v[:8,None,:]-v[IDS]
            relative[:,:,1]-=self.omega[:,None]*off[:,:,2]
            relative[:,:,2]+=self.omega[:,None]*off[:,:,1]
            self.attached&=np.linalg.norm(err,axis=2)<.014
            m=self.mass[IDS]
            # Feed forward the common acceleration from the external clamp.
            common=force[:8]/(self.mass[:8]+(m*self.attached).sum(1))[:,None]
            extra=np.maximum(0,9.81-common[:,2])
            common[:,2]+=extra
            F=m[:,:,None]*(11200*err+90*relative+common[:,None,:])
            cap=self.bond*.87
            if n in ('fill','wrap','squeeze'):cap[j]=.77
            F*=np.minimum(1,cap[:,None]/(np.linalg.norm(F,axis=2)+1e-12))[:,:,None]*self.attached[:,:,None]
            force[IDS]+=F;force[:8]-=F.sum(1)
            if self.case=='slipped_core' and n=='turn' and j==7 and u<.044 and self.attached[j,0]:
                force[IDS[j,0],0]+=1.07
        floor=np.full(len(p),.915)
        board=(abs(p[:,0]-BOARD[0])<=.245)&(abs(p[:,1]-BOARD[1])<=.196)
        floor[board]=BOARD[2]
        dpan=np.linalg.norm(p[:,:2]-HOB[:2],axis=1)
        floor[dpan<.122]=HOB[2]
        onplate=np.linalg.norm(p[:,:2]-PLATE[:2],axis=1)<.148
        floor[onplate]=PLATE[2]
        radial=self.rest.copy()
        radial[:8]=.0128+.0029*np.minimum(1,self.wound/LIMIT)
        if self.breakpoints[2:].min()>.99 and n!='length_cut':radial[ORANGE]=.0044
        embedded=np.zeros(len(p),bool)
        embedded[IDS]=self.attached
        embedded[VEG]|=self.onboard
        if n=='fill' and self.acquired and self.touch:embedded[IDS[j]]|=self.pick[j]
        # Kelvin-Voigt normal only within the contact envelope, Coulomb-limited damping.
        gap=floor+radial-p[:,2]
        normal=np.where((gap>-.00016)&(~embedded),np.clip(23800*gap-148*v[:,2],0,260),0.)
        normal[36:]=0.
        self.normal=normal*self.mass
        force[:,2]+=self.normal
        force[:,:2]-=self.mass[:,None]*np.clip(v[:,:2]*61,-normal[:,None]*.48,normal[:,None]*.48)
        return dpan

    def observe(self):
        delta=self.p[IDS]-self.p[:8,None,:]
        local=np.stack([rotate_x(delta[j],-self.angle[j]) for j in PORK])
        contained=(np.linalg.norm(local[:,:,1:]-OFF[:,:,1:],axis=2)<.002)&(abs(local[:,:,0])<.01)&self.attached
        served=(np.linalg.norm(self.p[:8,:2]-PLATE[:2],axis=1)<.14)&(self.p[:8,2]<PLATE[2]+.018)&(self.normal[:8]>.02)
        return dict(action=self.action.name,unit=self.action.index,cut_fraction=self.breakpoints.tolist(),
            peel_fraction=self.peeled.tolist(),peel_loss_g=self.peel_loss.tolist(),microwave_powered_s=self.micro_s,
            vegetable_C=self.vegetable.tolist(),pan_C=self.panC,contact_s=self.hot_s.tolist(),seam_down_s=self.seam_s.tolist(),
            inside_C=self.inside.tolist(),inner_C=self.inner.tolist(),bands_C=self.temp.tolist(),
            max_C=self.peak.tolist(),band_s=self.contact_time.tolist(),free_g=self.skin_water.tolist(),
            filling_flux_W=self.core_link.tolist(),brown=self.brown.tolist(),winding_rad=self.wound.tolist(),
            seam_bond=self.bond.tolist(),rotation_rad=self.angle.tolist(),turn_torque_Nm=self.turn_load.tolist(),
            axial_offset_m=delta[:,:,0].tolist(),local_core_m=local.tolist(),contained=contained.tolist(),
            plate_supported=served.tolist(),pan_arrivals=self.loaded.tolist(),plate_arrivals=self.plated.tolist(),released_speed_m_s=np.linalg.norm(self.v[:8],axis=1).tolist(),
            dose_g=self.issued.tolist(),shaker_deposit_g=self.grains.tolist(),oil_g=self.oil,steam_water_g=self.water,
            steam_g=self.steam,drain_g=self.drained,glaze_pan_g=self.sauce,glaze_vapor_g=self.sauce_vapor,
            coat_g=self.coat.tolist(),film_g=self.film_g.tolist(),solids_fraction=self.tack.tolist(),
            pork_evap_g=(1000*self.evaporated).tolist(),support_N=self.normal.tolist(),position_m=self.p.tolist(),
            velocity_m_s=self.v.tolist(),force_N=self.applied.tolist(),work_J=self.work.tolist(),tool_contact_N=self.contactN,
            tool_friction_W=self.shear,tool_reaction_N=self.reaction.tolist(),flow_g_s=self.flow,boil_g_s=self.boil,
            grip_center_m=self.p[self.tool_id].tolist(),jaw_normal_N=self.jaw_normal.tolist(),
            contact_pair_N=self.last_pair.tolist(),pair_impulse_Ns=self.action_impulse.tolist(),
            peak_pair_N=self.max_pair,clamp_work_J=self.transfer_work,grip_roll=self.active_roll,
            max_grip_N=self.max_grip,min_tool_gap_m=self.min_error,grip_s=self.touched_s,tool=self.names[self.tool_id],
            jaws_m=self.jaws.get(self.tool_id),traction_limit_N=self.grip_limit,turn_work_J=self.torque_work.tolist(),
            cut_work_J=self.cut_work,blade_substeps=self.blade_samples,dry_scatter=self.scatter.observe(),
            microwave_W=self.microwave_W,spoon_tilt_rad=self.spoon_tilt,liquid=self.liquid.observe(self),
            insert_reaction_N=self.basket_reaction.tolist(),failed=self.failure,material_clock_s=self.clock_s,
            pool_C=self.pool_C,burner_W=self.watt,burner_J=self.incident_J,mass=self.ledger(served,contained))
