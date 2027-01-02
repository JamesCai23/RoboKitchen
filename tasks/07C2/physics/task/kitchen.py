"""07C2. SI mechanics, energy in J, food ledger in grams and temperatures in Celsius."""
from pathlib import Path
import shutil
import json, math, ctypes as ct, subprocess, os, time
import numpy as np
from math import sin,cos,pi
here=Path(__file__).resolve().parent
base=here.parents[1]
origin=np.array([-.589,.295,.937])
A=np.array
K=7
# Maple bowl in the upright drive frame, shared by the mesh and contact solve.
# Semi-axes, bowl centre above the drive, transverse curvature (metres).
SPOON_SHAPE=A([.017,.006,.024,.003,.006])
SPOON_REACH=SPOON_SHAPE[2]-SPOON_SHAPE[3]
SPOON_GAP=.002  # travel limit of the depth guide above the pan's inner floor
def build():
    so=base/'leaf110.so'
    src=here/'material.cpp'
    if not so.exists() or max(src.stat().st_mtime,(here/'neighbourhood.hpp').stat().st_mtime,(here/'ribbon.cpp').stat().st_mtime)>so.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-fno-math-errno','-fPIC','-shared',str(src),'-o',str(so)],check=True,timeout=90,env={**os.environ,'TMPDIR':str(base)})
    lib=ct.CDLL(str(so))
    lib.rods.argtypes=[ct.c_int]+[ct.c_void_p]*9+[ct.c_double,ct.c_int,ct.c_int]
    lib.visible.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.simmer.argtypes=[ct.c_int]*3+[ct.c_void_p]*10
    lib.simmer.restype=None
    lib.rods.restype=lib.visible.restype=None
    P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    for fun,sig in [(lib.cloud,[I]+[P]*8+[D]),(lib.laminate,[I]*5+[P]*16),(lib.camera_project,[I,P,P,P,D,D,P]),
                    (lib.extrema,[I,P,P]),(lib.maxima,[I,P,P,I,P,P,D,P])]:
        fun.argtypes=sig;fun.restype=None
    lib.host_rods=lib.rods
    if 'EN26_TRIAL_ROOT' in os.environ:
        solar=base/'packing.so'
        subprocess.run([os.environ.get('NVCC') or shutil.which('nvcc') or str(Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','-Xcompiler=-fPIC',
                        '--shared',str(here/'packing.cu'),'-o',str(solar)],check=True,env=dict(os.environ,TMPDIR=str(base)))
        lib.packing=ct.CDLL(str(solar))
        solve=lib.packing.solve
        solve.argtypes=lib.rods.argtypes+[ct.c_int]
        def solve_checked(*args,steps=1):
            rc=solve(*args,steps)
            if rc:raise RuntimeError(('CUDA rod constraints',rc))
        lib.rods=solve_checked
    return lib

def addr(*arr):
    assert all(a.flags.c_contiguous for a in arr)
    return [a.ctypes.data for a in arr]
def rot(a):
    c,s=cos(a),sin(a)
    return A([[c,0,-s],[0,1,0],[s,0,c]])
def world(p,f):return p@rot(f[3])+f[:3]
def frame(lip,r,h,angle):
    return np.r_[A(lip)-A([r,0,h])@rot(angle),angle]
def unit(p):return p/np.maximum(1.e-10,np.linalg.norm(p,axis=-1,keepdims=True))
def bound(x,v):return x*min(1,v/(float(x@x)**.5+1.e-15))

class Drive:
    """Three-axis force handle, counterbalanced gravity and a torque-limited rotary joint."""
    def __init__(self,q,m,cap,torque=3.6):
        self.q=A(q,dtype=float);self.v=np.zeros(4);self.m=m;self.cap=cap;self.torque=torque
        self.work=0.;self.peak=0.;self.f=np.zeros(4);self.j=np.zeros(4)
        self.payload=self.mx=self.mz=self.inertia=0.
        self.transfer=np.zeros(4)
        self.reaction=np.zeros(4)
    def cargo(self,kg,mx=0.,mz=0.,inertia=0.):
        # Moments about the vessel reference, in world X,Z. Tare stays fixed.
        self.payload,self.mx,self.mz,self.inertia=kg,mx,mz,inertia
    def support(self):
        return dict(tare_kg=self.m,cargo_kg=self.payload,weight_N=9.81*(self.m+self.payload),
                    cargo_weight_N=9.81*self.payload,gravity_torque_Nm=9.81*self.mx,
                    transfer_Ns_Nms=self.transfer.copy())
    def run(self,goal,dt,drag=None,stop=None,scale=1.):
        # Entrained mass, including off-axis inertia, acts on the handle.
        # Relative rod motion is solved by the packing solver. Airborne mass
        # contributes neither weight nor inertia. Retain the actuator limits.
        m=self.m+self.payload; I=self.m*.011+self.inertia
        x,z=self.mx,self.mz
        omega2=self.v[3]**2
        a=(goal-self.q)*48**2-92*self.v
        a[2]+=9.81
        force=a[:3]*m
        force[0]+=z*a[3]-x*omega2
        force[2]-=x*a[3]+z*omega2
        self.f[:3]=bound(force,self.cap*scale)
        self.f[3]=max(-self.torque,min(self.torque,I*a[3]+z*a[0]-x*a[2]))
        w=self.f.copy()
        w[0]+=x*omega2
        w[2]+=z*omega2-m*9.81
        w[3]+=x*9.81
        if drag is not None:w[:3]+=drag
        alpha=(w[3]-(z*w[0]-x*w[2])/m)/(I-(x*x+z*z)/m)
        w[0]-=z*alpha
        w[2]+=x*alpha
        accel=w/m;accel[3]=alpha
        self.reaction[:]=self.m*accel
        self.reaction[2]+=self.m*9.81
        self.reaction[3]*=.011
        self.reaction-=self.f
        if drag is not None:self.reaction[:3]-=drag
        self.v+=dt*accel
        self.v[:3]=bound(self.v[:3],1.32)
        self.v[3]=min(6.,max(-6.,self.v[3]))
        self.q+=self.v*dt
        if stop is not None:
            ax,sg,val=stop
            if sg*(self.q[ax]-val)>0:
                self.j[ax]+=m*abs(self.v[ax]);self.v[ax]=0.;self.q[ax]=val
        self.work+=float(self.f@self.v)*dt
        self.peak=max(self.peak,float(np.linalg.norm(self.f[:3])))
    def dump(self):
        return dict(q=self.q.copy(),v=self.v.copy(),applied_N_Nm=self.f.copy(),limit=[self.cap,self.torque],
                    peak_N=self.peak,work_J=self.work,reaction_Ns=self.j.copy(),
                    cargo_reaction_N_Nm=self.reaction.copy(),**self.support())
class Head:
    def __init__(self,onion,rng):
        self.onion=onion
        R,H,nz,nl,na=(.034,.065,19,6,2) if onion else (.075,.141,29,10,4)
        self.R=R;self.H=H
        self.z=np.linspace(0,H,nz+1)
        self.z[1:-1]+=rng.uniform(-.00034,.00034,nz-1)
        iz,layer,quad=np.indices((nz,nl,na)).reshape(3,-1)
        self.iz,self.layer,self.quad=iz,layer,quad
        self.width=np.diff(self.z)[iz]
        self.sign=A([[1,1],[-1,1],[-1,-1],[1,-1]])[quad] if not onion else A([[0,1],[0,-1]])[quad]
        # Consecutive boundaries share the same tissue coordinates on both sides of a bond.
        th=(quad[:,None]+np.linspace(0,1,K))*2*pi/na
        def lamina(z,t):
            h=z/H
            b=layer.reshape((-1,)+(1,)*(h.ndim-1))/(nl-1)
            rr=R*np.maximum(.055,1-((h-.49)*1.925)**2)**(.48 if onion else .43)
            core=.002 if onion else .004+.014*np.clip((h-.40)/.60,0,1)
            r=core+(rr-core)*(.052+.948*b)
            wave=(.017*np.sin(5*t+7*h+b)+.012*np.cos(11*t-8*h)+.014*np.sin(13*t+21*h+4*b)+.007*np.cos(23*t-16*h))
            if onion:
                r*=1-.53*h**14-.17*(1-h)**11
                r=r*(1+.28*wave+.012*np.sin(15*t+2*h))
            else:
                # Scalloped, overlapping wrapper leaves. Break up concentric
                # bands without moving the actual horizontal knife planes.
                seam=4*t+4.6*h+1.16*np.sin(3*t-4*h)+4*b
                rim=np.exp(-19*(1-np.cos(seam)))
                r=r*(1+wave+.026*np.sin(3*t+2.5*h)+.019*np.cos(t-5*h)
                     +b**3*(.031*rim+.018*np.sin(seam+1.4)*np.sin(7*t+11*h)))
            return np.stack((r*np.cos(t),r*np.sin(t)*(.987 if onion else .954),np.broadcast_to(z,r.shape)),axis=-1)
        self.lamina=lamina
        self.low=lamina(self.z[iz,None],th);self.high=lamina(self.z[iz+1,None],th)
        self.raw=(self.low+self.high)*.5
        self.len=np.linalg.norm(np.diff(self.raw,axis=1),axis=-1).sum(1)
        self.weight=self.len*self.width*(1+.13*rng.random(len(iz)))
        self.weight*= (144 if onion else 862)/self.weight.sum()
        self.rib=np.clip(.6+.45*np.cos(11*th-iz[:,None]*.47+layer[:,None]*.67)+.27*np.sin(6*th+iz[:,None]*.76),0,1)**6
        self.expose=np.zeros(nz+1,bool);self.gap=0.;self.vgap=0.
        self.cuts=0;self.broken=False
    def attached(self,f):
        delta=np.column_stack((self.sign*self.gap,np.maximum(0,(self.iz>0)*self.expose[self.iz]*.00015)))[:,None,:]
        return world(self.raw+delta,f)
class Kitchen:
    def __init__(self,lib,case='recipe'):
        self.lib=lib;self.case=case;self.rng=np.random.default_rng(7202)
        self.heads=[Head(i,self.rng) for i in range(2)]
        self.drives={}
        def drive(name,*args):
            d=self.drives[name]=Drive(*args);return d
        self.boards=[drive('beech',[-.65,0,.007,0],1.58,53),drive('walnut',[-.949,0,.006,0],.41,22)]
        self.pan=drive('saucepan',[0,0,.006,0],2.48,82,10)
        # Fixed support under the ceramic serving dish, estimated tare.
        self.bowl=drive('dish',[.458,0,.008,0],.74,0.)
        self.dish=self.bowl.q
        self.knife=drive('chef',[-.75,-.307,.013,0],.25,54)
        self.blade='long';self.angle=np.zeros(2);self.omega=np.zeros(2);self.knife_tau=np.zeros(2)
        # A quadrant's reference point is the blade intersection at the root.
        # All four initially share both diametric bonds and their leaf attachments.
        h=self.heads[0]
        self.core_band=12
        self.core_length=h.H-h.z[self.core_band]
        self.pith_sign=h.sign[:4]
        self.pith_ids=[9,13,14,15]
        self.cores=[drive('pith%d'%j,[-.65,0,.007+h.H,0],.0095,2.) for j in range(4)]
        self.pith_depth=np.zeros(2);self.pith_work=np.zeros(2)
        self.pith_state=['bound']*4
        self.peel_J=np.zeros(4);self.peel_N=np.zeros(4)
        self.release_order=[]
        # Separate tapered waste sockets on the worktop behind the board.
        self.seats=A([[-.65+dx,.171,self.core_length-.004,0.] for dx in (.063,-.063,-.021,.021)])
        self.spoon=drive('maple',[-.36,-.31,.015,0],.092,16)
        self.spoon_path=[]
        self.lid=drive('lid',[.0,-.405,-.01,0],.616,33)
        self.stick=drive('cassia',[-.445,-.18,-.003,0],.004,.19)
        self.stick_mode='dry'
        self.park={k:d.q.copy() for k,d in self.drives.items()}
        self.cups={}
        for i,name in enumerate(['brown_sugar','cider_vinegar','red_wine','butter','salt','black_pepper']):
            x=-1.04+i*.118
            self.cups[name]=drive(name,[x,-.452,-.005,0],.235,13)
            self.park[name]=self.cups[name].q.copy()
        amounts=here.parent/('payload/amounts.json' if base==here else 'amounts.json')
        lot=json.loads(amounts.read_text())['lots']
        self.issue={k:v['total_g'] for k,v in lot.items()}
        self.left={k:float(self.issue[k]) for k in self.cups}
        self.added=dict.fromkeys(self.cups,0.)
        self.drop=[];self.butterpos=None;self.butterV=0.
        self.m=np.concatenate([h.weight for h in self.heads])*.001
        self.n=len(self.m);self.split=len(self.heads[0].weight)
        self.slices=[slice(0,self.split),slice(self.split,None)]
        self.onion=np.arange(self.n)>=self.split
        self.p=np.concatenate([h.attached(b.q) for h,b in zip(self.heads,self.boards)])
        self.v=np.zeros_like(self.p)
        self.loc=np.full((self.n,K),-1,np.int32)
        self.length=np.empty((self.n,K,2))
        for d in [1,2]:
            self.length[:,:-d,d-1]=np.linalg.norm(self.p[:,:-d]-self.p[:,d:],axis=2)
            self.length[:,-d:,d-1]=self.length[:,-d-1:-d,d-1]
        self.soft=np.zeros(self.n);self.acid=self.soft.copy();self.water=self.m*1000*.904
        self.temp=np.full(self.n,20.);self.inner=self.temp.copy();self.wet=self.soft.copy()
        self.liqT=20.;self.metal=20.;self.lidT=20.;self.spiceT=20.;self.toolT=20.
        self.ev=0.;self.dumped=0.;self.melt=0.;self.dissolve=0.;self.cond=0.
        self.heat=0.;self.env=0.;self.dial=0.;self.target=0.;self.power=0.;self.hold=[0.,0.]
        self.t=0.;self.tick=0;self.action='reset';self.active=None;self.load=0.;self.cutJ=0.;self.stirJ=0.
        self.collision=np.zeros(5);self.height=.006;self.paused=False;self.fractures=[];self.attached=[True,True]
        self.qtr=[];self.shreds=[];self.turn=0.;self.sauce=0.;self.drip=0.;self.film=0.
        self.contact=0.;self.impact=0.;self.flow=0.;self.hiss=0.;self.spoon_force=0.;self.had_cover=False
        self.grain=[];self.burn=False;self.drop_id=0;self.served=0.;self.locked=False;self.was_hot=False;self.last_evap=0.;self.jaw=0.;self.spread=np.ones(self.n)
        self.integrated=0.;self.scale=1;self.stage=-1;self.busy=0.;self.scrape=0.;self.blade_work=0.
        self.carriers={key:self.drives[key] for key in ('beech','walnut','saucepan','dish','lid',*self.cups)}
        self.weigh()
    def node_kg(self):
        # Dry tissue + residual water + surface film. Film accompanies the
        # wetted strands individually during decant, including free flight.
        grams=self.water+96*self.m
        if self.film>0:
            affinity=self.wet*self.m*(.125+.037*self.soft)
            grams=grams+self.film*affinity/max(1.e-15,affinity.sum())
        return grams*(.001/K)
    def film_support(self):
        # Same affinity and seven equal shares per strand as node_kg().
        if self.film<=0:return [0.,0.,0.]
        a=self.wet*self.m*(.125+.037*self.soft)
        bins=np.bincount(self.loc.ravel(),weights=a.repeat(K),minlength=7)
        return (self.film*bins[4:7]/(K*a.sum())).tolist()
    def weigh(self):
        loc=self.loc.ravel()
        node=self.node_kg()
        # -1 is restrained on the corresponding board until slip. Bins 3
        # and 5 are ballistic and intentionally excluded from all carriers.
        if any(self.attached):
            loc=loc.copy()
            if self.attached[0]:loc[:self.split*K]=1
            if self.attached[1]:loc[self.split*K:]=2
        kg_bins=np.bincount(loc,weights=node.repeat(K),minlength=7)
        self.in_air_kg=kg_bins[3]+kg_bins[5]+.001*sum(drop[1] for drop in self.drop)
        for idx,d in zip((1,2,4,6),(*self.boards,self.pan,self.bowl)):
            kg=kg_bins[idx]
            if kg and self.drives.get(self.active) is d:
                ii=np.flatnonzero(loc==idx)
                g=node[ii//K]
                pos=self.p.reshape(-1,3)[ii]-d.q[:3]
                x,z=pos[:,0],pos[:,2]
                d.cargo(kg,g@x,g@z,g@(x*x+z*z))
            else:d.cargo(kg)
        self.boards[0].payload+=sum(c.m for c,s in zip(self.cores,self.pith_state) if s=='bound')
        self.lid.cargo(.001*self.cond)
        # All received seasoning is carried even before heat is turned on.
        # The loose fraction rests in the pan. Reduction leaves only film.
        pool=.001*max(0.,self.wetmass()-self.film)
        self.pan.payload+=pool
        self.pan.inertia+=pool*.005
        if self.covered() and self.active!='lid':self.pan.payload+=self.lid.m+self.lid.payload
        if self.stick_mode=='floating' and self.active!='cassia':self.pan.payload+=self.stick.m
        for name,d in self.cups.items():
            kg=.001*self.left[name]
            # Cylindrical fill centroid. A tilted liquid shifts to the lip.
            height=.5*kg/(1000*pi*.033**2)
            a=d.q[3]
            shift=.018*sin(a) if name in ('red_wine','cider_vinegar') else 0.
            x=shift*cos(a)+height*sin(a)
            z=height*cos(a)-shift*sin(a)
            d.cargo(kg,kg*x,kg*z,kg*(x*x+z*z+.033**2/4+height**2/3))
    def supports(self):
        return {key:drive.support() for key,drive in self.carriers.items()}
    def covered(self):
        return np.linalg.norm(self.lid.q[:3]-A([0,0,.121]))<.004
    def surface(self,x,y,r=.021):
        pts=self.p.reshape(-1,3)
        near=((pts[:,0]-x)**2+(pts[:,1]-y)**2<r*r)&(self.loc.ravel()==4)
        return float(pts[near,2].max(initial=.006))
    def heights(self,x,y,r):
        x,y=np.ascontiguousarray(x,float),np.ascontiguousarray(y,float)
        z=np.empty_like(x)
        self.lib.maxima(self.n*K,*addr(self.p,self.loc),len(x),*addr(x,y),r,*addr(z))
        return z
    def wetmass(self):
        return sum(self.added.values())+float(self.m.sum()*1000*.904-self.water.sum())-self.ev-self.dumped-self.cond
    def season(self,dt):
        for k,cup in self.cups.items():
            a=cup.q[3]
            if a<.72 or self.left[k]<=0:continue
            density=self.issue[k]
            # Drain at the low rim, using remaining head and angle.
            rate=density*(max(0,a-.72)**1.4)*2.3
            g=min(self.left[k],rate*dt)
            if k=='butter':
                if a<1.34:continue
                g=self.left[k]
            if not g:continue
            self.left[k]-=g
            liquid=k in ('red_wine','cider_vinegar')
            pos=world(A([.037,0,.064]),cup.q)
            self.drop_id+=1
            rel=A([.11,0,-.09])+self.rng.normal(0,.027 if liquid else .116,3)
            arm=pos-cup.q[:3]
            vel=rel+cup.v[:3]+np.cross([0.,cup.v[3],0.],arm)
            J=-.001*g*rel
            cup.transfer[:3]+=J
            cup.transfer[3]+=arm[2]*J[0]-arm[0]*J[2]
            cup.v[:3]+=J/(cup.m+cup.payload)
            cup.v[3]+=(arm[2]*J[0]-arm[0]*J[2])/(cup.m*.011+cup.inertia)
            self.drop.append([k,g,pos,vel,self.drop_id])
        for j in range(len(self.drop)-1,-1,-1):
            k,g,p,v,i=self.drop[j];v[2]-=9.81*dt;p+=dt*v
            if p[2]<.144 and p[2]<=self.surface(*p[:2],.014)+.003:
                if np.linalg.norm(p[:2])>.14:raise ArithmeticError(('spilled',k,p))
                self.flow+=g;self.impact+=g*.001*abs(v[2]);self.added[k]+=g
                J=.001*g*(v-self.pan.v[:3])
                self.pan.transfer[:3]+=J
                self.pan.transfer[3]+=(p[2]-self.pan.q[2])*J[0]-(p[0]-self.pan.q[0])*J[2]
                if k=='butter':self.butterpos=p.copy()
                else:
                    for _ in range(min(12,1+int(g*6))):
                        xy=p[:2]+self.rng.normal(0,.01,2)
                        self.grain.append((k,*xy,self.surface(*xy,.009),i))
                self.drop.pop(j)
    def thermal(self,dt):
        # Two thermal DOFs per ribbon. Film, pan, lid and ambient exchange heat.
        covered=self.covered()
        stir=min(1.,self.spoon_force*.6)
        tg=self.temp
        w=self.wetmass()
        z=np.maximum(0,self.p[:,:,2].mean(1)-self.pan.q[2])
        heat=self.power*dt
        self.heat+=heat
        dQ=(self.metal-self.liqT)*162*dt*(1-self.served)
        shellloss=(self.metal-20)*1.13*dt
        self.metal+=(heat-dQ-shellloss)/538
        self.env+=shellloss
        total=np.maximum(self.m*1000*.096+self.water,.01)
        C=total*3.79
        share=.38*C
        exposed=np.clip(z/.068,0,1)
        hit=(.32+np.exp(-z/.022)*2.+stir*1.4+.23*covered)
        if self.pan.q[2]>.018 or self.served>0:
            self.served=float((self.loc==6).mean())
            hit=hit*(self.loc==4).mean(axis=1)
        exch=(self.liqT-tg)*hit*share*dt/8.
        Qair=(tg-20)*exposed*C*(.00016 if covered else .00064)*dt
        conduct=(tg-self.inner)*C*(.063+.023*self.onion)*dt
        tg+=(exch-conduct-Qair)/share
        self.inner+=conduct/(C-share)
        self.env+=float(Qair.sum())
        # Contact of lid with hot vapour and subsequent condensation, including drip back.
        steam=(self.liqT-self.lidT)*int(covered)*3.1*dt
        lidloss=(self.lidT-20)*.94*dt
        self.lidT+=(steam-lidloss)/346.
        self.env+=lidloss
        cap=max(76.,w*3.43)
        latent=(self.liqT-20)*(1.05 if covered else 2.1)*dt
        self.env+=latent
        self.liqT+=(dQ-float(exch.sum())-steam-latent)/cap
        # open evaporation plus boiling above the water/ethanol mixture's saturation point
        boiling=98.4+.95*min(1,self.ev/114.)
        g=min(max(0.,w-105.),max(0.,self.liqT-boiling)*cap/2240.+max(0.,self.liqT-67.)*.00052*dt*(.09 if covered else 1.))
        self.liqT-=g*2240/cap
        self.ev+=g;self.hiss+=g
        self.cond+=max(0.,steam)*.00038-min(self.cond,self.cond*dt*.061)
        self.dissolve+=min(70-self.dissolve,(70-self.dissolve)*dt*(.026+stir*.35))
        self.melt+=min(25-self.melt,max(0.,self.liqT-31.)*.048*dt)
        self.spiceT+=((self.liqT if self.stick_mode=='floating' else 20)-self.spiceT)*dt*.038
        self.toolT+=((self.liqT if self.spoon_force>.01 else 20)-self.toolT)*dt*.016
        raw=self.soft.copy()
        self.soft+=(1-self.soft)*np.clip((self.inner-62)/36,0,1.1)**2*dt*(.00297+.0006*self.onion)
        self.water-=self.m*1000*(self.soft-raw)*(.136+.03*self.onion)
        self.wet+=(1-self.wet)*dt*(.041*hit+.082*stir)
        concentration=self.added['cider_vinegar']/max(100.,w)
        self.acid+=(min(1.,concentration*4.65)-self.acid)*self.wet*dt*(.004+hit*.0026)
        self.sauce=self.wetmass()
        self.film=min(self.sauce,float((self.wet*self.m*(.125+.037*self.soft)).sum()*1000))
        self.drip=max(0.,self.sauce-self.film)
        self.integrated+=dt
    def simmer(self,factor,native):
        assert self.action in ('heat','reduce','covered0','covered1','covered2')
        assert self.stick_mode=='floating' and not self.served and not self.spoon_force
        seated=self.covered()
        if self.stage==0 and not seated:raise RuntimeError('unseated lid')
        fields=('metal','liqT','lidT','spiceT','toolT','ev','hiss','cond','dissolve','melt','heat','env','integrated')
        fields2=('dumped','sauce','film','drip')
        s=A([*(getattr(self,f) for f in fields),self.hold[self.stage],*(getattr(self,f) for f in fields2),
            self.m.sum()*1000*.904,sum(self.added.values()),self.added['cider_vinegar'],self.power,self.pan.q[2],
            seated,self.case=='discard' and self.stage==1,self.stage>=0],float)
        rows=np.empty((factor,18))
        self.lib.simmer(self.n,self.split,factor,*addr(self.p,self.m,self.temp,self.inner,self.water,self.soft,self.wet,self.acid,s,rows))
        for f,v in zip(fields,s):setattr(self,f,float(v))
        for f,v in zip(fields2,s[14:]):setattr(self,f,float(v))
        if self.stage>=0:self.hold[self.stage]=float(s[13])
        if native is not None:native.samples(self,rows)
    def pith_poses(self):
        return A([d.q for d in self.cores])
    def waste_core_g(self):
        return sum(1000*d.m for j,d in enumerate(self.cores) if self.pith_state[j]=='seated'
                   and np.linalg.norm(d.q-self.seats[j])<.001 and np.linalg.norm(d.v)<.001)
    def core_log(self):
        return dict(ids=self.pith_ids,parents=list(range(4)),g=[1000*d.m for d in self.cores],
                    state=self.pith_state.copy(),length_m=self.core_length,penetration_m=self.pith_depth.copy(),
                    blade_J=self.pith_work.copy(),peel_work_J=self.peel_J.copy(),peak_peel_N=self.peel_N.copy(),
                    removed=self.release_order.copy(),waste_g=self.waste_core_g())
    def mark(self):
        return dict(tick=self.tick,action=self.action,pan_C=self.metal,liquid_C=self.liqT,lid_C=self.lidT,
          T=[self.temp.min(),self.temp.mean(),self.temp.max()],centre_min=self.inner.min(),soft_min=self.soft.min(),
          seasoning=self.added.copy(),remain=self.left.copy(),melted_g=self.melt,dissolved_g=self.dissolve,
          film_g=self.film,loose_g=self.drip,condensate_g=self.cond,evaporated_g=self.ev,drained_g=self.dumped,
          water_g=self.water.sum(),acid=self.acid.mean(),wet=self.wet.mean(),heater_J=self.heat,environment_J=self.env,
          covered=self.covered(),holds=self.hold.copy(),material_s=self.integrated,stir_work_J=self.stirJ,
          cinnamon=self.stick.q.copy(),spice_state=self.stick_mode,core=self.pith_poses(),core_parts=self.core_log(),cut_J=self.cutJ,
          quarters=self.qtr.copy(),severed=self.shreds.copy(),nodes=np.unique(self.loc,return_counts=True),
          peak_speed=self.collision[3],highest=self.p[:,:,2].max(),dial=self.dial,power=self.power,
          carriers=self.supports(),in_air_kg=self.in_air_kg)

    def mechanically(self,goal,stop,cut,dt):
        drive=self.drives.get(self.active)
        if self.active in self.carriers:self.weigh()
        prior_pan=self.pan.q.copy()
        sub=dt/4
        for j in range(4):
            drag=np.zeros(3)
            orient={'long':(0.,0.),'cross':(pi*.5,0.),'flat':(0.,-pi*.5)}[self.blade]
            self.knife_tau=bound(.0013*((A(orient)-self.angle)*42**2-80*self.omega),1.48)
            self.omega=bound(self.omega+self.knife_tau*(sub/.0013),8.)
            self.angle+=sub*self.omega
            if drive is not None:
                if cut:
                    ix,ax,sg,start,end,kind=cut
                    head=self.heads[ix]
                    dist=sg*(drive.q[ax]-start)
                    if 0<=dist<sg*(end-start):
                        resistance=(12.5 if kind=='quarter' else (6.3 if ix==0 else 2.9))*(1+.25*sin(810*dist))
                        if kind=='quarter' and dist<(.068 if ix else self.core_length): resistance+=7.4
                        drag[ax]=-sg*resistance
                        self.load=max(self.load,resistance)
                        if self.case=='uncut' and kind=='quarter': # compressive stop below tear threshold
                            drag[ax]=-sg*min(resistance,8.)
                            stop=(ax,sg,start+sg*.002)
                if drive is self.spoon:
                    if self.spoon_force>0:
                        drag=-unit(drive.v[:3])*min(4.,self.spoon_force)
                    # The pan is seated and level throughout all four stirs.
                    # Limit downward travel inside it, including entry and lift.
                    # Outside the rim the spoon must still seat in its lower rest.
                    if np.linalg.norm(drive.q[:2]-self.pan.q[:2])<.14:
                        zmin=self.pan.q[2]+SPOON_REACH+SPOON_GAP
                        stop=(2,-1,max(zmin,stop[2] if stop else zmin))
                pulling=drive in self.cores
                if pulling:
                    idx=self.cores.index(drive)
                    if self.pith_state[idx]=='bound':
                        # Restrained leaf roots react against the gripper until
                        # the transverse fibres fail in tension (estimated stiffness).
                        delta=drive.q[:3]-self.anchor
                        drag=-175.*delta
                        self.peel_N[idx]=max(self.peel_N[idx],np.linalg.norm(drag))
                        self.load=max(self.load,self.peel_N[idx])
                before=drive.q.copy()
                drive.run(goal,sub,drag,stop,.105 if self.case=='uncut' and cut else 1.)
                if cut:
                    d=max(0,sg*(drive.q[ax]-before[ax]))
                    self.blade_work+=d*abs(drag[ax]);self.cutJ+=d*abs(drag[ax])
                    if kind=='quarter' and not ix and abs(drag[ax])>0:
                        plane=int(self.blade=='cross')
                        if (np.linalg.norm(drive.q[:2]-self.boards[0].q[:2])<.001
                                and abs(self.angle[0]-plane*pi/2)<.01):
                            depth=min(self.core_length,start-drive.q[2])
                            travel=max(0.,depth-self.pith_depth[plane])
                            self.pith_depth[plane]+=travel
                            self.pith_work[plane]+=7.4*travel
                if pulling and self.pith_state[idx]=='bound':
                    self.peel_J[idx]+=max(0.,-drag@(drive.q[:3]-before[:3]))
                    if self.peel_J[idx]>=.00010 and self.peel_N[idx]>.12:
                        self.pith_state[idx]='gripped'
                        self.release_order.append([idx,self.tick])
                if pulling and stop and drive.q[2]==stop[2]:
                    # Coulomb friction at the socket floor, with mu=0.4.
                    normal=max(0.,drive.m*9.81-drive.f[2])
                    dv=bound(drive.v[:2],.4*normal*sub/drive.m)
                    drive.j[:2]+=drive.m*abs(dv)
                    drive.v[:2]-=dv
                if drive is self.spoon:
                    self.stirJ+=max(0,-float(drag@drive.v[:3]))*sub
                    self.spoon_path.append(drive.q[:3].copy())
            if self.action=='spread':
                h=self.heads[0]
                # Two orthogonal opposing spring jaws. Restrained base, no position target on the food.
                force=max(-1.4,min(1.4,(.017-h.gap)*111.-h.vgap*9.6))
                h.vgap+=force/.216*sub
                h.gap+=h.vgap*sub
                # Same constrained velocity as the corresponding leaf quadrant.
                for d,sign in zip(self.cores,self.pith_sign):
                    d.v[:2]=sign*h.vgap
                    d.q[:2]+=d.v[:2]*sub
                self.contact=max(self.contact,abs(force)*(.216+self.cores[0].m)/.216)
            if self.stick_mode in ('fall','floating') and self.active!='cassia':
                s=self.stick;v=s.v
                v[2]-=9.81*sub
                s.q[:3]+=v[:3]*sub
                if self.spoon_force>0:
                    xy=s.q[:2]-self.spoon.q[:2]
                    if np.linalg.norm(xy)<.055:v[:2]+=unit(xy)*2.0*sub
                v[:2]*=.97
                if abs(s.q[0])>.068:s.q[0]=np.sign(s.q[0])*.068;v[0]=0.
                if abs(s.q[1])>.074:s.q[1]=np.sign(s.q[1])*.074;v[1]=0.
                if j==0:
                    self.spice_base=max(self.surface(s.q[0]+x,s.q[1],.012) for x in [-.035,0,.035])+.005
                if s.q[2]<self.spice_base:
                    self.impact+=max(0,-v[2]*.004)
                    s.q[2]=self.spice_base;v[2]=0.;self.stick_mode='floating'
        if self.active in self.cups or self.drop:self.season(dt)
        for ix,(b,h,sl) in enumerate(zip(self.boards,self.heads,self.slices)):
            if self.attached[ix]:
                if self.action=='spread' or drive is b or self.action=='slice':
                    self.p[sl]=h.attached(b.q)
                if b.q[3]>.41 and h.broken:
                    self.loc[sl]=ix+1
                    self.v[sl]=b.v[:3]+np.cross(A([0.,b.v[3],0.]),self.p[sl]-b.q[:3])
                    self.attached[ix]=False
        if self.attached[0] or self.locked:return
        # Advance detached material every substep, including quiet periods
        # between pours. Controller tick number is not a sleep criterion.
        F=np.ascontiguousarray([self.boards[0].q,self.boards[1].q,self.pan.q,self.dish,self.spoon.q,prior_pan])
        self.collision[4]=float(self.covered())
        m=4 if self.action in ('settle','release') else 1
        self.rod_substeps+=m
        # Keep the exact 104 device path through retrieval. From pan lift
        # onward the dense packing and stationary-dish subcycles run on
        # the CPU team, freeing the assigned GPU for the live camera.
        rods=self.lib.host_rods if self.stick_mode=='returned' else self.lib.rods
        if m==4 and rods is self.lib.rods and 'packing' in vars(self.lib):
            rods(self.n*K,*addr(self.p,self.v,self.length,self.loc,self.soft,self.m,F,self.collision,SPOON_SHAPE),dt/m,5,self.split*K,steps=m)
            return
        for substep in range(m):
            receiving=self.action in ('tip_leaves','tip_onion','fall','pour','decant')
            if receiving:
                previous=self.loc.copy()
                incoming=self.v.copy()
            rods(self.n*K,*addr(self.p,self.v,self.length,self.loc,self.soft,self.m,F,self.collision,SPOON_SHAPE),dt/m,5,self.split*K)
            if receiving:
                holder=self.pan if self.action in ('tip_leaves','tip_onion','fall') else self.bowl
                new=4 if holder is self.pan else 6
                i,j=np.nonzero((previous!=new)&(self.loc==new))
                if len(i):
                    J=(incoming[i,j]-self.v[i,j])*self.node_kg()[i,None]
                    r=self.p[i,j]-holder.q[:3]
                    holder.transfer[:3]+=J.sum(0)
                    holder.transfer[3]+=r[:,2]@J[:,0]-r[:,0]@J[:,2]
    def mechanics(self,goal,stop,cut,factor):
        # Independent of dial torque. Remember the induction footprint at
        # the input boundary, before advancing the handle and the food.
        started=time.monotonic()
        on_hob=np.linalg.norm(self.pan.q[:2])<.035 and self.pan.q[2]<.011
        self.rod_substeps=0
        self.tick+=1;self.t=self.tick/20
        self.spoon_path.clear()
        self.flow=self.impact=self.hiss=self.load=self.contact=0.
        for d in self.carriers.values():d.transfer.fill(0.)
        self.scale=factor
        self.collision[:3]=0.
        if self.active=='maple':self.turn+=np.linalg.norm(self.spoon.v[:2])*.05
        for _ in range(3):self.mechanically(goal,stop,cut,1/60)
        if self.action=='core_down':
            stem=self.drives[self.active];j=self.cores.index(stem)
            if (stem.j[2]>0 and stem.q[2]==self.seats[j,2]
                    and np.linalg.norm(stem.q-self.seats[j])<.001 and np.linalg.norm(stem.v)<.001):
                self.pith_state[j]='seated'
        self.spoon_force=self.collision[0]/3.
        self.scrape=self.collision[1]
        if self.active=='maple' and self.spoon_force>.001 and self.grain:
            self.grain=[g for g in self.grain if (g[1]-self.spoon.q[0])**2+(g[2]-self.spoon.q[1])**2>.025**2]
        return on_hob,started,time.monotonic()
    def step(self,goal=None,stop=None,cut=None,factor=1,native=None,flight=None):
        if native is not None:self.dial=native.dial_reading
        else:self.dial+=np.clip(self.target-self.dial,-.135,.135)
        sample=flight.result() if flight is not None else self.mechanics(goal,stop,cut,factor)
        on_hob,self.mech_start,self.mech_end=sample
        self.power=self.dial*2100 if on_hob else 0.
        heat=self.target>0 or self.metal>20.001
        if heat and factor>1:self.simmer(factor,native)
        elif heat:
            for j in range(factor):
                self.thermal(.05)
                if self.stage>=0:
                    if self.stage==0 and not self.covered():raise RuntimeError('unseated lid')
                    self.hold[self.stage]+=.05
                if self.case=='discard' and self.stage==1 and self.hold[1]<160:
                    self.dumped+=min(self.drip,.05*1.35)
                if native is not None and self.stage>=0:native.heat_sample(self)
        self.weigh()
        self.impact+=sum(float(d.j.sum()) for d in self.drives.values())
