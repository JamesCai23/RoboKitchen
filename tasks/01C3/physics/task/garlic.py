"""Cohesive cutting fixture for the separate garlic lot.

The clove is supported broadside so a guided lengthwise blade meets the
germ plane. Compression and newly fractured area come from relative tool
motion. No recipe milestones, forced cuts or prescribed food translations.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
import trimesh
from .stage import ROOT,HERE
from .physics import Contact,DT

DENSITY=1060.
RINGS=38
WIDTH=40
NCHIPS=12
CUT_WORK=43.   # estimated J/m² of new projected area
EDGE=.000024
GERM_WORK=.00051
GRAV=9.81
H=.00005

def partition(rings,start,end):
    """Paired transverse cut faces use the same oriented boundary ring.
    Generated sub-mesh volume is included once in the parent tissue.
    """
    x=rings[start:end+1]
    n,m=x.shape[:2]
    a=np.arange((n-1)*m)
    b=a//m*m+(a+1)%m
    caps=[]
    for j in range(m//2-1):
        for row in [[j,m-1-j,j+1],[j+1,m-1-j,m-2-j]]:
            caps.extend([row,[k+(n-1)*m for k in row[::-1]]])
    tri=np.vstack([np.c_[a,b,a+m],np.c_[a+m,b,b+m],caps])
    shape=trimesh.Trimesh(x.reshape(-1,3),tri,process=False)
    if not shape.is_winding_consistent:trimesh.repair.fix_normals(shape)
    if shape.volume<0:shape.invert()
    if not shape.is_volume:raise RuntimeError('non-manifold garlic segment')
    return shape

@dataclass
class Edge:
    mass:float=.217
    position:float=.035
    velocity:float=0.
    cap:float=12.
    work:float=0.

    def integrate(self,command_n,load_n):
        if not np.isfinite(command_n) or abs(command_n)>self.cap+1.e-8:
            raise ValueError('blade force outside cap')
        start=self.position
        self.velocity+=H*(command_n+load_n-self.mass*GRAV)/self.mass
        self.position+=self.velocity*H
        self.work+=command_n*(self.position-start)

def fall(z,v,stop,seconds):
    """Analytic ballistic motion to an inelastic board contact under
    lateral guide constraint. An impact consumes the remaining vertical
    momentum. Zero restitution is a wet tissue assumption.
    """
    gap=max(0.,z-stop)
    hit=(v+np.sqrt(v*v+2*GRAV*gap))/GRAV
    if hit>=seconds:
        return z+v*seconds-.5*GRAV*seconds**2,v-GRAV*seconds,0.,seconds
    return stop,0.,GRAV*seconds-v,hit

class Clove:
    def __init__(self):
        stage=Usd.Stage.Open(str(HERE/'meal.usdc'))
        def retrieve(part):
            p=stage.GetPrimAtPath(ROOT+'garlic/'+part)
            return np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float).reshape(RINGS,WIDTH,3)
        data=[retrieve(name) for name in ['lobe_0','lobe_1','germ']]
        # Reset orientation only. Rotate the existing lobe interface into
        # a vertical plane for a long-axis fixture cut, keeping the same lot.
        split=(data[0][:,0,2]+data[1][:,0,2])*.5
        base=min(p[:,:,1].min() for p in data)
        for p in data:
            p[:,:,1],p[:,:,2]=(-(p[:,:,2]-split[:,None]),p[:,:,1]-base)
        self.rings=data
        self.sections={}
        self.native_edge=None
        self.bounds=np.rint(np.linspace(0,RINGS-1,NCHIPS+1)).astype(int)
        self.parts=[[partition(data[i],int(a),int(b)) for a,b in zip(self.bounds,self.bounds[1:])] for i in range(2)]
        # The blade crosses the germ. Interpolate the two exact boundary
        # points on the parent rings and cap the two resulting half-germs.
        # A two-pronged catch lifts both pieces on a shared guide.
        parent=data[2]
        def split_row(row):
            a,b=row[:,9],row[:,10]
            f=(-a[:,1]/(b[:,1]-a[:,1]))[:,None]
            return a+(b-a)*f
        outer=parent[:,:20]
        inner=parent[:,20:][:,::-1]
        o=split_row(outer)[:,None,:]
        r=split_row(inner)[:,None,:]
        left=np.concatenate((outer[:,:10],o,r,inner[:,:10][:,::-1]),axis=1)
        right=np.concatenate((o,outer[:,10:],inner[:,10:][:,::-1],r),axis=1)
        self.germ_halves=[partition(v,0,RINGS-1) for v in (left,right)]
        self.germ=partition(data[2],0,RINGS-1)
        assert abs(sum(p.volume for p in self.germ_halves)-self.germ.volume)<1.e-11
        # The de-shearing transform aligns the blade plane without changing
        # local section area. Check against the measured allocation.
        self.mass=np.array([[p.volume*DENSITY for p in half] for half in self.parts])
        self.germ_mass=self.germ.volume*DENSITY
        self.total=self.mass.sum()+self.germ_mass
        self.height=max(p[:,:,2].max() for p in data)
        self.top=np.max(np.stack([p[:,:,2].max(axis=1) for p in data]),axis=0)
        self.bottom=np.min(np.stack([p[:,:,2].min(axis=1) for p in data]),axis=0)
        self.length=data[0][:,0,0]
        self.dx=np.gradient(self.length)
        self.height_cut=np.zeros(RINGS)
        self.fresh=np.zeros((2,NCHIPS-1))
        self.limits=np.array([[np.ptp(p[k,:,2]) for k in self.bounds[1:-1]] for p in data[:2]])
        self.widths=np.array([[np.ptp(p[k,:,1]) for k in self.bounds[1:-1]] for p in data[:2]])
        self.surface_area=0.
        self.damage=0.
        self.germ_v=0.
        self.germ_z=0.
        self.germ_free=False
        self.germ_on_pick=False
        self.germ_load=0.
        self.pick=Edge(.004,.0,cap=.6)
        self.blade=Edge()
        self.rail_x=self.rail_v=self.yaw=self.yaw_rate=0.
        self.rail_work=0.
        self.tip_x=-.022
        self.tip_v=0.
        self.supported=True
        self.t=0.
        self.journal=[]
        self.support_log=[]
        self.dz=np.zeros((2,NCHIPS))
        self.vz=np.zeros_like(self.dz)
        self.floor=np.asarray([[-p.bounds[0,2] for p in parts] for parts in self.parts])

    def supported_regions(self):
        """Open only measured seams, preserving each paired ring."""
        for side in range(2):
            begin=0
            for end in range(1,NCHIPS+1):
                if end<NCHIPS and self.fresh[side,end-1]<self.limits[side,end-1]-1.e-8:continue
                key=side,begin,end
                if key not in self.sections:
                    self.sections[key]=partition(self.rings[side],int(self.bounds[begin]),int(self.bounds[end]))
                p=self.sections[key]
                yield (side,begin,end,p,self.dz[side,begin],self.mass[side,begin:end].sum())
                begin=end

    def settle(self):
        # Blade guides constrain x and y only. Each newly cut column
        # inherits the prior vertical velocity and settles by gravity.
        for side in range(2):
            first=0
            for last in range(1,NCHIPS+1):
                if last<NCHIPS and self.fresh[side,last-1]<self.limits[side,last-1]-1.e-8:continue
                group=(side,slice(first,last))
                end=self.floor[group].max()
                mass=self.mass[group].sum()
                z,v,impulse,t=fall(self.dz[side,first],self.vz[side,first],end,DT)
                self.dz[group]=z
                self.vz[group]=v
                self.support_log.append((self.t,side,first,last,mass,z,v,impulse*mass,t))
                first=last

    @property
    def split(self):
        return bool(np.all(self.height_cut>=self.top-self.bottom-1.e-8))

    @property
    def chip_count(self):
        return int(2+np.sum(self.fresh>=self.limits-1.e-8)) if self.split else 1

    def section(self,plane):
        if plane is None:return self.top,self.bottom,self.dx,self.height_cut
        if not 1<=plane<NCHIPS:raise ValueError('cross-cut must intersect a seam')
        k=self.bounds[plane]
        idx=plane-1
        top=np.array([np.max(p[k,:,2]) for p in self.rings[:2]])+self.dz[:,plane]
        return top,top-self.limits[:,idx],self.widths[:,idx],self.fresh[:,idx]

    def traverse_tick(self,x,yaw):
        # Move the blade carriage horizontally under force and angular
        # torque limits. The edge must clear the material throughout.
        start=self.t
        peak=torque_peak=0.
        for _ in range(round(DT/H)):
            if self.blade.position<=self.height+.001:
                raise RuntimeError('insufficient blade clearance')
            force=np.clip(355*(x-self.rail_x)-16.2*self.rail_v,-2.,2.)
            torque=np.clip(.72*(yaw-self.yaw)-.068*self.yaw_rate,-.185,.185)
            self.rail_work+=H*(force*self.rail_v+torque*self.yaw_rate)
            self.rail_v+=H*force/self.blade.mass
            self.yaw_rate+=H*torque/.0017
            self.rail_x+=H*self.rail_v
            self.yaw+=H*self.yaw_rate
            self.blade.integrate(self.blade.mass*GRAV+750*(.035-self.blade.position)-23*self.blade.velocity,0.)
            self.t+=H
            peak=max(peak,abs(force))
            torque_peak=max(torque_peak,abs(torque))
        self.settle()
        self.journal.append(dict(start_s=start,rail_x_m=self.rail_x,yaw_rad=self.yaw,
                 peak_rail_N=peak,peak_torque_Nm=torque_peak,work_J=self.rail_work))

    def approach_tick(self):
        # A guided fine pick advances in the newly opened channel.
        if not self.split or self.blade.position<self.height+.004:
            raise ValueError('insufficient clearance for germ access')
        for _ in range(round(DT/H)):
            force=np.clip(-17*self.tip_x-.49*self.tip_v,-.41,.41)
            self.tip_v+=H*force/self.pick.mass
            self.tip_x+=H*self.tip_v
            self.t+=H
        self.journal.append(dict(time_s=self.t,pick_x_m=self.tip_x,pick_v_m_s=self.tip_v))

    def accelerate(self,library):
        import ctypes as ct
        self.native_edge=library.edge_step
        self.native_edge.argtypes=[ct.c_int]*2+[ct.c_double]*6+[ct.c_void_p]*5
        self.native_edge.restype=None
        # Immutable boundary triangulations for registered cut-plane pairs.
        for i in range(2):
            for a in range(NCHIPS):
                self.sections[i,a,a+1]=self.parts[i][a]
                self.sections[i,a,NCHIPS]=partition(self.rings[i],int(self.bounds[a]),RINGS-1)

    def slice_tick(self,force_n,plane=None,target=None):
        # The blade meets a spring-loaded resisting process zone. Only
        # positive work overcoming the cohesive load advances the crack.
        start=self.t
        # Geometric tolerance of the fixture's 38 longitudinal stations.
        expect=0. if plane is None else self.length[self.bounds[plane]]
        angle=0. if plane is None else np.pi/2
        if abs(self.rail_x-expect)>.00014 or abs(self.yaw-angle)>.003:
            raise RuntimeError('blade outside registered section')
        top,bottom,width,depth=self.section(plane)
        before=self.surface_area
        board_impulse=0.
        tissue_impulse=0.
        peak_approach=0.
        min_gap=1.
        if target is not None and self.native_edge is not None:
            b=self.blade
            st=np.array([b.position,b.velocity,b.work,self.surface_area,0.,0.,0.,1.],dtype='d')
            arrays=[np.ascontiguousarray(a,dtype='d') for a in (top,bottom,width,depth)]
            self.native_edge(len(top),round(DT/H),H,target,b.mass,GRAV,CUT_WORK,EDGE,
                *(a.ctypes.data for a in arrays),st.ctypes.data)
            depth[:]=arrays[3]
            (b.position,b.velocity,b.work,self.surface_area,board_impulse,tissue_impulse,
                peak_approach,min_gap)=st.tolist()
            self.t+=DT
        else:
            for _ in range(round(DT/H)):
                b=self.blade
                gap=b.position
                normal=max(0.,-gap*82000.-136.*b.velocity) if gap<0 else 0.
                min_gap=min(min_gap,gap)
                front=top-depth
                compressed=np.maximum(front-gap,0)
                active=(depth<top-bottom-1e-9)&(compressed>0)
                resistance=np.where(active,np.minimum(1.,compressed/EDGE)*CUT_WORK*width,0.)
                reaction=float(resistance.sum())
                tissue_impulse+=H*reaction
                board_impulse+=H*normal
                if normal+reaction>0:peak_approach=max(peak_approach,-b.velocity)
                drive=force_n(b) if callable(force_n) else force_n
                b.integrate(drive,reaction+normal)
                work=np.maximum(gap-b.position,0.)*resistance
                opened=np.minimum(np.maximum(0.,top-bottom-depth),
                         np.minimum(np.maximum(front-b.position,0.),work/(CUT_WORK*width)))
                self.surface_area+=float(opened@width)
                depth+=opened
                self.t+=H
        self.settle()
        rec=dict(start_s=start,plane=plane,position_m=self.blade.position,velocity_m_s=self.blade.velocity,
              rail_x_m=self.rail_x,yaw_rad=self.yaw,
              support_Ns=board_impulse,tissue_Ns=tissue_impulse,peak_approach_m_s=peak_approach,
              depth_m=depth.tolist(),penetration_m=max(-min_gap,0.),
              new_area_m2=self.surface_area-before,fracture_work_J=(self.surface_area-before)*CUT_WORK,
              applied_work_J=self.blade.work,mass_kg=self.total)
        self.journal.append(rec)
        outputs=[]
        if tissue_impulse:
            outputs.append(Contact('knife','garlic',(self.rail_x,0.,max(self.blade.position,0.)),
                tissue_impulse/DT,approach_m_s=peak_approach,station=0 if plane is None else plane%6))
        if board_impulse:
            outputs.append(Contact('knife','board',(self.rail_x,0.,0.),board_impulse/DT,approach_m_s=peak_approach))
        return tuple(outputs)

    def lift_tick(self,force_n):
        # Constrained fine pick: hook begins just underneath the central
        # germ in a fixed channel, with 0.35 mm free travel before contact.
        if abs(self.tip_x)>.0003:raise RuntimeError('pick outside germ channel')
        impulse=0.
        sliding=0.
        for _ in range(round(DT/H)):
            p=self.pick
            gap=p.position-self.germ_z-.00035
            tension=np.clip(92*gap+.047*(p.velocity-self.germ_v),0,.24) if gap>0 and self.split else 0.
            if not self.germ_free:
                resistance=31.*self.germ_z+.049*self.germ_v
            else:resistance=.012*self.germ_v
            if self.germ_z<0:resistance+=180.*self.germ_z+.045*self.germ_v
            before=self.germ_z
            self.germ_v+=H*((tension-resistance)/self.germ_mass-GRAV)
            self.germ_z+=H*self.germ_v
            if not self.germ_free:
                self.damage+=max(0.,self.germ_z-before)*max(0.,tension-.023)
                if self.damage>=GERM_WORK:self.germ_free=True
            self.germ_on_pick=bool(self.germ_free and tension>0.)
            drive=force_n(p) if callable(force_n) else force_n
            p.integrate(drive,-tension)
            impulse+=tension*H
            sliding+=abs(self.germ_z-before)
            self.t+=H
        self.germ_load=impulse/DT
        self.journal.append(dict(time_s=self.t,pick_m=self.pick.position,
                         germ_m=self.germ_z,germ_load_N=self.germ_load,
                         bond_work_J=self.damage,detached=self.germ_free))
        return (Contact('pick','garlic',(0.,0.,self.pick.position),self.germ_load,
                slip_m_s=sliding/DT,tangential_N=self.germ_load*.25),) if impulse else ()

    def regions(self):
        """Return mass-conserving topology for the host and paired cut rings.
        A host must physically support each group it separates after a cut.
        """
        pieces=[]
        for side,halves in enumerate(self.parts):
            group=0
            for i,p in enumerate(halves):
                solid=p.copy()
                solid.apply_translation((0.,0.,self.dz[side,i]))
                if i and self.fresh[side,i-1]>=self.limits[side,i-1]-1e-8:group+=1
                pieces.append(dict(path=f'garlic/lobe_{side}/piece_{i:02}',parent=f'lobe_{side}',
                        group=f'{side}_{group}' if self.split else 'whole',solid=solid,mass_kg=self.mass[side,i]))
        for i,section in enumerate(self.germ_halves):
            pieces.append(dict(path=f'garlic/germ_{i}',parent='garlic',group='pick' if self.germ_free else 'whole',
                               solid=section,mass_kg=section.volume*DENSITY))
        return pieces
