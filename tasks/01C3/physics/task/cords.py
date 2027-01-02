"""Cohesive dorsal strand model. Calibrate on fixed raw supports.
Each pick is a spring-driven slider perpendicular to the local dorsal line.
Only elastic reactions transmit its load. There is no prescribed food motion.
"""
from pathlib import Path
import argparse,json,wave
import numpy as np
from .anatomy import IDS,Spec
from .physics import Kitchen,DT,Input,Contact
from .stage import ROOT,mesh,shader
from pxr import Usd,UsdGeom,Sdf

NODE_COUNT=13
STEP=.00005
ROOT_INDEX=5
CUT_DISTANCE=.00155
BOND_K=12.
AXIAL_K=170.
COVISC=.0102
PICK_K=92.
PICK_MASS=.004
GRAV=9.81

class Dorsal:
    def __init__(self,model):
        self.model=model
        self.parts=[list(Spec(i).surfaces()) for i in range(14)]
        self.tubes=[next(p for p in parts if p.kind=='vein') for parts in self.parts]
        self.anchor=np.stack([p.xyz[:-2].reshape(73,10,3).mean(axis=1)[::6] for p in self.tubes])
        self.mass=model.veins[:,None,None]/NODE_COUNT
        self.rest=np.linalg.norm(np.diff(self.anchor,axis=1),axis=2,keepdims=True)
        self.position=self.anchor.copy()
        self.velocity=np.zeros_like(self.position)
        line=self.anchor[:,ROOT_INDEX+1]-self.anchor[:,ROOT_INDEX-1]
        normal=np.c_[line[:,1],-line[:,0],np.zeros(len(IDS))]
        self.axis=normal/np.linalg.norm(normal,axis=1)[:,None]
        self.pick=np.full(14,-.00065)
        self.speed=np.zeros(14)
        self.engaged=np.zeros(14,bool)
        self.floor=np.array([parts[0].xyz[:,2].min()+.00035 for parts in self.parts])
        self.vertical_peak=np.zeros(14)
        self.bonds=np.ones((14,NODE_COUNT),bool)
        self.released_time=np.full((14,NODE_COUNT),-1.)
        self.bond_work=np.zeros((14,NODE_COUNT))
        self.work=np.zeros(14)
        self.peak=np.zeros(14)
        self.journal=[]
        self.seconds=0.
        self.native=None

    def accelerate(self,library):
        import ctypes as ct
        self.native=library.strand
        self.native.argtypes=[ct.c_void_p]*20+[ct.c_double,ct.c_double,ct.c_int]
        self.native.restype=None

    def solve_native(self,targets,impulse,slip,fastest):
        inputs=[self.position,self.velocity,self.anchor,self.mass,self.rest,self.axis,self.pick,
              self.speed,self.engaged,self.floor,self.vertical_peak,self.bonds,self.released_time,
              self.bond_work,self.work,self.peak,np.ascontiguousarray(targets,dtype='d'),impulse,slip,fastest]
        if not all(a.flags.c_contiguous and (a.dtype==np.bool_ if i in (8,11) else a.dtype==np.float64)
                   for i,a in enumerate(inputs)):raise ValueError('strand layout')
        self.native(*(a.ctypes.data for a in inputs),self.seconds,STEP,round(DT/STEP))
        self.seconds+=DT

    def step(self,targets):
        if np.asarray(targets).shape!=(14,) or not np.isfinite(targets).all():raise ValueError('fixture drives')
        impulse=np.zeros(14)
        slip=np.zeros(14)
        fastest=np.zeros(14)
        if self.native:self.solve_native(targets,impulse,slip,fastest)
        for _ in range(0 if self.native else round(DT/STEP)):
            # The hook approaches the cord from underneath the recessed
            # line. Short-range normal force engages only after contact.
            delta=self.position-self.anchor
            local=(delta[:,ROOT_INDEX]*self.axis).sum(axis=1)
            rate=(self.velocity[:,ROOT_INDEX]*self.axis).sum(axis=1)
            gap=self.pick-local
            load=np.where(gap>0,np.clip(PICK_K*gap+.021*(self.speed-rate),0,.39),0)
            drive=np.clip(21*(targets-self.pick)-.54*self.speed,-.48,.48)
            impulse+=load*STEP
            fastest=np.maximum(fastest,np.where(load>0,np.maximum(self.speed-rate,0.),0.))
            self.peak=np.maximum(self.peak,np.abs(drive))
            self.speed+=(drive-load)/PICK_MASS*STEP
            self.pick+=self.speed*STEP
            self.work+=self.speed*STEP*drive
            slip+=np.abs(self.speed-rate)*STEP*(load>0)
            # Stretch-only springs preserve free slack and transmit a pull
            # progressively from the hooked point into adjacent attachments.
            span=np.diff(self.position,axis=1)
            length=np.linalg.norm(span,axis=2,keepdims=True)
            tangent=span/np.maximum(length,1.e-9)
            strain_rate=(np.diff(self.velocity,axis=1)*tangent).sum(axis=2,keepdims=True)
            tension=np.maximum(0.,AXIAL_K*(length-self.rest)+COVISC*strain_rate)
            force=np.zeros_like(self.position)
            force[:,:-1]+=tangent*tension
            force[:,1:]-=tangent*tension
            force[:,ROOT_INDEX]+=load[:,None]*self.axis
            # Hook shoulders resist transverse slip once the cord enters
            # the throat. Vertical support is necessary under gravity.
            self.engaged|=(load>.001)
            side=delta[:,ROOT_INDEX]-local[:,None]*self.axis
            slip_v=self.velocity[:,ROOT_INDEX]-rate[:,None]*self.axis
            clamp=np.clip(-16.*side-.0038*slip_v,-.021,.021)*self.engaged[:,None]
            force[:,ROOT_INDEX]+=clamp
            self.vertical_peak=np.maximum(self.vertical_peak,np.abs(clamp[:,2]))
            contact=self.floor[:,None]-self.position[:,:,2]
            force[:,:,2]+=np.where(contact>0,np.maximum(0.,15.*contact-.004*self.velocity[:,:,2]),0.)
            force[:,:,2]-=self.mass[:,:,0]*GRAV
            norm=np.linalg.norm(delta,axis=2)
            broken=(norm>CUT_DISTANCE)&self.bonds
            self.bond_work[broken]=.5*BOND_K*norm[broken]**2
            self.released_time[broken]=self.seconds
            self.bonds[broken]=False
            force-=(BOND_K*delta+.0057*self.velocity)*self.bonds[:,:,None]
            # Mobile strand drag is viscous. Gravity and residual tension
            # remain after the last bond opens.
            force-=.000174*self.velocity
            self.velocity+=STEP*force/self.mass
            self.position+=STEP*self.velocity
            self.seconds+=STEP
        if not np.isfinite(self.position).all():raise FloatingPointError('strand integrator')
        record=dict(time_s=self.seconds,hook_m=self.pick.tolist(),hook_velocity=self.speed.tolist(),
            force_limit_N=.48,drive_work_J=self.work.tolist(),impulse_Ns=impulse.tolist(),
            bonds=self.bonds.tolist(),points_m=self.position.tolist(),velocity_m_s=self.velocity.tolist(),
            fracture_J=self.bond_work.tolist())
        self.journal.append(record)
        return tuple(Contact('pick_lip',uid,tuple(self.position[i,ROOT_INDEX]),impulse[i]/DT,
                  slip_m_s=slip[i]/DT,approach_m_s=fastest[i],tangential_N=.2*impulse[i]/DT,
                  station=2,separation_m=self.pick[i]) for i,uid in enumerate(IDS) if impulse[i]>0)

    def receive(self):
        # A separated mass must have released all local attachments before
        # changing custody. Store the actual station history and preserve ID.
        for i,uid in enumerate(IDS):
            if self.bonds[i].any() or not self.model.has_vein[i]:continue
            self.model.release(i,self.bond_work[i].sum(),self.pick[i])

    def surface(self,i):
        part=self.tubes[i]
        ring=part.xyz[:-2].reshape(73,10,3)
        # Cubic strand between the 13 measured material nodes, preserving
        # each node and the curvature of the underlying undeformed tissue.
        shift=self.position[i]-self.anchor[i]
        g=np.gradient(shift,axis=0)
        seg=np.minimum(11,np.arange(73)//6)
        u=(np.arange(73)/6.-seg)[:,None]
        q=u*u*(3.-2.*u)
        path=ring.mean(1)+shift[seg]*(1.-q)+shift[seg+1]*q
        path+=u*(1.-u)*((1.-u)*g[seg]-u*g[seg+1])
        tangent=np.gradient(path,axis=0)
        tangent/=np.maximum(1.e-10,np.linalg.norm(tangent,axis=1,keepdims=True))
        normal=np.cross([0.,0.,1.],tangent)
        normal/=np.maximum(1.e-10,np.linalg.norm(normal,axis=1,keepdims=True))
        vertical=np.cross(tangent,normal)
        radius=np.linalg.norm(ring-ring.mean(1,keepdims=True),axis=2)
        # Local incompressibility during stretch. Conserve the complete
        # distributed tissue volume while following the measured path.
        old=np.linalg.norm(np.gradient(ring.mean(1),axis=0),axis=1)
        now=np.maximum(np.linalg.norm(np.gradient(path,axis=0),axis=1),old*.31)
        phase=np.linspace(0.,1.,73)
        profile=1.+.152*np.sin(37*phase+i)+.11*np.cos(65*phase+.7*i)
        area=np.mean(radius**2,axis=1)
        profile*=np.sqrt((old*area).sum()/(profile**2*old*area).sum())
        radius*=np.sqrt(old/now)[:,None]*profile[:,None]
        theta=np.arange(10)*np.pi/5
        moved=path[:,None,:]+radius[:,:,None]*(normal[:,None,:]*np.cos(theta)[None,:,None]
                    +vertical[:,None,:]*np.sin(theta)[None,:,None])
        return np.vstack([moved.reshape(-1,3),moved[0].mean(0),moved[-1].mean(0)])

    def export(self,destination):
        stage=Usd.Stage.CreateNew(str(destination))
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
        UsdGeom.Xform.Define(stage,'/World/Meal')
        shader(stage)
        for i,uid in enumerate(IDS):
            # Independent supports use fixed offsets. The measured
            # relative tissue and strand coordinates are preserved.
            parent=UsdGeom.Xform.Define(stage,ROOT+uid)
            parent.AddTranslateOp().Set((.138*(i%4),.147*(i//4),0.))
            for part in self.parts[i]:
                if part.kind=='embedded':continue
                solid=part.solid()
                if part.kind=='vein':solid.vertices=self.surface(i)
                m=mesh(stage,ROOT+uid+'/'+part.name,solid,part.rgb,part.roughness,part.opacity,
                   self.model.T[i,part.station,part.layer])
                if part.kind=='vein':
                    m.GetPrim().CreateAttribute('tissue:attached',Sdf.ValueTypeNames.Bool).Set(bool(self.bonds[i].any()))
        stage.GetRootLayer().Save()
