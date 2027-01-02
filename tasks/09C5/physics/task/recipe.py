"""A feedback controller. A generator yields after each 50 ms control command."""
import math
import numpy as np
from .reach import Z, HOMES, RADIUS, lane, ceiling
from .root import CUTS,SLOPES,BOARD
from .material import BOWL,OIL,PAN,TRAY,TOWEL,PLATE

from . import paper, ceramic, pinch
from scipy.spatial.transform import Rotation

class Recipe:
    verify=False
    repair_only=False
    material_s=0.
    material_steps=0
    heat_test=None
    contrast=None
    unscaled=False
    paired_until=-1
    paired_label=None

    def __init__(self,w,m,seeds,variant='recipe'):
        self.w=w;self.m=m;self.seeds=seeds;self.variant=variant;self.stage='reset'
        self.focus=BOARD;self.span=.52;self.phase_tick=0;self.tick=0;self.events=[]
        self.dosing=None
        self.base_N=np.zeros(len(m.m))
        self.fold_N=np.zeros(len(m.m))
        self.paper_records={}
        self.jet=[]
        self.lip=None
        self.jet_impulse=np.zeros(3)
        self.flow_source=None
        self.blot=np.zeros(len(m.m));self.emit=False;self.fractures=[];self.notes=[]

    def mouth(self,k):
        w=self.w
        rot=Rotation.from_quat(w.tp[w.index[k],3:]).as_matrix()
        down=rot[2,:2]
        rim=-RADIUS[k]*down/max(1e-9,np.linalg.norm(down))
        return w.at(k)+rot@np.r_[rim,w.scene.stockheight[k]+.018],rot[2,2]

    def step_contrast(self):
        w=self.w
        self.contrast.step(w.pose[:,:3],w.vel[:,:3],w.low,w.high,.05,self.base_N,self.fold_N)

    def couple(self,after_material=None):
        w,m=self.w,self.m
        m.flow=0.
        self.jet_impulse.fill(0.)
        for entry in self.jet[:]:
            k,pos,velocity,kg=entry
            velocity[2]-=.05*9.81
            pos+=.05*velocity
            center=OIL if k=='oil' else PAN
            if pos[2]<=(m.oil_level if k=='oil' else m.syrup_level):
                if np.linalg.norm(pos[:2]-center[:2])>(.083 if k=='oil' else .103):
                    raise RuntimeError(f'{k} stream missed receiver at {pos}')
                m.receive(k,kg)
                self.jet_impulse+=kg*velocity
                self.jet.remove(entry)
        if self.dosing:
            k=self.dosing
            self.lip,up=self.mouth(k)
            if up<.14:
                self.flow_source=k
                kg=m.dose(k,.05)
                if kg>0:
                    self.jet.append([k,self.lip.copy(),np.array([0.,.046,-.08]),kg])
        self.base_N,self.fold_N=paper.sample(w)
        self.blot=self.fold_N>0.
        self.material_steps=0
        # Verification alone subcycles unattended thermal and moisture dynamics.
        # Evaluate the actual endpoint at each original 50 ms material step.
        if self.verify and self.heat_test is not None and not self.unscaled:
            from .hold import Hold
            states=[m] if self.contrast is None else [m,self.contrast]
            holds=[Hold(state,w,self.base_N,self.fold_N) for state in states]
            for _ in range(300):
                for h in holds:h.step()
                self.material_steps+=1
                self.material_s+=.05
                if self.heat_test():break
            for h in holds:h.finish()
        else:
            m.step(w.pose[:,:3],w.vel[:,:3],w.low,w.high,.05,self.base_N,self.fold_N)
            # The primary state is final for this tick. Seed flight touches
            # only its own arrays and sesame stock. The independent 160 C
            # material branch has no inputs from those and never drives RTX.
            if after_material is not None:after_material(self)
            elif self.contrast is not None:self.step_contrast()
            self.material_steps=1
            self.material_s+=.05
        if self.emit:
            self.lip,up=self.mouth('sesame')
            n=self.seeds.emit(self.lip,48) if up<0. else 0
            m.stock['sesame']=max(0.,m.stock['sesame']-n*m.issued['sesame']/self.seeds.count)
        self.seeds.step(m)
