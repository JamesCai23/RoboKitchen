"""Shared raw rest geometry before the first PhysX simulation step."""
from .design import BOWL,BOWL_TARE,SCALE_K,HOMES,LOTS,HOB,PARK,COUNTER
import numpy as np

def issue():
    return {
        'Bowl':(BOWL-[0,0,BOWL_TARE*9.81/SCALE_K],BOWL_TARE,.003),
        **{k:((*HOMES[k],COUNTER),.065+g*.0001,.00024) for k,(g,rho,r) in LOTS.items()},
        'Pan':(HOB,.52,.0038),'Whisk':(PARK['Whisk'],.068,.00056),
        'Ladle':(PARK['Ladle'],.102,.0008),'Paper':(PARK['Paper'],.012,.00003),
        'Turner':(PARK['Turner'],.132,.0011)
    }

class RestPose:
    def __init__(self,name):
        pos,self.mass,self.inertia=issue()[name]
        self.name=name
        self.p=np.array(pos,float)
        self.v=np.zeros(3)
        self.a=self.w=0.
