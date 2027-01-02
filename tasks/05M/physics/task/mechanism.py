"""Bounded couples at actual handles. Passive detents and gravity compensation."""
import math
import numpy as np
from .spec import *

class Handles:
    def __init__(self):
        self.trace=[];self.keeper=False
    def step(self,L,cmd):
        self.trace=[]
        self.keeper=(self.keeper or L.machine.latch) and L.angles[1]<2.4
        for j,k in enumerate(HINGES):
            i=len(BODIES)+j
            deg=L.angles[j];axis_id=0 if j==2 else 1;omega=L.w[i,axis_id]
            requested=cmd.get(k)
            if j==1:
                if requested is None:
                    # Over-centre keeper pressure at the actual latch, after closure.
                    torque=-2.8 if self.keeper else 0.
                else:
                    if requested>5:self.keeper=False
                    theta=math.radians(deg)
                    gravity=-6.2*9.81*(.027*math.cos(theta)+.327*math.sin(theta))
                    seal_pressure=-1.3 if requested<=0. and deg<2.5 else 0.
                    torque=max(-54.,min(54.,58*math.radians(requested-deg)-11*omega+gravity+seal_pressure))
                arm=.59
            else:
                detents=(0.,66.) if j==0 else (0.,24.,46.,72.)
                detent=min(detents,key=lambda a:abs(a-deg))
                lock=max(-.0018,min(.0018,.005*math.radians(detent-deg)-.0011*omega)) if abs(detent-deg)<8 else 0.
                # Finger couples on the swing lever and selector knurl.
                bound=.10 if j==0 else .035
                torque=lock if requested is None else max(-bound,min(bound,(.055 if j==0 else .024)*math.radians(requested-deg)-(.0035 if j==0 else .0019)*omega))
                arm=.090 if j==0 else .020
            if torque!=0.:
                lever=L.axes[i,:,2]*arm
                tip=L.p[i,:3]+lever
                x,y,z=lever
                perpendicular=(0.,-z,y) if axis_id==0 else (z,0.,-x)
                force=np.asarray(perpendicular)*(torque/(arm*arm))
                L.apply(i,tip,force);L.apply(i,L.p[i,:3],-force)
            self.trace.append((k,requested,float(deg),float(torque),float(torque*omega*H)))
