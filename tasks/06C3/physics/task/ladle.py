"""Guided ladle. The source frame owns the grains until after the lift."""
import numpy as np
from math import sin,cos,pi,hypot,sqrt,atan2
from .stew import LAD,vec

# Disc quadrature in the same flared bowl as bowl.h and surface.crock.
FLAT=.029
def floor_at(radius,b):
 return np.maximum(0,(radius-FLAT)*b[4]/(b[3]-FLAT))
def volume(b,plane):
 r=b[3];x=r*np.sqrt((np.arange(24)+.5)/24)[:,None]
 y=x*np.cos(np.arange(36)*pi/18)
 return (pi*r*r*1e6)*np.maximum(0.,plane-floor_at(x,b)+y*np.tan(b[5])).mean()
def retention(b):
 if b[5]>=pi/2:return 0.
 return volume(b,b[4]-b[3]*np.tan(b[5]))

def init(s):
 s.sweep=vec(-1.,0.);s.az_goal=s.az_speed=0.
 s.hits=np.zeros((len(s.p),12))
 s.sauced=np.zeros((6,3)) # mass moments for deposited gravy
 s.stream=0.;s.head=0.;s.surface=0.
 s.rim_min=1.;s.rim_max=-1.

def flux(s,h):
 # Advected fluid enters over the submerged moving lip. A viscous sheet
 # drains back down the tilted skirt as the edge clears the free surface.
 b=s.b[LAD];src=s.b[0];t=s.t
 if t.gravy<1 or b[5]<0:return
 yaw=s.sweep[1];sn=sin(b[5]);cs=cos(b[5])
 R,H=b[3:5]
 low=b[2]-src[2]-sn*R+cs*H
 s.rim_min=min(low,s.rim_min);s.rim_max=max(low,s.rim_max)
 head=s.surface-low
 s.head=head
 if head<=0:return
 width=2*R*sqrt(max(0,1-max(0,1-head/(R*sn+1.e-8))**2))
 sweep=max(0,b[6]*cos(yaw)+b[7]*sin(yaw)+b[9]*(cs*H-sn*R))
 rate=1.e6*width*head*(.48*sweep+.086*sqrt(2*9.81*head))
 # Through-flow under the lip, limited by the current fill.
 # Exchange real mass and enthalpy at each wetted substep. The moving
 # pocket is limited to half the empty volume to allow for solids.
 dm=np.clip(h*(rate-3.8*sn*s.stream),-s.stream,min(76.-s.stream,max(0.,t.gravy-1.1)))
 if dm>0:
  s.temp[LAD]=(s.temp[LAD]*s.stream+t.sauceT*dm)/(s.stream+dm)
 elif dm<0:t.sauceT=(t.sauceT*t.gravy-s.temp[LAD]*dm)/(t.gravy-dm)
 oil=t.oilmass*dm/t.gravy
 s.liq[LAD,4]+=dm;s.liq[LAD,0]+=oil;s.stream+=dm
 t.solids*=1-dm/t.gravy;t.gravy-=dm;t.oilmass-=oil

def sample(s):
 j=int(s.sweep[0]);b=s.b[LAD]
 if j<0:return
 h=s.hits
 s.contact=h[:,0].sum()*20
 s.surface=s.fluidlevel(j)
 s.peaks[3]=max(s.contact,s.peaks[3])
 force=h[:,1].sum()*20
 s.loads[j]=max(0.,s.loads[j]-force)
 s.applied[2]+=force
 s.work+=abs(force*b[8])*.05+h[:,2].sum()
 ids=np.flatnonzero((h[:,0]>0)|(h[:,10]>0))
 s.trace('bowl',source=j,pose=b[:10],yaw=s.sweep[1],ids=ids,contacts=h[ids],
         surface=s.surface,head=s.head,flux_g=s.stream,effort_N=s.applied[:3],
         source_xyz=s.b[j,:3],local=s.p[ids,1:10])
 s.contacts.flush()
