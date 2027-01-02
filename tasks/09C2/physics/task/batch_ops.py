"""Accelerated conservative contact branch and exact finite-volume loop."""
import numpy as np
from .kernel import lib
from .scene import RACK,PLATE
def pointers(*arrays):
    return np.array([a.ctypes.data for a in arrays],dtype=np.uintp)

class Bearing:
    def __init__(self,b,r,kg):
        self.args=pointers(b.pos,b.vel,b.contact_N,b.indent,b.wire_s,r,kg,b.site,b.blade_on)
        self.tools=np.empty((7,3));self.tools[:2]=RACK,PLATE
        self.defer=np.empty(b.n,np.int32)
    def residual(self,c,sheets):
        self.tools[2]=c
        self.tools[3],self.tools[4]=sheets[0]
        self.tools[5],self.tools[6]=sheets[1]
        lib.bearing(len(self.defer),self.args.ctypes.data,self.tools.ctypes.data,self.defer.ctypes.data)
        return np.flatnonzero(self.defer).tolist()

def heat_steps(b,xyz,angle,dt,count):
    n=b.n
    coil=np.clip(abs(angle['Bake'])/1.7,0,1)
    leak=.0013+.012*np.clip(abs(angle['Door']),0,1)
    loaded=np.array([abs(xyz['Tray'+str(k)][0])<.35 and .07<xyz['Tray'+str(k)][1]<.54 and .41<xyz['Tray'+str(k)][2]<.59 for k in range(2)])
    p=b.pos[:n];t=b.temp[:n]
    inside=(abs(p[:,0])<.35)&(p[:,1]>.065)&(p[:,1]<.55)&(p[:,2]>.41)&(p[:,2]<.62)
    contact=b.contact_N[:n]
    frac=contact/np.maximum(1e-10,contact.sum(1)[:,None])
    qsheet=np.empty((n,2));qsteel=np.empty(n);qwire=np.empty(n);qdish=np.empty(n);ev=np.empty((n,6))
    args=pointers(t,b.zone_g,b.water,b.vapor,frac,inside,qsheet,qsteel,qwire,qdish,ev)
    boundary=np.empty(6)
    rim,base,core,skin,choc,inclusion=t.T
    cooked=b.set[:n];brown=b.brown[:n];spread=b.spread[:n];melted=b.melt[:n]
    melt_weight=-np.expm1(-dt*.24)
    for _ in range(count):
        b.material_clock+=dt
        heater=coil*max(0.,min(1.,(190.5-b.oven)/1.5))
        b.oven+=dt*(heater*2.9-leak*(b.oven-22.))
        pan_heat=np.where(loaded,(b.oven-b.pan)*4.8,(22.-b.pan)*2.4)
        b.oven_seconds[:n]+=dt*inside
        boundary[:]=b.oven,b.pan[0],b.pan[1],b.blade_C,b.rack_C,b.plate_C
        lib.conduction(n,args.ctypes.data,dt,boundary.ctypes.data)
        pan_heat-=qsheet.sum(0)
        b.blade_C+=dt*(.25*(22.-b.blade_C)-qsteel.sum())/19.
        b.rack_C+=dt*(2.1*(22.-b.rack_C)-qwire.sum())/179.
        b.plate_C+=dt*(.65*(22.-b.plate_C)-qdish.sum())/240.
        b.flux+=float(ev.sum()/b.heat_dt)
        cooked+=(1-cooked)*(-np.expm1(-dt*.00055*np.maximum(t-60,0)))
        brown+=(1-brown)*(-np.expm1(-dt*.00017*np.maximum(t-119,0)))
        spread+=(1-spread)*(-np.expm1(-dt*.00065*np.maximum(rim-33,0)*(1-cooked[:,2])))
        melt=np.clip((choc-27)/8,0,1)
        melted+=(melt-melted)*melt_weight
        strain=np.maximum(rim-core,skin-core)
        b.crack[:n]=np.maximum(b.crack[:n],cooked[:,0]*spread*np.clip(strain/40,0,1))
        b.pan+=dt*pan_heat/(.34*870)
