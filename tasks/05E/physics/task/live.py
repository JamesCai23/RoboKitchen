"""Single live stage. Only import Kit modules after SimulationApp starts."""
from .model import *
import os,wave,time,json,sys
from pathlib import Path

VIEWS={
 'room':([0,-.62,.92],[0,0,.023],69),
 'fruit':([-.305,-.298,.339],[-.405,0,.054],57),
 'edge':([-.319,-.24,.161],[-.441,-.067,.056],43),
 'lastcut':([-.21,-.17,.218],[-.345,.067,.061],42),
 'rawLift':([-.60,-.208,.154],[-.44,-.067,.095],53),
 'peel':([-.235,-.247,.31],[-.30,-.05,.139],62),
 'salt':([-.108,-.235,.261],[-.076,-.006,.117],56),
 'dew':([.056,-.212,.279],[-.048,.02,.086],43),
 'drip':([-.032,-.201,.233],[-.028,-.015,.069],47),
 'basin':([-.043,-.101,.405],[-.029,-.041,.040],39),
 'blot':([-.172,-.248,.28],[-.024,.035,.088],56),
 'rear':([.126,-.098,.363],[-.025,.158,.096],58),
 'stains':([-.203,-.623,.532],[-.224,-.247,.003],62),
 'glaze':([.403,-.044,.058],[.364,.075,.022],49),
 'transfer':([.098,-.427,.41],[.107,-.04,.07],82),
 'dish':([.451,-.107,.341],[.392,.145,.035],54),
 'wide':([.014,-.568,.875],[0,0,.025],72),
 'service':([.014,-.568,.875],[.35,0,.018],39),
 'detail':([.169,-.302,.151],[.36,-.166,.014],53)
}

class Sound:
    def __init__(self):
        self.tail=np.zeros((7200,2));self.rng=np.random.default_rng(SEED+1)
        t=np.arange(4280)/48000
        self.modes={}
        for kind,f,q,gain in [('rind',2150,320,8),('pith',584,630,2.4),('wood',493,102,3.1),
                ('land',1231,65,10),('drop',1602,91,1.1),('salt',4312,1175,.47),('fibre',860,490,8)]:
            self.modes[kind]=gain*np.exp(-q*t)*(np.sin(2*PI*f*t)+.4*np.sin(2*PI*f*1.78*t))
    def render(self,s):
        for kind,k,x,excite in s.signals:
            pan=np.clip(.5+x*.72,.075,.925)
            onset=min(2399,200*k)
            pulse=self.modes[kind]*excite
            if kind in ('pith','rind','salt','fibre'):pulse=pulse*self.rng.normal(.43,.56,len(pulse))
            for channel,weight in enumerate((1-pan,pan)):
                a=onset+int((1-weight)*19)
                self.tail[a:a+len(pulse),channel]+=m.sqrt(weight)*pulse
        out=self.tail[:2400].copy()
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        return np.rint(32767*np.tanh(out)).astype('<i2')

class Native:
    def advance(self,load):
        # Two 240 Hz material impulses drive each native support step.
        self.loads.append(load.copy())
        if len(self.loads)%2:return
        load=(self.loads[-2]+self.loads[-1])*.5
        self.force[:,2]=-load[self.slots]
        dt=2*H
        self.bodies.apply_forces_and_torques_at_position(self.force,self.zeros,np.ascontiguousarray(self.pos[:,:3],dtype='f'),self.ids,True)
        self.sim.simulate(dt,self.simtime);self.sim.fetch_results();self.simtime+=dt
        v=self.bodies.get_velocities().copy()
        support=TARE*(G+(v[self.order,2]-self.velocity[self.order,2])/dt)+load
        self.N+=support/6
        self.velocity=v
        net=None
        if self.contact is not None:
            try:
                net=self.contact.get_net_contact_forces(dt)[:,2].copy()
                self.Ncontact+=net/6
            except Exception as exc:
                self.contact=None;print('contact read fallback',exc)
        self.support.append((load,support,net,v[self.order,2]))
    def feedback(self,s):
        self.pos=self.bodies.get_transforms().copy()
        self.measured=self.Ncontact.copy()
        s.readback=self.N.copy()
        if hasattr(self,'z0'):
            dz=self.pos[self.order,2]-self.z0
            if not np.isfinite(dz).all() or np.max(np.abs(dz))>.0015:raise RuntimeError(('support deflection',dz))
            s.floor[:4]=DECK[:4]+np.where(abs(dz)>.000025,dz,0.)
        # The same top plane as the native ceramic meshes, including small
        # pitch and roll. Transform world normals back into lot coordinates.
        for z in (2,3):
            pose=self.pos[self.order[z]].astype(float)
            x,y,w,r=pose[3:]
            n=np.array([2*(y*w-r*x),-2*(x*w+r*y),1-2*(x*x+y*y)])
            s.slope[z]=-n[:2]/n[2]
            rel=pose[:3]-world([*CENTRES[z],0.])
            s.floor[z]=rel[2]+DECK[z]/n[2]-s.slope[z]@[rel[1],-rel[0]]
        self.N[:]=0;self.Ncontact[:]=0
