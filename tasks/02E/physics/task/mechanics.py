"""SI, world Z-up. Bounded cutting and handling drives. No animation clocks."""
from pathlib import Path
import numpy as np, json, math, time
from scipy.spatial.transform import Rotation
from math import pi,sin,cos
A=np.asarray
E=np.eye(3)
UP=E[2]
def rot(i,v):
    return Rotation.from_rotvec(E[i]*v).as_matrix()
def norm(x):
    return math.sqrt(float(x@x))
def cap(x,n):
    return x*min(1,n/max(1.e-12,norm(x)))
def smooth(x):
    x=min(1.,max(0.,x));return x*x*(3-2*x)
def serial(v):
    return json.dumps(v,default=lambda x:x.tolist()if isinstance(x,np.ndarray)else x.item(),allow_nan=False,separators=(',',':'))
HERE=Path(__file__).resolve().parent
DT=.05
H=DT/12
G=9.81
WOOD=.8985569
DECK=.94482
BOWL=A([.636,-.147,.889902569])
TRAY=A([[-.24,-.337,DECK],[.24,-.337,DECK]])
RAW=A([[.622,-.452,0.],[.627,-.554,0.]])
# The edge coordinates are local to a balanced tool carrier.
MASS=A([.084,.209])
INERTIA=A([.00043,.00172])
PARK=A([[.680,-.369,WOOD+.00185],[.458,-.482,.890+.01024242]])
PARK_R=A([E,rot(2,pi/2)@rot(0,-pi/2)])
TOOL_LIMIT=A([14.,40.])
def blade_floor(v,k):
    return float(v[:,2].min())
class Drive:
    """Elastic six-axis gripper in front of a real force-integrated tool."""
    def __init__(self):
        self.x=PARK.copy();self.q=PARK_R.copy()
        self.v=np.zeros((2,3));self.omega=self.v.copy()
        self.wrench=np.zeros((2,2,3))
        self.command=np.zeros_like(self.wrench)
        self.newton=np.zeros(2)
        self.hands=np.zeros(2,dtype=bool)
        self.bus=0.
    def step(self,f,t,h):
        self.v+=f/MASS[:,None]*h
        self.x+=h*self.v
        self.omega+=t/INERTIA[:,None]*h
        self.q=Rotation.from_rotvec(self.omega*h).as_matrix()@self.q
    def actuate(self,k,goal,R,feed,reaction,h):
        # Physical floor pads in the two parking nests. When not held,
        # only gravity and the table contact, no commanded force or torque.
        f=-MASS[:,None]*G*UP;t=np.zeros((2,3))
        self.hands[:]=False;self.wrench[:]=0.;self.command[:]=0.
        if k>=0:
            self.hands[k]=True
            # Force plus measured contact reaction. Angular bearing balanced about pivot.
            w=110.
            command=MASS[k]*(w*w*(goal-self.x[k])+1.46*w*(feed-self.v[k])+G*UP)
            ang=Rotation.from_matrix(R@self.q[k].T).as_rotvec()
            torque=cap(INERTIA[k]*(64**2*ang-110*self.omega[k]),.93)
            command=cap(command,TOOL_LIMIT[k])
            self.command[k]=[command,torque]
            self.wrench[k,0]=reaction
            f[k]+=command+reaction;t[k]+=torque
        for j in range(2):
            if norm(self.x[j,:2]-PARK[j,:2])<.012 and self.x[j,2]<PARK[j,2]+.002:
                # Normal complementarity at the actual low point in its rest.
                normal=max(0.,MASS[j]*((PARK[j,2]-self.x[j,2])/h-self.v[j,2])/h-f[j,2])
                f[j,2]+=normal
                if normal:
                    f[j,:2]+=cap(-MASS[j]*self.v[j,:2]/h,.45*normal)
                    t[j]+=cap(-INERTIA[j]*self.omega[j]/h,.028*normal)
                self.wrench[j,0,2]+=normal
        self.newton=np.linalg.norm(f,axis=1)
        self.step(f,t,h)
        self.bus+=h
class Stock:
    def __init__(self):
        source=json.loads((HERE/'stock.json').read_bytes())
        self.ids=list(source['parts']);self.idx={p:i for i,p in enumerate(self.ids)}
        self.parts=list(source['parts'].values());self.bonds=source['bonds']
        self.mass=A([r['mass']for r in self.parts])
        self.kind=A([r['kind']for r in self.parts])
        self.orig=A([r['center']for r in self.parts])
        self.root=A([int(r['root'][-1])-1 for r in self.parts])
        self.rind=A([[self.idx[b['right']] for b in self.bonds if b['mode']=='rind'and ('carrot%d/'%(i+1))in b['right']] for i in range(2)])
        self.rind=np.sort(self.rind,axis=1).reshape(2,12,8)
        self.area={self.idx[b['right']]:b['rind_interface_m2']for b in self.bonds if b['mode']=='rind'}
        with np.load(HERE/'material.npz') as a:
            self.cloud=[a['m%d'%i].astype(float) for i in range(len(self.ids))]
            self.knife=a['knife']
        self.flesh=[np.flatnonzero((self.kind!='peel')&(self.root==i))for i in range(2)]
        self.cut=[i for i,b in enumerate(self.bonds)if b['mode']in('cross','long_y','long_z')]
        self.edge=np.zeros(len(self.ids))
        for j in range(2):
            for stripe in self.rind[j]:
                at=self.orig[stripe,1:]
                zy=at[:5].mean(0)-self.orig[self.rind[j,:,:5],1:].mean((0,1))
                self.edge[stripe]=math.atan2(zy[0],zy[1])
        self.start=RAW.copy()
        for j in range(2):
            self.start[j,2]=WOOD-min(self.orig[i,2]+self.cloud[i][:,2].min()for i in np.flatnonzero(self.root==j))
        self.floor=np.empty((len(self.ids),2))
        for i,x in enumerate(self.cloud):self.floor[i]=[x[:,2].min(),x[:,2].max()]
    def section(self,j,stripe):
        ids=self.rind[j,stripe];Q=rot(0,self.edge[ids[0]])
        # For each of the eight patches use measured, facing skin sections.
        # The 12 points per cross section are two matched 6-vertex layers.
        rows=[]
        for idx in ids:
            p=(self.cloud[idx]+self.orig[idx])@Q.T
            q=p[np.argsort(p[:,0])].reshape(-1,12,3)
            rows.append(np.stack([q[:,:,0].mean(1),q[:,:,1].mean(1),q[:,:,2].max(1)],axis=1))
        return ids,Q,rows
