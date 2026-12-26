"""Mass-conserving free surfaces and buoyancy for the serving station.

Displacement uses vertical slices of each oriented collider. Hydrostatic forces
are evaluated at 20 Hz and refreshed at the COM on every PhysX substep.
No hidden grasp, horizontal guide forces, particle drag or scripted release.
"""
import math
import numpy as np
from . import skimmer as s

G=9.81

def capacity(rotation):
    # Lowest rim point. For symmetric pairs use their midpoint.
    h=s.LIPS@rotation[2]
    lowest=float(h.min())
    exit_point=s.LIPS[h-lowest<1.e-8].mean(axis=0)
    if rotation[2,2]<1.e-5:return exit_point,0.
    depth=(lowest-s.GRID@rotation[2,:2])/rotation[2,2]-s.BASE
    return exit_point,float(np.clip(depth,0.,s.DEPTH).mean()*s.AREA*1.e6)

def immersion(z,dz,volume,level):
    return volume*np.clip(.5+(level-z)/dz,0.,1.)

def level(base,area,ml,z,dz,volume):
    # Fixed point for a horizontal free surface with immersed solids.
    if ml<=1.e-8:return base,np.zeros_like(volume)
    h=base+ml*1.e-6/area
    for i in range(12):
        wet=immersion(z,dz,volume,h)
        new=base+(ml+wet.sum())*1.e-6/area
        if abs(new-h)<2.e-8:break
        h=new
    return float(new),wet

class Stock:
    def __init__(self,initial,bowls):
        self.pot=initial
        self.ladle=self.spill=self.soil=self.rinse=0.
        self.bowls=dict.fromkeys(bowls,0.)
        self.surface={}
        self.force={}

    def step(self,row,dt):
        from .ladle import P,L,F,POT,POT_R,AREA,RINSE,BX,BY,Z,RADIUS
        xyz,rot=row['xyz_m'],row['rot']
        p=np.asarray(xyz[L]);R=np.asarray(rot[L])
        food=np.array([xyz[n] for n in F])
        vertical=np.abs(np.asarray([rot[n][2] for n in F]))
        height=vertical@[.018,.018,.017]
        height[1::2]=.016*vertical[1::2,2]+.018*np.linalg.norm(vertical[1::2,:2],axis=1)
        # Exact volumes of the two rigid collision proxies, in mL.
        vol=np.full(len(F),.018*.018*.017*1.e6)
        vol[1::2]=math.pi*.009**2*.016*1.e6
        cup=(food-p)@R
        aboard=s.inside(cup[:,:2])&(cup[:,2]>=s.BASE)&(cup[:,2]<s.LIP+.009)
        out_local,max_ml=capacity(R)
        outlet=p+R@out_local
        disp=immersion(food[:,2],height,vol*aboard,outlet[2])
        cap=max(0.,max_ml-float(disp.sum()))
        # Empty only what cannot fit at the present pitch.
        out=max(0.,self.ladle-cap)
        self.ladle-=out
        receiver=None
        if out:
            for n,x in zip(self.bowls,BX):
                if np.linalg.norm(outlet[:2]-[x,BY])<RADIUS and outlet[2]>Z+.03:
                    self.bowls[n]+=out
                    receiver=n
                    break
            if receiver is None:
                if np.linalg.norm(outlet[:2]-POT[:2])<POT_R:self.pot+=out
                else:self.spill+=out
        mask=(np.linalg.norm(food[:,:2]-POT[:2],axis=1)<POT_R)&(food[:,2]>Z+.009)&~aboard
        free,wet=level(Z+.01,AREA,self.pot,food[:,2],height,vol*mask)
        head=free-outlet[2]
        if np.linalg.norm(outlet[:2]-POT[:2])<POT_R and head>0 and R[2,2]>.75:
            take=max(0.,min(cap-self.ladle,self.pot,dt*1.e6*.0013*math.sqrt(2*G*head)))
            self.ladle+=take
            self.pot-=take
            self.soil=1.
            free,wet=level(Z+.01,AREA,self.pot,food[:,2],height,vol*mask)
        levels={P:free}
        sinks=np.where(wet>0,P,'').astype(object)
        # At a tilted rim, liquid plus solids fills the cavity to the lower lip.
        # For partially filled scoops solve the world-height plane by bisection.
        inside=np.zeros_like(wet)
        if self.ladle>0.:
            if cap-self.ladle<.005:
                inside=disp
                levels[L]=float(outlet[2])
            elif np.any(aboard):
                high=float(outlet[2])
                low=p[2]+float((s.BOTTOM@R[2]).min())
                planar=s.GRID@R[2,:2]+p[2]
                for _ in range(16):
                    mid=.5*(low+high)
                    inside=immersion(food[:,2],height,vol*aboard,mid)
                    space=float(np.clip((mid-planar)/R[2,2]-s.BASE,0.,s.DEPTH).mean()*s.AREA*1.e6)
                    if space-inside.sum()>self.ladle:high=mid
                    else:low=mid
                levels[L]=float(mid)
            else:
                levels[L]=float(p[2]+R[2,2]*(s.BASE+self.ladle*1.e-6/s.AREA))
            wet+=inside
            sinks[inside>0]=L
        for n,x in zip(self.bowls,BX):
            in_bowl=(np.linalg.norm(food[:,:2]-[x,BY],axis=1)<RADIUS)&(food[:,2]>Z+.01)&~aboard
            levels[n],sub=level(Z+.012,math.pi*RADIUS**2,self.bowls[n],food[:,2],height,vol*in_bowl)
            wet+=sub
            sinks[sub>0]=n
        if np.any(wet>vol+.0001):raise ValueError('overlapping receiving volumes')
        if np.all(abs(p[:2]-RINSE[:2])<[.056,.087]) and p[2]<Z+.060 and R[2,2]>.86:
            self.rinse+=dt
            self.soil*=math.exp(-dt/.25)
        self.force={n:float(v*.001*G) for n,v in zip(F,wet) if v>0}
        self.surface=levels
        return dict(pot=self.pot,cup=self.ladle,spill=self.spill,bowls=self.bowls.copy(),rinse_s=self.rinse,
                    remaining_soil=self.soil,outlet_m=outlet.tolist(),pour_ml=out,receiver=receiver,
                    level_m=levels,buoyancy_N=self.force,
                    immersed={n:v for n,v in zip(F,sinks) if v},cup_displacement_ml=float(inside.sum()))

class Hydrostatic:
    """A substep callback. Raw force samples remain distinct from gripper data."""
    def __init__(self):
        self.ids={}
        self.substeps=0
        self.totals={}

    def __call__(self,t):
        import carb
        from pxr import PhysicsSchemaTools
        k=t.k
        f=t.last['liquid_ml']
        self.substeps+=1
        for n,v in f['buoyancy_N'].items():
            if n not in self.ids:self.ids[n]=PhysicsSchemaTools.sdfPathToInt('/World/'+n)
            p=k.read(n)[0]
            # A downward reaction on the wall of a movable ladle. Fixed
            # worktop and pot sinks are not dynamic actors.
            k.sim.apply_force_at_pos(k.sid,self.ids[n],carb.Float3(0.,0.,v),carb.Float3(*p.tolist()),'Force')
            if f['immersed'][n]=='SoupLadle':
                if 'SoupLadle' not in self.ids:self.ids['SoupLadle']=PhysicsSchemaTools.sdfPathToInt('/World/SoupLadle')
                k.sim.apply_force_at_pos(k.sid,self.ids['SoupLadle'],carb.Float3(0.,0.,-v),carb.Float3(*p.tolist()),'Force')
            self.totals[n]=self.totals.get(n,0.)+v/(60*k.substeps)

    def sample(self):
        out={'count':self.substeps,'upward_Ns':self.totals}
        self.substeps=0
        self.totals={}
        return out
