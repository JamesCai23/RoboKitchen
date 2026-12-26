"""Contact-formed dimples and scoring in two prepared bread doughs.

A silicone docking tip compresses the focaccia. A short steel scoring edge
draws two grooves in the soda loaf. Local deformation is a surface state on
a rigid substrate. No free fracture, fingers, or volumetric dough is claimed.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies import vectors

CASES = {'06C5','10C5'}
BLADES = {'06C5':'ENBreadLame','10C5':'ENDoughTip'}
START = {'06C5':[-.562,-1.601,.946],'10C5':[.457,.055,.929]}
MASS = {'06C5':.097,'10C5':.082}
BINS = np.linspace(-.065,.065,14)


def install(stage,key,usd_only):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    from ..wet.geometry import configure
    knife=key=='06C5'
    if knife:
        tip=[(0.,.013,.00055),(.002,.013,.0011),(.024,.011,.0014),(.031,.008,.0025)]
    else:
        tip=[(0.,.004,.004),(.002,.007,.007),(.006,.009,.009),(.031,.009,.009)]
    profile=tip+[(.033,.011,.011),(.043,.011,.011),(.05,.010,.010),
                 (.106,.010,.010),(.133,.011,.011),(.145,.011,.011),(.149,.009,.009)]
    a=np.arange(36)*math.tau/36
    s,t=np.cos(a),np.sin(a)
    rings=[]
    for i,(z,x,y) in enumerate(profile):
        exponent=.36 if knife and i<len(tip) else 1.
        rings.append(np.c_[x*np.sign(s)*abs(s)**exponent,y*np.sign(t)*abs(t)**exponent,z+0*s])
    rings=np.array(rings)
    v,f=_surface(rings)
    hulls=[rings[:4].reshape(-1,3),rings[3:].reshape(-1,3)]
    rot=Rotation.from_euler('x',-90.,degrees=True).as_matrix()
    obj=body(stage,BLADES[key],START[key],rot,MASS[key],hulls,(v,f))
    configure(obj,MASS[key],[0.,0.,.081],[.00017,.00017,.000006],usd_only)
    wood=[.45,.202,.055]
    c=np.where((v[:,2]<.032)[:,None],[.52,.54,.57] if knife else [.029,.225,.214],wood)
    c[(v[:,2]>.032)&(v[:,2]<.045)]=[.51,.41,.28]
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(c))


class Pressure:
    def __init__(self,key):
        self.key=key
        self.tool=BLADES[key]
        self.blade=key=='06C5'
        self.last=None
        self.grooves=np.zeros((2,len(BINS)))
        self.points=[]
        self.load=[]
        self.peak=0.
        self.before=None
        self.shear_J=0.
        self.compaction_Ns=0.

    def depth(self):
        # Each arm must have at least six adjacent scored marks out of seven.
        section=self.grooves.reshape(4,-1)
        left=section[:,:-1].min(axis=1)
        right=section[:,1:].min(axis=1)
        return float(np.max([left,right],axis=0).min())

    def count(self):
        return sum(d>=.0035 for d in self.load)

    def formed(self):
        return self.depth()>=.005 if self.blade else self.count()>=12

    def _knife(self,tip,hit,orientation,force):
        old=self.last
        self.last=tip
        if old is None:
            return
        # The blade must be aligned along the local draw. Only tangential
        # travel under load does work. Pressing in place cannot cut a cross.
        axis=int(np.argmax(abs(orientation[:2,0])))
        if abs(orientation[axis,0])<.90 or abs(hit[1-axis])>.008:
            return
        slide=abs(tip[axis]-old[axis])
        if slide<.0002 or slide>.014 or slide<abs(tip[1-axis]-old[1-axis]):
            return
        q=np.maximum(0.,1.-abs(BINS-tip[axis])/.014)
        if q.sum()<=0.:
            return
        work=max(0.,force-.12)*(slide-.0002)
        self.shear_J+=work
        # Effective cohesive work per metre of penetration of a 10 mm segment.
        self.grooves[axis]=np.minimum(.011,self.grooves[axis]+work/1.2*q/q.sum())

    def _tip(self,tip,hit,force):
        if abs(hit[0])>.156 or abs(hit[1])>.104 or np.linalg.norm(tip[:2]-hit[:2])>.012:
            return
        j=max(0.,force-.12)*.05
        if j<=0.:
            return
        xy=hit[:2]
        # Existing wells accumulate plastic strain, repeated contacts in
        # one patch never increase the number of distinct impressions.
        gap=[float(np.linalg.norm(xy-p)) for p in self.points]
        if not gap or min(gap)>.021:
            self.points.append(xy.copy())
            self.load.append(0.)
            i=len(self.load)-1
        else:
            i=int(np.argmin(gap))
        self.load[i]=min(.007,self.load[i]+j/24.)
        self.compaction_Ns+=j

    def sample(self,row,name):
        label='/'.join(sorted((name,self.tool)))
        carrier='/'.join(sorted((name,'ENMix')))
        j,point=row['contacts'].get(label,(0.,None))
        seated=row['oven']['tray_seated']
        if seated and self.before is None:
            self.before=self.formed()
        force=0.
        if (point is not None and j>1.e-6 and row['contacts_Ns'].get(carrier,0.)>1.e-9
             and not seated and self.before is None and row['t']>0):
            piece=row['pieces'][0]
            tool=row['tools'][self.tool]
            mat=Rotation.from_quat(piece['quat']).as_matrix()
            rot=mat.T@Rotation.from_quat(tool['quat']).as_matrix()
            tip=mat.T@(np.asarray(tool['xyz_m'])-piece['xyz'])
            hit=mat.T@(np.asarray(point)-piece['xyz'])
            if rot[2,2]>.85 and hit[2]>.002 and np.linalg.norm(tip-hit)<.019:
                force=j/.05
                if self.blade:
                    self._knife(tip,hit,rot,force)
                else:
                    self._tip(tip,hit,force)
        if force==0.:
            self.last=None
        self.peak=max(self.peak,force)
        events={'shaping_force_N':force}
        if self.blade:
            events.update(cross_depth_mm=1000.*self.depth(),score_work_J=self.shear_J)
        else:
            events.update(dimple_count=self.count(),tip_compression_Ns=self.compaction_Ns)
        return events

    def report(self):
        return dict(tool=self.tool,peak_N=self.peak,formed_before_loading=self.before,
                    groove_mm=self.grooves*1000.,centres_m=self.points,
                    depth_mm=np.array(self.load)*1000.)

    def paint(self,p,colour):
        from ..surface import upload
        from pxr import UsdGeom
        orig,f=p.original
        x,y,z=orig.T
        top=np.clip(z/p.height*6.-.28,0.,1.)
        v=orig.copy()
        dz=np.zeros_like(x)
        if self.blade:
            width=.0028+.0018*p.set_frac
            for axis,(u,lateral) in enumerate(((x,y),(y,x))):
                depth=np.interp(u,BINS,self.grooves[axis])
                depth*=np.clip((.077-abs(u))/.012,0.,1.)
                dz=np.minimum(dz,-depth*np.exp(-(lateral/width)**2))
        else:
            # A narrow depression with the same integrated displaced volume
            # in a lower, broader annular ridge on the continuous top plane.
            for pt,d in zip(self.points,self.load):
                u=((x-pt[0])**2+(y-pt[1])**2)/.009**2
                dz+=d*(np.exp(-u/4.)-4.*np.exp(-u))/3.
        v[:,2]+=dz*top
        p.xyz=v
        c=colour*np.clip(1.+dz*top*40.,.62,1.07)[:,None]
        upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),v,f,np.clip(c,0.,1.))

    def run(self,t):
        from ..wet.utensil import Guide
        g=Guide(t,self.tool,MASS[self.key],[0.,0.,.081],[.018,.018,.074],6.)
        origin,rot=g.pos.copy(),g.rot.copy()
        g.go(t,'pick_bread_tool',origin+[0.,0.,.155])
        g.go(t,'orient_bread_tool',origin+[0.,0.,.185],np.eye(3))
        def target(x,y,h):
            p,m=t.k.read(t.plan.parts[0].name)
            return p+m@np.array([x,y,h])
        if self.blade:
            for i in range(2):
                attitude=Rotation.from_euler('z',90.*i,degrees=True).as_matrix()
                def pt(s,z):
                    return target(s if not i else 0.,s if i else 0.,z)
                g.go(t,'align_lame',pt(-.072,.098),attitude)
                g.go(t,'engage_lame',pt(-.072,.008),duration=.7)
                for end in (.072,-.072):
                    g.go(t,'draw_lame',pt(end,.008),duration=2.4)
                g.go(t,'withdraw_lame',pt(-.072,.098))
        else:
            for i,y in enumerate(np.linspace(-.080,.080,4)):
                for x in np.linspace(-.134,.134,5)[::1-2*(i%2)]:
                    xy=x+.003*np.sin(y*40.+x*22.),y+.002*np.cos(x*38.)
                    g.go(t,'align_docker',target(*xy,.049),duration=.51)
                    g.go(t,'compress_dough',target(*xy,-.006),duration=.43)
                    g.pause(t,'plastic_set',.31)
                    g.go(t,'withdraw_docker',target(*xy,.049),duration=.42)
        g.go(t,'raise_bread_tool',g.pos+[0.,0.,.103])
        g.go(t,'return_bread_tool',origin+[0.,0.,.185])
        g.go(t,'rotate_bread_tool',origin+[0.,0.,.155],rot)
        g.go(t,'stow_bread_tool',origin)
        t.wait(.8,'settle')
