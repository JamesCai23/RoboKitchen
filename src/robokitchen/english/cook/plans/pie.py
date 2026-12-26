"""06C2 contact preparation on a sixteen-well tin with assembled pastry lids.

The seal and vent are pressure-driven surface measurements. The pastry hull
remains rigid. This cannot verify airtight closure or a through-thickness cut.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation
from . import salmon

VERSION='pie-lid-1'
FORK=salmon.FORK
HOME=(-.302,-1.731,.943)


class Lids:
    def __init__(self):
        self.rim=np.zeros((16,4))
        self.hole=np.zeros(16)
        self.loaded=None

    def sealed(self):
        return (self.rim>=.025).all(axis=1)

    def vented(self):
        return self.hole>=.030

    def formed(self):
        return bool(self.sealed().all() and self.vented().all())

    def sample(self,row,parts,covered):
        if row['oven']['tray_seated'] and self.loaded is None:
            self.loaded=self.formed()
        peak=0.
        tool=row['tools'][FORK]
        if self.loaded is None and row['t']>0.:
            for i,(part,piece) in enumerate(zip(parts,row['pieces'],strict=True)):
                pair='/'.join(sorted((FORK,part['name'])))
                j,contact=row['contacts'].get(pair,(0.,None))
                support='/'.join(sorted(('ENMix',part['name'])))
                if contact is None or j<.005 or row['contacts_Ns'].get(support,0.)<=1.e-9:
                    continue
                rot=Rotation.from_quat(piece['quat']).as_matrix()
                R=rot.T@Rotation.from_quat(tool['quat']).as_matrix()
                hit=rot.T@(np.asarray(contact)-piece['xyz'])
                tip=rot.T@(np.asarray(tool['xyz_m'])-piece['xyz'])
                if R[2,2]<.88 or hit[2]<.005 or np.linalg.norm(tip-hit)>.015:
                    continue
                load=max(0.,min(.032,j)-.004)
                peak=max(peak,j/.05)
                r=np.linalg.norm(tip[:2])
                if .019<r<.030 and .018<np.linalg.norm(hit[:2])<.033:
                    index=round(math.atan2(tip[1],tip[0])*2./math.pi)%4
                    normal=np.array([math.cos(index*math.pi/2.),math.sin(index*math.pi/2.)])
                    if normal@tip[:2]>.9*r and abs(normal@R[:2,0])<.40:
                        self.rim[i,index]+=load
                elif r<.005 and self.sealed()[i] and covered[i]>=.5:
                    self.hole[i]+=load
        return dict(crimp_force_N=peak,sealed_lid_count=int(sum(self.sealed())),
                    vented_count=int(sum(self.vented())))

    def report(self):
        return dict(version=VERSION,rim_Ns=self.rim,vent_Ns=self.hole,
                    formed_before_baking=self.loaded,tool=FORK)

    def paint(self,p,i,c):
        from ..surface import upload
        from pxr import UsdGeom
        original,faces=p.original
        x,y,z=original.T
        exposed=np.clip((z-.004)/.006,0.,1.)
        displacement=np.zeros_like(x)
        for j in range(4):
            if self.rim[i,j]<=0.:continue
            r=(x,y,-x,-y)[j]
            q=(y,-x,-y,x)[j]
            grooves=sum(np.exp(-((q-u)/.00135)**2) for u in (-.009,-.003,.003,.009))
            displacement+=.0025*min(1.,self.rim[i,j]/.025)*np.exp(-((r-.025)/.005)**2)*grooves
        punctures=sum(np.exp(-((x-u)/.0015)**2-(y/.0018)**2) for u in (-.009,-.003,.003,.009))
        hole=min(1.,self.hole[i]/.030)*punctures*exposed
        depression=exposed*displacement+.0036*hole
        v=original.copy()
        v[:,2]-=depression
        p.xyz=v
        c=c*np.clip(1.-depression*84.,.55,1.)[:,None]
        c+=hole[:,None]*([.056,.012,.008]-c)
        upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),v,faces,np.clip(c,0.,1.))

    def run(self,t,vent=False):
        from ..wet.utensil import Guide
        g=Guide(t,FORK,salmon.TOOLS[FORK][0],[0.,0.,.078],[.016,.014,.073],4.2)
        origin,rot=g.pos.copy(),g.rot.copy()
        g.go(t,'lift_pastry_fork',origin+[0.,0.,.136])
        g.go(t,'orient_pastry_fork',origin+[0.,0.,.179],np.eye(3))
        for i,p in enumerate(t.plan.parts):
            for j in range(1 if vent else 4):
                angle=j*math.pi/2.
                dest=np.zeros(3) if vent else np.array([.025*math.cos(angle),.025*math.sin(angle),0.])
                basis=np.eye(3) if vent else Rotation.from_euler('z',angle+math.pi/2.).as_matrix()
                pos,R=t.k.read(p.name)
                here=pos+R@dest
                g.go(t,'aim_tines',here+[0.,0.,.049],basis,duration=.48)
                g.go(t,'pierce_centre' if vent else 'press_edge',here+[0.,0.,.004],duration=.35)
                g.pause(t,'pierce_hold' if vent else 'edge_hold',.35)
                if i==5 and j==0:
                    pair='/'.join(sorted((FORK,p.name)))
                    if t.row['contacts_Ns'].get(pair,0.)>.005:
                        t.capture('vent-contact' if vent else 'crimp-contact','prep')
                g.go(t,'withdraw_tines',here+[0.,0.,.049],duration=.31)
        g.go(t,'return_pastry_fork',origin+[0.,0.,.179])
        g.go(t,'turn_pastry_fork',origin+[0.,0.,.136],rot)
        g.go(t,'rest_pastry_fork',origin)
        t.wait(.55,'release_pastry_fork')
