"""A loaded fork levels the 03C5 crumb bed.

Reference 86–104 s, especially the four-tine pass at 91–92 s. This state
tracks pressure on one cohesive bed. It does not model free granular flow,
nor claim a measured apple cut, butter rubbing, oats or cream dispensing.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from .salmon import FORK,TOOLS
from .crumble import on_surface

VERSION='crumble-press-1'
TINES=np.array([-.009,-.003,.003,.009])
PITCH=.001
EDGE=.096
GRID=np.arange(-96,97)*PITCH
# Rim clearance leaves 174 mm of accessible surface between the shoulders.
INTERIOR=slice(9,-9)
HOME=TOOLS[FORK][1]


class Rake:
    def __init__(self):
        self.pressure=np.zeros((len(GRID),len(GRID)),float)
        self.loaded=None
        self.travel=0.
        self.last=None
        self.previous_render=0
        self.contacts=0
        self.peak=0.
        self.joint_dwell=0.
        self.best_dwell=0.
        self.covered=0.

    def formed(self):
        return self.covered>=.9 and self.best_dwell>=.1 and self.travel>.95

    def sample(self,row,name):
        if self.loaded is None and row['oven']['tray_seated']:
            self.loaded=self.formed()
        load=0.
        if self.loaded is None:
            pair='/'.join(sorted((name,FORK)))
            impulse,where=row['contacts'].get(pair,(0.,None))
            support=row['contacts_Ns'].get('/'.join(sorted((name,'ENMix'))),0.)
            if impulse>=.005 and where is not None and support>1.e-8:
                piece=row['pieces'][0]
                rot=Rotation.from_quat(piece['quat']).as_matrix().T
                fork=row['tools'][FORK]
                tip=rot@(np.asarray(fork['xyz_m'])-piece['xyz'])
                hit=rot@(np.asarray(where)-piece['xyz'])
                basis=rot@Rotation.from_quat(fork['quat']).as_matrix()
                if (.01<hit[2]<.033 and np.max(np.abs(tip[:2]))<.094 and
                        np.linalg.norm(tip-hit)<.0155 and basis[2,2]>.78 and
                        abs(basis[0,0])>.80):
                    load=impulse/.05
                    self.touch(tip[:2],basis[:2,:2],impulse)
        if load==0.:
            self.last=None
        self.joint_dwell=(self.joint_dwell+.05 if load>=.1 and self.covered>=.90 else 0.)
        self.best_dwell=max(self.best_dwell,self.joint_dwell)
        self.peak=max(self.peak,load)
        return dict(crumb_coverage_frac=self.covered,fork_contact_N=load,
                    fork_bed_travel_m=self.travel,crumb_contact_s=self.best_dwell)

    def touch(self,xy,basis,impulse):
        # Integrate a short swept contact patch between consecutive valid
        # contact centres. Avoid filling intervals with missing tool contact.
        previous=self.last
        self.last=xy
        self.contacts+=1
        travel=math.dist(previous,xy) if previous is not None else 0.
        if not .00015<travel<.011:
            previous=xy
            travel=0.
        self.travel+=travel
        # Restrict the field update to the current pressure neighbourhood.
        x0,y0=np.maximum(0,np.floor((np.minimum(previous,xy)+EDGE-.019)/PITCH).astype(int))
        x1,y1=np.minimum(len(GRID),np.ceil((np.maximum(previous,xy)+EDGE+.019)/PITCH).astype(int))
        X=GRID[None,x0:x1]
        Y=GRID[y0:y1,None]
        n=max(1,int(np.ceil(travel/.0025)))
        for j in range(n):
            cx,cy=previous+(xy-previous)*((j+1)/n)
            u=(X-cx)*basis[0,0]+(Y-cy)*basis[1,0]
            v=(X-cx)*basis[0,1]+(Y-cy)*basis[1,1]
            transverse=np.minimum.reduce([abs(u-tine) for tine in TINES])
            self.pressure[y0:y1,x0:x1]+=(min(impulse,.022)/n)*np.exp(
                -(transverse/.00205)**2-(v/.0036)**2)
        self.covered=float(np.mean(self.pressure[INTERIOR,INTERIOR]>.00038))

    def report(self):
        return dict(version=VERSION,tool=FORK,loaded_after_press=self.loaded,
                    qualified_coverage=self.covered,peak_N=self.peak,travel_m=self.travel,
                    contact_intervals=self.contacts,covered_while_loaded_s=self.best_dwell)

    def deform(self,p):
        if self.previous_render==self.contacts:
            return False
        self.previous_render=self.contacts
        initial=p.original[0]
        v=initial.copy()
        # Keep the underside of the crumb bed and all apple geometry fixed.
        # Apply one coherent compression field to the top and loose clumps.
        field=.00275*(-np.expm1(-self.pressure/.012))
        xy=initial[:p.sand_count,:2]
        v[:p.sand_count,2]-=map_coordinates(field,((xy+EDGE)/PITCH).T[::-1],
                                            order=1,mode='nearest')
        # Move rigid clumps to their new contact heights without flattening
        # them or leaving isolated grains above the pressed bed.
        clumps=v[p.bed_end:p.fruit_start]
        h=on_surface(v[:p.sand_count],p.original[1][:2*162*160],clumps[:,:2])
        limits=(h-clumps[:,2]).reshape(-1,12)
        shift=.59*limits.max(axis=1)+.41*limits.min(axis=1)
        clumps[:,2]+=np.repeat(shift,12)
        p.xyz=v
        p.crumb_col=None
        return True

    def run(self,t):
        from ..wet.utensil import Guide
        g=Guide(t,FORK,TOOLS[FORK][0],[0.,0.,.078],[.016,.014,.073],4.2)
        origin,posture=g.pos.copy(),g.rot.copy()
        g.go(t,'lift_crumb_fork',origin+[0.,0.,.138])
        g.go(t,'orient_crumb_fork',origin+[0.,0.,.186],np.eye(3))
        p=t.plan.parts[0]
        for j,x in enumerate(np.linspace(-.077,.077,8)):
            center,R=t.k.read(p.name)
            y=.086*(-1.)**j
            q=center+R@[x,y,.014]
            end=center+R@[x,-y,.014]
            g.go(t,'align_crumb_fork',q+[0.,0.,.064],R)
            g.go(t,'press_topping',q,duration=.52)
            g.pause(t,'rest_tines',.22)
            g.go(t,'level_crumbs',end,duration=2.50)
            g.pause(t,'rest_tines',.25)
            if j==3 and t.row['signals']['fork_contact_N']>=.1:
                t.capture('fork-topping','prep')
            g.go(t,'withdraw_tines',end+[0.,0.,.064],duration=.46)
        g.go(t,'return_crumb_fork',origin+[0.,0.,.186])
        g.go(t,'turn_crumb_fork',origin+[0.,0.,.138],posture)
        g.go(t,'stow_crumb_fork',origin)
        t.wait(.55,'release_crumb_fork')
