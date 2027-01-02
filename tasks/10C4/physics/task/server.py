"""Unilateral support on the perforated spoon. SI units, 240 Hz.
The spoon sweeps beneath the food, lifts through the pan/board plane,
then pitches forward. No object can be towed outside the blade.
"""
import numpy as np
from .strands import PLATES
from . import contact
from math import sin,cos,pi

R=.045
G=np.array([0.,0.,-9.81])
def smooth(x):
    x=max(0.,min(1.,x))
    return x*x*(3-2*x)

def aim(x,p):
    if len(x)==0:return p.copy()
    # Aim a fixed-size skimmer at a portion. Prefer centres with a clear rim.
    a=np.arange(1600)*2.39996323
    rad=.079*np.sqrt(np.arange(len(a))/len(a))
    c=p[:2]+np.column_stack((rad*np.cos(a),rad*np.sin(a)))
    d=np.linalg.norm(c[:,None]-x[None,:,:2],axis=2)
    count=(d<=R).sum(1)
    # Prefer a margin on both sides of the rim over a centred pass.
    best=np.argmin(10*abs(count-min(20,len(x)))-np.min(abs(d-R),1)+.005*rad-.004*(c[:,1]-p[1]))
    return np.r_[c[best],p[2]]

def mass(s):
    return (1.25-.25*s.loss-1.25*s.render*s.fat)*.001

HEIGHT=np.array([.020,.019])
def garlic_h(s):
    return .5*(HEIGHT-.006*s.damage-s.elastic)

def press(s,board,dt):
    # Flat blade with its lower face at tool.z. Each clove is backed by
    # the board. Elastic compression rebounds, cell damage remains.
    xy=np.abs(s.gar[:,:2]-s.tool[:2])
    overlap=(xy[:,0]<.075)&(xy[:,1]<.020)
    gap=s.tool[2]-board[2]
    thickness=HEIGHT-.006*s.damage
    depth=np.maximum(0.,thickness-gap)*overlap
    load=np.where(depth>0.,np.clip(2150*depth-1.85*s.vel[2],0.,14.),0.)
    s.blade_N+=load/12.
    s.press_J+=load*max(0.,-s.vel[2])*dt
    s.vel[2]+=load.sum()*dt/.235
    s.damage+=dt*.36*np.maximum(0.,load-3.25)*(1-s.damage)
    s.bruise=float(np.average(s.damage,weights=[5.2,4.8]))
    s.elastic[:]=np.maximum(0.,HEIGHT-.006*s.damage-gap)*overlap

class Skimmer:
    def __init__(self):
        self.xyz=np.zeros(3)
        self.v=np.zeros(3)
        self.angle=self.w=self.torque=self.work=0.
        self.force=np.zeros(3)
        self.normal=self.impulse=0.
        self.active=False
        self.bearing=np.zeros(80,bool)
        self.on_garlic=np.zeros(2,bool)
        self.clearance=np.full(80,np.nan)
        self.ids=np.array([],int)
    def begin(self,s,board,waste):
        self.active=s.action in ('tip','twist','remove') and not (s.action=='remove' and s.case=='garlic')
        self.normal=self.impulse=0.
        self.bearing.fill(False)
        self.on_garlic.fill(False)
        if not self.active:return
        self.meat=s.action=='twist'
        if self.meat:
            self.origin=aim(s.pork[s.hit],s.pan)
            self.dst=PLATES[s.which]+[.002,.076,.105]
            self.rise=.146
        else:
            self.origin=s.gar.mean(0)
            self.origin[2]=board[2] if s.action=='tip' else s.pan[2]
            self.dst=s.pan+[.035,.099,.085] if s.action=='tip' else waste+[0,.083,.076]
            self.rise=.133
        self.dest=waste if s.action=='remove' else s.pan
        self.xyz=self.origin+[0,.053,.00005]
        self.v.fill(0.)
        self.angle=self.w=0.
        self.taken=False
        self.ids=np.array([],int)
        self.release=np.zeros(80 if self.meat else 2,bool)
    def step(self,s):
        if not self.active:return
        self.normal=self.impulse=0.
        dt=1/240
        h=contact.height(s) if self.meat else garlic_h(s)
        m=mass(s) if self.meat else np.array([.0052,.0048])
        x,v=(s.pork,s.pv) if self.meat else (s.gar,s.gv)
        on=self.bearing if self.meat else self.on_garlic
        for b in range(12):
            u=(s.age+(b+1)/12)/s.length
            # The thin leading edge enters at pan level before taking any load.
            f=smooth((u-.115)/.535)
            goal=self.origin+(self.dst-self.origin)*f
            goal[1]+=.053*(1-smooth(u/.081))
            goal[2]+=.00005+self.rise*sin(pi*f)
            if self.meat:goal[1]+=.081*sin(pi*f)
            goal[2]+=.126*smooth((u-.88)/.12)
            goal[1]+=.05*smooth((u-.88)/.12)
            tilt=1.18*smooth((u-.759)/.123 if self.meat else (u-.665)/.136)
            old=self.xyz.copy()
            load=m[on].sum()
            self.force=(.138+load)*(3700*(goal-self.xyz)-103*self.v-G)
            self.force*=min(1,14/max(1.e-9,np.linalg.norm(self.force)))
            self.v+=dt*(self.force/(.138+load)+G)
            self.xyz+=dt*self.v
            self.torque=np.clip(.00049*(1660*(tilt-self.angle)-71*self.w),-.24,.24)
            self.w+=dt*self.torque/.00049
            self.angle+=dt*self.w
            self.work+=dt*(abs(self.force@self.v)+abs(self.torque*self.w))
            if u<.115:continue
            if not self.taken:
                # Selection requires an actual overlapping footprint at lift-off.
                ok=(np.linalg.norm(x[:,:2]-self.xyz[:2],axis=1)<=R)&(np.abs(x[:,2]-h-self.xyz[2])<.001)
                if self.meat:
                    ok&=s.hit
                    s.hold[:]=ok
                    s.hit[ok]=False
                self.ids=np.flatnonzero(ok)
                self.taken=True
            ids=self.ids[~self.release[self.ids]]
            on.fill(False)
            if not len(ids):continue
            # Relative velocity at the moving contact, inelastic normal
            # response, bounded static and kinetic friction. Slip past the
            # edge breaks contact and leaves the measured departure velocity.
            n=np.array([0.,-sin(self.angle),cos(self.angle)])
            tangent=np.array([0.,cos(self.angle),sin(self.angle)])
            q=x[ids]-old
            arm=q@tangent
            face=self.v+(self.w*arm[:,None])*n
            v[ids]+=G*dt
            rel=v[ids]-face
            vn=rel@n
            slip=rel-vn[:,None]*n
            speed=np.linalg.norm(slip,axis=1)
            dv=np.maximum(-vn,0.)
            gap=q@n-h[ids]
            inside=(arm*arm+q[:,0]**2<=(R+.0006)**2)
            touch=inside&(gap+dt*vn<=.00012)
            dv*=touch
            friction=np.where(speed<=.57*dv,speed,np.minimum(speed,.35*dv))
            v[ids]+=dv[:,None]*n-slip*(friction/(speed+1e-14))[:,None]
            x[ids]+=v[ids]*dt
            residual=(x[ids]-self.xyz)@n-h[ids]
            x[ids]+=np.maximum(-residual,0.)[:,None]*inside[:,None]*n
            J=m[ids]@dv
            self.normal+=J/.05
            self.impulse+=J
            on[ids]=touch
            self.release[ids[~inside]]=True
            if self.meat:
                # A freely falling piece changes owner only above the receiving plate.
                escaped=ids[~inside]
                for i in escaped:
                    if np.linalg.norm(x[i,:2]-PLATES[s.which,:2])<.13:
                        s.plate_id[i]=s.which
                    s.hold[i]=False
            if self.meat:self.clearance[ids]=(x[ids]-self.xyz)@n-h[ids]
            # Finish ballistic motion for the remainder of the release tick.
            if np.any(~inside):
                dt_left=(11-b)*dt
                off=ids[~inside]
                x[off]+=v[off]*dt_left+.5*G*dt_left**2
                v[off]+=G*dt_left
                if self.meat:s.just_off[off]=True
                else:s.gar_off[off]=True
        s.contact+=self.normal
    def report(self,s):
        return dict(active=self.active,xyz=self.xyz,v=self.v,angle=self.angle,force_N=self.force if self.active else 0.,
            torque_Nm=self.torque if self.active else 0.,work_J=self.work,normal_N=self.normal,
            pork_ids=np.flatnonzero(self.bearing),clove_ids=np.flatnonzero(self.on_garlic),
            pork_gap_m=self.clearance[self.bearing],free_pork=np.flatnonzero(s.hold&~self.bearing))

def cloves(s,board,waste):
    # The two separate bodies also settle as the damaged cloves flatten.
    h=garlic_h(s)
    if s.action=='bruise':
        # Reaction of the board at the lower face of the deforming pair.
        s.gar[:,2]=board[2]+h
        s.gv.fill(0.)
        return
    if s.action in ('tip','remove') and s.server.active:
        mask=~s.gar_off
        if s.server.taken:mask&=s.server.release
    else:mask=np.ones(2,bool)
    m=np.array([.0052,.0048])
    for _ in range(12):
        s.gv[mask]+=G/240
        s.gar[mask]+=s.gv[mask]/240
        near_pan=np.linalg.norm(s.gar[:,:2]-s.pan[:2],axis=1)<.132
        waste_r=np.linalg.norm(s.gar[:,:2]-waste[:2],axis=1)
        floor=np.where(near_pan,s.pan[2],np.where(waste_r<.11,waste[2]+np.maximum(0,waste_r-.088)*1.9,board[2]))
        hit=mask&(s.gar[:,2]<=floor+h)
        s.gar[hit,2]=(floor+h)[hit]
        s.gv[hit,:2]*=.68
        s.gv[hit,2]=0.
        s.gar_pan=near_pan&hit
    s.gar_N=9.81*m*s.gar_pan


def traction(s,loose):
    # Local viscous shear in the compact wet layer. Require an occupied
    # cut face under the closing fork, not proximity to the centre of the pan.
    s.rake_contacts=0
    if s.action!='twist' or not s.server.taken or not s.p.band.any():return
    if s.tool[2]>s.pan[2]+.014 or not loose.any():return
    idx=np.flatnonzero(loose)
    bed=s.pork[idx]
    pts=contact.sample_rods(s.p.x[s.p.loc==0])
    pts=pts[pts[:,2]<s.pan[2]+.015]
    if not len(pts):return
    d=contact.cKDTree(pts).query(bed)[0]
    pressure=np.clip((contact.radius(s)[idx]+.002-d)/.002,0,1)
    s.rake_contacts=int(np.count_nonzero(pressure))
    r=bed[:,:2]-s.pan[:2]
    radial=r/np.maximum(1e-8,np.linalg.norm(r,axis=1)[:,None])
    fork=s.p.fork
    flow=min(fork.closing,0.)*radial+np.column_stack((-r[:,1],r[:,0]))*.061*fork.spin
    dv=pressure[:,None]*(flow-s.pv[idx,:2])
    dv*=np.minimum(1.,.27/(np.linalg.norm(dv,axis=1,keepdims=True)+1e-10))
    s.pv[idx,:2]+=dv
    s.contact+=np.sum(mass(s)[idx]*np.linalg.norm(dv,axis=1))/.05
