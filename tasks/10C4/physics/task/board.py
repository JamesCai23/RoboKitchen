"""Removable chopping insert, SI. Origin is the centre of the pouring edge."""
import numpy as np
from .decant import G,rotation
from . import contact,server

HALF=.069
WIDTH=.116
DEPTH=.008
DT=1/240

def ease(t):
    u=np.clip(t,0.,1.)
    return u*u*(3-2*u)

class Board:
    def __init__(self,origin):
        self.home=origin+[HALF,0,0]
        self.lip=self.home.copy()
        self.v=np.zeros(3)
        self.force=np.zeros(3)
        self.pitch=self.w=self.work=self.torque=0.
        self.normal=self.J=self.sliding=0.
        self.on=np.ones(80,bool)
        self.bearing=self.on.copy()
        self.roll=np.zeros(80)
        self.left=np.full(80,-1.)
        self.exit_v=np.zeros((80,3))
        self.limit=16.
        self.returning=False
    def drive(self,s,tau):
        # Lift clear of the counter before traversing. Keep the discharging
        # edge still while rotating the insert, then return it to its recess.
        depart=ease((tau-5)/22)
        back=ease((tau-47)/22)
        f=depart-back
        dst=self.end
        goal=self.home+(dst-self.home)*f
        goal[2]+= (.174-(dst[2]-self.home[2])*f)*ease(tau/9)*(1-ease((tau-22)/7)+ease((tau-42)/7))*(1-ease((tau-65)/9))
        tilt=1.18*(ease((tau-28)/10)-ease((tau-43)/8))
        mass=.143+server.mass(s)[self.bearing].sum()
        self.force=mass*(3470*(goal-self.lip)-102*self.v-G)
        self.force*=min(1.,self.limit/max(1.e-9,np.linalg.norm(self.force)))
        self.v+=DT*(self.force/mass+G)
        self.lip+=DT*self.v
        I=mass*(2*HALF)**2/3
        gravity=9.81*mass*HALF*np.cos(self.pitch)
        self.torque=np.clip(I*(2270*(tilt-self.pitch)-81*self.w)+gravity,-.53,.53)
        self.w+=DT*(self.torque-gravity)/I
        self.pitch+=DT*self.w
        self.work+=DT*(abs(self.v@self.force)+abs(self.w*self.torque))
    def step(self,s):
        self.J=self.normal=self.sliding=0.
        self.bearing.fill(False)
        if s.action=='fry':
            if self.returning:
                for b in range(12):self.drive(s,48+s.age+(b+1)/12)
                if s.age>=32:self.returning=False
            return
        if s.action!='tip':
            self.bearing[:]=self.on
            return
        if s.age==0:
            if not np.all(s.cuts>.083):raise RuntimeError('insert still carries bonded pork')
            self.end=s.pan+[-.062,-.039,.090]
            self.returning=True
        x,v=s.pork,s.pv
        h=contact.height(s)
        m=server.mass(s)
        # Raw face friction depends on seams exposed by the cut.
        mu=.69-.62*s.fat+.055*np.sin(np.arange(80)*3.93)
        self.bearing[:]=self.on
        for b in range(12):
            tau=s.age+(b+1)/12
            old=self.lip.copy()
            R=rotation(self.pitch)
            self.drive(s,tau)
            moving=~s.hit
            v[moving]+=DT*G
            ids=np.flatnonzero(self.on)
            if len(ids):
                q=(x[ids]-old)@R.T
                # The same material point of the moving board at both ends
                # of this substep gives the full relative velocity at contact.
                B=rotation(self.pitch)
                face=(self.lip+q@B-x[ids])/DT
                rel=(v[ids]-face)@B.T
                gap=q[:,2]-h[ids]
                dv=np.maximum(0.,-rel[:,2]-gap/DT)
                speed=np.linalg.norm(rel[:,:2],axis=1)
                slip=np.where(speed<=mu[ids]*dv,speed,np.minimum(speed,.72*mu[ids]*dv))
                tang=-rel[:,:2]*(slip/(speed+1.e-14))[:,None]
                v[ids]+=np.column_stack([tang,dv])@B
                self.bearing[ids]=dv>0
                self.normal+=m[ids]@dv/.05
                self.sliding+=m[ids]@(slip*speed)
                self.roll[ids]=self.pitch
            x[moving]+=DT*v[moving]
            if len(ids):
                local=(x[ids]-self.lip)@B.T
                # Neighbouring cut faces within a lane transmit compression
                # before crossing the lip. No attraction across a cut.
                for _ in range(4):
                    pair=self.on[8:]&self.on[:-8]
                    rear=np.flatnonzero(pair)
                    a,bx=rear,rear+8
                    delta=(x[bx]-x[a])@B[0]
                    depth=np.maximum(0.,.011-delta)
                    if depth.max(initial=0.)<1.e-7:break
                    corr=.5*depth[:,None]*B[0]
                    x[bx]+=corr
                    x[a]-=corr
                    rate=((v[bx]-v[a])@B[0])-self.w*((x[bx]-x[a])@B[2])
                    impulse=-.5*np.minimum(rate,0.)[:,None]*(depth>0)[:,None]*B[0]
                    v[bx]+=impulse
                    v[a]-=impulse
                local=(x[ids]-self.lip)@B.T
                gone=ids[(local[:,0]>=0)|(abs(local[:,1])>WIDTH/2)|(local[:,0]<-2*HALF)]
                self.on[gone]=self.bearing[gone]=False
                self.left[gone]=tau
                self.exit_v[gone]=v[gone]
            # Floor impact and inelastic rocking onto a cut face. Only landed
            # pieces participate in the pan-plane separation solve.
            loose=~self.on
            if not loose.any():continue
            r=np.linalg.norm(x[:,:2]-s.pan[:2],axis=1)
            floor=s.pan[2]+h*(abs(np.cos(self.roll))+abs(np.sin(self.roll)))
            hit=loose&~s.hit&(x[:,2]<=floor)&(r<.126)
            self.J+=m[hit]@np.maximum(0.,-v[hit,2])
            s.hit|=hit
            s.angle[hit]+=.73*np.sin(4.07*np.flatnonzero(hit))*np.abs(v[hit,2])
            v[hit,:2]*=.52
            self.roll[s.hit]*=.53
            x[s.hit,2]=s.pan[2]+h[s.hit]*(np.cos(self.roll[s.hit])+np.abs(np.sin(self.roll[s.hit])))
            v[s.hit,2]=0
            x[s.hit&~hit,:2]+=DT*v[s.hit&~hit,:2]
            v[s.hit,:2]*=.91
            if hit.any() or b==11:
                contact.spread(s,s.hit,s.pan,.115,10 if hit.any() else 16,s.gar_pan.any())
        s.contact+=self.normal+self.J/.05
        s.tool=self.lip.copy()
        s.vel=self.v.copy()
        s.toolF=self.force.copy()
        s.toolTorque=self.torque
        s.speed=np.linalg.norm(self.v)+HALF*abs(self.w)
        if s.age==s.length-1 and not s.hit.all():
            raise RuntimeError('incomplete board discharge '+str(np.flatnonzero(~s.hit)))
    def report(self,s):
        R=rotation(self.pitch)
        local=(s.pork-self.lip)@R.T
        gap=local[:,2]-contact.height(s)
        return dict(lip=self.lip,pitch=self.pitch,lip_v=self.v,omega=self.w,normal_N=self.normal,
            force_N=self.force,torque_Nm=self.torque,work_J=self.work,sliding_J=self.sliding,pan_Ns=self.J,
            on=int(self.bearing.sum()),air=int((~self.bearing&~s.hit).sum()) if s.action=='tip' else 0,
            max_contact_gap_m=np.max(abs(gap[self.bearing]),initial=0.))
