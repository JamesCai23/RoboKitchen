"""Compliant fixture constraints on the rendered clove and potato envelopes."""
import numpy as np
from math import sin, cos, pi, sqrt
A=np.array
PAD=np.array([.0085,.010,.012])
def envelope(delta,axes):
    r2=(delta[:,0]/axes[0])**2+(delta[:,1]/axes[1])**2
    return np.where(r2<=1,delta[:,2]-axes[2]*(1-np.sqrt(np.maximum(0,1-r2))),-np.inf)

class Press:
    def __init__(self):
        self.rub=np.array([[-.56,-.38,1.174],[-.52,-.38,1.174]])
        self.ram=np.array([-.50,-.216,1.148])
        self.previous=0.
        self.points=[]
        self.work=0.
    def align(self,b,target,mode,phase):
        if mode=='pad':
            if phase<.0005:self.start=self.rub.copy()
            x=b.food[target].a*.29
            from geometry import rot
            self.rub=self.start+(b.p[target]+A([[-x,0,.136],[x,0,.136]])@rot(b.yaw[target])-self.start)*phase
        else:
            if phase<.0005:self.start=self.ram.copy()
            self.ram=self.start+(b.p[target]+[0.,0.,.121]-self.start)*phase
        self.previous=0.
    def solve(self,b,i,kind,dt):
        from geometry import clove_shape,rot
        u=b.phase
        h=b.h
        # Closed approach, load and withdrawal. End points clear the food.
        stroke=min(1.,min(u,1-u)*4)
        s=stroke*stroke*(3-2*stroke)
        if kind=='bash':
            j=i-13
            free=clove_shape(b,j,0.)[0]
            high=free[:,2].max()
            compression=max(0.,high-(.121*(1-s)+.007*s))
            # Ram spring and clove tangent stiffness in series.
            normal=min(41.,compression/(1/6800+1/26000))
            plastic=min((1-b.bruise[j]),max(0.,normal-10)*dt*.67*(1-b.bruise[j]))
            b.bruise[j]+=plastic
            if plastic:high=clove_shape(b,j,0.)[0][:,2].max()
            normal=min(41.,max(0.,high-(.121*(1-s)+.007*s))/(1/6800+1/26000))
            b.squeeze[j]=normal/26000
            self.ram=b.p[i]+[0.,0.,max(high-b.squeeze[j],.121*(1-s)+.007*s)]
            work=normal*max(0.,self.previous-self.ram[2]) if self.previous else 0.
            self.previous=self.ram[2]
            shear=0.
            b.audio[0]+=work*.19
            contacts=[self.ram.copy()]
            forces=[[0.,0.,-normal]]
            load=normal
            cap=41.
        else:
            f=b.food[i]
            R=rot(b.yaw[i])
            # Two opposed fingertip pads straddle the middle slits.
            amount=min(1.,max(0.,(u-.25)*2.0))
            x=f.a*(.29+.23*amount)
            motion=x-self.previous if self.previous else 0.
            self.previous=x
            skin=b.peels[i].contact_band(b)
            xy=b.p[i]+A([[-x,0,0],[x,0,0]])@R
            onsets=[];contacts=[]
            for a in xy:
                profile=envelope((skin-a)@R.T,PAD)
                k=np.argmax(profile)
                onsets.append(profile[k])
                contacts.append(skin[k])
            motor=.136*(1-s)+(f.height-.0075)*s
            # Differential yoke shares load between independently seated pads.
            normal=min(4.4,730*max(0.,min(onsets)-motor))
            self.rub=xy.copy()
            self.rub[:,2]+=np.maximum(onsets,motor)
            shear=.48*normal*np.tanh(motion/(dt*.005))
            f.load_pair(x,shear,2*motion,dt)
            work=abs(2*shear*motion)
            if work>0:
                h.wick(i,2*normal,dt)
                b.audio[4]+=.44*sqrt(work*dt)
            forces=A([[-shear,0,-normal],[shear,0,-normal]])@R
            load=2*normal
            cap=4.4
        b.press=max(b.press,normal)
        b.audio[7]=b.p[i,0]
        self.work+=work
        if load>0:
            self.points.append(dict(tick=b.clock+1,t_s=b.time,mode=kind,id=i,points_m=contacts,food_force_N=forces,
                opposing_fixture_N=-A(forces),support_m=b.p[i].copy(),support_N=load+9.81*b.mass(i),
                fixture_limit_each_N=cap,shear_N=shear,work_J=work,dt_s=dt,
                oil_gap_g=h.channel[i] if i<13 else None,clove_strain=b.bruise[i-13] if i>=13 else None))

class Plate:
    """Released feet on the flat well of the faience dish. SI, world axes.

    Solve ballistic time of impact, inelastic normal reaction and Coulomb
    friction at the patch (including torsional friction). No position servo.
    A landed item stays in the solver through every subsequent transfer.
    """
    def __init__(self, origin):
        self.origin=origin
        self.free=np.zeros(20,bool)
        self.start=np.full(20,-1,int)
        self.steps=np.zeros(20,int)
        self.radius=np.r_[np.full(13,.010),np.full(4,.005),np.full(3,.002)]
        self.history=[]
        self.hits=[]
        self.release=[]
        self.initial=[]
        self.flight=[]

    def let_go(self,b,i):
        assert not self.free[i]
        self.free[i]=True
        self.start[i]=b.clock+1
        self.initial.append(dict(id=i,at_tick=b.clock,foot_m=b.p[i].copy(),velocity_m_s=b.v[i].copy(),
                                 spin_rad_s=b.spin[i],yaw_rad=b.yaw[i],mass_kg=b.mass(i)))

    def begin(self,b):
        self.ids=np.flatnonzero(self.free)
        ids=self.ids
        self.mass=A([b.mass(i) for i in ids])
        self.start_p=b.p[ids]
        self.start_v=b.v[ids]
        self.normal=np.zeros(len(ids))
        self.tangent=np.zeros((len(ids),2))
        self.torsion=np.zeros(len(ids))
        self.contacts=np.zeros(len(ids),int)
        self.slip=np.zeros(len(ids))
        self.peak=np.zeros(len(ids))

    def step(self,b,dt,j):
        ids=self.ids
        p=b.p[ids]
        v=b.v[ids]
        w=b.spin[ids]
        m=self.mass
        z=self.origin[2]
        # Same superellipse as the innermost flat ring in vessel().
        xy=(p[:,:2]-self.origin[:2])/(.89*A([.247,.2]))
        inside=(np.abs(xy)**6.25).sum(axis=1)<=1.
        h=p[:,2]-z
        vz=v[:,2].copy()
        vn=vz-9.81*dt
        hit=inside & (h>=-1.e-9) & (h+dt*.5*(vz+vn)<=0.)
        tof=np.where(hit,np.clip((vz+np.sqrt(np.maximum(0.,vz*vz+19.62*h)))/9.81,0.,dt),dt)
        J=np.where(hit,-m*vn,0.)
        # Impact plus the weight reaction for the remainder of this interval.
        shock=np.where(hit,np.maximum(0.,9.81*tof-vz)*m,0.)
        for k in np.flatnonzero(shock>1.e-9):
            moment=j*dt+tof[k]
            site=p[k]+tof[k]*v[k]-A([0.,0.,4.905*tof[k]**2])
            event=dict(tick=b.clock+1,offset_s=moment,id=ids[k],point_m=site,
                       incoming_m_s=shock[k]/m[k],impact_Ns=shock[k])
            self.hits.append(event)
            b.audio[2]+=shock[k]
            b.audio[7]=site[0]
        # Project combined slip and twist onto a single friction disk.
        r=self.radius[ids]
        inertia=m*np.where(ids<13,.00062,.00011)
        spin_equiv=inertia*w/r
        demand=np.sqrt(np.sum((m[:,None]*v[:,:2])**2,axis=1)+spin_equiv**2)
        scale=np.minimum(1.,.36*J/np.maximum(1.e-18,demand))
        tang=-scale[:,None]*m[:,None]*v[:,:2]
        twist=-scale*inertia*w
        flight=tof+(dt-tof)*(1.-scale)
        delta=flight[:,None]*v[:,:2]
        p[:,:2]+=delta
        b.yaw[ids]+=w*flight
        p[:,2]+=tof*(vz-4.905*tof)
        v[:,2]=vn+J/m
        v[:,:2]*=(1.-scale[:,None])
        b.spin[ids]=w*(1.-scale)
        b.p[ids]=p
        b.v[ids]=v
        self.contacts+=hit
        self.normal+=J
        self.tangent+=tang
        self.torsion+=twist
        self.peak=np.maximum(self.peak,J/dt)
        self.slip+=np.linalg.norm(delta,axis=1)
        keep=(self.steps[ids]<24)|(b.name=='release')
        if keep.any():
            self.flight.append(np.column_stack((np.full(len(ids),b.clock+1),np.full(len(ids),j),
                ids,p,v,b.yaw[ids],b.spin[ids],hit,J,tang,twist))[keep])

    def end(self,b):
        ids=self.ids
        self.steps[ids]+=1
        g=b.p[ids,2]-self.origin[2]
        speed=np.linalg.norm(b.v[ids],axis=1)
        b.served[ids]=(self.contacts>0)&(abs(g)<1.e-5)&(speed<.001)&(abs(b.spin[ids])*self.radius[ids]<.001)
        sample=dict(tick=b.clock+1,ids=ids,substeps=self.contacts,foot_m=b.p[ids],
            velocity_m_s=b.v[ids],yaw_rad=b.yaw[ids],spin_rad_s=b.spin[ids],
            mass_kg=self.mass,normal_Ns=self.normal,tangent_Ns=self.tangent,
            torsion_Nms=self.torsion,peak_normal_N=self.peak,travel_xy_m=self.slip,
            clearance_m=g,step_since_release=self.steps[ids])
        self.history.append(sample)
        if b.name=='release':
            self.release.append(dict(**sample,from_m=self.start_p,from_velocity_m_s=self.start_v,
                support='/World/Batch/Faience',external_N=0.,external_Nm=0.,
                supported=b.served[ids],dish_reaction_N=-self.normal.sum()/.05))

    def pack_prefix(self):
        # Exact immutable rows. Do not modify the live particle buffers.
        hist=self.history
        self.packed_n=len(hist)
        self.packed={k:np.concatenate([s[k] for s in hist]) for k in hist[0] if k!='tick'}
        self.packed['tick']=np.repeat([s['tick'] for s in hist],[len(s['ids']) for s in hist])
        self.flight_n=len(self.flight)
        self.packed_xyz=np.vstack(self.flight) if self.flight else None

    def save(self,out):
        from timing import save as write
        write(out/'contacts.json',dict(first_free_tick=self.start,free_ticks=self.steps,
              dt_s=1/240,steps_per_tick=12,initial=self.initial,impacts=self.hits,release=self.release))
        prefix=getattr(self,'packed_xyz',None)
        frames=self.flight if prefix is None else [prefix,*self.flight[self.flight_n:]]
        np.savez(out/'free_substeps.npz',values=np.vstack(frames),
            fields=['tick','substep','id','x','y','z','vx','vy','vz','yaw','spin',
                    'contact','normal_Ns','tangent_x_Ns','tangent_y_Ns','torsion_Nms'])
        # Ragged trajectory indexed by (tick, id), from first free flight to final observation.
        tail=self.history[getattr(self,'packed_n',0):]
        data={k:np.concatenate([s[k] for s in tail]) for k in tail[0] if k!='tick'}
        data['tick']=np.repeat([s['tick'] for s in tail],[len(s['ids']) for s in tail])
        if hasattr(self,'packed'):data={k:np.concatenate((self.packed[k],v)) for k,v in data.items()}
        np.savez(out/'trajectory.npz',**data)
