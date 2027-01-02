"""Ballistic service filaments. Each node carries actual material from a
substep of the moving spout to the first intersection with the bowl."""
import numpy as np
from math import pi,sqrt,sin,cos
from scoop import R,H
dt=1/240
def waterline(g):
    return ((.047**3+3*.70*max(0,g)*1e-6/pi)**(1/3)-.047)/.70
def texture(x,y):
    return .55*np.sin(143*x+15*y)*np.cos(37*y)+.34*np.cos(x*41-y*84)+.23*np.sin(293*x+241*y)
def relief(x,y,r,rough,phase,d,spin):
    v=np.hypot(x,y)/r
    return waves(.00124*v**35,texture(x*2,y*2),rough,phase,d,spin)
def waves(rim,field,rough,phase,d,spin):
    ripple=.0016*np.sin(210*d-phase)*np.exp(-13*d)+.00051*field
    if spin:ripple-=.007*np.exp(-(d/.027)**2)*min(1,abs(spin))
    return rim+.00012*field+rough*ripple
def bowl_surface(s,j,x,y):
    g=s.portion[j].sum()-s.portion[j,6]
    if g<=0:return .009+0*x
    z=waterline(g)
    return .009+z+relief(x,y,.047+.70*z,min(1,s.splash[j]*11),13*s.t,np.hypot(x,y),0)
def release(s,g,temp,j,milk):
    s.emission=(g,temp,j,milk)
def flight(s,B,cream):
    s.hits=[];s.flowing=False
    if s.emission is None and not s.inflight:return
    if s.emission is not None:
        g,T,j,milk=s.emission
        d=s.d['cream' if milk else 'ladle']
        s.flowing=True
        dm=g/12
    # Positions and velocities at control substeps, including angular
    # velocity of the rim. Last sample is at the current physical spout.
    dtg=np.array([0,0,9.81*dt])
    # Within the wet radius, |texture| <= 1.12 and rough <= 1.
    # The rim, ripple and texture contributions total < 3.55 mm.
    # Refresh this conservative free-flight bound after EVERY deposit.
    # All potential hits still intersect the exact instantaneous surface.
    def ceiling(i):
        z=waterline(s.portion[i].sum()-s.portion[i,6])
        return B[i,2]+.009+z+.0036,(.047+.70*z)**2
    levels={}
    for k in range(12):
        live=[]
        for mass,p,v,temp,i in s.inflight:
            new=p+dt*(v-.5*dtg)
            b=B[i]
            if i not in levels:levels[i]=ceiling(i)
            top,r2=levels[i]
            if new[2]>top and (new[0]-b[0])**2+(new[1]-b[1])**2<r2:
                live.append((mass,new,v-dtg,temp,i))
                continue
            target=b[2]+bowl_surface(s,i,*(new[:2]-b[:2]))
            if new[2]>target:
                live.append((mass,new,v-dtg,temp,i))
                continue
            u=np.clip((p[2]-target)/max(1e-12,p[2]-new[2]),0.,1.)
            hit=p+u*(new-p)
            xy=hit[:2]-b[:2]
            hit[2]=b[2]+bowl_surface(s,i,*xy)
            if np.linalg.norm(xy)>.047+.70*waterline(s.portion[i].sum()-s.portion[i,6]):
                s.waste+=mass;s.check(False,'missed bowl');continue
            s.portion_in(mass,temp,i,hit[:2])
            levels[i]=ceiling(i)
            s.audio[2]+=mass.sum()
            s.hits.append((mass,hit,v-u*dtg,temp,i))
        if s.flowing:
            pos,vel,a,w=d.path[k]
            if milk:
                start=pos
                v=np.array([vel[0]*.55,vel[1]*.55,-.29+vel[2]])
            else:
                arm=np.array([R*cos(a)+H*sin(a),0,H*cos(a)-R*sin(a)])
                start=pos+arm
                v=vel+np.array([w*arm[2]+.064,0,-w*arm[0]-.24])
            live.append((dm,start,v,T,j))
        s.inflight=live
    s.emission=None
    if s.hits:
        g,hit,v,T,i=s.hits[-1]
        xy=hit[:2]-B[i,:2]
        # Contact follows the displacement caused by this tick's deposits.
        hit[2]=B[i,2]+bowl_surface(s,i,*xy)
        s.event('impact',bowl=i,milk=bool(g[cream]),xyz=hit.copy(),speed_m_s=np.linalg.norm(v),
                delivered_g=sum(q[0].sum() for q in s.hits),airborne_g=sum(q[0].sum() for q in s.inflight),
                bowl_g=s.portion[i].sum(),jet_C=T,bowl_C=s.T[i])
