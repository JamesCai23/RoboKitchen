"""Passive wet contact, measured clamp loads and adhesion. All force pairs balance."""
import numpy as np
import math
from _rk04selected.model import SP,ON,SB,SH,G,SAUCE
from _rk04selected.packing import cap

def mix(e,dt):
    b=e.b
    mass_sites=(np.linalg.norm(b.p[6:12,:2]-e.mix[:2],axis=1)<.076)&(
        (b.p[6:12,2]>e.mix[2])&(b.p[6:12,2]<e.mix[2]+.068))
    onion=b.p[ON]-e.mix
    if b.leekcut>=30 and np.linalg.norm(onion[:2])<.077 and -.001<onion[2]<.06:
        b.onion_in=G['long_onion']
    total=0.
    for i,key in enumerate(e.pork):
        f=e.forces[SP,int(key)]
        if not mass_sites[i] or f<=0:continue
        rel=b.v[SP]-e.vel[key]
        speed=float(np.linalg.norm(rel))
        drag=min(3.7,speed*6,.52*f)
        total+=drag*speed*dt
    if total>0:
        b.shear+=total;b.mix_angle+=np.linalg.norm(b.v[SP])*dt*3.
        if b.onion_in and np.linalg.norm(onion[:2])<.077 and mass_sites.all():
            b.leek_g=max(b.leek_g,b.onion_in*min(1.,b.shear/.48))
        b.tack=1-math.exp(-b.shear*2.7*b.dispensed['salt']/G['salt'])
    # Sauce is a separate continuous phase. Measured spoon immersion creates
    # equal and opposite viscous stress and mixing work at its actual position.
    local=(b.p[SP]-b.p[SB])@e.rot[SB]
    wet=sum(b.dispensed[lot] for lot in SAUCE)-b.ejected_sauce
    depth=wet*1.e-6/(math.pi*.047**2)
    if wet>0 and np.linalg.norm(local[:2])<.046 and -.002<local[2]<depth+.003:
        slip=b.v[SP]-e.velocity(SB,b.p[SP])
        speed=float(np.linalg.norm(slip))
        if speed>.0005:
            drag=min(3.7,1.45*speed)
            e.pair(SP,SB,-slip*(drag/speed),b.p[SP])
            work=drag*speed*dt
            b.scrape+=work
            b.stir=1-(1-b.stir)*math.exp(-21*work)
    # The onion is a composite particle. Its last numerical marker remains
    # non-interacting after all 36 grams have migrated into the mince.
    if b.leek_g>=G['long_onion'] and not e.onion_done:
        e.onion_done=True
        from pxr import UsdPhysics as P
        prim=e.stage.GetPrimAtPath(e.paths[ON]+'/stalk')
        P.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        # Remove its remaining 1 mg numerical marker from free fall too.
        P.RigidBodyAPI(e.stage.GetPrimAtPath(e.paths[ON])).CreateKinematicEnabledAttr(True)

def assign(e,i,j):
    # Establish measured mince-to-pocket identity on contact. Re-index only
    # two still-free material channels; no physical poses or velocities change.
    b=e.b
    if i==j:return
    if b.bond[i] or b.bond[j] or b.contact.captured[j] or b.shed[j]:raise RuntimeError('occupied slot')
    e.pork[[i,j]]=e.pork[[j,i]]
    b.p[[i+6,j+6]]=b.p[[j+6,i+6]];b.v[[i+6,j+6]]=b.v[[j+6,i+6]]
    b.T[[i,j],3:]=b.T[[j,i],3:]
    b.evap[[i,j],1]=b.evap[[j,i],1]
    b.set[[i,j]]=b.set[[j,i]]
    e.events.append((b.t,'material',i,int(e.pork[i])))

def solve(e,dt):
    b=e.b
    mix(e,dt)
    # A pork node may enter either half only via actual opposed surface
    # contacts with that slit, with the selected 240 Hz pressure integral.
    for i,flap in enumerate(e.flaps):
        if not e.unlocked[i] or not b.hinge[i] or b.shed[i]:continue
        frame=e.rot[i];normal=frame[:,2]
        off=frame@np.array([.24*e.length[i],0.,.008+b.gap[i]*.5])
        seat=e.pos[i]+off
        if not b.contact.captured[i]:
            for j,node in enumerate(e.pork):
                if b.contact.captured[j] or b.bond[j] or b.shed[j]:continue
                node=int(node)
                if not (e.forces[node,i]>0 or e.forces[node,flap]>0):continue
                # Use actual compressed core centre. The original spring
                # contact model uses a 24 mm thick uncompressed meat lobe.
                slip=np.linalg.norm(e.pos[node]-seat)
                speed=np.linalg.norm(e.vel[node]-e.velocity(i,seat))
                if slip<.0045 and speed<.085 and b.gap[i]>.018:
                    assign(e,i,j)
                    b.contact.captured[i]=True
                    e.events.append((b.t,'capture',i,node,float(slip)))
                    break
        if not b.contact.captured[i]:continue
        key=int(e.pork[i])
        d=e.pos[key]-seat
        dv=e.vel[key]-e.velocity(i,seat)
        slip=np.linalg.norm(d)
        b.contact.reg[i]=slip
        b.contact.peak[i]=max(b.contact.peak[i],slip)
        if slip>.007 or not b.hinge[i]:
            b.contact.captured[i]=b.bond[i]=False
            b.shed[i]=True
            e.events.append((b.t,'loss',i,float(slip)))
            continue
        lo=e.forces[key,i];hi=e.forces[key,flap]
        b.contact.walls[i]=lo,hi
        b.contact.press_Ns[i]+=min(lo,hi)*dt
        b.pack[i]=min(1.,b.contact.press_Ns[i]/.125)
        if not b.bond[i] and b.pack[i]>.24 and min(lo,hi)>.06:
            b.bond[i]=True;e.events.append((b.t,'clamp',i,int(key),float(b.contact.press_Ns[i])))
        # Retain the original calibrated shear response. Both normal loads
        # have already been solved by PhysX, so they are not applied twice.
        limit=.48*(lo+hi)
        if b.bond[i]:limit+=.04+1.1*b.tack*b.pack[i]+.38*b.dust[i]+.43*b.set[i]
        b.contact.adhesion_N[i]=limit
        vt=dv-normal*(dv@normal)
        shear=cap(-235*(d-normal*(d@normal))-1.60*vt,limit)
        b.contact.shear[i]=shear
        b.contact.scrub+=min(1.60*float(vt@vt),limit*np.linalg.norm(vt))*dt
        e.scrub=seat
        if np.any(shear):e.pair(key,i,shear,e.pos[key])
        b.slip[i]=slip
        b.bond_load[i]=math.sqrt((lo-hi)**2+float(shear@shear))
        b.shear_peak[i]=max(b.shear_peak[i],b.bond_load[i])
        b.strain[i]=b.gap[i]/(.5*e.length[i])*.21+b.bond_load[i]*.004
        if b.strain[i]>.17:
            b.hinge[i]=False;b.bond[i]=False;b.shed[i]=True
            e.hinges[i].CreateJointEnabledAttr(False)
            e.events.append((b.t,'tear',i,float(b.strain[i])))
