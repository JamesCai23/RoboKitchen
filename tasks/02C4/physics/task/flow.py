"""Cup + retained contents are one variable-mass rigid load on the drive.
At detachment a packet exchanges impulse with the moving low rim. Capture is
inelastic on a fixed skillet. All vectors in world axes, masses in kg except
the existing recipe ledger (grams). Both integration backends use these laws.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from recipe import DOSES, PAN, PAN_FLOOR
from material import bounded

G=9.81
GRAVITY=np.array([0.,0.,-G])

def vessel_data(name):
    grams,r,density=DOSES[name]
    tare=.19 if name=='water' else .048
    height=max(.021,grams/density*1e-6/(np.pi*(.92*r)**2)+.012)
    return dict(tare=tare,height=height,radius=r,mass=tare+.001*grams)

def init(k):
    k.jet_log=[]
    k.received_Ns=np.zeros(3)
    k.cup_ids=np.array([k.ti['Cup_'+name] for name in DOSES])
    k.dose_tare=np.array([k.tooldata['Cup_'+n]['tare'] for n in DOSES])
    k.pan.impact_xy=PAN[:2].copy()
    k.pan.impact_v=k.pan.impact_h=0.
    begin(k)

def begin(k):
    k.cup_impulse=np.zeros((len(DOSES),3))
    k.delivery_impulse=np.zeros(3)
    k.delivery_moment=np.zeros(3)
    k.impact_energy=0.
    k.outflow_g=np.zeros(len(DOSES))
    k.landed_g=np.zeros(len(DOSES))

def drives(k):
    a=k.tools
    m=a.mass[:,None]
    a.force=bounded(m*(1050*(k.target-a.xyz)-58*a.vel-GRAVITY),m*115)
    a.torque=bounded(m*.002*(720*(Rotation.from_quat(k.qtarget)*a.rot.inv()).as_rotvec()-42*a.spin),m*.75)
    k.drive_N=a.force[k.cup_ids].copy()

def emit(k,dt):
    a=k.tools
    # Sample the actual mouth before the step. The remaining rigid mass
    # takes the recoil during this same step, including the rim lever arm.
    jets=[]
    if not any(k.stock.values()):
        drives(k)
        return
    axes=a.rot[k.cup_ids].apply([0.,0.,1.])
    for j,(name,(_,r,density)) in enumerate(DOSES.items()):
        g=k.stock[name]
        if g<=0 or axes[j,2]>.999999:continue
        i=k.cup_ids[j]
        axis=axes[j];tilt=np.arccos(np.clip(axis[2],-1,1))
        h=k.tooldata['Cup_'+name]['height']
        depth=g/density*1e-6/(np.pi*(.93*r)**2)
        head=depth+r*np.tan(min(tilt,1.49))-h
        if head<=.0005:continue
        speed=np.sqrt(2*G*min(head,.11))
        qty=min(g,dt*density*1e6*.60*(r*.72)**2*speed)
        side=np.r_[axis[:2],0.]
        side/=max(1.e-9,np.linalg.norm(side))
        low=side*np.cos(tilt)-np.array([0,0,np.sin(tilt)])
        arm=axis*h+r*low
        lip=a.xyz[i]+arm
        # The sheet turns down the outside of the rounded rim.
        relative=np.cross(a.spin[i],arm)+.07*side+[0.,0.,-.38*speed]
        velocity=a.vel[i]+relative
        dm=qty*.001
        impulse=-dm*relative
        # Same lumped I/m as the PhysX fixture. Subtract angular momentum
        # carried by the jet, correcting for the simultaneous decrease of I.
        angular=-dm*np.cross(arm,relative)+dm*.002*a.spin[i]
        k.stock[name]-=qty
        k.air.append([name,qty,lip.copy(),velocity.copy()])
        k.outflow_g[j]+=qty
        k.cup_impulse[j]+=impulse
        a.mass[i]=k.dose_tare[j]+k.stock[name]*.001
        jets.append((i,impulse,angular))
        k.jet_log.append(dict(s=k.t,dt=dt,lot=name,g=qty,lip_m=lip.tolist(),
            velocity_m_s=velocity.tolist(),carrier_m_s=a.vel[i].tolist(),
            cup_Ns=impulse.tolist(),cup_Nms=angular.tolist(),retained_g=k.stock[name]))
    if jets:
        a.reweigh([i for i,_,_ in jets])
    drives(k)
    for i,impulse,angular in jets:
        a.force[i]+=impulse/dt
        a.torque[i]+=angular/dt

def land(k,dt):
    p=k.pan
    still=[]
    for name,qty,x,v in k.air:
        # Intersect the swept parabola with the current free surface.
        gap=max(0.,x[2]-(p.level+.003))
        tau=(v[2]+np.sqrt(v[2]**2+2*G*gap))/G
        hit=x+tau*(v+.5*tau*GRAVITY)
        if tau<=dt and np.linalg.norm(hit[:2]-PAN[:2])<.131 and x[2]>PAN_FLOOR-.03:
            vel=v+tau*GRAVITY
            impulse=.001*qty*vel
            moment=np.cross(hit-PAN,impulse)
            p.add(name,qty)
            k.landed_g[list(DOSES).index(name)]+=qty
            k.delivery_impulse+=impulse;k.delivery_moment+=moment
            k.received_Ns+=impulse
            k.impact_energy+=.0005*qty*(vel@vel)
            # The fixed support takes the net impulse. The local depression
            # mode has zero mean displacement and drives the visible wake.
            p.impact_xy=hit[:2].copy()
            p.impact_v+=.14*impulse[2]/(.052+.001*p.free)
            k.jet_log.append(dict(s=k.t+tau,lot=name,g=qty,hit_m=hit.tolist(),
                velocity_m_s=vel.tolist(),skillet_Ns=impulse.tolist(),skillet_Nms=moment.tolist()))
        else:
            x+=dt*(v+.5*dt*GRAVITY);v+=dt*GRAVITY
            if x[2]<.89:k.loss[name]+=qty
            else:still.append([name,qty,x,v])
    k.air=still
    p.impact_v-=dt*(29*p.impact_v+1100*p.impact_h)
    p.impact_h+=dt*p.impact_v

def readings(k):
    # Fixed skillet force balance for the free contents and incident jet.
    # Wet solids/strands carry their own bound fractions after uptake.
    p=k.pan
    support=-p.free*.001*GRAVITY-k.delivery_impulse/.05
    return dict(order=list(DOSES),tare_kg=k.dose_tare.tolist(),
        gross_kg=k.tools.mass[k.cup_ids].tolist(),observed_kg=k.tools.observed_mass[k.cup_ids].tolist(),weight_N=(G*k.tools.mass[k.cup_ids]).tolist(),
        drive_N=k.drive_N.tolist() if hasattr(k,'drive_N') else None,
        applied_N=k.tools.force[k.cup_ids].tolist(),outflow_g=k.outflow_g.tolist(),
        cup_recoil_Ns=k.cup_impulse.tolist(),air_g=sum(q[1] for q in k.air),
        landed_g=k.landed_g.tolist(),pan_impact_Ns=k.delivery_impulse.tolist(),
        pan_total_impact_Ns=k.received_Ns.tolist(),pan_inelastic_J=k.impact_energy,
        pan_free_g=p.free,pan_free_and_impact_support_N=support.tolist(),
        pan_support_moment_Nm=(-k.delivery_moment/.05).tolist(),wake_m=p.impact_h)
