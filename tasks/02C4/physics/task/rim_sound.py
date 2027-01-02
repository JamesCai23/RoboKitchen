"""Contact acoustic observer for the initial seating of the stationary skillet lid."""
import numpy as np

def begin(k,closing):
    # Keep only immutable samples across the detached observation writer.
    k.rim_tracking=closing
    k.rim_time=k.t
    k.rim_seated=False
    event=getattr(k,'rim_event',None)
    k.rim_event=event if event and k.t-event[0]<.15 else None

def before(k,table,j,h):
    # Observe the rigid state before this exact PhysX microstep. Do not
    # change the body table, step, force application, or readback order.
    i=k.ti['Cover']
    if j==0:
        x=k.tools.xyz[i];v=k.tools.vel[i];w=k.tools.spin[i]
    else:
        rows=table.rows[1]
        ii=rows.start+i if isinstance(rows,slice) else rows[i]
        x=table.view.get_transforms()[ii,:3]
        twist=table.view.get_velocities()[ii]
        v=twist[:3];w=twist[3:]
    k.rim_pre=(k.t+j*h,tuple(x),tuple(v),tuple(w))

def impact(k,point,normal,impulse):
    # Only the verified Cover against CookingPan/Asset reaches this observer.
    # Kinematic skillet velocity is zero. Orient the seating normal upward.
    k.rim_seated=True
    t,c,v,w=k.rim_pre
    old=k.rim_event
    if old is not None and old[0]!=t:return
    n=np.array(normal,float);norm=np.linalg.norm(n)
    if not norm:return
    n/=norm
    if n[2]<0:n=-n
    p=np.array(point,float)
    closing=-float(n@(v+np.cross(w,p-c)))
    J=abs(float(n@impulse))
    if closing<=0 or J<=0:return
    if old is not None:
        _,j,s,q=old
        closing=(j*s+J*closing)/(j+J)
        p=(j*np.array(q)+J*p)/(j+J)
        J+=j
    # Fold same-step points into one impulse. Never let a supporting load
    # in a later substep excite the resonator again.
    k.rim_event=(t,J,closing,tuple(p))

def ring(k,t,add):
    if not k.rim_event:return
    when,J,speed,p=k.rim_event
    if J<.00015:return
    offset=round((when-k.rim_time)*48000)
    tau=t-offset/48000.
    use=tau>=0.
    if not use.any():return
    # Same modal gain, pitch and decay as the original cover. The pulse
    # starts at the collision's microstep and may decay into the next block.
    x=tau[use]
    a=min(.38,J*2.5)*min(1.,speed/.07)
    y=np.zeros_like(t)
    y[use]=a*np.exp(-115*x)*(np.sin(2*np.pi*710*x)+.32*np.sin(2*np.pi*710*2.61*x))
    add(y,p)
