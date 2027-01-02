"""Contact-resolved knife work. Uses actual swept tool edge, including failed cuts."""
import numpy as np
from _rk04selected import model as m

X=np.linspace(-.0595,.0595,43)
EDGE=np.stack((X,np.zeros_like(X),.011*(.5-X/.119)**24),axis=1)

def stroke(e,dt):
    b=e.b
    blade=b.p[m.KN]+EDGE@e.rot[m.KN].T
    previous=e.last_edge
    e.last_edge=blade
    if previous is None:return
    direction=e.rot[m.KN][:,0]
    normal=e.rot[m.KN][:,2]
    def paired(i,j,tangent,n):
        # Cut resistance is a dissipative contact. Apply the opposite reaction
        # to the actual material body, even if the material itself is lifted.
        x=blade[j]
        v=e.velocity(m.KN,x)-e.velocity(i,x)
        closing=float(v@tangent)
        if closing<=.0007:return 0.
        resistance=n*tangent
        e.pair(i,m.KN,resistance,x)
        work=n*closing*dt
        b.hit+=work
        return work
    down=np.array([0.,0.,-1.])
    # End-cap cut and full lengthwise separation require the real blade to span
    # the stock. A tip tap cannot release an entire longitudinal seam.
    for j in range(3):
        i=2*j
        if b.cut[j]>.99:continue
        axis=e.rot[i][:,0]
        p=b.p[i]
        if abs(normal[2])<.72:continue
        longitudinal=abs(float(axis@direction))
        if b.trim[j]<=.95:
            if longitudinal>.34:continue
            point=p-axis*(.5*m.D[i])
            min_length=.024
        else:
            if longitudinal<.91:continue
            point=p
            min_length=.084
        delta=blade-point
        along=delta@direction
        if along.min()>-min_length/2 or along.max()<min_length/2:continue
        index=int(np.argmin(abs(along)))
        if np.linalg.norm(delta[index,:2])>.011:continue
        height=delta[index,2]+m.R[i]
        if not -.002<height<2*m.R[i]:continue
        work=paired(i,index,down,1.55 if height>2*m.R[i]-.003 else .53)
        if not work:continue
        fraction=m.ramp((2*m.R[i]-height)/(2*m.R[i]-.0035))
        if b.trim[j]<=.95:
            b.trim[j]=max(b.trim[j],fraction)
            if b.trim[j]>.95:
                e.trim_joints[j].CreateJointEnabledAttr(False)
                e.cap_filter[j].SetTargets([])
                e.events.append((b.t,'cap',j))
        else:
            b.cut[j]=max(b.cut[j],fraction)
            if b.cut[j]>.99:
                e.seams[j].CreateJointEnabledAttr(False)
                for rel in e.mask[i:i+2]:rel.SetTargets([])
                e.events.append((b.t,'length',j))
    # Tip insertion along the local length axis. Retain the uncut hinge.
    for i in range(6):
        if b.cut[i//2]<=.99 or not b.hinge[i]:continue
        r=e.rot[i];u=(blade-b.p[i])@r
        if abs(normal@r[:,2])>.43 or abs(direction@r[:,0])<.74:continue
        good=(abs(u[:,1])<m.R[i])&(u[:,2]>.004)&(u[:,2]<.015)
        if e.unlocked[i]:
            # A blade sliding into an existing slit can lever it open.
            # Thickness and lift come from the actual tool pose, with a
            # dissipative reaction at the measured contact on the same tip.
            mask=(abs(u[:,1])<m.R[i])&(u[:,0]>.012)&(u[:,0]<.49*m.D[i])
            if mask.any():
                j=np.flatnonzero(mask)[np.argmin(abs(u[mask,0]-.032))]
                z=u[j,2];right=max(.1,u[j,0]/(.46*m.D[i]))
                lower=.008;upper=lower+b.gap[i]*right
                if lower-.001<z<upper+.004:
                    opening=min(1.5,500.*max(0.,z+.001-upper))
                    if opening>0:
                        e.pair(e.flaps[i],m.KN,opening*r[:,2],blade[j])
        if not good.any():continue
        index=np.flatnonzero(good)[np.argmin(u[good,0])]
        x=u[index,0]
        if not -.5*m.D[i]<x<.50*m.D[i]:continue
        if b.notch[i]==0 and x<.31*m.D[i]:continue
        work=paired(i,index,-r[:,0],(.92 if x<0 else 1.1+.7*(x>.042)))
        if not work:continue
        b.incisions[i]+=work
        progress=m.ramp(1-2*x/m.D[i])
        # Never grant more cut travel than the measured edge work.
        b.notch[i]=max(b.notch[i],min(progress,2*b.incisions[i]/(m.D[i]*1.1)))
        if b.notch[i]>.84 and not e.unlocked[i]:
            e.hinges[i].CreateLowerLimitAttr(-48.)
            e.unlocked[i]=True;e.events.append((b.t,'open',i))
        b.overcut[i]=max(b.overcut[i],-x)
        if b.overcut[i]>.47*m.D[i] and b.incisions[i]>.080:
            b.hinge[i]=False;e.hinges[i].CreateJointEnabledAttr(False)
            e.events.append((b.t,'overcut',i))
    if abs(normal[2])<.65:return
    for key,halfwidth,radius,height in [(m.ON,.095,.011,.010),(m.SH,.039,.032,.0019)]:
        if key==m.ON and b.leekcut>=37:continue
        q=(blade-b.p[key])@e.rot[key]
        reach=halfwidth+(.014 if key==m.SH and not b.petiole else 0.)
        good=(np.abs(q[:,1])<radius)&(np.abs(q[:,0])<=reach)&(np.abs(q[:,2])<height+.002)
        if not good.any():continue
        ix=np.flatnonzero(good)[np.argmin(np.abs(q[good,1]))]
        if not paired(key,ix,down,.21):continue
        depth=.0039-height
        qlast=(previous[ix]-b.p[key])@e.rot[key]
        if not qlast[2]>=depth>q[ix,2]:continue
        x=q[ix,0]
        if key==m.SH and not b.petiole:
            if x<.032:continue
            b.petiole=True;e.stem.CreateJointEnabledAttr(False)
        elif key==m.SH:
            e.leaves.add(int(np.floor((x+.039)/.003)))
            b.leafcut=len(e.leaves)
        else:
            e.chopped.add(int(np.clip(np.floor((x+.095)/.19*37),0,36)))
            b.leekcut=len(e.chopped)
        b.cuts.append([b.t,key,blade[ix].copy(),.21])
