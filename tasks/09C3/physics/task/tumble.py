"""Turn small tong loads over the middle of the bowl. SI, except lot grams."""
import numpy as np
from math import pi
PAD=np.array([.031,.091])
CYCLE=2.4

def lane(rows,x):
    return np.column_stack((x+.019*(rows%3-1),.043*(2*((rows//3)%2)-1)))

def bed(s):
    # Shallow, mobile bulk bed. Dry density in g/ml from the recipe.
    return 1e-6*(s.powder@[15/8,2.5])/(4*np.prod(PAD))

def init(s):
    s.spin=np.zeros(s.n)
    s.spin_rate=np.zeros(s.n)
    s.torque_x=np.zeros(s.n)
    s.turn_j=np.zeros(s.n)
    s.tumble=[]
    s.bites=[]
    s.jaws=None

def turn(s,center,ease):
    # Top six first. The other layers stay at rest. Re-sort only in
    # the empty channel between stacks, after the lift has cleared them.
    stage=int(round(20*s.tt-1))//48
    t=s.tt-CYCLE*stage
    ids=np.arange(stage*6,stage*6+6)
    a=s.A
    if t<.051:
        s.pad_start=s.nodes[ids,:,2].mean(1)
    q=lane(ids,-.068+.068*(ease((t-.21)/.31)+ease((t-1.73)/.32)))
    scrub=ease((t-.7)/.22)-ease((t-1.32)/.19)
    q[:,0]+=.0028*scrub*np.sin(18*t)
    q[:,1]+=.003*scrub*np.cos(14*t)
    z=s.pad_start+(.106+center[2]-s.pad_start)*ease(t/.25)
    z+=(-.091*ease((t-.47)/.12)+.091*ease((t-1.49)/.25)-.036*ease((t-2.)/.19))
    # Release under gravity for the landing and at the receiving stack.
    grip=(t<=.525 or .73<t<=2.13)
    if .73<t<1.49:z[:]=center[2]+bed(s)-.0007
    a[ids,14:16]=center[:2]+q
    a[ids,16]=pi/2+.024*scrub*np.sin(17*t+ids)
    a[ids,17]=z;a[ids,18]=grip
    if .51<t<.6:a[ids,10]=300+ids
    # Bounded rolling moment about the fibre axis, with free rotation
    # in flight, then friction from the contacted powder.
    inertia=.001*a[ids,6]*(a[ids,7]**2+s.h0[ids]**2)/3
    for j in range(12):
        target=pi*ease((t-(11-j)/240-.12)/.265)
        w=s.spin_rate[ids]
        accel=1200*(target-s.spin[ids])-60*w if grip else -w*(35 if t>.62 else .8)
        tau=np.clip(inertia*accel,-.00026,.00026)
        s.torque_x[ids]=tau
        w+=tau/inertia/240
        s.turn_j[ids]+=abs(tau*w)/240
        s.spin[ids]+=w/240;s.spin_rate[ids]=w
    # Two jaw rows on one transverse carrier. The ferrule follows the
    # actual pinched sections. It clears during both free falls.
    s.jaws=(ids,grip)
    s.tool=('tongs',np.r_[a[ids,:2].mean(0),s.nodes[ids,:,2].mean()],.027)

def collect(s,center,dt):
    b=s.nodes;a=s.A
    ids=np.flatnonzero(s.beef)
    local=s.world(ids)-center[:2]
    gap=b[ids,:,2]-a[ids,8,None]-b[ids,:,4]
    live=(b[ids,:,6]==-101)&(abs(gap)<.00005)&(b[ids,:,5]>0)&(np.abs(local)<=PAD).all(-1)
    normal=np.where(live,b[ids,:,5],0).sum(1)
    slip=np.linalg.norm(a[ids,3:5],axis=1)+abs(a[ids,5])*a[ids,9]+abs(s.spin_rate[ids])*a[ids,7]
    if s.phase=='dust':
        k=s.jaws[0]
        s.tumble.append(dict(tick=s.tick+1,rows=k,center=a[k,:2],nodes_z=b[k,:,2],angle=s.spin[k],
            moment_Nm=s.torque_x[k],work_J=s.turn_j[k],grip_N=a[k,19:22],contacts=live[k].sum(1),
            normal_N=normal[k],pad_height=bed(s),stock_g=s.powder.copy(),coat_g=s.coat[k]))
    if not live.any() or s.powder.sum()<=1.e-9:return
    # Compression renews contact as the strip rolls and slides. The wet
    # surface and remaining supply both limit uptake.
    area=live.mean(1)
    pressure=np.minimum(1.,normal/(.007*s.m0[ids]))
    flux=dt*s.m0[ids]*np.sqrt(area)*pressure*(.095+np.minimum(.15,slip*4))
    uptake=np.minimum(np.maximum(0.,s.m0[ids]*.077-s.coat[ids].sum(1)),flux)
    share=uptake[:,None]*s.powder/max(s.powder.sum(),uptake.sum())
    for i in np.flatnonzero(uptake>1.e-10):
        j=int(np.argmax(live[i]))
        s.bites.append(dict(row=ids[i],node=j,tick=s.tick+1,g=share[i],gap_m=gap[i,j],
             position_m=np.r_[local[i,j]+center[:2],b[ids[i],j,4]],load_N=normal[i],roll=s.spin[ids[i]],slip_mps=slip[i]))
    s.coat[ids]+=share
    s.powder-=share.sum(0)
