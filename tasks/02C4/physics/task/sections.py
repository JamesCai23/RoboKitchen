"""Board cutting with loads on both the real edge and the local material pair."""
import numpy as np
from scipy.spatial.transform import Rotation
from recipe import STOCK, BOARD
from material import bounded

HALF=.061
Z=BOARD[2]

def init(k):
    def grid(name,n):
        return np.array(sorted(np.flatnonzero((k.kind==name)&(k.region=='edible')),
                               key=lambda i:k.parts[i]['path'])).reshape(n,2)
    k.zz=grid('courgette',10)
    k.gg=grid('garlic',6)
    k.median=np.zeros(10,bool);k.cross=np.zeros((9,2),bool)
    k.gmedian=np.zeros(6,bool);k.gcross=np.zeros((5,2),bool)
    k.turn=0.;k.board_grip=True;k.clove_grip=True
    k.cut_work=np.zeros(4);k.edge_depth=np.zeros(4)
    k.median_J=np.zeros(10);k.cross_J=np.zeros((9,2))
    k.front=np.zeros(10);k.trans=np.zeros((9,2))
    k.gfront=np.zeros(6);k.gtrans=np.zeros((5,2))
    k.gmedian_J=k.gfront.copy();k.gcross_J=k.gtrans.copy()
    k.blade_load=0.;k.cut_accum=0.;k.edge_trace=[]
    k.germ_hit=None;k.stroke=None
    k.previous=k.tools.xyz[k.ti['Blade']].astype(float)
    k.prev_axis=k.tools.rot[k.ti['Blade']].apply([1.,0.,0.])
    k.seams=[]
    for grid,name,pitch in ((k.zz,'courgette',.010),(k.gg,'garlic',.0036)):
        # Material markers on the actual paired faces. Use the two current
        # transforms even when a previous kerf has shifted the remaining bank.
        for cross in (False,True):
            pairs=np.stack([grid[:-1],grid[1:]],-1) if cross else grid
            offset=[];top=[]
            for pair in pairs.reshape(-1,2):
                dp=[];peak=[]
                for side,h in enumerate(pair):
                    p=k.rest[h];v=k.parts[h]['vertices']
                    if cross:
                        # The local midplane of this interface lies between
                        # the paired cut faces at the same axial coordinate.
                        x=(v[:,0].max() if not side else v[:,0].min())
                        band=v[np.abs(v[:,0]-x)<.00046]
                        crest=band[np.argmax(abs(band[:,1]+p[1]-STOCK[name][1])
                                            if name=='courgette' else band[:,2])]
                        dp.append([x,0,0])
                    else:
                        y=STOCK[name][1]-p[1]
                        band=v[np.abs(v[:,1]-y)<.00048]
                        crest=band[band[:,2].argmax()]
                        dp.append([0,y,0])
                    peak.append(crest)
                offset.append(dp);top.append(peak)
            k.seams.append((pairs,np.array(offset).reshape(-1,3),np.array(top).reshape(-1,3)))

def flat(k):
    ids=k.zz.ravel()
    q=k.food.rot[ids].apply(np.tile([[0,1.,0],[0,-1.,0]],(10,1)))
    height=k.food.xyz[ids,2]-.0083*q[:,2]-Z
    return float(q[:,2].min()),float(height.min()),float(height.max())

def sites(k,plane):
    pairs,offset,crest=k.seams[plane]
    ids=pairs.ravel();p=k.food.xyz[ids];rot=k.food.rot[ids]
    pts=(p+rot.apply(offset)).reshape(*pairs.shape,3).mean(-2)
    top=(p+rot.apply(crest))[:,2].reshape(pairs.shape).max(-1)
    return pts,top

def start(k,plane,j):
    k.stroke=(plane,j)
    pt,top=sites(k,plane)
    # Freeze thickness on approach. Compression of the cut surface must
    # never be counted as additional travel of the edge.
    k.stroke_top=top
    k.swept=np.zeros_like(top)
    k.touch_z=np.full_like(top,np.nan)
    k.first_contact=None
    return pt[j].mean(0) if plane%2 else pt.mean(0)

def blade_drive(k):
    # The knife guide settles laterally before its plunge. Commands are
    # targets only. Translation, rotation and board reaction are physical.
    i=k.ti['Blade'];a=k.tools
    err=(Rotation.from_quat(k.qtarget[i])*a.rot[i].inv()).as_rotvec()
    a.force[i]=bounded(a.mass[i]*(2350*(k.target[i]-a.xyz[i])-76*a.vel[i]+[0,0,9.81]),a.mass[i]*115)
    a.torque[i]=bounded(a.mass[i]*.002*(2250*err-74*a.spin[i]),a.mass[i]*.75)

def contact(k,dt):
    b=k.ti['Blade'];a=k.tools;f=k.food
    edge=a.xyz[b].astype(float);axis=a.rot[b].apply([1.,0.,0.])
    old,oa=k.previous,k.prev_axis;k.previous=edge;k.prev_axis=axis
    k.blade_load=0.
    if k.stroke is None or edge[2]>k.stroke_top.max()+.003:return
    plane,j=k.stroke
    across=plane%2;garlic=plane>=2
    if abs(axis[across])<.998 or a.rot[b].apply([0.,0.,1.])[2]<.997:return
    if across and not garlic:
        align,low,high=flat(k)
        if not k.median.all() or align<.985 or low<-.0013 or high>.0016:return
    if across and garlic and not k.split:return
    broken,front,energy,width=(
        (k.median,k.front,k.median_J,.010),(k.cross,k.trans,k.cross_J,.039),
        (k.gmedian,k.gfront,k.gmedian_J,.0036),(k.gcross,k.gtrans,k.gcross_J,.008))[plane]
    pairs=k.seams[plane][0];pt,_=sites(k,plane)
    normal=a.rot[b].apply([0.,1.,0.])
    s=(pt-edge)@axis
    height=edge[2]+axis[2]*s
    last=old[2]+oa[2]*((pt-old)@oa)
    # Distance from material seam to the vertical blade plane evaluated
    # at edge height, rather than projected from a remote body origin.
    lateral=abs((pt-edge)@normal-(pt[...,2]-height)*normal[2])
    top=k.stroke_top;thickness=top-Z
    depth=np.clip(top-height,0.,thickness)
    active=(depth>0)&(abs(s)<HALF-.0015)&(lateral<(.0011 if garlic else .0018))&~broken
    if across:active&=(np.arange(len(pairs))[:,None]==j)
    if not active.any():return
    # Preserve missing travel on late entry, and never double count
    # returning through an already open portion of the same seam.
    sweep=np.minimum(np.maximum(0.,depth-front),np.maximum(0.,last-height))*active
    starting=active&np.isnan(k.touch_z)
    k.touch_z[starting]=np.minimum(last,top)[starting]
    rind=(depth<.0012)|(height<Z+.001)
    density=np.where(rind,4.8,2.65)+.65*np.minimum(1,depth/.003)
    if garlic:density=.86+.23*np.minimum(1.,depth/.002)
    loads=width*density*active
    work=loads*sweep
    k.swept+=sweep;energy+=work;k.cut_work[plane]+=work.sum();k.cut_accum+=float(work.sum())
    front[:]=np.maximum(front,np.where(active,depth,0.))
    k.edge_depth[plane]=max(k.edge_depth[plane],k.swept.max())
    k.blade_load=float(loads.sum())
    a.force[b,2]+=k.blade_load
    reaction=np.cross(axis,[0.,0.,1.])*float((s*loads).sum())
    a.torque[b]+=reaction
    np.add.at(f.force[:,2],pairs.ravel(),-.5*np.repeat(loads.ravel(),2))
    if plane==2 and k.germ_hit is None:
        h=np.flatnonzero(k.germ)[0];g=f.xyz[h]
        z=edge[2]+axis[2]*((g-edge)@axis)
        # The edge must actually sweep the narrow core while it is
        # seated in the clove, before the extraction grip can engage.
        if (last.min()>g[2]-.00094 and z<=g[2]+.00094 and
            abs((g-edge)@normal)<.001 and abs((g-edge)@axis)<HALF-.008
            and Z<g[2]<Z+.010 and sweep.any()):
            k.germ_hit=dict(t=k.t,edge_m=edge.tolist(),germ_m=g.tolist(),load_N=k.blade_load,
                            normal_gap_m=float(abs((g-edge)@normal)),local_z_m=float(z))
    # Each station must accumulate its own complete stroke and work at
    # the edge, down to the board. A tilted knife can finish one end first.
    new=active&(height<=Z+.00015)&(k.swept>=thickness-.00018)&(energy>width*thickness*(.75 if garlic else 2.2))
    broken[new]=True
    k.edge_trace.append([float(k.t),plane,float(edge[2]-Z),float(k.swept.max()),
        k.blade_load,float(work.sum()),int(new.sum()),float(lateral[active].max())])
    if not new.any():return
    if across:
        linked=np.zeros_like(k.gg if garlic else k.zz,bool)
        linked[:-1]|=~broken;linked[1:]|=~broken
        k.bond[k.gg if garlic else k.zz]=linked
    k.events.append(dict(t=k.t,tool='Blade',edge=edge.tolist(),point=edge.tolist(),
        impulse_Ns=k.blade_load*dt,load_N=k.blade_load,fracture_work_J=float(energy[new].sum()),
        edge_board_m=float(height[new].max()-Z),blade_travel_m=float(k.swept[new].min()),
        station_travel_m=k.swept[new].tolist(),required_m=thickness[new].tolist(),
        station_error_m=lateral[new].tolist(),seams=np.argwhere(new).tolist(),
        flat=flat(k) if plane==1 else None,members=pairs[new].ravel().tolist(),
        cause=('lengthwise split','10 mm transverse cut','garlic longitudinal seam','garlic mince')[plane]))
    if plane==2 and k.gmedian.all() and k.germ_hit is not None:
        k.split=True;k.bond[k.germ]=False
        k.events.append(dict(t=k.t,tool='Blade',cause='median split',contact=k.germ_hit,
                             detached=np.flatnonzero(k.germ).tolist(),edge_board_m=float(height.max()-Z),
                             germ_z_m=float(f.xyz[k.germ,2][0]),point=edge.tolist(),impulse_Ns=k.blade_load*dt))

def check(k,plane,j):
    complete=(k.median,k.cross,k.gmedian,k.gcross)[plane]
    done=complete[j].all() if plane%2 else complete.all()
    if not done or (plane==2 and not k.split):
        raise RuntimeError(f'Incomplete board stroke {plane}/{j}, bonds retained. Sweep {k.swept}, thickness {k.stroke_top-Z}')
    k.stroke=None

def gate(k,ids):
    if k.veg[ids].any() and (not k.median.all() or not k.cross.all() or k.bond[k.veg].any()):
        raise RuntimeError('courgette still attached')
    if k.clove[ids].any():
        if not k.split or k.germ_hit is None or k.bond[k.germ].any():raise RuntimeError('germ still attached')
        if (k.clove[ids]&~k.germ[ids]).any() and (not k.gcross.all() or k.bond[k.clove].any()):
            raise RuntimeError('clove still attached')

def spread(broken,depth):
    width=np.maximum(.00185*broken,.00155*np.clip(depth/.004,0,1))
    gaps=np.vstack([np.zeros((1,2)),np.cumsum(width,axis=0)])
    return (gaps-gaps.mean(0)).ravel()

def support(k):
    f=k.food
    def clamp(ids,target,q):
        m=f.mass[ids,None]
        f.force[ids]=bounded(m*(6600*(target-f.xyz[ids])-107*f.vel[ids]+[0,0,9.81]),m*195)
        f.torque[ids]=bounded(m*.00013*(3100*(q*f.rot[ids].inv()).as_rotvec()-83*f.spin[ids]),m*.35)
    if k.clove_grip:
        ids=k.gg.ravel()
        target=k.rest[ids].copy()
        opening=np.maximum(.00092*np.clip(k.gfront/.003,0,1),k.half_open)
        target[:,1]+=np.tile([1.,-1.],6)*opening.repeat(2)
        target[:,0]+=spread(k.gcross,k.gtrans)
        clamp(ids,target,Rotation.identity(len(ids)))
    if not k.board_grip:return
    ids=k.zz.ravel();sign=np.tile([1.,-1.],10)
    turn=k.turn*float(k.median.all())
    theta=turn*np.pi/2
    q=Rotation.from_rotvec(np.c_[sign*theta,np.zeros((len(ids),2))])
    target=k.rest[ids].copy()
    split=np.maximum(k.median*.0016,.00085*np.clip(k.front/.006,0,1))
    target[:,1]=STOCK['courgette'][1]+sign*((.0083+split.repeat(2))*np.cos(theta)+.0228*np.sin(theta))
    target[:,2]=Z+.01965*np.cos(theta)+.00826*np.sin(theta)+.005*np.sin(turn*np.pi)
    target[:,0]+=spread(k.cross,k.trans)
    clamp(ids,target,q)
