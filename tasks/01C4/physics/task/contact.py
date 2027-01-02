"""Two-way spoon/bath coupling and puncture-friction law. SI units."""
from .scene import *

# Same ladle, tines and free surface that the renderer uses.
_bowl=tools('spoon')['utensil'][0]
BOWL=_bowl[0][:35*24]
_tri=BOWL[_bowl[1][:2*34*23]]
CENTRES=_tri.mean(1)
AREAS=.5*np.linalg.norm(np.cross(_tri[:,1]-_tri[:,0],_tri[:,2]-_tri[:,0]),axis=1)
def wet_triangles(a,points,time):
    # Bound level() over the accepted 104 mm disk. The wave terms have
    # magnitude <= .64*amp and the attenuated wake <= |splash|. Keep a
    # numerical margin and evaluate the original wave law for every
    # possible contact, in mesh order, at this exact substep.
    amp=min(.55*a.height,.000085+.00072*min(1.,a.vaporRate*2900))
    ceiling=.006+a.height+.64*amp+abs(a.splash)+.00057+1.e-12
    z=points[:,2]
    candidates=np.flatnonzero((z>.006)&(z<ceiling))
    p=points[candidates]
    inside=(np.sum(p[:,:2]**2,1)<.104**2)&(p[:,2]<level(a,*p[:,:2].T,time))
    return candidates[inside]

def cross3(a,b):
    x,y,z=a
    u,v,w=b
    return np.array([y*w-z*v,z*u-x*w,x*v-y*u])

def level(a,x,y,time):
    r=np.hypot(x,y)
    t=np.arctan2(y,x)
    amp=min(.55*a.height,.000085+.00072*min(1.,a.vaporRate*2900))
    wave=amp*(.33*np.sin(t*7+time*6+302*r)+.31*np.cos(t*10-15*time-122*r))
    d=np.hypot(x-a.wake_pos[0],y-a.wake_pos[1])
    wake=a.splash*np.exp(-d/.036)*np.sin(459*d-17*time)
    return .006+a.height+np.maximum(-.75*a.height,wave+wake)+.00057*(r/.106)**14

def stir(a,h,dt):
    k='spoon'
    base=h.x[k]-P
    a.splash*=math.exp(-dt/.13)
    if base[2]>.035 or np.linalg.norm(base[:2])>.135 or a.height<=0:return
    Rk=h.R[k]
    tip=BOWL@Rk.T+base
    lowest=tip[tip[:,2].argmin()]
    surface=level(a,*lowest[:2],h.time)
    area=force=work=stroke=0.
    if lowest[2]<.006+a.height+.002:
        points=CENTRES@Rk.T+base
        inside=wet_triangles(a,points,h.time)
        if len(inside):
            weights=AREAS[inside]
            area=weights.sum()
            centre=(weights@points[inside])/area
            arm=centre-base
            vel=h.v[k]+cross3(h.omega[k],arm)
            speed=np.linalg.norm(vel)
            if speed>1.e-4:
                # Two wetted sides. Effective frontal area for a rounded nose.
                resistance=area*(.32*1040*speed+3.+50.*a.sugar**2)*vel
                force=np.linalg.norm(resistance)
                work=dt*force*speed
                stroke=np.linalg.norm(vel[:2])*dt
                a.stir+=stroke
                a.drag_J+=work
                h.load(k,-resistance,'broth drag',cross3(arm,-resistance))
                # The pot absorbs momentum not coupled to neighbouring solids.
                if a.active.any():
                    bodies=[key for i,key in enumerate(FOODS) if a.active[i]]
                    d=np.asarray([h.x[key] for key in bodies])-(P+centre)
                    w=np.exp(-np.sum(d*d,1)/.0012)
                    shear=resistance*[1.,1.,0.]
                    for key,frac in zip(bodies,w/max(1.,w.sum())):
                        if frac>.0001:h.load(key,.71*frac*shear,'broth shear')
                a.wake_pos=centre[:2]
                a.splash=max(a.splash,min(.0012,.15*force))
                a.emit(h,'stir',P+centre,force,work,439.)
    # Distances measured from the inner pan floor. Include dry samples.
    a.spoon_samples.append((h.sub,(lowest[2]-.006)*1e3,(surface-.006)*1e3,
                            area*1e6,force,work,stroke))

def tine_depth(a,i,local):
    # Undeformed surface. Subtracting elastic strain a second time here
    # would turn relaxation into spurious new cuts.
    s=a.s[i]
    x,y,z=local.T
    theta=np.arctan2(y,x+R[i+1]-s.R)%(2*pi)
    distance=np.hypot(y,x+R[i+1]-s.R)
    rim=radius(i+1,theta)-s.skin*min(1.,a.peel[i])
    ir=np.rint(np.minimum(1.,distance/rim)*(len(s.rad)-1)).astype(int)
    it=np.rint(theta*(len(T)-1)/(2*pi)).astype(int)
    top=s.ends[1][0].reshape(-1,len(T),3)[ir,it,2]*(1.-.026*a.soft[i].mean())
    return np.where((distance+.0003<rim)&(z>-.0048),top-z,-.01)

class Tracks:
    """Per-tine indentation, irreversible tip penetration and shaft shear."""
    def __init__(self):
        self.cut=np.zeros(4)
        self.work=np.zeros(4)
        self.slip=np.zeros(4)
        self.delta=np.zeros((4,3))
        self.last=None
        self.holes=np.zeros((4,2))
        self.strain=np.zeros(4)
        self.pull=np.zeros(4)
        self.cap=np.zeros(4)
        self.max_depth=np.zeros(4)

    def solve(self,d,local,direction,dt,soft,integrity):
        # Estimated axial tissue stiffness, yield displacement, and
        # hardening per prong (N/m, m, N/m). Return to the yield surface.
        k=(54.+155.*(1.-soft))*integrity
        hard=3.6*integrity
        y=.00047+.00078*(1.-soft)
        depth=np.maximum(0.,d)
        old=self.cut.copy()
        self.cut=np.maximum(old,(depth-y)*k/(k+hard))
        dx=self.cut-old
        self.strain=np.maximum(0.,depth-self.cut)
        compress=k*self.strain
        # Integrate yield force along virgin fibre only. No extra fracture
        # or impulsive repulsion on a rebound inside a worked channel.
        dw=(k*y+.5*hard*(old+self.cut))*dx
        self.work+=dw
        new=(old==0)&(dx>0)
        self.holes[new]=local[new,:2]
        self.max_depth=np.maximum(self.max_depth,depth)
        # Relative motion at mid-shaft in the material frame, including roll.
        mid=local+.5*self.cut[:,None]*(direction-Z)
        step=np.zeros_like(mid) if self.last is None else mid-self.last
        self.last=mid
        self.delta[:,:2]+=step[:,:2]
        lateral=np.linalg.norm(self.delta[:,:2],axis=1)
        # Transverse yielding opens the channels. A supported twisting
        # withdrawal relieves the radial pressure by actual sliding.
        plastic=np.maximum(0.,lateral-.00030)
        self.slip+=plastic*(self.cut>0)
        self.delta[:,:2]*=(1.-plastic/np.maximum(lateral,1.e-12))[:,None]
        self.delta[:,2]=np.maximum(0.,self.delta[:,2]+step[:,2])
        overlap=np.minimum(depth,self.cut)
        # Wetted shear stress on a tapered shaft. Engagement builds with
        # dissipated puncture work. No force across an empty channel.
        radius=.00030+.5*(.00045/.008)*overlap
        pressure=6800.*integrity*(1.-np.exp(-self.work/35.e-6))*np.exp(-self.slip/.00041)
        self.cap=2*pi*radius*overlap*pressure
        self.delta[self.cap<=0]=0.
        stiffness=np.array([29.,29.,43.])
        trial=self.delta*stiffness
        scale=np.minimum(1.,self.cap/np.maximum(np.linalg.norm(trial,axis=1),1.e-12))
        self.delta*=scale[:,None]
        force=self.delta*stiffness+step/dt*[.12,.12,.194]
        force[:,2]=np.maximum(0.,force[:,2])
        force*=np.minimum(1.,self.cap/np.maximum(1.e-12,np.linalg.norm(force,axis=1)))[:,None]
        self.pull=force[:,2]
        return compress,force,dx,dw,plastic

def tine_cross(a,b):
    # Each row is one of the four contacts. Avoid repeated axis and
    # broadcasting setup for this fixed 4 x 3 shape at 320 Hz.
    x,y,z=a.T
    u,v,w=b.T
    return np.array([y*w-z*v,z*u-x*w,x*v-y*u]).T

def pierce(a,h,dt):
    tip=h.x['fork']
    basis=h.R['fork']
    tips=TIPS@basis.T+tip
    for i,k in enumerate(FOODS):
        delta=tip-h.x[k]
        if abs(delta[2])>.024 or delta[:2]@delta[:2]>.032**2:continue
        A=h.R[k]
        axis=A[:,2]
        if basis[:,2]@axis<.87:continue
        rel=(tips-h.x[k])@A
        depths=tine_depth(a,i,rel)
        tr=a.tracks[i]
        if depths.max()<=0. and not tr.strain.any() and not tr.cap.any():continue
        push,force,dx,dw,slip=tr.solve(depths,rel,A.T@basis[:,2],dt,a.soft[i,4],a.integrity()[i])
        work,total,grip=dw.sum(),push.sum(),tr.pull.sum()
        a.fork_work+=work
        a.press=max(a.press,total)
        a.grip=max(a.grip,grip)
        if work>1.e-10:a.emit(h,'fork',tip,total,work,2170.)
        lateral_J=slip@np.linalg.norm(force[:,:2],axis=1)
        if lateral_J>1.e-9:a.emit(h,'ream',tip,np.linalg.norm(force[:,:2]),lateral_J,1130.)
        # Equal and opposite wrenches about the measured points of contact.
        # The shaft resists bending only over its remaining embedded length.
        reach=np.minimum(tr.cut,np.maximum(0.,depths))
        tilt=tine_cross(axis,basis[:,2])
        bend=.003*tilt+.000048*(h.omega['fork']-h.omega[k])
        bend-=axis*(axis@bend)
        bend*=min(1.,.34*(tr.cap@reach)/max(np.linalg.norm(bend),1.e-12))
        end=push[:,None]*axis
        mid=tips+.5*reach[:,None]*basis[:,2]
        shaft=force@A.T
        for label,F,pt,tau in (
                ('puncture',-end,tips,np.zeros(3)),
                ('tine grip',shaft,mid,bend)):
            if F.any() or tau.any():
                net=F.sum(0)
                h.load(k,net,label,tine_cross(pt-h.x[k],F).sum(0)+tau)
                h.load('fork',-net,label,tine_cross(pt-tip,-F).sum(0)-tau)
        # Contact conductance from the embedded area of each prong.
        area=2*pi*.00045*np.maximum(0.,depths).sum()
        power=510.*area*(a.cells[i,-1]-a.fork_C)
        a.fork_C+=dt*power/(.046*470.)
        a.cells[i,-1]-=dt*power/(a.peeled()[i]*3790./9)
        # Contact wrench transmitted up each blade, in the steel frame.
        # Divide the common bending couple in proportion to engaged capacity.
        shaft=-shaft
        root=tips+basis[:,1]*(.0031+.00066*(TIPS[:,:1]/.008)**2)+basis[:,2]*RAKE_Z
        reaction=(end+shaft)@basis
        bending=tine_cross(tips-root,end)+tine_cross(mid-root,shaft)
        bending-=(tr.cap*reach/max(1.e-15,tr.cap@reach))[:,None]*bend
        a.tine_samples.append((h.sub,i,*list(depths*1000),total,grip,
              tr.cap.sum(),dx.mean(),work,tr.cut.tolist(),tr.work.tolist(),
              tr.slip.tolist(),tr.pull.tolist(),tr.cap.tolist(),tr.strain.tolist(),
              dict(steel_N=reaction.tolist(),root_Nm=(bending@basis).tolist(),
                   tip_m=tips.tolist(),compression_N=push.tolist())))
