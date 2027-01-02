"""Local compliant brush and wet mass, temperature and discharge balances."""
from .spec import *
from . import basin
import math
import ctypes
from pathlib import Path
try:
    _contact=ctypes.CDLL(str(Path(__file__).with_name('pulp_contact.so')))
    _project=_contact.project_pulp
    _project.argtypes=[np.ctypeslib.ndpointer(np.float64,ndim=2,flags='C_CONTIGUOUS'),ctypes.c_int]
    _project.restype=ctypes.c_int
except OSError:
    _project=None
def init(L):
    from .wet import sector_mass_g,drops
    basin.init(L)
    L.wall_g=sector_mass_g.copy()
    L.bottom=pad()
    L.free=np.zeros(64,'i1') # 0 attached 1 falling 2 captured 3 escaped
    L.speed=np.zeros((64,3));L.slip=np.zeros(64)
    L.pool=L.solute=L.poured=L.lost=L.volume=L.cone=L.taplost=L.leak=L.escaped=0.
    L.outsum=L.fedin=L.spill=L.bypass=0.
    L.inflight=[];L.spots=None;L.overflow=0.
    L.tap_receiver=None;L.tap_impulse=0.;L.tap_point=TIP
    L.cap_ml={name:np.zeros_like(target) for name,(_,target,_) in drops.items()}
    L.bound_ml={name:0. for name in drops}
    L.liquid_centres={}
    L.T["Overflow"]=22.
    L.gap=np.linalg.norm(L.pos['Disk']-L.pos['Funnel']-L.rot['Funnel'][:,2]*SEAT)
    L.dose=0;L.tip=None;L.travel=np.zeros(3)
def pre(L):
    d=L.pos['Disk'];b=L.pos['Brush']
    x,y,z=b-d
    L.brush=L.press=0.
    if abs(x)<.071 and abs(y)<.060 and .022<z<.04:
        p=d+np.array([x*.54,np.clip(y,-.034,.034),.0032])
        L.press=min(.005,max(0.,.0362-z))
        overlap=min(1.,max(0.,(.058-abs(y))/.027))
        L.brush=137*overlap*L.press
        slip=L.vel['Brush']-L.vel['Disk']
        F=np.array([-.33*math.tanh(slip[0]*18),-.33*math.tanh(slip[1]*18),1.])*L.brush
        if L.brush:
            L.force('Brush',F,p,'bristles')
            L.force('Disk',-F,p,'bristles')
    for k,ml in [('Jug',L.water),('Funnel',L.cone)]:
        if ml>0:
            L.force(k,(0.,0.,-.00981*ml),L.liquid_centres[k],'fluid')
    if L.tap_receiver is not None and L.tap_impulse:
        L.force(L.tap_receiver,(0.,0.,-L.tap_impulse/H),L.tap_point,'impingement')
    if L.spill>0:
        L.force('Jug',-.001*L.spill*L.pour_relative_velocity,L.pour_point,'outflow')
def spread(xy,indices):
    # Damped equal-mass contact projection in a thin layer of sticky pulp.
    # Constrain a pair's wet boundary before any further shear integration.
    if len(indices)<2:return
    x=np.ascontiguousarray(xy[indices,:2],dtype='d')
    if _project is None:
        project_numpy(x)
    elif _project(x,len(x))<0:
        raise ValueError('Unsupported fragment layer')
    xy[indices,:2]=x
def project_numpy(x):
    a,b=pair_ids[len(x)]
    for _ in range(50):
        dx=x[a,0]-x[b,0];dy=x[a,1]-x[b,1]
        d2=dx*dx+dy*dy
        hit=d2<.00339**2
        if not hit.any():break
        i=a[hit];j=b[hit]
        k=(.00340/np.sqrt(np.maximum(1e-20,d2[hit]))-1)*.46
        for axis,delta in enumerate([dx,dy]):
            q=delta[hit]*k
            x[:,axis]+=np.bincount(i,q,len(x))-np.bincount(j,q,len(x))
pair_ids=[np.triu_indices(n,1) for n in range(65)]
def airborne(L):
    # Wet impacts between falling fragments, with low normal restitution.
    ids=np.flatnonzero(L.free==1)
    if len(ids)<2:return
    a,b=pair_ids[len(ids)]
    p=L.xyz[ids];v=L.speed[ids]
    for _ in range(12):
        sep=p[a]-p[b]
        d2=np.einsum('ij,ij->i',sep,sep)
        hit=d2<.00339**2
        if not hit.any():break
        i=a[hit];j=b[hit];r=np.sqrt(d2[hit])[:,None]
        normal=sep[hit]/np.maximum(1e-9,r)
        delta=(.0034-r)*.5*normal
        np.add.at(p,i,delta);np.add.at(p,j,-delta)
        closing=np.minimum(0.,np.sum((v[i]-v[j])*normal,axis=1))
        impulse=-.54*closing[:,None]*normal
        np.add.at(v,i,impulse);np.add.at(v,j,-impulse)
    L.xyz[ids]=p;L.speed[ids]=v
def pulp(L):
    d=L.pos['Disk'];b=L.pos['Brush']
    if L.brush>.04:
        rel=L.rot['Disk'].T@(b-d)
        inside=(abs(L.seeds[:,0]-rel[0])<.028)&(abs(L.seeds[:,1]-rel[1])<.016)&(L.free==0)
        motion=(L.vel['Brush']-L.vel['Disk'])[:2]*H
        L.slip[inside]+=L.brush*.33*np.linalg.norm(motion)/64
        moving=inside&(L.slip>2.2e-6)
        L.seeds[moving,:2]+=motion*.97
        if moving.any():
            spread(L.seeds,np.flatnonzero(L.free==0))
            radial=np.linalg.norm(L.seeds[:,:2],axis=1)
            L.seeds[:,2]=.003157+L.bottom+.000243*np.clip((radial-.037)/.002,0,1)
        detached=(L.free==0)&(np.sum(L.seeds[:,:2]**2,axis=1)>.0457**2)
        L.free[detached]=1
        L.speed[detached,:2]=L.vel['Brush'][:2]*.67+L.seeds[detached,:2]*.85
        L.xyz[detached]=L.seeds[detached]@L.rot['Disk'].T+d
    attached=L.free==0
    L.xyz[attached]=L.seeds[attached]@L.rot['Disk'].T+d
    falling=L.free==1
    if falling.any():
        L.speed[falling,2]-=9.81*H
        L.xyz[falling]+=L.speed[falling]*H
        airborne(L)
        bottom=FLOOR+.006+L.bottom
        caught=falling&(L.xyz[:,2]<=bottom)&(np.sum((L.xyz[:,:2]-POT)**2,axis=1)<.08**2)
        L.xyz[caught,2]=bottom[caught];L.free[caught]=2
        if caught.any():
            spread(L.xyz,np.flatnonzero(L.free==2))
            L.speed[caught]=0
        lost=falling&(L.xyz[:,2]<FLOOR)
        L.xyz[lost,2]=FLOOR+.002;L.free[lost]=3
        L.waste=(L.free==2).sum()*(.66/64);L.escaped=(L.free==3).sum()*(.66/64)
def thermal(L,name,cp,fluid,Tin,UA):
    # Lumped body in contact with well mixed liquid, equal and opposite sensible heat.
    J=(Tin-L.T[name])*min(UA*H,fluid*4.18*.44)
    L.T[name]+=J/cp
    return Tin-J/max(.00001,fluid*4.18)
# Integrate the open stem, taper, shoulder and lip in their local Z frame.
# The removable ring reduces the top cross-section while fitted.
bore_z=np.linspace(0,.0705,283)
def fill_profile(fitted):
    r=np.interp(bore_z,[0,.025,.029,.057,.061,.064,.06425,.0705],
                [.008,.008,.009,.038,.039,.04,.0387 if fitted else .0448,.0387 if fitted else .045])
    area=math.pi*r*r
    v=np.r_[0,np.cumsum(.5*(area[1:]+area[:-1])*np.diff(bore_z))]*1e6
    return r,v
profiles=[fill_profile(False),fill_profile(True)]
bore_moments=[np.r_[0,np.cumsum(np.diff(v)*(bore_z[1:]+bore_z[:-1])*.5)] for _,v in profiles]
def level(volume_ml,fitted,retained=.24):
    r,v=profiles[int(fitted)]
    z=float(np.interp(max(volume_ml-retained,0),v,bore_z))
    return z,float(np.interp(z,bore_z,r))-.00011

# Inner mould surface and rounded lip of the 96-sided measuring jug.
jug_height=np.unique(np.r_[np.linspace(.006,.088,129),.008,.011,.0865,.0876])
def jug_radius(z):
    return np.interp(z,[.006,.008,.011,.0865,.0876,.088],[.041,.044,.045,.045,.0453,.0465])
jug_r=jug_radius(jug_height)
jug_dz=np.diff(jug_height)
jug_mid=(jug_height[:-1]+jug_height[1:])*.5
facet_area=48*math.sin(math.pi/48)
jug_slice_r=np.sqrt(facet_area/(3*math.pi)*(jug_r[:-1]**2+jug_r[:-1]*jug_r[1:]+jug_r[1:]**2))
jug_volume=np.r_[0,np.cumsum(math.pi*jug_slice_r**2*jug_dz)*1.e6]
jug_moments=np.r_[0,np.cumsum(np.diff(jug_volume)*jug_mid)]
barrel_base_ml=float(np.interp(.011,jug_height,jug_volume))
barrel_ml_per_m=facet_area*.045**2*1.e6
mouth_x,mouth_weight=np.polynomial.legendre.leggauss(40)
mouth_weight*=np.sqrt(1-mouth_x**2)
mouth_weight*=facet_area*jug_r[-1]**2/mouth_weight.sum()
mouth_x*=jug_r[-1]
def jug_below(plane,c,s):
    if s<1.e-6:
        ml=np.interp(plane/c,jug_height,jug_volume)
        return ml if c>0 else jug_volume[-1]-ml
    u=np.clip((plane-c*jug_mid)/(s*jug_slice_r),-1.,1.)
    return float((jug_slice_r**2*(np.arcsin(u)+math.pi/2+u*np.sqrt(1-u*u)))@jug_dz*1.e6)
def jug_plane(ml,c,s):
    if s<1.e-6:
        return c*np.interp(ml if c>0 else jug_volume[-1]-ml,jug_volume,jug_height)
    # In the straight-sided bore the average height of a tilted plane
    # through a symmetric extrusion is its height on the axis. This holds
    # for the actual 96-sided section as well as for a cylinder.
    if abs(c)>1.e-6:
        upright_ml=ml if c>0 else jug_volume[-1]-ml
        centre=.011+(upright_ml-barrel_base_ml)/barrel_ml_per_m
        excursion=.045*s/abs(c)
        if .011<=centre-excursion and centre+excursion<=.0865:
            return c*centre
    lo=min(.006*c,.088*c)-jug_r[-1]*s
    hi=max(.006*c,.088*c)+jug_r[-1]*s
    for _ in range(18):
        mid=(hi+lo)*.5
        if jug_below(mid,c,s)<ml:lo=mid
        else:hi=mid
    return (lo+hi)*.5
def jug_discharge(L,axis,c):
    s=float(np.linalg.norm(L.rot['Jug'][2,:2]))
    free=max(0.,L.water-L.bound_ml['Jug'])
    held=jug_below(.088*c-jug_r[-1]*s,c,s) if c>0 else 0.
    if free<=held+1.e-8:return 0.
    plane=jug_plane(free,c,s)
    speed=np.sqrt(19.62*np.maximum(0.,plane-.088*c-s*mouth_x))
    flux=.62e6*mouth_weight*speed
    rate=flux.sum()
    if rate<=0:return 0.
    offset=.044*axis
    if s>1.e-6:
        radial=L.rot['Jug'][:,:2]@(L.rot['Jug'][2,:2]/s)
        offset=offset+radial*(flux@mouth_x/rate)
    L.pour_point=L.pos['Jug']+offset
    direction=axis.copy()
    # Flow over an upward-facing low lip leaves tangentially. Once the
    # mouth points down, it discharges along the opening normal.
    direction[2]=min(0.,direction[2])
    direction/=max(np.linalg.norm(direction),1.e-9)
    L.pour_relative_velocity=direction*(flux@speed/rate)
    L.pour_velocity=L.vel['Jug']+np.cross(L.omega['Jug'],offset)+L.pour_relative_velocity
    return min((free-held)/H,rate)
def bind_drops(L,name,ml,admitted,surface_z):
    from .wet import drops
    _,capacity,centres=drops[name]
    available=ml-L.bound_ml[name]
    remaining=capacity-L.cap_ml[name]
    if available<=1.e-12 or np.max(remaining)<1.e-12:return
    offset=.044 if name=='Jug' else .05
    xyz=(centres-[0.,0.,offset])@L.rot[name].T+L.pos[name]
    exposure=(xyz[:,2]<=surface_z)*(8.*H)
    if admitted>0:
        speed=L.tap_impulse/(.001*admitted)
        spread=.006+min(.06,.15*speed*speed/19.62)
        distance=np.sum((xyz-L.tap_point)**2,axis=1)
        exposure+=admitted*np.exp(-distance/(2*spread**2))/.65
    uptake=remaining*(-np.expm1(-exposure))
    L.cap_ml[name]+=uptake*min(1.,available/max(1.e-20,uptake.sum()))
    L.bound_ml[name]=float(L.cap_ml[name].sum())
def liquid_centres(L,fitted):
    from .wet import drops
    centres={}
    for name,total,origin in [('Jug',L.water,.044),('Funnel',L.cone,.05)]:
        if total<=0:continue
        free=max(0.,total-L.bound_ml[name])
        moment=L.cap_ml[name]@drops[name][2]
        if free>1.e-9 and name=='Funnel':
            moment[2]+=np.interp(free,profiles[int(fitted)][1],bore_moments[int(fitted)])
        elif free>1.e-9:
            up=L.rot[name][2];s=float(np.linalg.norm(up[:2]));c=up[2]
            if s<.001:
                if c>0:moment[2]+=np.interp(free,jug_volume,jug_moments)
                else:moment[2]+=jug_moments[-1]-np.interp(jug_volume[-1]-free,jug_volume,jug_moments)
            else:
                plane=jug_plane(free,c,s)
                u=np.clip((plane-c*jug_mid)/(s*jug_slice_r),-1.,1.)
                chord=np.sqrt(1-u*u)
                slices=jug_slice_r**2*(np.arcsin(u)+math.pi/2+u*chord)*jug_dz
                # First moment of the circular segment below gravity's plane.
                lateral=(-2./3.)*np.sum((jug_slice_r*chord)**3*jug_dz)
                integrated=slices.sum()
                if integrated>0:
                    moment[:2]+=free*(lateral/integrated)*(up[:2]/s)
                    moment[2]+=free*(slices@jug_mid/integrated)
        local=moment/total-[0.,0.,origin]
        centres[name]=L.pos[name]+L.rot[name]@local
    return centres
def advance(L):
    pulp(L)
    L.q=95*min(1.,max(0.,(L.angle-.025)/(math.radians(70)-.025)))
    L.volume+=L.q*H
    if L.q>0:L.inflight.append([Z,.005+L.q*.014,L.q*H])
    j=L.pos['Jug'];f=L.pos['Funnel'];axis=L.rot['Jug'][:,2];c=axis[2]
    top=j+.044*axis
    hitJ=c>.83 and (top[0]-X)**2+(top[1]-Y)**2<.041**2
    hitF=(f[0]-X)**2+(f[1]-Y)**2<.04**2
    fitted=L.gap<.002
    height,_=level(L.cone,fitted,L.bound_ml['Funnel'])
    # Follow water below the insert down to the receiving surface.
    receiving=max(.001,height)
    dest=j[2]-.044+np.interp(max(0.,L.water-L.bound_ml['Jug']),jug_volume,jug_height) if hitJ else f[2]-.05+receiving if hitF else FLOOR
    L.tap_receiver='Jug' if hitJ else 'Funnel' if hitF else None
    # A fitted woven inlet intercepts the jet above the stem reservoir.
    # When the reservoir floods above it, the first contact is the free surface.
    if hitF and not hitJ and fitted:
        normal=L.rot['Disk'][:,2]
        if normal[2]>.1:
            wire_top=L.pos['Disk']+normal*.003157
            screen_z=wire_top[2]-(normal[0]*(X-wire_top[0])+normal[1]*(Y-wire_top[1]))/normal[2]
            if screen_z>=dest:dest=screen_z;L.tap_receiver='Disk'
    L.tap_point=(X,Y,dest);L.tap_impulse=0.
    low=Z;flux=0.;keep=[];tap_hits=[]
    for row in L.inflight:
        start_z,speed,ml=row
        row[1]=speed+9.81*H
        row[0]=start_z-(speed+4.905*H)*H
        low=min(low,row[0])
        if row[0]<=dest:
            drop=max(0.,start_z-dest)
            arrival=math.sqrt(speed*speed+19.62*drop)
            dt=2*drop/(arrival+speed)
            flux+=ml;L.tap_impulse+=.001*ml*arrival
            tap_hits.append((dt,L.tap_point,ml,arrival))
        else:keep.append(row)
    L.inflight=keep
    L.streams[0]=None
    if keep:
        high,velocity,ml=keep[-1]
        L.streams[0]=((X,Y,Z if L.q else high),(X,Y,max(low,dest)),math.sqrt(ml*1e-6/(H*math.pi*velocity)))
    L.dose=flux/H if hitJ else 0.
    L.inlet=flux/H if hitF else 0.
    if not (hitJ or hitF):L.taplost+=flux
    L.rinse+=L.dose*H
    if L.dose:
        v=L.dose*H
        L.T['Pour']=(L.water*L.T['Pour']+v*15)/(L.water+v)
        L.water+=v
        # Each circumferential sector exchanges solids with the water that
        # actually reaches it. Pool depth wets the wall from the floor up.
        # Impact fans farther along the near side for an off-axis jet.
        from .wet import sector_frame,sector_height
        axis_up=L.rot['Jug'][2]
        local=(np.array([X,Y,dest])-j)@L.rot['Jug']
        distance=np.linalg.norm(.0448*sector_frame-local[:2],axis=1)
        depth=L.water*1.e-6/(math.pi*.0448**2)
        head=np.maximum(0,depth-.0448*(sector_frame@axis_up[:2])/max(.83,c))
        immersed=np.minimum(1,head/np.maximum(.0002,sector_height))
        splash=np.exp(-distance/.037)
        rate=.31+.84*immersed+.46*splash
        removed=L.wall_g*(-np.expm1(-v*rate/39.))
        L.wall_g-=removed
        L.solute+=float(removed.sum());L.soil=float(L.wall_g.sum())
    L.spill=0;L.streams[2]=None
    if L.water>0:
        L.T['Pour']=thermal(L,'Jug',104.,L.water,L.T['Pour'],6.)
        if L.dose>0 or L.bound_ml['Jug']<.37-1.e-9:
            up=L.rot['Jug'][2];sn=float(np.linalg.norm(up[:2]))
            surface=j[2]-.044*c+jug_plane(max(0.,L.water-L.bound_ml['Jug']),c,sn)
            bind_drops(L,'Jug',L.water,L.dose*H,surface)
        L.spill=jug_discharge(L,axis,c)
        if L.spill:
            v=L.spill*H
            s=L.solute*v/L.water;L.solute-=s;L.poured+=s
            L.water-=v;L.lost+=v
    L.fedin+=L.inlet*H
    L.cone+=L.inlet*H
    # Upstream overflow of a flooded 44.8 mm mouth.
    premix=L.cone
    L.overflow=max(0.,premix-(profiles[int(fitted)][1][-1]+L.bound_ml['Funnel']))/H
    L.cone-=L.overflow*H
    L.leak+=L.overflow*H
    # Hydraulic resistance of the wetted cake over the central intake.
    obstruction=np.count_nonzero((L.free==0)&(np.sum(L.seeds[:,:2]**2,axis=1)<.0225**2)) if L.gap<.002 else 0
    openarea=math.exp(-.059*obstruction)
    if L.cone>0:
        height,_=level(L.cone,fitted,L.bound_ml['Funnel'])
        bind_drops(L,'Funnel',L.cone,L.inlet*H,f[2]-.05+height)
    head,_=level(L.cone,fitted,L.bound_ml['Funnel'])
    L.outlet=min(max(0.,L.cone-L.bound_ml['Funnel'])/H,1e6*.72*math.pi*.008**2*openarea*math.sqrt(19.62*head))
    L.streams[1]=None
    if L.cone>0:
        L.T['Outlet']=(L.T['Outlet']*(premix-L.inlet*H)+15*L.inlet*H)/premix
        L.T['Overflow']=L.T['Outlet']
        if obstruction and L.inlet>0:
            L.T['Outlet']=thermal(L,'Pulp',.66*3.3,L.cone,L.T['Outlet'],1.5)
        if L.gap<.002:L.T['Outlet']=thermal(L,'Disk',18.,L.cone,L.T['Outlet'],4.7)
        L.T['Outlet']=thermal(L,'Funnel',162.,L.cone,L.T['Outlet'],7.2)
        L.cone-=L.outlet*H;L.outsum+=L.outlet*H
        if L.gap>.002:L.bypass+=L.outlet*H
        if L.outlet>1:
            src=f-.05*L.rot['Funnel'][:,2]
            L.streams[1]=(src,(src[0],src[1],FLOOR),min(.0078,math.sqrt(L.outlet*1e-6/math.pi)))
    for i,seg in enumerate(L.streams):
        if seg:
            org,end,rad=seg
            rate=(L.q,L.outlet,L.spill)[i]
            L.travel[i]+=H*rate*1.e-6/(math.pi*rad*rad*max(.02,np.linalg.norm(np.subtract(org,end))))
    basin.advance(L,flux if not (hitJ or hitF) else 0.)
    for k in (*PATHS,'Pulp'):L.T[k]+=(22-L.T[k])*H*.002
    for name in ('Discharge','Pour','Outlet'):L.T[name+'Mist']=L.T[name]
    L.liquid_centres=liquid_centres(L,fitted)
    return dict(water=L.water,cone=L.cone,ml_in=L.volume,jet_ml=sum(r[2] for r in keep),runoff=L.lost,sink=L.taplost,
                cake_fragments=obstruction,free_surface_m=level(L.cone,fitted,L.bound_ml['Funnel'])[0],head_m=head,impact_ml_s=flux/H,impact_z_m=dest,tap_hits=tap_hits,tap_receiver=L.tap_receiver,tap_impulse_Ns=L.tap_impulse,overflow=L.overflow,overflow_ml=L.leak,inlet=L.inlet,dose=L.dose,outlet=L.outlet,past_stem=L.outsum,bypass=L.bypass,adherent=L.soil,dissolved=L.solute,poured_g=L.poured,
                retained_ml=L.bound_ml.copy(),liquid_centres_m=L.liquid_centres,pour_boundary=(L.pour_point,L.pour_velocity,L.pour_relative_velocity) if L.spill else None,
                basin_impacts=L.basin_hits,basin_to_water_J=L.basin_water_J,basin_from_backing_J=L.basin_back_J,wall_sector_g=L.wall_g.copy(),particle_status=L.free.copy(),particle_xyz=L.xyz.copy(),shear_J=L.slip.copy(),press_m=L.press,angle_rad=L.angle,temperature_C=L.T.copy())
