"""Conservative physical exchange. Positions in m, transfers in kg."""
import math
import numpy as np
from pxr import UsdPhysics as P,UsdGeom as G
from _rk_selected_01C3 import Stream,IDS
from _rk_selected_01C3.physics import DT
from .rig import R

WASH=np.array([-.345,.559,.918])
MID=2
G0=9.81
FILL={'water':1000.,'olive_oil':910.,'sake':986.,'salted_butter':930.,
      'black_pepper':480.,'cake_flour':540.,'parsley':785.}

def occupancy(s,key,r,h):
    p,R=s.at(key)
    q=(s.xyz[:,MID]-p)@R
    return (np.sum(q[:,:2]**2,axis=1)<r*r)&(q[:,2]>-.002)&(q[:,2]<h)

def cut(t,c):
    """Failed bonds consume measured edge work once, at the struck seam.
    The germ has to be picked after the clove actually splits.
    """
    k=t.k
    if c.a not in ('knife','pick'):return
    p,r=t.at(c.b)
    local=t.chips[c.b][0]+(np.asarray(c.xyz_m)-p)@r
    seam=('lobe_0_6','lobe_1_6')
    if c.a=='pick' and seam not in t.broken:return
    choices=[]
    for pair,(_,tool,limit,xyz,_) in t.edges.items():
        if pair in t.broken or tool!=c.a:continue
        if pair==seam:
            if c.b=='germ' or c.b.startswith('lobe_'):
                # Along-axis cleave. Work anywhere near the medial plane
                # contributes, without counting the same energy at a cross-cut.
                choices.append((abs(local[1]),pair))
        elif c.b in pair:
            choices.append((abs(local[0]-xyz[0]) if c.a=='knife' else np.linalg.norm(local-xyz)*.1,pair))
    if not choices:return
    dist,pair=min(choices)
    if dist>.0025:return
    joint,tool,limit,xyz,spent=t.edges[pair]
    work=min(c.tangential_N,.27*c.normal_N)*abs(c.slip_m_s)*DT
    if tool=='knife':
        work+=.5*c.normal_N*DT*max(c.approach_m_s,0.)
        k.garlic_cut_J+=work
    else:k.germ_pull_J+=work
    t.edges[pair][4]=spent+work
    if spent+work<limit:return
    joint.Set(False)
    t.broken.add(pair)
    if pair==seam:
        for left,right,_ in t.seam:left.SetTargets([R+'germ'])
    if tool=='pick':
        for left,right,_ in t.seam:
            left.SetTargets([]);right.SetTargets([])
    t.receipts.append((k.tick+1,'fracture',pair,spent+work,limit))

def close_clove(t,forces):
    seam=('lobe_0_6','lobe_1_6')
    free={n for n in t.chips if n!='germ' and seam in t.broken and
          all(pair in t.broken for pair in t.edges if n in pair and 'germ' not in pair)}
    t.mince_kg=sum(t.chips[n][1] for n in free)
    k=t.k
    if not t.germ_removed and ('lobe_0_6','germ') in t.broken:
        distances=[np.linalg.norm(t.at('germ')[0]-t.at(name)[0]) for name in t.chips if name!='germ']
        if min(distances)>.017:
            kg=k.ledger.move('garlic','stock','spent_germ',t.clove.germ_mass)
            if abs(kg-t.clove.germ_mass)>1e-9:raise ValueError('unaccounted garlic germ')
            t.germ_removed=True
    # A discrete chip joins the selected bed only upon physical floor contact.
    for n in sorted(free-t.garlic_landed):
        p,_=t.at(n)
        if forces['skillet',n]<=0 or p[2]>.996 or np.linalg.norm(p[:2]-t.pan[:2])>.115:continue
        kg=t.chips[n][1]
        t.serial+=1
        stream=Stream('garlic','stock','skillet',kg/DT,float(np.linalg.norm(t.velocity(n))),tuple(p))
        t.streams.append(stream)
        k.solids.land(t.serial,'garlic',p,kg,k.tick+1)
        t.garlic_landed.add(n)
        # Replace the entire solid, once, by the same finite volume in SolidBed.
        path=R+n
        prim=t.stage.GetPrimAtPath(path)
        P.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        P.CollisionAPI(t.stage.GetPrimAtPath(path+'/clove')).CreateCollisionEnabledAttr(False)
        G.Imageable(prim).CreateVisibilityAttr('invisible')
        t.skipped.add(path)

def spawn(t,lot,src,kg,p,v):
    t.serial+=1
    key='flight_'+str(t.serial)
    m=t.k.ledger.move(lot,src,key,kg)
    if m:t.in_air.append((key,lot,m,np.asarray(p),np.asarray(v),t.serial))

def emit(t,key,lot,src,rad,h,dt):
    p,r=t.at(key)
    up=r[2,2]
    mobile=lot in ('water','sake','olive_oil')
    start=.60 if mobile else (-.12 if lot=='salted_butter' else .13)
    if up>=start:return
    balance=t.k.ledger.balance[src,lot]
    if balance<1e-14:return
    down=-r[2,:2]
    down/=max(1e-8,np.linalg.norm(down))
    x=p+r@np.array([*list(rad*down),h])
    speed=math.sqrt(2*G0*max(.0001,float(p[2]+.01-x[2])))
    # Tilt about a horizontal axis, finite hydraulic head and rim size.
    rate=FILL.get(lot,810.)*speed*.1*rad**2*min(1.,(start-up)*1.5)
    kg=min(balance,rate*dt)
    if lot=='salted_butter':kg=balance
    launch=t.point_velocity(key,x)+speed*(r[:,:2]@down)
    spawn(t,lot,src,kg,x,launch)

def impact(t,lot,a,p):
    """Earliest crossing of a measured material station or open vessel floor."""
    hits=[]
    def plane(q,up,name,inside):
        da=(a-q)@up
        db=(p-q)@up
        if da>=0 and db<0:
            f=float(da/(da-db))
            y=a+f*(p-a)
            if inside(y-q):hits.append((f,name,y,2,1))
    z=np.array([0.,0.,1.])
    if max(a[2],p[2])>=.85:
        # Conservative broad phase first, then half-space clipping against
        # the corresponding authored convex hull, in the measured station frame.
        lo=np.minimum(a,p)-.022;hi=np.maximum(a,p)+.022
        for i,j in np.argwhere(((t.xyz>=lo)&(t.xyz<=hi)).all(2)):
            normals,w=t.planes[i,j]
            pa=(a-t.xyz[i,j])@t.rot[i,j]
            pb=(p-t.xyz[i,j])@t.rot[i,j]
            d0=normals@pa+w;d1=normals@pb+w
            if (np.minimum(d0,d1)>0).any():continue
            den=d0-d1
            incoming=den>1e-13;out=den< -1e-13
            start=max(0.,np.max(d0[incoming]/den[incoming],initial=0.))
            end=min(1.,np.min(d0[out]/den[out],initial=1.))
            if start<=end:
                hits.append((start,IDS[i],a+(p-a)*start,int(j),int((pa+(pb-pa)*start)[2]>0)))
        plane(WASH,z,'wash_bowl',lambda v:v@v<.154**2)
        plane(t.pan,z,'skillet',lambda v:v@v<.115**2)
        plane(np.array([-.52,.176,.929]),z,'light_board',lambda v:abs(v[0])<=.216 and abs(v[1])<=.138)
        plane(np.array([-.965,.18,.913]),z,'plate',lambda v:(v[0]/.158)**2+(v[1]/.116)**2<1)
        plane(np.array([.007,.18,.942]),z,'board',lambda v:abs(v[0])<.27 and abs(v[1])<.155)
        for key,radius in (('mix_bowl',.117),('sieve',.10)):
            c,r=t.at(key)
            if r[2,2]>.45:plane(c+r[:,2]*.0018,r[:,2],key,lambda v:v@v<radius**2)
        if lot=='water':
            for key,(_,radius,h,_) in t.cups.items():
                c,r=t.at(key)
                if r[2,2]>.65:
                    plane(c+r[:,2]*h,r[:,2],key,lambda v:v@v<(radius-.002)**2)
    plane(np.array([0.,0.,.91]),z,'spill',lambda v:not (.29<v[0]<1.15 and .03<v[1]<.68))
    plane(np.array([0.,0.,.72]),z,'drain',lambda v:True)
    return min(hits,key=lambda q:q[0]) if hits else None

def motion(t,dt):
    if t.angle('tap')>2.:
        p,r=t.at('faucet')
        outlet=p+r@np.array([.09890,-.17842,.231])
        # 6 litres/minute at full opening from the selected 2 kg rinse allocation.
        spawn(t,'water','stock',dt*.1*t.angle('tap')/57.,outlet,np.array([0.,0.,-.6]))
    for key,(lot,rad,h,tare) in t.cups.items():
        emit(t,key,lot,'stock',rad,h,dt)
        emit(t,key,'water',key,rad,h,dt)
    for lot in ('sake','water','marinade_salt','black_pepper'):
        emit(t,'mix_bowl',lot,'mix_bowl',.119,.0938,dt)
    mobile=[]
    for src,lot,kg,a,velo,ident in t.in_air:
        delta=np.array([0.,0.,-G0*dt])
        p=a+dt*(velo+.5*delta)
        hit=impact(t,lot,a,p)
        if hit is None:
            mobile.append((src,lot,kg,p,velo+delta,ident))
            continue
        fraction,dst,x,j,f=hit
        speed=float(np.linalg.norm(velo+fraction*delta))
        if dst=='sieve' and lot in ('water','sake'):dst='drain'
        if dst.startswith('cup_') and t.k.ledger.balance[dst,'water']>=.051:dst='spill'
        if dst in IDS and lot not in ('water','parsley','cake_flour'):
            # Liquid or powder on raw muscle is not a substitute for rubbing.
            # Drain only to a vessel actually under and containing the shrimp.
            i=IDS.index(dst)
            if lot in ('sake','marinade_salt','black_pepper') and t.in_mix()[i]:dst='mix_bowl'
            elif lot.startswith('wash_') and np.linalg.norm(t.xyz[i,MID]-WASH)<.154:dst='wash_bowl'
            elif lot in ('olive_oil','salted_butter') and np.linalg.norm(t.xyz[i,MID]-t.pan)<.115:dst='skillet'
            else:dst='spill'
        if dst=='skillet' and lot=='parsley':
            t.k.solids.land(ident,lot,x,kg,t.k.tick+1)
        temp=6. if lot=='salted_butter' else 21.
        t.streams.append(Stream(lot,src,dst,kg/DT,speed,tuple(x),temp,j,f))
    t.in_air=mobile

def exchange(t,contacts,forces):
    k=t.k
    close_clove(t,forces)
    wash=(np.linalg.norm(t.xyz[:,MID,:2]-WASH[:2],axis=1)<.154)&(t.xyz[:,MID,2]<1.042)
    mix=t.in_mix()
    # integrated.Service.wet_exchange with a mobile mix bowl. Occluded
    # portions receive no direct dose without a positive sliding contact.
    for c in contacts:
        if c.b not in IDS or c.slip_m_s<.0006:continue
        i=IDS.index(c.b)
        if wash[i]:
            zone_key='wash_bowl';lots=('wash_salt','wash_potato_starch')
        elif mix[i]:
            zone_key='mix_bowl';lots=('sake','marinade_salt','black_pepper')
        else:continue
        if c.a!=zone_key and c.a not in IDS:continue
        shear=min(c.tangential_N,.4*c.normal_N)*c.slip_m_s*DT
        if shear<=1.e-11:continue
        for lot in lots:
            if c.a==zone_key:
                room=max(0.,k.ledger.initial[lot]*.095-k.ledger.balance[c.b,lot])
                kg=k.ledger.move(lot,zone_key,c.b,room*(-np.expm1(-shear*1400.)))
                dst=c.b
            else:
                a,b=c.a,c.b
                if k.ledger.balance[a,lot]<k.ledger.balance[b,lot]:a,b=b,a
                delta=k.ledger.balance[a,lot]-k.ledger.balance[b,lot]
                kg=k.ledger.move(lot,a,b,.5*delta*(-np.expm1(-shear*6700.)))
                dst=b
                if lot=='wash_potato_starch' and kg:
                    other=IDS.index(a)
                    k.starch[other]*=max(0.,1-kg/max(kg,k.starch[other].sum()))
            if kg>0:
                index=IDS.index(dst)
                if lot=='sake':k.mixing_work_J[index]+=shear
                if lot=='wash_potato_starch':k.starch[index,c.station,c.face]+=kg
    p,r=t.at('sieve')
    local=(t.xyz[:,MID]-p)@r
    for i in np.nonzero((np.sum(local[:,:2]**2,axis=1)<.092**2)&(local[:,2]>0)&(local[:,2]<.20))[0]:
        m=k.ledger.balance[IDS[i],'sake']
        if m>0 and r[2,2]>.5:k.ledger.move('sake',IDS[i],'drain',m*(-np.expm1(-DT*4.)))
    oil=k.ledger.balance['skillet','olive_oil']+k.butter_melt*k.ledger.balance['skillet','salted_butter']
    k.film_h.fill(0.)
    if oil>1e-8:
        bottom=np.einsum('ijkl,ijl->ijk',t.touch,t.rot[:,:,2,:]).min(-1)+t.xyz[:,:,2]
        dz=np.maximum(0.,bottom-t.pan[2])
        radius=max(.005,k.film_radius)
        layer=oil/(910.*np.pi*radius**2)
        origin=t.pan[:2] if radius>=.1125 else t.pan[:2]+(k.film_origin-t.pan[:2])*(1.-radius/.1125)
        valid=(np.linalg.norm(t.xyz[:,:,:2]-origin,axis=2)<radius)&(dz<layer+.00018)
        conductance=np.minimum(1220.,.172/(.000115+dz))
        side=(t.rot[:,:,2,2]<0).astype(int)
        ii,jj=np.nonzero(valid)
        k.film_h[ii,jj,side[ii,jj]]=conductance[ii,jj]
    if k.pan_C>=90:
        for c in contacts:
            if c.a=='skillet' and c.b in IDS:
                i=IDS.index(c.b);j=c.station
                local=(np.asarray(c.xyz_m)-t.xyz[i,j])@t.rot[i,j]
                local[2]=1.
                k.imprint[i,j,c.face]+=local*c.normal_N*DT

def after(t):
    k=t.k
    # Refresh only scalar mass. No pose, velocity or command is written.
    scale=np.array([k.ledger.resident(uid)+k.marinated_kg[i] for i,uid in enumerate(IDS)])/k.mass
    for i in np.flatnonzero(np.abs(scale-t.scale)>1.e-6):
        for j in range(6):
            t.asset_masses[IDS[i]+'_'+str(j)].Set(float(t.bare[i,j]*scale[i]))
        t.scale[i]=scale[i]
    for key,(lot,rad,h,tare) in t.cups.items():
        m=tare+k.ledger.balance['stock',lot]+k.ledger.balance[key,'water']
        if abs(t.vessel[key]-m)>1e-8:
            t.asset_masses[key].Set(m)
            t.vessel[key]=m
    for key,bare in t.rest_mass.items():
        m=bare+k.ledger.resident(key)
        if abs(t.asset_masses[key].Get()-m)>1e-7:t.asset_masses[key].Set(m)
