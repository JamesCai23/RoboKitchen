"""Formed sink bottom, native strainer bars, gravity-driven run-off and a drain throat."""
import math
import numpy as np
from pxr import Gf,UsdGeom as U,UsdPhysics as P,UsdShade as Sh,Vt
from .spec import BASIN,BED_SLOPE,BED_Z,DRAIN,DRAIN_R,FLANGE_R,H,ROOM,pi

COLLAR_SLOPE=.085
THROAT_Z=.678

def bed(r):
    return BED_Z+np.where(r>=FLANGE_R,BED_SLOPE,COLLAR_SLOPE)*(r-FLANGE_R)

def steel_lens(ml):
    # Shallow sessile lens on wetted steel. The apparent contact angle sets
    # the small-drop shape, and gravity limits the depth of larger puddles.
    volume=np.asarray(ml)*1.e-6
    angle=math.radians(48.)
    capillary=math.sqrt(.072/(997.*9.81))
    depth=np.minimum(np.cbrt(volume*math.tan(angle)**2/(2*pi)),2*capillary*math.sin(angle/2))
    return np.sqrt(2*volume/(pi*np.maximum(depth,1.e-15))),depth

def install(stage):
    from .scene import bind
    steel=Sh.MaterialBindingAPI(stage.GetPrimAtPath('/World/wash/p630')).ComputeBoundMaterial()[0]
    collar=Sh.MaterialBindingAPI(stage.GetPrimAtPath('/World/wash/p645')).ComputeBoundMaterial()[0]
    inside=Sh.MaterialBindingAPI(stage.GetPrimAtPath('/World/wash/p647')).ComputeBoundMaterial()[0]
    for name in ('p630','p645','p646','p647'):
        stage.GetPrimAtPath('/World/wash/'+name).SetActive(False)
    # Existing vertical sink walls sit on this rectangular perimeter.
    xmin,xmax,ymin,ymax=-.604,-.107,.165,.850
    corner=np.array([[x,y] for x in (xmin,xmax) for y in (ymin,ymax)])-DRAIN
    angle=np.unique(np.r_[np.arange(96)*2*pi/96,np.mod(np.arctan2(corner[:,1],corner[:,0]),2*pi)])
    unit=np.column_stack((np.cos(angle),np.sin(angle)))
    limits=np.where(unit>0,[xmax,ymax],[xmin,ymin])-DRAIN
    outer=np.min(limits/np.where(abs(unit)>1e-10,unit,np.where(unit>0,1e-10,-1e-10)),axis=1)
    def ring(radius,height):
        radius=np.broadcast_to(radius,len(unit))
        return np.column_stack((DRAIN+radius[:,None]*unit,np.broadcast_to(height,len(unit))))
    def strip(name,ring1,ring2,material):
        n=len(unit);j=np.arange(n,dtype='i');k=(j+1)%n
        m=U.Mesh.Define(stage,'/World/BasinFloor/'+name);m.CreateSubdivisionSchemeAttr('none')
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.vstack((ring1,ring2)).astype('f')))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n,4,'i')))
        idx=np.stack((j,j+n,k+n,k),1).ravel()
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx))
        bind(m,material);P.CollisionAPI.Apply(m.GetPrim())
    mouth=ring(DRAIN_R,bed(DRAIN_R));flange=ring(FLANGE_R,BED_Z)
    strip('Bed',flange,ring(outer,bed(outer)),steel)
    strip('Flange',mouth,flange,collar)
    strip('Throat',ring(DRAIN_R,THROAT_Z-.04),mouth,inside)
    for j in range(648,658):P.CollisionAPI.Apply(stage.GetPrimAtPath('/World/wash/p'+str(j)))

class Basin:
    def __init__(self,stage):
        cache=U.XformCache();starts=[];ends=[];radii=[]
        for j in range(648,658):
            c=U.Cylinder.Get(stage,'/World/wash/p'+str(j));m=cache.GetLocalToWorldTransform(c.GetPrim())
            axis='XYZ'.index(c.GetAxisAttr().Get());unit=np.eye(3)[axis]
            half=unit*float(c.GetHeightAttr().Get())*.5
            starts.append(np.array(m.Transform(Gf.Vec3d(*(-half).tolist()))))
            ends.append(np.array(m.Transform(Gf.Vec3d(*half.tolist()))))
            cross=np.eye(3)[(axis+1)%3]*float(c.GetRadiusAttr().Get())
            radii.append(np.linalg.norm(m.TransformDir(Gf.Vec3d(*cross.tolist()))))
        self.starts=np.asarray(starts);self.axes=np.asarray(ends)-self.starts
        self.radius=np.asarray(radii);self.length2=(self.axes*self.axes).sum(1)
        self.bar_C=np.full(len(self.starts),ROOM)
        # Equal-area quadrature over the footprint, weighted by local depth.
        radial=np.sqrt((np.arange(6)+.5)/6)
        theta=(np.arange(24)+.5)*2*pi/24
        self.lens_xy=(radial[:,None,None]*np.stack((np.cos(theta),np.sin(theta)),axis=1)).reshape(-1,2)
        self.lens_weight=np.repeat(1-radial**2,24);self.lens_weight/=self.lens_weight.sum()
        self.lens_height=np.repeat(1-radial**2,24)
        farther=np.linalg.norm(self.starts[:,:2]-DRAIN,axis=1)>np.linalg.norm((self.starts+self.axes)[:,:2]-DRAIN,axis=1)
        ends=np.where(farther[:,None],self.starts,self.starts+self.axes)[:,:2]-DRAIN
        self.spoke_angles=np.sort(np.arctan2(ends[:,1],ends[:,0]))
        self.bar_capacity=7808.*490.*pi*self.radius**2*np.sqrt(self.length2)
        self.temperature=np.full((12,24),ROOM)
        outer=FLANGE_R+np.arange(13)*.033
        self.capacity=(np.diff(outer**2)*pi/24*.0009*7808.*490.)[:,None]
        self.theta_step=np.maximum(.05,FLANGE_R+.033*(np.arange(12)+.5))*2*pi/24
        self.active=False

    def cells(self,xy):
        delta=xy-DRAIN;r=np.linalg.norm(delta,axis=1)
        ring=np.clip(((r-FLANGE_R)/.033).astype(int),0,11)
        sector=np.floor(np.arctan2(delta[:,1],delta[:,0])*24/(2*pi)).astype(int)%24
        return ring,sector

    def grate(self,F,ids,before):
        tracks=[]
        if not len(ids):return tracks
        # Intersect the swept parcel centres with each observed cylinder. A
        # crossing of an open wedge can fall directly into the existing throat.
        after=F.pos[ids];motion=after-before
        initial=before[:,None,:]-self.starts
        along0=np.einsum('nsi,si->ns',initial,self.axes)/self.length2
        along_v=(motion@self.axes.T)/self.length2
        offset=initial-along0[:,:,None]*self.axes
        swept=motion[:,None,:]-along_v[:,:,None]*self.axes
        a=np.einsum('nsi,nsi->ns',swept,swept)
        b=np.einsum('nsi,nsi->ns',offset,swept)
        c=np.einsum('nsi,nsi->ns',offset,offset)-self.radius**2
        disc=b*b-a*c
        hit=(-b-np.sqrt(np.maximum(0.,disc)))/np.maximum(a,1e-18)
        along=along0+hit*along_v
        valid=(a>1e-18)&(disc>=0)&(hit>=0)&(hit<=1)&(along>=0)&(along<=1)
        pick=np.flatnonzero(valid.any(axis=1))
        if len(pick):
            # First time of impact wins, including the original native spoke
            # order when two reported intersections coincide.
            which=np.argmin(np.where(valid,hit,np.inf),axis=1)
            spoke=which[pick];t=hit[pick,spoke];parcels=ids[pick]
            n=(offset[pick,spoke]+t[:,None]*swept[pick,spoke])/self.radius[spoke,None]
            point=before[pick]+t[:,None]*motion[pick]
            incident=F.vel[parcels].copy()
            dt=H*(1.-t);incident[:,2]+=9.81*dt
            normal_v=np.einsum('ij,ij->i',incident,n)
            departing=incident-np.minimum(0.,normal_v)[:,None]*n
            origins=point+n*.000015
            F.pos[parcels]=origins+dt[:,None]*departing
            F.pos[parcels,2]-=.5*9.81*dt**2
            F.vel[parcels]=departing;F.vel[parcels,2]-=9.81*dt
            tracks.extend(zip(parcels,origins,t))
            for index,where,dv,frac,normal,j in zip(parcels,point,normal_v,t,n,which[pick]):
                F.events.append(('strainer_bar',int(F.serial[index]),where.tolist(),F.ml[index],abs(dv)*F.ml[index]*.001,float(frac)))
                sphere=(F.ml[index]*3.e-6/(4*pi))**(1/3)
                water_cap=F.ml[index]*4.18;bar_cap=self.bar_capacity[j]
                contact=310.*4.*self.radius[j]*sphere*H*(1-frac)
                heat=(F.C[index]-self.bar_C[j])*contact/(1.+contact*(1./water_cap+1./bar_cap))
                F.C[index]-=heat/water_cap;self.bar_C[j]+=heat/bar_cap
                if heat:self.active=True
                if F.last_bar[index]==j or sphere<=self.radius[j]:continue
                # A finite drop wider than a rod straddles its crown. Split the
                # actual circular footprint about the rod; both limbs retain
                # their share of solute, heat and tangential momentum.
                axis=self.axes[j]/math.sqrt(self.length2[j])
                lateral=np.cross(axis,[0.,0.,1.]);lateral/=np.linalg.norm(lateral)
                offset=float(np.clip(((where-self.starts[j])@lateral)/sphere,-1.,1.))
                share=(math.acos(-offset)+offset*math.sqrt(max(0.,1-offset*offset)))/pi
                if not .015<share<.985:continue
                tangent=np.cross(axis,normal);tangent/=np.linalg.norm(tangent)
                speed=.20*math.sqrt(dv*dv+2*9.81*(sphere-self.radius[j]))
                dt=H*(1-frac);origin=where+normal*.000015
                mean=F.vel[index].copy();mean[2]+=9.81*dt
                v1=mean+2*speed*(1-share)*tangent;v2=mean-2*speed*share*tangent
                ml=F.ml[index];soil=F.solute[index]
                h=F.emit(int(F.kind[index]),origin,v2,ml*(1-share),F.C[index],soil*(1-share))
                F.ml[index]=ml*share;F.solute[index]=soil*share
                pair=[index,h];speeds=np.stack((v1,v2))
                F.pos[pair]=origin+dt*speeds;F.pos[pair,2]-=.5*9.81*dt**2
                F.vel[pair]=speeds;F.vel[pair,2]-=9.81*dt
                tracks.append((h,origin,frac))
                F.last_bar[index]=F.last_bar[h]=j
                F.events.append(('bar_split',int(F.serial[index]),int(F.serial[h]),float(ml),float(share),int(j)))
        return tracks

    def advance(self,L,F,air,before):
        if not len(air) and not np.any(F.on_floor & (F.ml>0)):
            self.relax_bed()
            return
        xy=F.pos[air,:2];z=F.pos[air,2];delta=xy-DRAIN;r=np.linalg.norm(delta,axis=1)
        inside=(xy[:,0]>BASIN[0])&(xy[:,0]<BASIN[1])&(xy[:,1]>BASIN[2])&(xy[:,1]<BASIN[3])
        live=F.ml[air]>0
        near=live&(r<FLANGE_R+.020)&(z<.719)&(before[:,2]>.705)
        changes=self.grate(F,air[near],before[near])
        elapsed=np.zeros(len(air))
        if changes:
            tracked={int(i):j for j,i in enumerate(air)}
            extra=[];starts=[];times=[]
            for i,origin,t in changes:
                if i in tracked:
                    j=tracked[i];before[j]=origin;elapsed[j]=t
                else:
                    extra.append(i);starts.append(origin);times.append(t)
            if extra:
                air=np.r_[air,extra];before=np.vstack((before,starts));elapsed=np.r_[elapsed,times]
        xy=F.pos[air,:2];z=F.pos[air,2];delta=xy-DRAIN;r=np.linalg.norm(delta,axis=1)
        live=F.ml[air]>0
        inside=(xy[:,0]>BASIN[0])&(xy[:,0]<BASIN[1])&(xy[:,1]>BASIN[2])&(xy[:,1]<BASIN[3])
        previous_r=np.linalg.norm(before[:,:2]-DRAIN,axis=1)
        mouth=float(bed(DRAIN_R))
        entry_t=np.clip((before[:,2]-mouth)/np.maximum(1.e-15,before[:,2]-z),0.,1.)
        entry=before[:,:2]+entry_t[:,None]*(xy-before[:,:2])
        entered=(z<mouth)&(np.linalg.norm(entry-DRAIN,axis=1)<DRAIN_R)&inside
        embedded=live&entered&(r>=DRAIN_R)
        if np.any(embedded):
            at=air[embedded];radial=delta[embedded]/r[embedded,None]
            F.pos[at,:2]=DRAIN+(DRAIN_R-.00005)*radial
            out=np.einsum('ij,ij->i',F.vel[at,:2],radial)
            F.vel[at,:2]-=np.maximum(0.,out)[:,None]*radial
            r[embedded]=DRAIN_R-.00005
        landing=live&inside&~entered&(r>=DRAIN_R)&(z<=bed(r))&(before[:,2]>=bed(previous_r)-.0001)
        idx=air[landing]
        if len(idx):
            rr=r[landing];slope=np.where(rr>=FLANGE_R,BED_SLOPE,COLLAR_SLOPE)
            normal=np.column_stack((-slope[:,None]*delta[landing]/rr[:,None],np.ones(len(rr))))
            normal/=np.linalg.norm(normal,axis=1)[:,None]
            vn=np.minimum(0.,np.einsum('ij,ij->i',F.vel[idx],normal))
            F.vel[idx]-=vn[:,None]*normal
            height0=before[landing,2]-bed(previous_r[landing]);penetration=bed(rr)-z[landing]
            fraction=np.clip(height0/np.maximum(1.e-12,height0+penetration),0.,1.)
            impact=before[landing]+fraction[:,None]*(F.pos[idx]-before[landing])
            impact[:,2]=bed(np.linalg.norm(impact[:,:2]-DRAIN,axis=1))
            fraction=elapsed[landing]+(1.-elapsed[landing])*fraction
            F.on_floor[idx]=True;F.pos[idx]=impact
            for h,dv,frac in zip(idx,vn,fraction):
                F.events.append(('basin_floor',int(F.serial[h]),F.pos[h].tolist(),F.ml[h],abs(dv)*F.ml[h]*.001,float(frac)))
        escaped=air[live&~inside&(z<.925)]
        for h in escaped:F.events.append(('outside_basin',int(F.serial[h]),F.pos[h].tolist(),F.ml[h]))
        L.spill+=F.ml[escaped].sum();F.soil_waste+=F.solute[escaped].sum();F.ml[escaped]=0.
        crossing=(F.ml[air]>0)&~F.on_floor[air]&inside&(before[:,2]>=THROAT_Z)&(F.pos[air,2]<=THROAT_Z)
        cand=air[crossing];start=before[crossing]
        fraction_out=(start[:,2]-THROAT_Z)/np.maximum(1.e-12,start[:,2]-F.pos[cand,2])
        section=start+fraction_out[:,None]*(F.pos[cand]-start)
        through=np.linalg.norm(section[:,:2]-DRAIN,axis=1)<DRAIN_R
        received=cand[through]
        for h,pt in zip(received,section[through]):
            F.events.append(('strainer',int(F.serial[h]),pt.tolist(),F.ml[h],F.solute[h]))
        L.drain+=F.ml[received].sum();F.soil_waste+=F.solute[received].sum();F.ml[received]=0.
        missed=air[(F.ml[air]>1.e-10)&inside&(F.pos[air,2]<THROAT_Z-.00001)]
        if len(missed):
            raise RuntimeError('Liquid below the collection plane without a crossing: '+str(F.serial[missed].tolist()))
        floor=np.flatnonzero(F.on_floor&(F.ml>0))
        if len(floor):
            dt=np.full(len(floor),H)
            if len(idx):dt[np.searchsorted(floor,idx)]=H*(1-fraction)
            xy=F.pos[floor,:2];delta=xy-DRAIN;r=np.linalg.norm(delta,axis=1)
            slope=np.where(r>=FLANGE_R,BED_SLOPE,COLLAR_SLOPE)
            downhill=-delta/np.maximum(1e-8,r[:,None])
            accel=9.81*(slope/(1.+slope*slope))[:,None]*downhill
            velocity=(F.vel[floor,:2]+dt[:,None]*accel)/(1.+1.7*dt[:,None])
            F.previous[floor]=F.pos[floor]
            xy=xy+dt[:,None]*velocity
            # The basin walls carry the normal reaction and leave tangent motion.
            for d,lo,hi in ((0,BASIN[0],BASIN[1]),(1,BASIN[2],BASIN[3])):
                wall=(xy[:,d]<lo)|(xy[:,d]>hi)
                velocity[wall,d]*=-.05;xy[:,d]=np.clip(xy[:,d],lo,hi)
            rr=np.linalg.norm(xy-DRAIN,axis=1)
            F.vel[floor,:2]=velocity;F.vel[floor,2]=(bed(rr)-F.pos[floor,2])/np.maximum(1.e-12,dt)
            F.pos[floor,:2]=xy;F.pos[floor,2]=bed(rr)
            edge=rr<DRAIN_R;F.on_floor[floor[edge]]=False
            for h in floor[edge]:F.events.append(('drain_lip',int(F.serial[h]),F.pos[h].tolist(),F.ml[h]))
            self.exchange(F,floor,dt)
            self.sheet(F,floor[~edge])
        self.relax_bed()

    def exchange(self,F,wet,dt):
        radius,_=steel_lens(F.ml[wet])
        xy=F.pos[wet,None,:2]+radius[:,None,None]*self.lens_xy
        on_bed=np.linalg.norm(xy-DRAIN,axis=2)>=DRAIN_R
        owner,_=np.where(on_bed)
        if not len(owner):return
        ring,sector=self.cells(xy[on_bed]);total=self.temperature.size
        pairs,count=np.unique(owner*total+24*ring+sector,return_counts=True)
        sample,cell=np.divmod(pairs,total)
        area=pi*radius[sample]**2*count/len(self.lens_weight)
        coupling=310.*area*dt[sample]
        water_cap=4.18*F.ml[wet];wall_cap=self.capacity[cell//24,0]
        water_sum=np.bincount(sample,weights=coupling,minlength=len(wet))
        wall_sum=np.bincount(cell,weights=coupling,minlength=total)
        heat=(F.C[wet[sample]]-self.temperature.flat[cell])*coupling
        heat/=1.+water_sum[sample]/water_cap[sample]+wall_sum[cell]/wall_cap
        F.C[wet]-=np.bincount(sample,weights=heat,minlength=len(wet))/water_cap
        np.add.at(self.temperature.ravel(),cell,heat/wall_cap)
        if np.any(heat):self.active=True

    def sheet(self,F,floor):
        if not len(floor):return
        from scipy.spatial import cKDTree
        radius,_=steel_lens(F.ml[floor])
        xy=F.pos[floor,:2]
        pairs=cKDTree(xy).query_pairs(2*radius.max(),output_type='ndarray')
        parent=np.arange(len(floor))
        def root(i):
            while i!=parent[i]:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        if len(pairs):
            a,b=pairs.T
            touching=np.linalg.norm(xy[a]-xy[b],axis=1)<=radius[a]+radius[b]
            for i,j in pairs[touching]:
                a,b=sorted((root(i),root(j)))
                parent[b]=a
            owners=np.asarray([root(i) for i in range(len(floor))])
            for group in np.unique(owners[parent!=np.arange(len(floor))]):
                members=floor[owners==group];i=members[0]
                volumes=F.ml[members];ml=volumes.sum();weights=volumes/ml
                F.events.append(('basin_merge',int(F.serial[i]),F.serial[members].tolist(),volumes.tolist()))
                F.pos[i]=weights@F.pos[members];F.vel[i]=weights@F.vel[members]
                F.C[i]=weights@F.C[members];F.solute[i]=F.solute[members].sum()
                F.ml[i]=ml
                F.ml[members[1:]]=0.;F.on_floor[members[1:]]=False;F.solute[members[1:]]=0.
                F.pos[i,2]=bed(np.linalg.norm(F.pos[i,:2]-DRAIN))
        wet=floor[F.ml[floor]>0]
        radius,depth=steel_lens(F.ml[wet])
        near=np.flatnonzero(np.linalg.norm(F.pos[wet,:2]-DRAIN,axis=1)<DRAIN_R+radius)
        for j in near:
            i=wet[j];sites=F.pos[i,:2]+radius[j]*self.lens_xy
            over=np.linalg.norm(sites-DRAIN,axis=1)<DRAIN_R
            if not np.any(over):continue
            xy=sites[over];thick=depth[j]*self.lens_height[over]
            free=thick.copy();level=float(bed(DRAIN_R))
            offset=xy[:,None,:]-self.starts[None,:,:2]
            along=np.einsum('pji,ji->pj',offset,self.axes[:,:2])/self.length2
            radial_distance=offset-along[:,:,None]*self.axes[None,:,:2]
            d2=np.einsum('pji,pji->pj',radial_distance,radial_distance)
            under=(d2<self.radius**2)&(along>=0.)&(along<=1.)
            gaps=self.starts[:,2]-level-np.sqrt(np.maximum(0.,self.radius**2-d2))
            for rod in np.flatnonzero(under.any(0)):
                touch=under[:,rod]&(gaps[:,rod]<thick)
                if not np.any(touch):continue
                free[touch]=np.minimum(free[touch],np.maximum(0.,gaps[touch,rod]))
                area=touch.sum()*pi*radius[j]**2/len(self.lens_weight)
                conduct=310.*area*H;water_cap=4.18*F.ml[i]
                heat=(F.C[i]-self.bar_C[rod])*conduct/(1.+conduct*(1./water_cap+1./self.bar_capacity[rod]))
                F.C[i]-=heat/water_cap;self.bar_C[rod]+=heat/self.bar_capacity[rod]
                F.events.append(('sheet_bar_contact',int(F.serial[i]),int(rod),float(area),float(heat)))
                if heat:self.active=True
            weights=self.lens_weight[over]*free/thick
            directions=xy-DRAIN
            slot=np.searchsorted(self.spoke_angles,np.arctan2(directions[:,1],directions[:,0]))%len(self.spoke_angles)
            fraction=0.;out_moment=np.zeros(2);initial_ml=F.ml[i];initial_soil=F.solute[i]
            for sector in np.unique(slot[weights>0]):
                take=slot==sector;w=weights[take];share=w.sum()
                ml=initial_ml*share;soil=initial_soil*share
                if ml<1.e-8:continue
                out_xy=w@xy[take]/share
                p=np.r_[out_xy,level+.5*(w@free[take])/share];v=F.vel[i].copy()
                v[2]=min(v[2],-math.sqrt(9.81*depth[j]))
                child=F.emit(int(F.kind[i]),p,v,ml,F.C[i],soil)
                F.events.append(('sheet_over_lip',int(F.serial[i]),int(F.serial[child]),float(ml),p.tolist(),int(sector)))
                F.ml[i]-=ml;F.solute[i]-=soil;fraction+=share;out_moment+=share*out_xy
            if not fraction:continue
            if fraction>=1.-1.e-12:
                F.ml[i]=0.;F.on_floor[i]=False
            else:
                F.pos[i,:2]+=(fraction*F.pos[i,:2]-out_moment)/(1.-fraction)
                F.pos[i,2]=bed(np.linalg.norm(F.pos[i,:2]-DRAIN))

    def relax_bed(self):
        if self.active:
            T=self.temperature
            self.bar_C+=(ROOM-self.bar_C)*H*.012
            tangential=(np.roll(T,1,1)+np.roll(T,-1,1)-2*T)/self.theta_step[:,None]**2
            dr=np.diff(T,axis=0);heat=4.2e-6*H*dr*.5*(self.capacity[1:]+self.capacity[:-1])/.033**2
            T[:-1]+=heat/self.capacity[:-1];T[1:]-=heat/self.capacity[1:]
            T+=4.2e-6*H*tangential+(ROOM-T)*H*.0018
