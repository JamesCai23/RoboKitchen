"""Conservative free-surface volume, ballistic pours and a two-node food heat balance."""
import numpy as np
from pxr import UsdGeom as G, Vt
from .immersion import dip,pool,capacity,fill_points,RIM as SKIM_RIM,N
from .geometry import grid_faces,ROOM,PAN,BOWL,CURD,ORIGIN,lathe,mesh
from .scene import FOOD,BEEF,ONION,TOFU,LOTS,ROOT,FIX,FLOOR,SEAT,WASTE,LIP_R,RIM

AQUEOUS=[list(LOTS).index(n) for n in ('water','sake','mentsuyu')]

def arr(v):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f'))

class Basin:
    def __init__(self,sc,name,center,radius):
        self.volume=np.array([sc.mass[n]/(1040 if n in BEEF else 1010) for n in FOOD])
        self.rot=np.eye(3);self.water_x=0.;self.plane=0.
        self.center=center.copy(); self.radius=radius; self.lots=np.zeros(len(LOTS))
        self.temp=ROOM; self.foam=0.; self.phase=0.
        self.z=np.zeros((13,65));self.dz=np.zeros_like(self.z)
        radii=np.linspace(.0001,radius,13)
        self.p,faces=lathe(list(zip(radii,np.zeros(13))),64)
        # The vessel Xform already places its children at ORIGIN + center.
        self.depth=0.
        self.sheet=mesh(sc.s,FIX+'/'+name+'/freeSurface',self.p,faces,sc.mat['broth'],np.ones_like(self.p))
        self.sheet.MakeInvisible()
        self.foampts=G.Points.Define(sc.s,FIX+'/'+name+'/scum')
        self.foampts.CreateDisplayColorAttr([(0.76,.67,.47)])
        self.foampts.CreateWidthsAttr([])
        self.foampts.CreatePointsAttr([])
        ran=np.random.default_rng(804)
        angles=ran.uniform(0,2*np.pi,100); rs=radius*ran.uniform(.16,.87,100)
        self.patches=np.column_stack((rs*np.cos(angles),rs*np.sin(angles)))
        self.bubbles=ran.uniform(.001,.0036,100)
        self.live=np.ones(100)
    def near(self,xyz):
        return np.linalg.norm(xyz[...,:2]-self.center[:2],axis=-1)<self.radius
    def immersion(self,xyz,half):
        bottom=xyz[:,2]-half[:,2]-self.center[2]
        return self.near(xyz)*(bottom>-.009)*np.clip((self.depth-bottom)/(2*half[:,2]),0,1)
    def add(self,lots,temp):
        a=self.lots.sum(); b=lots.sum()
        if b>0:self.temp=(a*self.temp+b*temp)/(a+b);self.lots+=lots
    def take(self,ml):
        lots=self.lots*min(1.,ml/max(self.lots.sum(),1e-9))
        self.lots-=lots
        return lots
    def step(self,dt,positions,half,excite_xy,impulse):
        vol=self.lots.sum()*1e-6
        bottom=positions[:,2]-half[:,2]-self.center[2]
        area=self.volume/(2*half[:,2])*self.near(positions)*(bottom>-.009)
        level=vol/(np.pi*self.radius**2)
        for _ in range(16):
            displaced=np.sum(area*np.clip(level-bottom,0,2*half[:,2]))
            level=(vol+displaced)/(np.pi*self.radius**2)
        self.water_x=0.
        if abs(self.rot[2,0])>.0005 and vol>0 and not np.any(area*(bottom<.04)):
            level,self.water_x=pool(vol*1e6,self.rot)
        self.plane=level
        self.depth=max(0.,level-self.rot[2,0]*self.radius/self.rot[2,2]) if vol>0 else 0
        # Ring-lattice wave propagation about the hydrostatic displaced volume.
        z=self.z[:,:-1]; v=self.dz[:,:-1]
        lap=(np.roll(z,1,axis=1)+np.roll(z,-1,axis=1)-2*z)
        lap[1:-1]+=z[2:]+z[:-2]-2*z[1:-1]
        v+=dt*(60*lap-4.1*v)
        if impulse>0:
            xy=excite_xy-self.center[:2]
            i=min(12,int(np.linalg.norm(xy)/self.radius*12));j=int(np.arctan2(xy[1],xy[0])/(2*np.pi)*64)%64
            v[i,j]+=min(.012,impulse*.0025)
        z+=dt*v;z-=np.mean(z);np.clip(z,-.003,.003,out=z)
        self.z[:,-1]=z[:,0];self.phase+=dt
    def foam_indices(self):
        return np.flatnonzero(self.live>0)[:min(100,int(self.foam*150))]
    def publish(self):
        ml=self.lots.sum()
        if ml<=.015:self.sheet.MakeInvisible()
        else:
            self.sheet.MakeVisible()
            z=self.z.copy()
            z[-1]+=.0011
            r=min(1.,(ml/6)**.40)
            pts=self.p.copy()
            pts[:,:2]*=r
            level=self.plane-pts[:,:2]@self.rot[2,:2]/self.rot[2,2]
            pts[:,2]=np.where(level>0,level+np.maximum(-level*.85,z.ravel()),-.00035)
            self.sheet.GetPointsAttr().Set(arr(pts))
            soak=min(1.,self.lots[4]/max(ml,1e-9)*5.7)
            color=(1-soak)*np.array([.595,.426,.198])+soak*np.array([.34,.119,.019])
            normals=np.gradient(z,axis=0).ravel()
            colors=np.clip(color*(1+24*normals[:,None]),0,1)
            self.sheet.GetDisplayColorPrimvar().Set(arr(colors))
        select=self.foam_indices()
        xy=self.patches[select]
        h=self.plane-xy@self.rot[2,:2]/self.rot[2,2]
        points=np.column_stack((xy[h>0],h[h>0]+.00075))
        select=select[h>0]
        self.foampts.GetPointsAttr().Set(arr(points))
        self.foampts.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(self.bubbles[select].astype('f')))


class Cook:
    def __init__(self,sc,case):
        self.sc=sc; self.case=case; self.pan=Basin(sc,'Pan',PAN,FLOOR);self.bowl=Basin(sc,'Bowl',BOWL,FLOOR)
        self.left=np.array([v[0] for v in LOTS.values()]);self.spill=np.zeros(5)
        self.issued=self.left.copy();self.densities=np.array([v[1] for v in LOTS.values()])
        self.covered=False;self.lid_C=ROOM;self.lid_load=0.;self.lid_gap=0.;self.lid_offset=0.
        self.input_J=0.;self.condensed_ml=0.;self.simmer_min=1e3
        self.bowl_wall=ROOM;self.jet=PAN.copy();self.stream_C=ROOM
        self.scoop=np.zeros(5);self.scoop_temp=ROOM;self.waste=np.zeros(5);self.vapour=0.
        self.foam_waste=0.; self.foam_carried=0.; self.skimmed=0.;self.parcels=[]
        self.foam_from_beef=np.zeros(len(BEEF))
        self.plate=ROOM;self.watts=0.;self.simmer_s=0.;self.material_s=0.;self.absorbed=np.zeros(5)
        self.surf=np.full(len(FOOD),ROOM); self.core=self.surf.copy()
        self.brown=np.zeros(len(FOOD));self.soft=np.zeros(len(FOOD));self.waterloss=np.zeros(len(FOOD))
        self.cp=np.array([3760 if n in TOFU else 3890 if n in ONION else 3270 for n in FOOD])
        self.mass=np.array([sc.mass[n] for n in FOOD]);self.area=np.array([4*np.prod(sc.half[n][:2]) for n in FOOD])
        self.hh=np.array([sc.half[n] for n in FOOD])
        self.absorbed_by_piece=np.zeros((8,5))
        self.paper_g=0.;self.skinwater_g=2.1
        self.skrot=np.eye(3);self.intake={};self.outlet=None;self.impact=None
        self.waste_C=ROOM;self.lip_out_ml=0.;self.foam_flight=0.
        self.dip_speed=0.;self.edge_hits=0;self.wet_ticks=0
        self.stream=mesh(sc.s,FIX+'/stream',np.zeros((41*15,3)),grid_faces(41,15),
                         sc.mat['broth'],np.ones((41*15,3)))
        self.stream.MakeInvisible()
        pts,faces=lathe([(.0001,0),(.023,0),(.028,.0006)],N)
        self.fillmesh=mesh(sc.s,ROOT+'skimmer/fill',pts,faces,sc.mat['broth'],np.ones_like(pts))
        self.fillmesh.MakeInvisible()
        self.catch=G.Points.Define(sc.s,ROOT+'skimmer/scum')
        self.bin=G.Points.Define(sc.s,FIX+'/Waste/scum')
        for g in (self.catch,self.bin):
            g.CreatePointsAttr([]);g.CreateWidthsAttr([])
            g.CreateDisplayColorAttr([(.78,.67,.49)])
        self.discard=mesh(sc.s,FIX+'/Waste/skim',pts,faces,sc.mat['broth'],np.tile([.53,.37,.22],(len(pts),1)))
        self.discard.MakeInvisible();self.discard_base=pts
        self.flow=0.;self.bubble_w=0.;self.sizzle=0.
        self.cupskins=[]
        self.published_food={}
        # The worker only sees static NumPy source meshes, never USD objects.
        self.skin_arrays={n:sc.skins[n][1:] for n in FOOD}
        for i,n in enumerate(LOTS):
            rad=.035 if n=='water' else .023
            pp,f=lathe([(.00001,0),(rad*.91,0),(rad*.925,.0007)],48)
            colors=np.tile([(.53,.39,.12),(.47,.50,.46),(.53,.46,.30),(.91,.88,.75),(.09,.032,.008)][i],(len(pp),1))
            geo=mesh(sc.s,ROOT+n+'/dose',pp,f,sc.mat['broth'],colors)
            self.cupskins.append((geo,pp,rad))
    def advance(self,w,dt,compress):
        ids=w.index
        food=w.pos[[ids[n] for n in FOOD]]
        hold=w.pos[ids['lid']]
        lid=ids['lid']
        self.lid_load=float(w.contact[lid,2])
        self.lid_gap=hold[2]-PAN[2]-SEAT
        self.lid_offset=np.linalg.norm(hold[:2]-PAN[:2])
        # Check both the original world tolerances and the entire bearing
        # circle relative to the moving skillet, including the high side.
        local=self.pan.rot.T@(hold-self.pan.center)
        normal=self.pan.rot[:,2]
        slope=np.linalg.norm(normal@w.rot[lid,:,:2])
        self.rim_gaps=local[2]-SEAT+np.array([-1.,1.])*LIP_R*slope
        self.rim_offset=np.linalg.norm(local[:2])
        self.rim_load=float(normal@w.contact[lid])
        # The shallow liquid covers the flat disk. Check the solids against
        # the pan's full inner wall profile, in the instantaneous pan frame.
        centres=(food-self.pan.center)@self.pan.rot
        z=centres[:,2]
        radius=np.interp(z,[0,.002,.044*.82,.044],[FLOOR,FLOOR+.004,RIM-.005,RIM])
        self.in_pan=(np.linalg.norm(centres[:,:2],axis=1)<radius)&(z>0)&(z<SEAT)
        # The released, level rim has to carry the lid's weight. Hovering
        # within a height band or touching the wrong support is insufficient.
        self.covered=bool('lid' not in w.targets and self.lid_offset<.002 and
            abs(self.lid_gap)<.0008 and w.rot[lid,2,2]>.99995 and
            abs(w.vel[lid,2])<.015 and .65*w.m[lid]*9.81<self.lid_load<1.4*w.m[lid]*9.81 and
            self.rim_offset<.002 and max(abs(self.rim_gaps))<.0008 and
            .65*w.m[lid]*9.81<self.rim_load<1.4*w.m[lid]*9.81)
        self.flow=0.;self.outlet=None;self.impact=None;self.lip_out_ml=0.
        # Packets leave over the measured low point in temporal order.
        def emit(k,offset,lots,temp,foam=0.):
            lip=w.pos[k]+w.rot[k]@offset
            velocity=w.vel[k,:3]+w.rot[k]@np.array([.094,0.,0.])
            self.outlet=lip.copy()
            for h in np.arange(12,0,-1)*dt/12:
                self.parcels.append((lip.copy(),velocity.copy(),lots/12,temp,foam/12,h))
        for j,n in enumerate(LOTS):
            if self.left[j]<1e-8:continue
            k=ids[n];rot=w.rot[k];tilt=np.arccos(np.clip(rot[2,2],-1,1))
            if tilt<.55:continue
            rad=.035 if n=='water' else .023
            ml=min(self.left[j],dt*(108 if n=='water' else 42)*min(1,(tilt-.55)*2.8))
            self.left[j]-=ml
            lot=np.zeros(5);lot[j]=ml
            emit(k,[rad,0.,.052],lot,ROOM)
        k=ids['skimmer'];sk=w.pos[k];turn=w.rot[k];self.skrot=turn.copy()
        pan=self.pan;self.intake={};self.dip_speed=0.
        if pan.near(sk) and sk[2]-pan.center[2]<.065 and pan.lots.sum()>0:
            draw,wet,self.intake=dip(sk,turn,pan.center,pan.rot,pan.plane,pan.z,pan.lots.sum(),self.scoop.sum(),dt)
            if len(wet):
                self.wet_ticks+=1
                self.dip_speed=float(np.linalg.norm(w.vel[k,:3]))
                if draw>0:
                    fill=pan.take(draw);v=self.scoop.sum()
                    self.scoop_temp=(v*self.scoop_temp+draw*pan.temp)/(v+draw)
                    self.scoop+=fill
                # Only scum patches on the captured side of the wet crest can adhere.
                live=pan.foam_indices()
                if len(live):
                    dist=np.linalg.norm(pan.patches[live,None]-wet[None,:,:],axis=2).min(axis=1)
                    hit=live[dist<(.0018+pan.bubbles[live])]
                    if len(hit):
                        foam=pan.foam*len(hit)/len(live)
                        pan.live[hit]=0;pan.foam-=foam;self.foam_carried+=foam
                        self.edge_hits+=len(hit)
                        self.intake.update(patches=hit,scum_g=foam)
        # Overflow follows the capacity under the lowest rim. During the
        # return to level the well deepens, trapping the admitted portion.
        v=self.scoop.sum()
        if v>0 and not self.intake.get('wet_edge_m',0.):
            excess=max(0.,v-capacity(turn))
            if excess>1e-7:
                dm=min(excess,dt*54.)
                lots=self.scoop*(dm/v)
                self.scoop-=lots;self.lip_out_ml=dm
                foam=self.foam_carried*dm/v;self.foam_carried-=foam
                emit(k,SKIM_RIM[np.argmin(SKIM_RIM@turn[2])],lots,self.scoop_temp,foam)
        flying=[];jet=PAN[:2].copy()
        for p,v,lot,t,foam,h in self.parcels:
            p+=v*h;p[2]-=.5*9.81*h*h;v[2]-=9.81*h
            dest=next((b for b in (pan,self.bowl) if b.near(p)),None)
            waste=np.linalg.norm(p[:2]-WASTE[:2])<.034
            if dest and p[2]<=dest.center[2]+dest.plane-(p[:2]-dest.center[:2])@dest.rot[2,:2]:
                dest.add(lot,t);dest.foam+=foam
            elif waste and p[2]<=WASTE[2]+self.waste.sum()*1e-6/(np.pi*.034**2):
                old=self.waste.sum();self.waste+=lot;self.foam_waste+=foam
                self.waste_C=(old*self.waste_C+t*lot.sum())/self.waste.sum()
            elif p[2]<-.02:
                self.spill+=lot
                if foam:raise RuntimeError('Foam missed the receiving vessel')
                continue
            else:
                flying.append((p,v,lot,t,foam,dt));continue
            self.flow+=lot.sum()/dt;jet=p[:2];self.jet=p.copy();self.impact=p.copy()
        self.parcels=flying
        self.foam_flight=sum(x[4] for x in flying)
        if flying:self.stream_C=sum(l.sum()*t for _,_,l,t,_,_ in flying)/sum(x[2].sum() for x in flying)
        for b in (self.pan,self.bowl):b.step(dt,food,self.hh,jet,self.flow*dt if b.near(self.jet) else 0.)
        near=self.pan.near(food); bottom=food[:,2]-self.hh[:,2]-PAN[2]
        touch=near&(bottom<.005)&(bottom>-.008)
        wet=self.pan.immersion(food,self.hh)
        # The displaced liquid can also be just oil and sugar. Only a
        # wetted beef surface in aqueous broth can release protein scum.
        self.wet_beef=self.in_pan[20:] & (wet[20:]>0)
        self.foam_generated=0.
        steam=near&(bottom<.052)&(bottom>-.009)&self.covered
        bowlwet=self.bowl.immersion(food,self.hh)
        # Only hot, physically supported simmer gets the validation time map.
        # Reheating and recovery use ordinary control time. Subcycle every
        # thermal process, including the lid, cores, absorption and cooling.
        hot=w.simmer and self.covered and self.in_pan.all() and self.pan.temp>=95 and self.pan.lots.sum()>35
        mdt=min(dt*compress,480.-self.simmer_s) if hot else dt
        self.material_s+=mdt
        loops=max(1,int(np.ceil(mdt/.05-1e-10)))
        counted=0.
        for _ in range(loops):
            h=mdt/loops; liquid=self.pan.lots.sum()
            before=self.pan.temp
            hp=(24 if liquid>10 else .12)*(self.plate-self.pan.temp) if liquid>.01 else 0.
            qpan=(self.plate-self.surf)*touch*self.area*(800 if liquid<20 else 115)
            qwet=(self.pan.temp-self.surf)*self.area*(wet*2100+steam*360)
            qwet*=min(1.,liquid/10)
            qlid=(self.pan.temp-self.lid_C)*2.4 if self.covered and liquid>10 else 0.
            qb=(self.bowl.temp-self.surf)*self.area*bowlwet*510
            qcore=(self.surf-self.core)*np.where(np.arange(len(FOOD))<8,1.12,1.65)
            denat=np.clip((self.surf-66)/42,0,1)*(1-self.brown)
            self.brown[20:]+=h*denat[20:]*.17
            self.soft+=h*np.maximum(self.core-65,0)/4600*(1-self.soft)
            moisture=np.minimum(self.mass*.12-self.waterloss,h*qw_evap(self.surf,self.area)*(1-wet))
            self.waterloss+=moisture
            effective=self.mass-self.waterloss
            effective[:8]+=((self.absorbed_by_piece@self.densities)-self.paper_g/8)*.001
            heat_capacity=effective*self.cp
            self.surf+=(h*(qpan+qwet+qb-qcore-.09*(self.surf-ROOM))-moisture*2.26e6)/(heat_capacity*.32)
            self.core+=h*qcore/(heat_capacity*.68)
            air=(.24 if self.covered else .78)*(self.pan.temp-ROOM)
            plate_loss=1.25*(self.plate-ROOM)
            if w.simmer and self.covered:
                # Feed forward the measured heat sink. Limit both the
                # temperature correction and the available medium-low power.
                load=air+qlid+qwet.sum()
                target=np.clip(load+32.+np.clip(62.*(99.2-before),-75.,210.),0.,640.)
                self.watts=float(np.clip(plate_loss+qpan.sum()+target+0.66*(target-hp),0.,695.))
            delivered=self.watts*np.clip((195-self.plate)/12,0,1)
            self.input_J+=h*delivered
            self.plate+=h*(delivered-hp-qpan.sum()-plate_loss)/(.46*510)
            self.bubble_w=0.;reflux_J=0.
            if liquid>.01:
                e=h*(hp-qwet.sum()-air-qlid)
                cap=max(18,liquid*4.05)
                self.pan.temp+=e/cap
                # Saturation energy drives phase change. Condensate returns
                # to the same lot and the lid receives its latent heat.
                if liquid>12 and self.pan.lots[1]>0:
                    excess=min(max(0,self.pan.temp-99.2)*cap,2260*self.pan.lots[1])
                    reflux_J=min(excess*.88,h*max(0,99.2-self.lid_C)*6.) if self.covered else 0.
                    self.condensed_ml+=reflux_J/2260
                    self.pan.temp-=excess/cap;self.bubble_w=excess/h
                    evaporate=(excess-reflux_J)/2260
                    self.pan.lots[1]-=evaporate;self.vapour+=evaporate
                if self.pan.temp>88 and self.pan.live.mean()>.65 and self.pan.lots[AQUEOUS].sum()>0:
                    protein=self.brown[20:]*self.wet_beef
                    if protein.any():
                        dm=h*protein.mean()*.032*max(0,1-(self.pan.foam+self.foam_waste+self.foam_carried+self.foam_flight+self.bowl.foam)/.78)
                        self.foam_from_beef+=dm*protein/protein.sum()
                        self.pan.foam+=dm
                        self.foam_generated+=dm
                uptake=h*np.maximum(self.core[:8]-50,0)*wet[:8]*.000063
                if uptake.sum()>0.:
                    taken=self.pan.take(uptake.sum())
                    self.absorbed+=taken
                    self.absorbed_by_piece+=np.outer(uptake/uptake.sum(),taken)
            self.lid_C+=(reflux_J+h*(qlid-.65*(self.lid_C-ROOM)))/(.185*890)
            if self.bowl.lots.sum()>.01:
                wall_flux=(self.bowl.temp-self.bowl_wall)*1.3
                self.bowl.temp-=h*(qb.sum()+wall_flux+.29*(self.bowl.temp-ROOM))/max(18,self.bowl.lots.sum()*4.05)
                self.bowl_wall+=h*(wall_flux-.3*(self.bowl_wall-ROOM))/(.32*840)
            if hot and min(before,self.pan.temp)>=95 and self.pan.lots.sum()>35:
                counted+=h
                self.simmer_min=min(self.simmer_min,before,self.pan.temp)
            self.sizzle=np.sum(qpan[20:]*touch[20:]*np.maximum(0,1-wet[20:]))
        self.simmer_s+=counted
        paper=w.pos[ids['paper']]
        if np.linalg.norm(paper[:2]-CURD[:2])<.025 and abs(paper[2]-CURD[2]-.034)<.0035:
            absorbed=min(self.skinwater_g,dt*max(0,w.contact[ids['paper'],2])*2.3)
            self.paper_g+=absorbed;self.skinwater_g-=absorbed
        self.sc.temp.update(zip(FOOD,self.surf))
        self.sc.temp[FIX+'/Pan']=self.plate; self.sc.temp[FIX+'/Bowl']=self.bowl_wall
        self.sc.temp[FIX+'/Pan/freeSurface']=self.pan.temp; self.sc.temp[FIX+'/Bowl/freeSurface']=self.bowl.temp
        self.sc.temp[FIX+'/Pan/scum']=self.pan.temp;self.sc.temp['lid']=self.lid_C
        self.sc.temp[ROOT+'skimmer/fill']=self.scoop_temp
        self.sc.temp[ROOT+'skimmer/scum']=self.scoop_temp
        self.sc.temp[FIX+'/Waste/scum']=self.waste_C
        self.sc.temp[FIX+'/Waste/skim']=self.waste_C
        self.sc.temp[FIX+'/stream']=self.stream_C
        balance=self.balance()
        if np.max(np.abs(balance))>1.e-6:raise RuntimeError(('unaccounted ml',balance))
    def flight(self):
        return sum((lot for _,_,lot,_,_,_ in self.parcels),np.zeros(5))
    def balance(self):
        accounted=self.pan.lots+self.bowl.lots+self.left+self.flight()+self.waste+self.spill+self.scoop+self.absorbed
        accounted[1]+=self.vapour
        return self.issued-accounted
    def ledger(self):
        food=self.mass*1000-self.waterloss*1000
        food[:8]+=self.absorbed_by_piece@self.densities-self.paper_g/8
        protein=self.pan.foam+self.foam_carried+self.foam_waste+self.foam_flight+self.bowl.foam
        food[20:]-=self.foam_from_beef
        residual=1000*self.mass.sum()+self.issued@self.densities-(
            food.sum()+self.waterloss.sum()*1000+self.paper_g+protein+self.vapour+
            (self.pan.lots+self.bowl.lots+self.left+self.flight()+self.waste+self.spill+self.scoop)@self.densities)
        return dict(net_food_g=food,foam_in_transit_g=self.foam_carried,absorbed_by_tofu_ml=self.absorbed_by_piece,
                    lot_error_ml=self.balance(),mass_error_g=residual,flight_by_lot_ml=self.flight())
    def publish_jet(self):
        # Sweep a tube through successive ballistic packets. Cross section
        # follows volume per unit arc length as the falling stream accelerates.
        if not self.parcels:
            self.stream.MakeInvisible()
            return
        packets=self.parcels[::-1]
        pts=np.array([q[0] for q in packets])
        amounts=np.array([q[2].sum() for q in packets])
        rates=amounts*240e-6
        speed=np.maximum(.12,np.linalg.norm([q[1] for q in packets],axis=1))
        radius=np.clip(np.sqrt(rates/(np.pi*speed)),.00025,.011)
        if self.outlet is not None:
            pts=np.vstack((self.outlet,pts));radius=np.r_[radius[0],radius]
        if self.impact is not None:
            pts=np.vstack((pts,self.impact));radius=np.r_[radius,radius[-1]]
        if len(pts)==1:
            pts=np.vstack([pts,pts+[0,0,-radius[0]]]);radius=np.repeat(radius,2)
        s=np.r_[0,np.cumsum(np.maximum(.000001,np.linalg.norm(np.diff(pts,axis=0),axis=1)))]
        u=np.linspace(0,s[-1],41)
        curve=np.stack([np.interp(u,s,x) for x in pts.T],axis=1)
        r=np.interp(u,s,radius)
        for _ in range(3):
            curve[1:-1]=.5*curve[1:-1]+.25*(curve[:-2]+curve[2:])
            r[1:-1]=.5*r[1:-1]+.25*(r[:-2]+r[2:])
        tangent=np.gradient(curve,axis=0)
        tangent/=np.maximum(1e-9,np.linalg.norm(tangent,axis=1))[:,None]
        across=np.cross(tangent,[0,1,0])
        across/=np.maximum(1e-9,np.linalg.norm(across,axis=1))[:,None]
        up=np.cross(tangent,across)
        angle=np.linspace(0,2*np.pi,15)[None,:,None]
        skin=curve[:,None]+r[:,None,None]*(np.cos(angle)*across[:,None]+np.sin(angle)*up[:,None])
        self.stream.GetPointsAttr().Set(arr(skin.reshape(-1,3)+ORIGIN))
        color=np.array([[.64,.49,.14],[.69,.73,.70],[.62,.55,.40],[.91,.85,.69],[.125,.04,.006]])
        lot=self.flight()
        tint=lot@color/lot.sum() if not lot[4] or lot[4]/lot.sum()>.7 else [.41,.168,.034]
        self.stream.GetDisplayColorPrimvar().Set(arr(np.tile(tint,(skin.shape[0]*skin.shape[1],1))))
        self.stream.MakeVisible()

    def prepare_food(self):
        # The solver has fetched this tick and cannot step again until
        # Camera.publish consumes the result. Keep 107's double precision
        # formulas and round once, at the original Vec3f boundary.
        changed=[]
        absorbed=self.absorbed.sum()
        for idx,n in enumerate(FOOD):
            value=self.brown[idx] if n in BEEF else self.soft[idx] if n in ONION else absorbed
            if self.published_food.get(n)==value:continue
            p,c,change=self.skin_arrays[n]
            points=colors=None
            if n in BEEF:
                b=value;cooked,brown=change
                colors=np.ascontiguousarray(c*(1-b)+brown*b,dtype='f')
                points=np.ascontiguousarray(p*(1-b)+cooked*b,dtype='f')
            elif n in ONION:
                u=value
                points=np.ascontiguousarray(p*(1-u)+change*u,dtype='f')
                colors=np.multiply(c,1-u*np.array([.11,.26,.46]),out=np.empty(c.shape,'f'))
            elif absorbed>.01:
                colors=np.multiply(c,1-min(.19,absorbed*.008)*np.array([.28,.66,1.]),out=np.empty(c.shape,'f'))
            changed.append((n,value,points,colors))
        return changed

    def publish(self,changes):
        self.pan.publish();self.bowl.publish()
        vol=self.scoop.sum()
        fill=fill_points(self.skrot,vol) if vol>.0005 else None
        if fill is not None:
            self.fillmesh.GetPointsAttr().Set(arr(fill))
            tint=[.364,.127,.015] if self.scoop[4]>0 else [.53,.39,.205]
            self.fillmesh.GetDisplayColorPrimvar().Set(arr(np.tile(tint,(len(fill),1))))
            self.fillmesh.MakeVisible()
        else:self.fillmesh.MakeInvisible()
        if self.waste.sum()>.001:
            p=self.discard_base.copy();p[:,2]+=self.waste.sum()*1e-6/(np.pi*.034**2)
            self.discard.GetPointsAttr().Set(arr(p));self.discard.MakeVisible()
        for g,grams,center in ((self.catch,self.foam_carried,fill[0] if fill is not None else SKIM_RIM[0]),
                               (self.bin,self.foam_waste,np.array([0.,0.,self.waste.sum()*1e-6/(np.pi*.034**2)]))):
            k=min(40,round(grams*1600))
            pos=self.pan.patches[:k]*.073
            g.GetPointsAttr().Set(arr(center+np.column_stack((pos,np.full(k,.00085)))))
            g.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(self.pan.bubbles[:k].astype('f')))
        self.publish_jet()
        for j,(g,p,r) in enumerate(self.cupskins):
            if self.left[j]<.02:g.MakeInvisible();continue
            pts=p.copy();pts[:,2]+=min(.049,self.left[j]*1e-6/(np.pi*(r*.88)**2))
            g.GetPointsAttr().Set(arr(pts))
        softened=float(self.soft[8:20].mean())
        # Avoid dirtying static meshes on every exposure. Compare the exact
        # constitutive inputs, never a time interval or an image difference.
        if self.published_food.get('onion_material')!=softened:
            self.sc.onion_opacity.Set(.985-.39*softened)
            self.sc.onion_rough.Set(.28-.136*softened)
            self.published_food['onion_material']=softened
        for n,value,points,colors in changes:
            g=self.sc.skins[n][0]
            if points is not None:g.GetPointsAttr().Set(arr(points))
            if colors is not None:g.GetDisplayColorPrimvar().Set(arr(colors))
            self.published_food[n]=value
    def state(self):
        return dict(intake=self.intake,wet_ticks=self.wet_ticks,scum_patches=self.edge_hits,
            wet_beef=self.wet_beef,foam_generated_g=self.foam_generated,foam_from_beef_g=self.foam_from_beef,
            rim_extreme_gap_m=self.rim_gaps,rim_offset_m=self.rim_offset,rim_normal_N=self.rim_load,
            in_pan=self.in_pan,
            pan_plane_m=self.pan.plane,scum_flight_g=self.foam_flight,scum_served_g=self.bowl.foam,
            discharge_ml=self.lip_out_ml,source_lip_m=self.outlet,stream_C=self.stream_C,lid_C=self.lid_C,lid_load_N=self.lid_load,lid_gap_m=self.lid_gap,lid_offset_m=self.lid_offset,
            input_J=self.input_J,condensate_returned_ml=self.condensed_ml,ledger=self.ledger(),
            ladle_C=self.scoop_temp,jet_xyz_m=self.jet,flow_ml_s=self.flow,boil_W=self.bubble_w,
            plate_C=self.plate,broth_C=self.pan.temp,bowl_C=self.bowl.temp,covered=self.covered,
            simmer_material_s=self.simmer_s,material_elapsed_s=self.material_s,core_C=self.core,surface_C=self.surf,
            denatured=self.brown,softened=self.soft,food_evaporated_kg=self.waterloss,absorbed_ml=self.absorbed,
            pan_ml=self.pan.lots,bowl_ml=self.bowl.lots,remaining_ml=self.left,waste_ml=self.waste,spill_ml=self.spill,
            pan_depth_m=self.pan.depth,bowl_depth_m=self.bowl.depth,foam_waste_g=self.foam_waste,foam_g=self.pan.foam,
            ladle_ml=self.scoop,free_flight_ml=sum(l.sum() for _,_,l,_,_,_ in self.parcels),
            evaporated_water_ml=self.vapour,paper_gain_g=self.paper_g,power_W=self.watts)

def qw_evap(t,area):
    return area*np.maximum(t-90,0)*.000014
