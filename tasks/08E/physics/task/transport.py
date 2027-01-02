"""Local contact removal, face-dependent rinse, routed flux, heat and drainage."""
import numpy as np
from surfaces import XY,GROOVE
from station import NAMES,BOARDS,PATH,TIPS,FLOOR,H,DRY,SLOT,RACK

class Transport:
    def __init__(self):
        self.rng=np.random.default_rng(8086)
        self.cell_capacity=2.4  # J/K for each 1.5 g wood surface region
        self.core_capacity=.363*1600-64*self.cell_capacity
        self.brush_capacity=.121*1500
        self.oil=self.rng.uniform(.008,.014,(2,2,len(XY)))
        self.initial=self.oil.copy();self.wet=np.zeros_like(self.oil)
        self.surface_C=np.zeros_like(self.oil)+np.array([21.1,21.4])[:,None,None]
        self.film_C=self.surface_C.copy()
        self.brush_g=0.;self.dish_g=0.;self.work=np.zeros(2)
        self.rinse=np.zeros((2,2));self.drain=np.zeros((2,2));self.edge_out=np.zeros((2,2,2))
        self.sump=np.zeros(2);self.tray=0.;self.counter=np.zeros(2);self.floor_ml=0.;self.deposits={};self.dishwater=np.zeros(2)
        self.impact_z=FLOOR.copy();self.flights=np.empty((0,11),dtype=float);self.history=[];self.rack=[False,False]
        self.dish_support=np.zeros(2);self.rack_support=np.zeros(2);self.touch_N=0.;self.max_dish_N=0.;self.crossings=0;self.crossed=[False,False]
        self.brush_basin_N=0.
        self.board_pair_N=0.
        self.last_impulse=0.;self.brush_power=0.;self.hit=[];self.bend=np.zeros(3);self.tip_z=np.array([-.0119,-.010,-.010])
        self.actor_index={PATH[name]:i for i,name in enumerate(NAMES[:6])}
        self.normal_impulse=np.zeros(6)
        self.tufts={PATH['AmberBrush']+'/'+name:(i,name,offset) for i,(name,offset) in enumerate(
                    [('ChannelTips',0.),('TuftBankA',-.0081),('TuftBankB',.0081)])}
        self.accessed=np.where(GROOVE,.72,1.)
        self.channel_floors={PATH[name]+'/Support'+str(j) for name in BOARDS for j in (1,3)}
        self.deposit_version=0
    def contacts(self,p,events):
        self.touch_N=0.;self.brush_power=0.;self.last_impulse=0.;self.rack=[False,False]
        self.dish_support.fill(0);self.rack_support.fill(0)
        self.brush_basin_N=0.;self.board_pair_N=0.
        self.bend*=np.exp(-H/.026)
        self.tip_z[:]=[-.0119,-.010,-.010]
        self.normal_impulse.fill(0)
        dish_rail=PATH['CleanRack']+'/DishRail';rack_root=PATH['CleanRack']+'/'
        for a,b,c,d,pt,normal,impulse,sep in events:
            ia=self.actor_index.get(a,-1);ib=self.actor_index.get(b,-1)
            if ia<0 and ib<0:continue
            J=abs(impulse[0]*normal[0]+impulse[1]*normal[1]+impulse[2]*normal[2])
            if ia>=0:self.normal_impulse[ia]+=J
            if ib>=0:self.normal_impulse[ib]+=J
            if J<1e-8:continue
            dish=ia if ia>=4 else ib
            if dish>=4 and (c.startswith(dish_rail) or d.startswith(dish_rail)):
                self.dish_support[dish-4]+=abs(impulse[2])/H
            if 2 in (ia,ib) and abs(normal[2])>.8 and (c.startswith('/World/Scullery/') or d.startswith('/World/Scullery/')):
                self.brush_basin_N+=abs(impulse[2])/H
            if (ia==0 and ib==1) or (ia==1 and ib==0):self.board_pair_N+=abs(impulse[2])/H
            tuft=self.tufts.get(c) or self.tufts.get(d)
            amber=tuft is not None
            if amber:index,foot,offset=tuft
            if amber and abs(normal[2])>.6:
                self.tip_z[index]=float((np.asarray(pt)-p.p[2])@p.rot[2,:,2])
            if 2 in (ia,ib) and dish>=4:
                self.touch_N+=J/H
                if amber:
                    spread=self.brush_g*(-np.expm1(-J*4.))
                    self.brush_g-=spread;self.dish_g+=spread
                    self.history.append(['dish oil',float(spread),pt])
            for i,k in enumerate(BOARDS):
                if i not in (ia,ib):continue
                if c.startswith(rack_root) or d.startswith(rack_root):
                    self.rack_support[i]+=abs(impulse[2])/H
                    self.rack[i]=self.rack_support[i]>.05
                if not amber:continue
                rboard=p.rot[i];rbrush=p.rot[2];contact=np.asarray(pt)
                loc=(contact-p.p[i])@rboard
                face=int(loc[2]<0)
                v=p.v[2]-p.v[i]+np.cross(p.w[2],contact-p.p[2])-np.cross(p.w[i],contact-p.p[i])
                slip=v@rboard[:,:2]
                # Nylon compressed at the bristle collider, shear work mu times normal load times slip.
                work=.48*J*np.linalg.norm(slip)
                brush_slip=v@rbrush[:,:2]
                self.bend+=np.r_[np.clip(-brush_slip*.004,-.0015,.0015),min(.0006,J/H*.00035)]
                self.bend=np.clip(self.bend,[-.0028,-.0028,0],[.0028,.0028,.0012])
                self.work[i]+=work;self.brush_power+=work/H
                centre=(p.p[2]-p.p[i]+rbrush[:,1]*offset)@rboard
                dist=np.abs(XY-centre[:2])
                span=.009 if foot=='ChannelTips' else .016
                weight=np.clip((.036-dist[:,0])/.011,0,1)*np.clip((span-dist[:,1])/.006,0,1)
                # A flange contact on the flat wood cannot remove mass in a recessed channel.
                groove=c in self.channel_floors or d in self.channel_floors
                if not groove or foot!='ChannelTips':
                    weight[GROOVE]=0.
                else:
                    weight[GROOVE & (XY[:,1]*loc[1]<=0)]=0.
                removed=self.oil[i,face]*(-np.expm1(-700*work*weight*self.accessed))
                normal_load=J/H
                contact_share=weight/max(1.,weight.sum())
                sensible=contact_share*min(.85,.26*normal_load)*(p.temps[2]-self.surface_C[i,face])*H
                self.surface_C[i,face]+=(sensible+.45*work*contact_share)/self.cell_capacity
                p.temps[2]+=(-sensible.sum()+.55*work)/self.brush_capacity
                self.oil[i,face]-=removed;self.brush_g+=removed.sum()
                if removed.sum()>1.e-8:self.history.append(['brush',i,face,float(removed.sum()),work,foot,loc.tolist(),float(removed[GROOVE].sum())])
        for j,capacity in enumerate((.388*820,.223*840)):
            if self.dish_support[j]>.03:
                p.temps[4+j]+=.52*(21.8-p.temps[4+j])*H/capacity
        self.max_dish_N=max(self.max_dish_N,self.touch_N)
    def route(self,p,dt):
        rot=p.rot
        self.hit=[];self.history=[];launch=[]
        for j,(tip,q) in enumerate(zip(TIPS,p.step_flow)):
            vol=q*dt
            if vol<=0:continue
            hit_z=FLOOR[j];hit=None
            for i in range(2):
                n=rot[i,:,2]
                if abs(n[2])<.12:continue
                face=int(n[2]<0)
                z=p.p[i,2]+(.007*(1-2*face)-(tip[:2]-p.p[i,:2])@n[:2])/n[2]
                if not hit_z<z<tip[2]:continue
                pt=np.r_[tip[:2],z]
                local=(pt-p.p[i])@rot[i]
                if np.all(np.abs(local[:2])<[.1145,.0665]):hit=(i,face,local);hit_z=z
            self.impact_z[j]=hit_z
            splash=vol*(.04 if hit else .012)
            impact=np.r_[tip[:2],hit_z+.001]
            speed=np.r_[self.rng.uniform(-.55,.55,2),self.rng.uniform(.35,.95)]
            launch.append([*impact,*speed,splash,j,p.supply[j],-1,p.time-.5*dt])
            self.history.append(['jet splash',j,splash,impact.tolist(),speed.tolist()])
            if hit:
                i,face,local=hit
                self.hit.append([j,i,face,vol,local.tolist()])
                if j==1:self.rinse[i,face]+=vol
                w=np.exp(-np.minimum(90,np.sum(((XY-local[:2])/[.043,.029])**2,axis=1)));w/=w.sum()
                m=vol-splash
                mass=self.wet[i,face];temperature=self.film_C[i,face]
                added=w*m
                temperature[:]=(mass*temperature+added*p.supply[j])/(mass+added)
                mass+=added
            else:self.sump[j]+=vol-splash
        # Capillary film moves to the two lower corners. Track every parcel to a sink or tray.
        for i in range(2):
            normal=rot[i,:,2];slope=np.sqrt(max(0.,1.-normal[2]**2))
            local_g=-rot[i,2,:2]
            for face in range(2):
                wet=self.wet[i,face]
                if not wet.any():continue
                water_C=self.film_C[i,face];wood_C=self.surface_C[i,face]
                water_capacity=4.184*wet
                equivalent=self.cell_capacity*water_capacity/(self.cell_capacity+water_capacity)
                wetted_fraction=-np.expm1(-wet/.12)
                conductance=550.*(.229*.133/len(XY))*wetted_fraction
                exponent=np.divide(-conductance*dt,equivalent,out=np.zeros_like(wet),where=equivalent>0)
                heat=equivalent*(water_C-wood_C)*(-np.expm1(exponent))
                wood_C+=heat/self.cell_capacity
                water_C-=np.divide(heat,water_capacity,out=np.zeros_like(wet),where=water_capacity>0)
                excess=np.maximum(0.,wet-.12)
                shed=excess*(-np.expm1(-dt*(2.4+9*slope)))+np.minimum(wet,.12)*(-np.expm1(-dt*(.07+1.8*slope)))
                m=shed.sum()
                if m<=1.e-8:continue
                wet-=shed
                direction=int(abs(local_g[1])>abs(local_g[0]))
                across=1-direction
                for sign in (-1,1):
                    subset=(XY[:,across]*sign)>0
                    volume=shed[subset].sum()
                    local=np.zeros(3)
                    local[direction]=np.copysign((.113,.065)[direction],local_g[direction])
                    local[across]=np.average(XY[subset,across],weights=shed[subset]) if volume>0 else 0.
                    local[2]=.007*(1-2*face)
                    pt=p.p[i]+rot[i]@local
                    if volume>0:
                        self.edge_out[i,face,int(sign>0)]+=volume
                        edge_velocity=p.v[i]+np.cross(p.w[i],pt-p.p[i])
                        pt=pt-.5*dt*edge_velocity
                        speed=edge_velocity+[0,0,-.08]
                        temperature=float(np.average(water_C[subset],weights=shed[subset]))
                        emitter=4*i+2*face+int(sign>0)
                        launch.append([*pt,*speed,volume,int(pt[0]>-.4),temperature,emitter,p.time-.5*dt])
                        self.history.append(['edge',i,face,sign,volume,pt.tolist(),speed.tolist(),temperature])
                self.drain[i,face]+=m
            exchange=.13*(p.temps[i]-self.surface_C[i])*dt
            self.surface_C[i]+=exchange/self.cell_capacity
            p.temps[i]-=exchange.sum()/self.core_capacity
            ex,ey=np.abs(rot[i,:2,:])@np.array([.1145,.0665,.007])
            x,y=p.p[i,:2]
            clean=x+ex>=-.12 and x-ex<=1.318 and y+ey>=-1.905 and y-ey<=-1.206
            if clean and not self.crossed[i] and self.oil[i].sum()>.03:self.crossings+=1
            self.crossed[i]=clean
        if launch:self.flights=np.concatenate((self.flights,np.asarray(launch)))
        self.land(p,rot,dt)
    def land(self,p,rot,dt):
        f=self.flights
        if not len(f):return
        old=f[:,:3].copy()
        # Fresh flux represents the midpoint of its emission interval.
        interval=np.clip(p.time-f[:,10],0.,dt)
        displacement=f[:,3:6]*interval[:,None]
        displacement[:,2]-=.5*9.81*interval**2
        f[:,:3]+=displacement;f[:,5]-=9.81*interval
        pos=f[:,:3];active=np.ones(len(f),dtype=bool)
        for i,(radius,height) in enumerate(((.102,.052),(.044,.18))):
            # Interpolate to the actual oriented rim plane within this substep.
            normal=rot[4+i,:,2];origin=p.p[4+i]+height*normal
            d0=(old-origin)@normal;d1=(pos-origin)@normal
            hits=np.flatnonzero(active & (d0>=0) & (d1<=0) & (d0>d1))
            if not len(hits):continue
            point=old[hits]+displacement[hits]*(d0[hits]/(d0[hits]-d1[hits]))[:,None]
            inside=np.linalg.norm(point-origin,axis=1)<=radius
            for idx,at in zip(hits[inside],point[inside]):
                volume=f[idx,6];self.dishwater[i]+=volume;active[idx]=False
                portion=float(d0[idx]/(d0[idx]-d1[idx]))
                self.history.append(['dish splash',i,volume,at.tolist(),float(np.linalg.norm(f[idx,3:6])),1-(1-portion)*interval[idx]/dt])
        x,y,z=pos.T;oldz=old[:,2]
        receivers=np.full(len(f),-1,dtype='i1')
        for sink,(ax,bx,ay,by,cx,dx,cy,dy) in enumerate((
            (-1.824,-1.23,-2.777,0,-1.660,-1.288,-1.101,-.332),
            (-.12,1.318,-1.905,-1.206,.657,1.054,-1.709,-1.325))):
            station=active & (x>=ax)&(x<=bx)&(y>=ay)&(y<=by)
            if not station.any():continue
            bowl=(x>=cx)&(x<=dx)&(y>=cy)&(y<=dy)
            basin=station & bowl & (z<=FLOOR[sink])
            wall=station & ~bowl & (z<.914) & (oldz<.914) & (abs(x-TIPS[sink,0])<.215) & (abs(y-TIPS[sink,1])<.40)
            pad=station & ~bowl & (abs(x-RACK[0])<=.0955) & (abs(y-RACK[1])<=.095) & (oldz>=.920) & (z<=.920)
            deck=station & ~bowl & ~pad & (oldz>=.914) & (z<=.914)
            self.sump[sink]+=f[basin|wall,6].sum()
            self.tray+=f[pad,6].sum();self.counter[sink]+=f[deck,6].sum()
            receivers[basin]=0;receivers[wall]=1;receivers[pad]=2;receivers[deck]=3
        floor=active & (receivers<0) & (z<=0)
        receivers[floor]=4;self.floor_ml+=f[floor,6].sum()
        names=('basin','basin wall','rack pad','counter','floor')
        for idx in np.flatnonzero(receivers>=0):
            code=receivers[idx];receiver=names[code];volume,j,temperature=f[idx,6:9]
            level=(FLOOR[0] if pos[idx,0]<-.4 else FLOOR[1],pos[idx,2],.920,.914,0.)[code]
            portion=float(np.clip((level-oldz[idx])/displacement[idx,2],0,1)) if displacement[idx,2] else 1.
            point=old[idx]+portion*displacement[idx]
            self.history.append(['landing',int(j),receiver,volume,point.tolist(),float(np.linalg.norm(f[idx,3:6])),1-(1-portion)*interval[idx]/dt])
            if code<2:continue
            level=(.920,.914,0.)[code-2]
            self.deposit_version+=1
            key=(receiver,round(point[0]/.012),round(point[1]/.012))
            previous=self.deposits.get(key)
            if previous is None:self.deposits[key]=[np.r_[point[:2],level+.0002],volume,temperature]
            else:
                previous[2]=(previous[2]*previous[1]+temperature*volume)/(previous[1]+volume)
                previous[1]+=volume
        self.flights=f[active & (receivers<0)]
    def step(self,p,events):
        self.route(p,H);self.contacts(p,events)
    def values(self,p):
        tilt=np.degrees(np.arccos(np.clip(np.abs(p.r.as_matrix()[:2,2,2]),0,1)))
        near=np.array([np.linalg.norm(p.p[i+4,:2]-np.array(DRY[i])[:2])<.030 and abs(p.p[i+4,2]-DRY[i][2])<.005 for i in range(2)])
        clearance=min((np.linalg.norm(p.p[4+i,:2]-TIPS[1,:2])-r-.12)*1000 for i,r in enumerate([.104,.044]))
        # Project both oriented boxes on their mutual normal for surface-to-surface spacing.
        axis=p.r[0].apply([0,0,1]);extent=np.abs(p.r.as_matrix()[:2].transpose(0,2,1)@axis)@[.1145,.0665,.007]
        spacing=abs((p.p[1]-p.p[0])@axis)-sum(extent)
        return dict(min_board_oil_g=self.oil.sum((1,2)).min(),max_board_oil_g=self.oil.sum((1,2)).max(),
            groove_oil_g=self.oil[:,:,GROOVE].sum(),min_brush_work_J=self.work.min(),min_clean_rinse_ml=self.rinse.sum(1).min(),
            board_spacing_mm=spacing*1000,min_board_tilt_deg=min(tilt),rack_contacts=sum(self.rack),
            dishes_water_ml=self.dishwater.sum(),dish_dry_clearance_mm=clearance if near.all() and np.all(self.dish_support>.03) else 0.,
            dirty_brush_dish_N=self.max_dish_N,greasy_crossings=self.crossings)
    def sample(self):
        return dict(oil_g=self.oil,wet_ml=self.wet,brush_g=self.brush_g,dish_oil_g=self.dish_g,surface_C=self.surface_C,film_C=self.film_C,
            sump_ml=self.sump,rack_runoff_ml=self.tray,counter_ml=self.counter,floor_ml=self.floor_ml,airborne_ml=self.flights[:,6].sum(),water_packets=self.flights,work_J=self.work,rinse_ml=self.rinse,
            draining_ml=self.drain,edge_out_ml=self.edge_out,dish_support_N=self.dish_support,rack_support_N=self.rack_support,brush_basin_N=self.brush_basin_N,dish_ml=self.dishwater,dirty_brush_peak_N=self.max_dish_N,jet_hit=self.hit)
