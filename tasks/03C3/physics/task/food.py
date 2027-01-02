"""Lagrangian food parcels, free-surface pressure and pan/utensil boundary coupling."""
import numpy as np
from grid import smooth_mass, DX, N, pressure, flight, gather
from scipy.spatial.transform import Rotation
from plan import *
from garnish import leaf_floor,leaf_contact
from containment import CupPacking

def grid_index(p):
    return np.clip(np.rint(p[:,:2]/DX).astype(int)+N//2,0,N-1)
class Food:
    def __init__(self):
        rng=np.random.default_rng(303); self.rng=rng
        self.kind=[]; self.vessel=[]; self.mass=[]; self.off=[]; self.egg=[]
        def lot(name,cup,g,count,off,egg=-1):
            weight=rng.uniform(.76,1.23,count);self.mass.extend(weight/weight.sum()*g*.001)
            self.kind.extend([name]*count);self.vessel.extend([cup]*count);self.egg.extend([egg]*count);self.off.extend(off)
        for cup,(_,_,r,h,lots) in CUPS.items():
            for name,g,count in lots:
                a=rng.uniform(0,2*np.pi,count);d=np.sqrt(rng.random(count))*.86*r
                z=rng.uniform(.12,.77,count)*h
                lot(name,cup,g,count,np.column_stack((d*np.cos(a),d*np.sin(a),z)))
        for i in range(4):
            n=34;v=rng.normal(size=(n,3));v/=np.linalg.norm(v,axis=1)[:,None]
            lot('white','Egg'+str(i),WHITE_G[i],n,v*[.017,.019,.015],i)
            lot('yolk','Egg'+str(i),YOLK_G[i],1,[[.0005,-.001,.001]],i)
        self.off=np.array(self.off);self.kind=np.array(self.kind);self.egg=np.array(self.egg)
        self.mass=np.array(self.mass);self.issued=self.mass.copy()
        self.vessel=np.array(self.vessel);self.bound=np.ones(len(self.mass),bool)
        self.rel_v=np.zeros_like(self.off);self.p=np.zeros_like(self.off);self.v=np.zeros_like(self.p)
        self.T=np.full(len(self.p),AMBIENT);self.core=self.T.copy();self.phase=np.zeros_like(self.T)
        self.film=np.zeros_like(self.T);self.on_pan=np.zeros_like(self.bound);self.floor=self.film.copy()
        self.white=self.kind=='white';self.yolk=self.kind=='yolk';self.leaf=self.kind=='leaf'
        # The existing nominal response at 17 g scales with diffusion length squared.
        self.core_rate=np.full(len(self.p),.033)
        self.core_rate[self.yolk]=.0043*(.017/self.issued[self.yolk])**(2./3.)
        self.tom=np.char.startswith(self.kind,'tomato');self.juice=np.char.startswith(self.kind,'juice')
        self.aromatic=np.isin(self.kind,['onionA','onionB','garlic','chilli','stalk'])
        self.sauce=self.egg<0;self.base=self.sauce & ~self.leaf
        self.liquid=np.isin(self.kind,['oil','juiceA','juiceB','white'])
        self.thick=self.mass**(1/3)*.033;self.thick[self.yolk]=.019
        self.theta=rng.uniform(0,2*np.pi,len(self.mass));self.shape=rng.uniform(.82,1.2,(len(self.mass),3))
        self.leaf_radius=np.cbrt(self.mass/1000)*1.68*np.sqrt(self.shape[:,0]*self.shape[:,1])
        self.leaf_impulse=np.zeros((len(self.mass),2))
        self.thick[self.leaf]=.00042
        self.caught=np.zeros_like(self.bound);self.spoonlocal=np.zeros_like(self.p)

        self.panT=AMBIENT;self.spoonT=AMBIENT;self.lidT=AMBIENT;self.plateT=np.array([AMBIENT,AMBIENT])
        self.breadT=np.full(4,AMBIENT+10);self.surface=np.zeros((N,N));self.soft=np.zeros_like(self.T)
        self.clocks={};self.last_evap=0.;self.evap_power=0.;self.impact=0.;self.scrape=0.;self.pour=0.
        self.reaction=np.zeros(3);self.last_spoon=None;self.opened=np.zeros(4,bool);self.gap=np.zeros(4)
        self.fracture_work=np.zeros(4);self.crack_event=0.;self.dip_load=0.;self.flare=np.zeros_like(self.T)
        self.support=np.full(len(self.mass),4) # 0 pan, 1/2 plates, 3 board, 4 reserve, 5 spoon, -1 ballistic
        self.heights={};self.last_spoon=None;self.sliding=np.zeros_like(self.p)
        self.wick=np.zeros_like(self.mass);self.wickT=self.T.copy()
        self.bread_force=np.zeros(3);self.bread_moment=np.zeros(3)
        self.drag=np.zeros(3);self.moment=np.zeros(3)
        self.skin_broken=np.zeros_like(self.bound);self.dent=np.zeros_like(self.mass)
        self.contact_depth=0.;self.normal_N=0.;self.tip=np.zeros(3)
        self.last_bp=None;self.last_vel=np.zeros(3);self.prev_clearance=np.full(len(self.p),-1.);self.prev_wood=self.prev_clearance.copy()
        a=np.arange(39,58)*2*np.pi/96
        x,y=crumb_outline(0,a)
        self.crumb=np.stack([x,y,crumb_bottom(x)],1)
        self.wet_origin=np.zeros_like(self.p)
        self.events=[]
        self.packing=CupPacking(self)
        # Per-parcel vessel constants. Index only still-contained material.
        self.cups=np.array([CUPS[k][2:4]+(k.startswith("Can"),) if k in CUPS else (0.,1.,0.) for k in self.vessel])
        self.cup_index=np.array([list(CUPS).index(k) if k in CUPS else -1 for k in self.vessel])
        self.egg_mid=np.zeros((4,3))
        self.strata=.32+.42*np.sin(self.theta)**2
        self.water=self.juice|self.tom|self.aromatic|self.white
        self.conductance=np.where(self.yolk,.018,np.where(self.white,.042+.025*(.5+.5*np.sin(self.theta)),.055))
        self.egg_groups=[np.flatnonzero(self.egg==i) for i in range(4)]
        self.lots={name:self.kind==name for name in np.unique(self.kind)}
    def issue(self,body):
        for cup in CUPS:
            ix=self.vessel==cup; pos,rot,_=body[cup];self.packing.rot[cup]=rot;self.p[ix]=pos+self.off[ix]@rot.T
        for i in range(4):
            ix=self.egg==i
            mid=(body[f'Shell{i}0'][0]+body[f'Shell{i}1'][0])/2
            self.egg_mid[i]=mid;self.p[ix]=mid+self.off[ix]
    def containers(self,body,h):
        ids=np.flatnonzero(self.bound & self.sauce)
        if len(ids):
            # One vectorised contact pass. Keep each cup's own angular
            # velocity, support profile, footprint, lip and released mass.
            rot=np.array([body[c][1] for c in CUPS])
            lv=self.rel_v[ids];q=self.off[ids]
            lv+=(-9.81*rot[:,2]*h)[self.cup_index[ids]]
            lv*=np.exp(-h*3.5);q+=lv*h
            level=self.packing.rest[ids]
            floor=q[:,2]<level;q[floor,2]=level[floor];lv[floor,2]=np.maximum(0,lv[floor,2])
            radius,rim,tin=self.cups[ids].T
            bottom=q[:,2]-self.packing.half[ids]
            wall=np.where(tin,.95,.65+.29*np.clip((bottom-.006)/(rim-.006),0,1))
            room=radius*wall*np.cos(np.pi/72)-.00025-self.packing.radius[ids]
            if (room<=0).any():raise ValueError("No radial clearance")
            d=np.hypot(q[:,0],q[:,1]);hit=d>room
            if hit.any():
                normal=q[hit,:2]/d[hit,None]
                q[hit,:2]=normal*room[hit,None]
                lv[hit,:2]-=normal*np.maximum((lv[hit,:2]*normal).sum(1,keepdims=True),0)
            self.off[ids]=q;self.rel_v[ids]=lv
            for cup,group in self.packing.groups.items():
                ix=group[self.bound[group]]
                if not len(ix):continue
                pos,r,vel=body[cup];self.packing.rot[cup]=r
                arm=self.off[ix]@r.T
                self.p[ix]=pos+arm
                v=vel[:3]+self.rel_v[ix]@r.T
                x,y,z=arm.T;wx,wy,wz=vel[3:]
                v[:,0]+=wy*z-wz*y;v[:,1]+=wz*x-wx*z;v[:,2]+=wx*y-wy*x
                self.v[ix]=v
                freed=ix[self.off[ix,2]-self.packing.half[ix]>CUPS[cup][3]]
                self.bound[freed]=False;self.pour+=float(self.mass[freed].sum())/h
        for i in range(4):
            left,right=body[f'Shell{i}0'],body[f'Shell{i}1']
            mid=(left[0]+right[0])/2; gap=max(0,np.linalg.norm(right[0]-left[0])-.02)
            self.gap[i]=gap
            if not self.opened[i] and gap>.0048:
                self.opened[i]=True;self.crack_event+=self.fracture_work[i]
            group=self.egg_groups[i];ix=group[self.bound[group]]
            self.egg_mid[i]=mid;self.p[ix]=mid+self.off[ix];self.v[ix]=(left[2][:3]+right[2][:3])/2
            if self.opened[i] and len(ix):
                width=np.where(self.yolk[ix],.030,.002+np.abs(self.off[ix,1])*1.2)
                self.bound[ix[gap>width]]=False
    def heat(self,body,h,clock,label):
        dt=h*clock; self.clocks[label]=self.clocks.get(label,0)+dt
        lid=body['Lid'][0];covered=np.linalg.norm(lid[:2])<.019 and .047<lid[2]<.077
        on=self.on_pan & ~self.caught
        water=self.water
        t=self.T; loss=np.clip((t-88)/12,0,1)*self.mass*np.where(self.juice,.0019,.00040)*(0.12 if covered else 1)*dt
        loss=np.where(on&water,np.minimum(np.maximum(0,self.mass-.49*self.issued),loss),0)
        self.mass-=loss;self.last_evap+=loss.sum();self.evap_power+=loss.sum()*2257000/dt
        if label in ('raw','release','serve','bread','dip','present','inspect','uncover') or (label=='pour' and self.opened.all()):power=0.
        else:
            # Low heat begins with the cover. This is a feedback controller on
            # measured pan temperature. No food temperatures are prescribed.
            target=84. if label in ('poach','cover') else (107. if label in ('open','well') else 148.)
            power=np.clip((target-self.panT)*95,0,1550)
        bulk=on & self.base
        bulkT=np.average(t[bulk],weights=self.mass[bulk]) if bulk.any() else self.panT
        k=self.conductance
        boundary=np.where(self.egg>=0,bulkT,self.panT)
        delta=np.where(on,k*(boundary-t),-.0018*(t-AMBIENT))*dt
        q=np.sum((delta*self.mass*3700)[on&self.base])
        # Equal and opposite sensible heat from the sauce into the eggs.
        eggQ=np.sum((delta*self.mass*3700)[on & (self.egg>=0)])
        if bulk.any():delta[bulk]-=eggQ/(3700*self.mass[bulk].sum())
        t+=delta-loss*2257000/(self.mass*3700)
        self.panT+=((power-3.2*(self.panT-AMBIENT))*dt-q)/525
        self.core+=(t-self.core)*(1-np.exp(-dt*self.core_rate))
        self.phase+= (1-self.phase)*(1-np.exp(-np.maximum(0,(np.where(self.yolk,self.core,t)-np.where(self.yolk,65,59)))*np.where(self.yolk,.0018,.0022)*dt))
        self.soft+=(1-self.soft)*(1-np.exp(-np.maximum(0,t-62)*.00055*dt))
        self.thick[self.yolk]=.018-.008*np.clip(self.flare[self.yolk],0,1)
        self.lidT+=( (bulkT if covered else AMBIENT)-self.lidT)*(1-np.exp(-dt*(.018 if covered else .003)))
        for j,c in enumerate(PLATES):
            ix=self.support==j+1
            heat=np.sum((t[ix]-self.plateT[j])*self.mass[ix]*.011*3700)*dt
            t[ix]-=(t[ix]-self.plateT[j])*.011*dt;self.plateT[j]+=heat/335
        self.breadT+=(AMBIENT-self.breadT)*.0004*h
    def layers(self,mask,local):
        sauce=mask & self.base
        white=mask & self.white
        a=smooth_mass(local[sauce],self.mass[sauce],2.8)
        w=smooth_mass(local[white],self.mass[white],1.9) if white.any() else np.zeros_like(a)
        return a,w

    def free_surface(self):
        # Column depths, from the layers actually at rest on each support.
        f=self.p
        fields=[]
        for j,c in enumerate(([0.,0.],*PLATES)):
            ix=self.support==j
            if j and not ix.any():
                fields.extend((None,None))
                continue
            local=f[:,:2]-c if j else f[:,:2]
            a,w=self.heights[j]=self.layers(ix,local)
            if not j:self.surface=a
            fields.extend((a,w))
        floor,vessel,base,white=gather(f,PLATES,R,fields)
        plate=(vessel==1)|(vessel==2)
        if plate.any():floor[plate]=dish_z(floor[plate])
        # Whites are a spreading phase above the sauce, yolks sag into the albumen.
        height=np.where(self.white,base+.35*white,np.where(self.yolk,base+.64*white,
               np.where(self.leaf,base+white,base*self.strata)))
        level=floor+height
        if np.any(self.leaf & ~self.bound):leaf_floor(self,level,vessel)
        return level,vessel,base,white

    def spoon_contact(self,body,h,depth,white):
        pos,rot,vel=body['Spoon']
        self.reaction[:]=0;self.drag[:]=0;self.moment[:]=0
        local=(self.p-pos)@rot
        x,y,z=local.T
        fill=(x/SX)**2+(y/SY)**2
        height=bowl_height(x,y)
        free=(self.support==0)&~self.bound
        # The open leading edge crosses a column of reduced sauce. Trace it
        # at the pan bed, not at the top of the column (which may bear a leaf).
        forward=-(vel[:3]@rot)[0]
        load=np.zeros(len(x),bool)
        if self.last_spoon is not None and rot[2,2]>.969 and forward>.005:
            bed=self.p.copy();bed[:,2]=.001
            q=(bed-pos)@rot
            span=SX*np.sqrt(np.maximum(0,1-(q[:,1]/SY)**2))
            lip=(pos[2]-span*rot[2,0]+q[:,1]*rot[2,1]+bowl_height(-span,q[:,1])*rot[2,2])
            pp,pr=self.last_spoon
            old=(bed-pp)@pr
            prev=old[:,0]+SX*np.sqrt(np.maximum(0,1-(old[:,1]/SY)**2))
            crossed=(prev<0)&(q[:,0]>=-span)&(span>0)&(q[:,0]<span)
            # Only material supported above a submerged lip can ride over it.
            column=.001+depth+white
            load=free & crossed & (lip>=.001)&(lip<column)&(lip<self.p[:,2])
            if load.any():
                ids=np.flatnonzero(load)
                self.events.append(dict(edge_ids=ids,lip_z_m=lip[ids],column_z_m=column[ids],
                                    added_g=1000*self.mass[ids].sum(),forward_m_s=forward))
                self.caught[load]=True;self.support[load]=5
                self.spoonlocal[load,:2]=q[load,:2]
                self.spoonlocal[load,2]=np.maximum(self.thick[load],self.p[load,2]-lip[load])
                self.sliding[load]=0
        # When a column splits at the leading edge its upper layers can
        # be in free fall for a substep. Resolve their swept underside
        # against the bowl and the mass resting on it, also during lift.
        bearing=self.caught & self.base
        atop=self.caught & self.white
        ii,jj=grid_index(local).T
        a=smooth_mass(self.spoonlocal[bearing],self.mass[bearing],2.8)[ii,jj] if bearing.any() else np.zeros(len(x))
        w=smooth_mass(self.spoonlocal[atop],self.mass[atop],1.8)[ii,jj] if atop.any() else np.zeros(len(x))
        fill_height=np.where(self.white,a+.35*w,np.where(self.yolk,a+.64*w,
                    np.where(self.leaf,a+w+.001,a*self.strata)))
        wood=z-height-self.thick
        clearance=wood-fill_height
        wood_hit=(self.prev_wood>=0)&(wood<=0)
        surface_hit=(self.prev_clearance>=0)&(clearance<=0)&(wood>0)&(self.support==-1)
        # Contact is one-sided. A particle can enter the cavity across
        # the upper face only by falling or by the blade rising under it.
        strike=(~self.bound & ~self.caught & (fill<1)&(rot[2,2]>.969)&
                (wood_hit|surface_hit)&((vel[2]>.002)|(self.v[:,2]<vel[2]-.002)))
        self.prev_clearance=clearance
        self.prev_wood=wood
        if strike.any():
            self.caught[strike]=True;self.support[strike]=5
            self.spoonlocal[strike]=local[strike]
            self.spoonlocal[strike,2]=self.thick[strike]+np.where(wood_hit[strike],0,fill_height[strike])
            self.sliding[strike]=0
            self.events.append(dict(impact_ids=np.flatnonzero(strike),gap_m=clearance[strike],
                                    added_g=1000*self.mass[strike].sum()))
            load|=strike
        self.last_spoon=(pos.copy(),rot.copy())
        # Wood back presses the viscous bed while edge-down. Its projected
        # velocity and immersion limit displacement. No lifting from below.
        touch=(free & ~load & (fill<1) & (rot[2,2]<.969) &
               (z+self.thick>=height-.0035)&(z-self.thick<height+.0035))
        # In a partly tilted bowl the low edge indents the continuous
        # sauce, not just the discrete parcel centres. Resolve lateral
        # squeeze flow around the lowest point on the wooden back. The
        # pressure footprint contracts as the wood emerges on withdrawal.
        edge=pos+rot@np.array([-SX,0.,bowl_height(-SX,0.)-.0055])
        press=(.50<rot[2,2]<.90 and edge[2]<.045 and np.linalg.norm(edge[:2])<R)
        if press:
            delta=self.p[:,:2]-edge[:2]
            radius=np.linalg.norm(delta,axis=1)
            immersion=np.maximum(0.,.001+depth-max(.001,edge[2]))
            # Effective curvature of the projected bowl across the back.
            overlap=immersion-radius**2/(2*SY)
            squeeze=(free & self.base & ~load & (overlap>0.) & (radius<.036))
            touch|=squeeze
        if touch.any():
            arm=self.p[touch]-pos;rel=vel[:3]+np.cross(vel[3:],arm)-self.v[touch]
            n=arm[:,:2].copy();n/=np.maximum(.0001,np.linalg.norm(n,axis=1))[:,None]
            push=np.maximum(0,(n*rel[:,:2]).sum(1)-rel[:,2]*.4)
            dv=n*np.minimum(.25,.12+push)[:,None]
            if press:
                lateral=delta[touch]/np.maximum(.0001,radius[touch,None])
                speed=np.maximum(0,(self.v[touch,:2]*lateral).sum(1))
                rate=np.maximum(0.,overlap[touch])*(22.+30.*np.maximum(0.,-rel[:,2]))
                dv=lateral*np.clip(rate-speed,0.,.28)[:,None]
                moving=np.linalg.norm(dv,axis=1)>0
                if moving.any():
                    ids=np.flatnonzero(touch)[moving]
                    self.events.append(dict(press_ids=ids,edge_m=edge,
                            squeeze_Ns=np.sum(self.mass[ids]*np.linalg.norm(dv[moving],axis=1))))
            self.v[touch,:2]+=dv
            impulse=self.mass[touch,None]*dv
            self.drag[:2]-=impulse.sum(0)/h
            self.scrape+=np.linalg.norm(impulse,axis=1).sum()/h
        ids=np.flatnonzero(self.caught)
        if len(ids):
            co=self.spoonlocal[ids].copy()
            v=self.sliding[ids].copy()
            # In the bed the bowl advances under the material against the
            # surrounding pressure. Once clear, gravity and wall friction govern slip.
            in_bed=(pos[2]<.019 and rot[2,2]>.969)
            if in_bed:
                v[:,0]=max(0.,forward)*.985
                v[load[ids]]=0
            else:
                g=-9.81*rot[2]
                slope=np.column_stack((.020*np.maximum(0,co[:,0])/SX**2+.002*co[:,0]/SX**2,.022*co[:,1]/SY**2))
                tangent=g[:2]+g[2]*slope
                static=.31*abs(g[2])
                slip=np.maximum(0,1-static/np.maximum(1.e-6,np.linalg.norm(tangent,axis=1)))
                v[:,:2]+=h*tangent*slip[:,None]
                v*=np.exp(-h*12.)
            # The load settles onto the local free surface as the
            # underlying sauce moves. The relative height is measured
            # from the curved wooden surface, never from the pan floor.
            target=self.thick[ids]+fill_height[ids]
            if not in_bed:co[:,2]+=np.clip(target-co[:,2],-.003,.003)
            co+=h*v
            self.sliding[ids]=v;self.spoonlocal[ids]=co
            out=(co[:,0]/SX)**2+(co[:,1]/SY)**2>1
            localp=co.copy()
            localp[:,2]+=bowl_height(co[:,0],co[:,1])
            arm=localp@rot.T
            self.p[ids]=pos+arm
            new_v=vel[:3]+np.cross(vel[3:],arm)+v@rot.T
            # Attached inertia and weight are applied through the native
            # mass tensor. Exchange only changes of relative momentum here.
            accel=(vel[:3]-self.last_vel)/h
            forces=self.mass[ids,None]*([0,0,-9.81]-(new_v-self.v[ids])/h)
            self.reaction=forces.sum(0)
            self.moment=np.cross(arm,forces).sum(0)
            self.drag+=self.reaction+self.mass[ids].sum()*(accel+[0,0,9.81])
            self.v[ids]=new_v
            if out.any():
                lost=ids[out]
                self.support[lost]=-1;self.caught[lost]=False
                self.events.append(dict(exit_ids=lost,exit_g=1000*self.mass[lost].sum(),
                                   exit_speed_m_s=v[out,0],exit_z_m=self.p[lost,2]))
        self.last_vel=vel[:3].copy()
        self.reaction[:2]+=0 if not touch.any() else -impulse.sum(0)/h
        return self.caught|touch

    def bread_contact(self,body,h):
        bp,br,bv=body['Bread0']
        self.bread_force[:]=0;self.bread_moment[:]=0;self.contact_depth=0.;self.normal_N=0.
        self.dent*=np.exp(-h*10)
        points=bp+self.crumb@br.T
        self.tip=points[np.argmin(points[:,2])]
        # Sample the actual torn underside contour against a supported dome.
        # A local indentation strains and opens the membrane. Only the film
        # admitted by the compressed crumb pores can leave with the bread.
        for i in np.flatnonzero(self.yolk & ((self.support==1)|(self.support==2))):
            r=points-self.p[i]
            radii=self.yolk_radii(i)
            rho=(r[:,0]/radii[0])**2+(r[:,1]/radii[1])**2
            within=rho<1
            if not within.any():continue
            top=-.7*self.thick[i]+radii[2]*(.5+.5*np.sqrt(np.maximum(0,1-rho)))
            depths=np.where(within,top-r[:,2],0)
            k=int(np.argmax(depths));depth=depths[k]
            if depth<=0:continue
            self.contact_depth=depth;self.tip=points[k]
            arm=points[k]-bp
            v=bv[:3]+np.cross(bv[3:],arm)
            normal=min(.42,24*depth+.042*max(0,-v[2]))
            if normal>.080:self.skin_broken[i]=True
            self.dent[i]=min(.006,depth)
            if self.skin_broken[i]:normal*=.47
            self.normal_N=normal;self.bread_force[2]+=normal
            self.bread_moment+=np.cross(arm,[0,0,normal])
            self.scrape+=normal*(.04+np.linalg.norm(v))
            # Exposed area from wet contour arc length and indentation.
            area=np.sum(np.clip(depths,0,.005))*.002
            capacity=min(.00165,area*.008*1000)
            take=0.
            if self.skin_broken[i]:
                take=max(0,min((capacity-self.wick[i])*(1-np.exp(-8*h)),self.mass[i]-.86*self.issued[i]))
            if take:
                old=self.wick[i]
                self.wick[i]+=take;self.mass[i]-=take
                self.wet_origin[i]=(old*self.wet_origin[i]+take*self.crumb[k])/self.wick[i]
                self.wickT[i]=(old*self.wickT[i]+take*self.T[i])/self.wick[i]
                self.bread_force+=take*(self.v[i]-v)/h
            self.events.append(dict(bread_contact_id=i,depth_m=depth,force_N=normal,uptake_g=take*1000,
                                    tip_xyz=points[k],area_m2=area))
        self.dip_load=float(self.wick.sum())
        if self.dip_load:
            wet=self.wick>0
            arm=self.wet_origin[wet]@br.T
            self.bread_moment+=np.cross(arm,self.wick[wet,None]*[0,0,-9.81]).sum(0)
            q=self.wick[wet]*3700*(self.wickT[wet]-self.breadT[0])*(1-np.exp(-h*.18))
            self.wickT[wet]-=q/(self.wick[wet]*3700)
            self.breadT[0]+=q.sum()/(.028*2500)
        self.last_bp=(bp,br,bv)

    def yolk_radii(self,i):
        sag=np.minimum(1.,self.flare[i])
        return np.cbrt(self.mass[i]/1000)*np.array([.83*(.85+.18*sag),.78*(.85+.18*sag),.85*(1.05-.38*sag)])

    def step(self,body,h,clock,label):
        self.containers(body,h)
        floor,vessel,depth,white=self.free_surface()
        self.floor=floor
        contact=self.spoon_contact(body,h,depth,white)
        free=~(self.bound|self.caught)
        ground=free & (self.support>=0)&(self.support<=3)
        damp=np.where(self.egg>=0,24+95*self.phase,np.where(self.leaf,65,12+25*self.soft))
        self.v[ground,:2]*=np.exp(-h*damp[ground,None])
        pressure(self,h,ground,PLATES)
        if (ground & self.leaf).any():leaf_contact(self,ground,h)
        flight(self,h,free,PLATES)
        land=free & (self.p[:,2]<=floor+self.thick)
        impact=np.maximum(-self.v[land,2],0);self.flare[land]=np.maximum(self.flare[land],impact)
        self.impact+=float((impact*self.mass[land]*(impact>.20)).sum())
        hit=land & self.white & (self.v[:,2]<-.22)&(self.phase<.6)
        self.v[hit,:2]+=np.column_stack((np.cos(self.theta[hit]),np.sin(self.theta[hit])))*np.minimum(.36,-self.v[hit,2,None]*.26)
        # Viscoplastic landing, including tangential momentum absorbed by sauce.
        self.v[land,:2]*=np.where((impact>.24)&~hit[land],.18,1.)[:,None]
        self.p[land,2]=floor[land]+self.thick[land];self.v[land,2]=0.
        self.support[free]=-1;self.support[land]=vessel[land]
        self.on_pan=self.support==0
        self.bread_contact(body,h)
        if contact.any():
            dq=self.mass[contact]*3700*(self.T[contact]-self.spoonT)*(1-np.exp(-.012*h*clock))
            self.T[contact]-=dq/(self.mass[contact]*3700);self.spoonT+=dq.sum()/206
        self.spoonT+=(AMBIENT-self.spoonT)*.0015*h
        self.heat(body,h,clock,label)
    def state(self):
        report={}
        def ledger(i):
            bins=np.bincount(self.support[i]+1,weights=1000*self.mass[i],minlength=7)
            return dict(air_g=bins[0],pan_g=bins[1],plate_g=bins[2:4],board_g=bins[4],
                        remaining_g=bins[5],spoon_g=bins[6],crumb_film_g=self.wick[i].sum()*1000)
        # These index lists retain lot order; masses and temperatures are
        # still read live, including evaporation and the bread transfer.
        if not hasattr(self,'report_indices'):
            self.report_indices={name:np.flatnonzero(mask) for name,mask in self.lots.items()}
        for name,i in self.report_indices.items():
            report[name]=dict(issued_g=1000*self.issued[i].sum(),**ledger(i),
                evaporated_g=1000*(self.issued[i]-self.mass[i]-self.wick[i]).sum(),
                surface_C=float(np.average(self.T[i],weights=self.mass[i])),soft=float(self.soft[i].mean()))
        y=self.yolk
        return dict(lots=report,inventory=ledger(np.ones_like(self.bound)),
            residual_g=1000*(self.issued.sum()-self.mass.sum()-self.last_evap-self.dip_load),
            pan_C=self.panT,spoon_C=self.spoonT,lid_C=self.lidT,plate_C=self.plateT,broken=self.opened,opening_m=self.gap,
            fracture_work_J=self.fracture_work,yolk_xyz=self.p[y],yolk_core_C=self.core[y],yolk_support=self.support[y],
            yolk_remaining_g=1000*self.mass[y],membrane_open=self.skin_broken[y],
            white_set=[self.phase[self.white&(self.egg==j)].mean() for j in range(4)],yolk_set=self.phase[y],
            spoon_load_g=1000*self.mass[self.caught].sum(),bread_adhesion_g=1000*self.dip_load,
            tip_xyz=self.tip,dip_depth_m=self.contact_depth,dip_normal_N=self.normal_N,crumb_C=self.breadT,
            film_C=self.wickT[self.wick>0],bread_reaction_N=self.bread_force,
            plate_food_load_N=[9.81*self.mass[self.support==j].sum() for j in (1,2)])
