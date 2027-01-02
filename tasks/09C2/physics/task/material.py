"""Finite material inventories, measured tool coupling and thermal contact."""
import math
import numpy as np
from .scene import BOWL, CUPS, GROUPS, GRAM, RAD, RACK, PLATE, slot, HALF_X, HALF_Y, HALF_Z, BEVEL
DT=.05
ROOM=22.
G=9.81
EMPTY=-1
FLIGHT=0
SPOON=1
TRAY0=2
TRAY1=3
WIRE=4
BLADE=5
DISH=6
SURFACES=["air","teaspoon","paper_0","paper_1","wire_rack","palette_knife","plate"]
WATER_FRAC=np.array([.14,0,0,.80,.53,.10,0,0,.012])
# Dry plus bound water compartments, in material order. Chip mass follows the
# actual charge, split into exposed and embedded inclusions by volume.
ZONES=('edge','base','core','skin','exposed_chip','embedded_chip')
PASTE=np.array([.205,.19,.47,.135])
WATER=np.array([.124,.115,.678,.083])
CHOC=np.array([.40,.60])
class Batch:
    def __init__(self):
        self.raw=GRAM.copy();self.bowl=np.zeros(9);self.flights=[]
        self.pos=np.zeros((30,3));self.vel=self.pos.copy()
        self.lots=np.zeros((30,9));self.site=np.full(30,EMPTY)
        self.temp=np.full((30,6),ROOM);self.water=np.zeros((30,6))
        self.zone_g=np.zeros_like(self.water)
        self.loose=np.zeros(9);self.bound=np.zeros(9)
        self.mixing_work=np.zeros(9);self.spoon_depth=0.
        self.blade_C=ROOM;self.rack_C=ROOM;self.plate_C=ROOM
        self.contact_N=np.zeros((30,len(SURFACES)))
        self.indent=np.zeros(30);self.friction_J=np.zeros(30)
        self.knife=np.zeros(3);self.heat_dt=DT;self.material_clock=0.
        self.blade_on=np.zeros(30,dtype=bool);self.blade_load_s=np.zeros(30)
        self.peak_indent=np.zeros(30);self.wire_s=np.zeros(30)
        self.contact_log=[]
        self.vapor=np.zeros(30);self.spread=np.zeros(30);self.brown=np.zeros((30,6))
        self.set=np.zeros((30,6));self.melt=np.zeros(30);self.crack=np.zeros(30);self.damage=np.zeros(30)
        self.shear=np.zeros(4);self.oven=ROOM;self.pan=np.full(2,ROOM)
        self.history=[];self.events=[];self.n=0;self.filling=None;self.clock=0.
        self.pick=False;self.mix_mode=0;self.stir_load=np.zeros(3)
        self.flux=0.;self.stream=0.;self.shear_w=0.;self.snap_j=0.
        self.press_n=0.;self.actuator_C=190.
        self.contact_tip=None;self.probe_trace=[];self.probe_job=None
        self.twin=None
        self.weights=1+.055*np.sin(np.arange(30)*2.31)
        self.weights*=GRAM.sum()/self.weights.sum()
        self.oven_seconds=np.zeros(30)
    def net(self):
        return self.lots.sum(1)-self.vapor
    def loads(self):
        # Contact fractions apportion weight once even during shared support.
        norm=self.contact_N.sum(1)
        shares=self.contact_N/np.maximum(norm[:,None],1.e-12)
        grams=self.net()@shares
        result=dict(zip(CUPS,[float(self.raw[g].sum()) for g in GROUPS]))
        result.update(Spoon=grams[SPOON],Blade=grams[BLADE],Tray0=grams[TRAY0],Tray1=grams[TRAY1],
                      CoolingRack=grams[WIRE],Plate=grams[DISH],MixingBowl=self.bowl.sum())
        return result
    def height(self):
        # Approximate fill radius of the tapered 24.6 cm bowl.
        return .006+.083*(self.bowl.sum()/GRAM.sum())**.67
    def radius(self):
        return (.0185+.0075*self.spread)*(np.maximum(self.net(),.001)/26.8)**(1/3)
    def thick(self):
        return (.0205-.009*self.spread)*(np.maximum(self.net(),.001)/26.8)**(1/3)
    def record(self,i,site,impulse):
        old=self.site[i]
        if old!=site:
            event=dict(t=self.clock,material_s=self.material_clock,net_g=float(self.lots[i].sum()-self.vapor[i]),id=int(i+1),before="mixing_bowl" if old<0 else SURFACES[old],
                       after=SURFACES[site],xyz=self.pos[i].copy(),impulse_Ns=float(impulse))
            self.events.append(event);self.history.append(event)
        self.site[i]=site
    def feed(self,xyz,angle,speed):
        for k,group in enumerate(GROUPS):
            name=CUPS[k];r=RAD[k];a=angle[name]
            # The lower lip rotates about the measured X axis. Its discharge
            # goes into free flight even if the vessel misses the mixing bowl.
            remaining=self.raw[group].sum()
            if remaining<1e-9:continue
            if k==5:
                outlet=xyz[name]+[0,0,.002];flow=np.clip((abs(speed[name][0])-.006)*20,0,1) if np.linalg.norm(outlet[:2]-BOWL[:2])<.09 and outlet[2]>BOWL[2]+.106 else 0.
            else:
                side=-np.sign(a)*r
                outlet=xyz[name]+[0,side*np.cos(a)-.86*r*np.sin(a),side*np.sin(a)+.86*r*np.cos(a)]
                flow=np.clip((abs(a)-.67)/.87,0,1)
            amount=min(remaining,DT*(100 if k!=3 else 25)*flow)
            if amount<=0:continue
            g=np.zeros(9);g[group]=amount*self.raw[group]/remaining;self.raw-=g
            self.flights.append([outlet.copy(),np.array(speed[name][:3])*.35,g])
        pending=[]
        for p,v,g in self.flights:
            v[2]-=G*DT;p+=v*DT
            if p[2]<=BOWL[2]+self.height() and np.linalg.norm(p[:2]-BOWL[:2])<.122:
                self.bowl+=g;self.loose+=g;self.stream+=g.sum()/DT
            elif p[2] > .0:pending.append([p,v,g])
            else:raise RuntimeError("ingredient missed receiver: "+str(g))
        self.flights=pending
    def mix(self,p,v):
        rel=p-BOWL;depth=np.clip(self.height()-rel[2]+.005,0,.032)
        self.stir_load=np.zeros(3)
        if self.bowl.sum() and np.linalg.norm(rel[:2])<.1 and depth>0:
            self.stir_load[:2]=-np.clip((95+65*self.bound.sum()/GRAM.sum())*depth*v[:2],-.9,.9)
            self.shear_w=float(-self.stir_load@v[:3]); self.shear[self.mix_mode]+=self.shear_w*DT
            # Finite kneading work per gram of unincorporated material. Stirring
            # air or a stationary spoon cannot emulsify or bind a new addition.
            work=self.shear_w*DT
            if self.bowl[0]>0 and work>0:
                cost=np.array([.00064,.00078,.00078,.00064,.00064,.00088,.00088,.00088,.00077])
                demand=cost*self.loose
                transfer=self.loose*min(1.,work/max(1e-15,demand.sum()))
                self.loose-=transfer;self.bound+=transfer;self.mixing_work+=transfer*cost
    def scoop(self,xyz,angle):
        if not self.pick or self.bound.sum()<1e-9:return
        p=xyz['Spoon']
        self.spoon_depth=BOWL[2]+self.height()-(p[2]-.0015)
        in_food=np.linalg.norm(p[:2]-BOWL[:2])<.085 and self.spoon_depth>0
        if not in_food or abs(angle['Spoon'])>.35:return
        if self.filling is None:
            if self.n>=30:return
            self.filling=self.n;self.n+=1
            self.pos[self.filling]=p+[0,0,.005];self.record(self.filling,SPOON,0)
        i=self.filling;remaining=self.bound.sum()
        if remaining<1e-9:return
        take=min(max(0.,self.weights[i]-sum(self.lots[i])),remaining,DT*130.)
        g=self.bound*(take/remaining);self.bound-=g;self.bowl[:]=self.bound+self.loose;self.lots[i]+=g
        self.zone_g[i,:4]+=g[:8].sum()*PASTE;self.zone_g[i,4:]+=g[8]*CHOC
        self.water[i,:4]+=(g[:8]@WATER_FRAC[:8])*WATER;self.water[i,4:]+=g[8]*WATER_FRAC[8]*CHOC
    def transport(self,xyz,angle,speed):
        self.friction_J.fill(0);self.contact_log=[]
        if not self.n:return
        size=self.radius();kg=self.net()*.001
        self.knife=xyz['Blade'].copy()
        # The palette knife is used level. There is no imposed cookie pose.
        # Compliant underside on steel, unilateral rigid side rails on paper/wires.
        if abs(angle['Blade'])>.001:raise RuntimeError('blade out of level')
        steel_v=speed['Blade'][:3];still=np.zeros(3)
        papers=[(xyz[n],speed[n][:3]) for n in ('Paper0','Paper1')]
        dt=DT/5
        from .batch_ops import Bearing
        checks=Bearing(self,size,kg) if self.n>=10 else None
        for j in range(5):
            u=(j+1)*dt-DT;c=self.knife+u*steel_v
            sheets=[(p+u*v,v) for p,v in papers]
            for i in (checks.residual(c,sheets) if checks else range(self.n)):
                site=self.site[i];p=self.pos[i];v=self.vel[i];m=kg[i]
                load=self.contact_N[i];load.fill(0)
                if site==SPOON and abs(angle['Spoon'])<1.05:
                    target=xyz['Spoon']+speed['Spoon'][:3]*u+[0,0,.002]
                    v[:]=speed['Spoon'][:3]+np.clip(65*(target-p),-.65,.65)
                    p+=dt*v;load[SPOON]=m*G;continue
                foot=.805*size[i]
                x=p[0]+v[0]*dt;y=p[1]+v[1]*dt
                level=-np.inf;support=FLIGHT;sv=still
                for k,(sheet,vp) in enumerate(sheets):
                    if abs(x-sheet[0])<.153 and abs(y-sheet[1])<.099:
                        z=sheet[2]+.0007
                        if p[2]>=z-vp[2]*dt-.00015 and z>level:
                            level=z;support=TRAY0+k;sv=vp
                dx=x-RACK[0];dy=y-RACK[1]
                if abs(dx)<.32 and abs(dy)<.11 and p[2]>=RACK[2]-.00015:
                    # At least one real wire on either side of the mass centre.
                    left=math.floor(dx/.011);right=left+1
                    if -29<=left and right<=29 and max(dx-.011*left,.011*right-dx)<foot+.00135:
                        level=RACK[2];support=WIRE;sv=still
                if (x-PLATE[0])**2+(y-PLATE[1])**2<.093**2 and p[2]>=PLATE[2]-.00015:
                    level=PLATE[2];support=DISH;sv=still
                vz=v[2]-G*dt;free=p[2]+dt*vz
                normal=0.;compression=0.;extent=0.
                dx=abs(x-c[0]);dy=y-c[1]
                ztop=c[2]+HALF_Z
                # Side entry is possible only at the foot, never through a top
                # face. Positive signed distance carries zero normal or drag.
                if dx<HALF_X+foot and abs(dy)<HALF_Y+foot and ztop>max(level,free) and (
                        self.blade_on[i] or ztop-steel_v[2]*dt<=p[2]+.00095):
                    chord=math.sqrt(max(0.,foot*foot-max(0.,dx-HALF_X)**2))
                    back=max(-HALF_Y,dy-chord);tip=min(HALF_Y,dy+chord)
                    extent=max(0.,tip-back)
                    ztop-=max(0.,back-HALF_Y+BEVEL)*(2*HALF_Z-.00006)/BEVEL
                    area=min(1.,extent/(2*foot))*min(1.,max(0.,foot+HALF_X-dx)/(2*HALF_X))
                    spring=172.*area;damp=1.65*area
                    # Implicit spring-damper. Recompute compression when the
                    # outer foot is stopped by a harder support in this step.
                    if ztop>max(level,free):
                        normal=max(0.,(spring*(ztop-free)+damp*(steel_v[2]-vz))/(1+dt*(dt*spring+damp)/m))
                        normal=min(normal,(ztop-free)*m/(dt*dt))
                        if free+dt*dt*normal/m<=level:
                            normal=max(0.,spring*(ztop-level)+damp*(steel_v[2]-(level-p[2])/dt))
                            normal=min(normal,(level-free)*m/(dt*dt))
                z=free+dt*dt*normal/m
                hard=max(0.,(level-z)*m/(dt*dt))
                if hard>0:
                    z=level;v[2]=sv[2];load[support]=hard
                else:v[2]=vz+normal*dt/m
                if normal>0:
                    compression=max(0.,ztop-z);load[BLADE]=normal
                    self.peak_indent[i]=max(self.peak_indent[i],compression)
                    self.blade_load_s[i]+=dt
                self.indent[i]=compression
                # Coulomb-limited momentum transfer. Exposed sides can hold
                # the cookie still while the knife slides out under its centre.
                for N,mu,w in ((normal,.64,steel_v),(hard,.95,sv)):
                    if N<=0:continue
                    ax=w[0]-v[0];ay=w[1]-v[1]
                    f=min(1.,mu*N*dt/(m*max(1.e-12,math.hypot(ax,ay))))
                    v[0]+=f*ax;v[1]+=f*ay
                if normal>0:
                    self.friction_J[i]+=.64*normal*math.hypot(*(steel_v[:2]-v[:2]))*dt
                p[0]+=dt*v[0];p[1]+=dt*v[1];p[2]=z
                if normal>0 or self.blade_on[i]:
                    self.contact_log.append(dict(id=i+1,substep=j,knife_m=c.copy(),foot_m=p.copy(),
                        steel_N=normal,overlap_y_m=extent,steel_top_m=ztop,compression_m=compression,
                        hard_N=hard,hard_surface=SURFACES[support],net_g=m*1000))
                self.blade_on[i]=normal>0
                s=support if hard>0 else (BLADE if normal>0 else FLIGHT)
                if s==WIRE:self.wire_s[i]+=dt
                if site!=s:self.record(i,s,(normal+hard)*dt)
                if p[2]<.05:raise RuntimeError(f"cookie {i+1} lost its support at {p}")
    def heat(self,xyz,angle,dt):
        # Six finite volumes per cookie, with separate convection for top
        # crumb and protruding chocolate. Core is observable only on fracture.
        self.material_clock+=dt
        heater=np.clip(abs(angle['Bake'])/1.7,0,1)*max(0.,min(1.,(190.5-self.oven)/1.5))
        leak=.0013+.012*np.clip(abs(angle['Door']),0,1)
        self.oven+=dt*(heater*2.9-leak*(self.oven-ROOM))
        loaded=np.array([abs(xyz['Tray'+str(k)][0])<.35 and .07<xyz['Tray'+str(k)][1]<.54 and .41<xyz['Tray'+str(k)][2]<.59 for k in range(2)])
        pan_heat=np.where(loaded,(self.oven-self.pan)*4.8,(ROOM-self.pan)*2.4)
        n=self.n
        if n:
            p=self.pos[:n];t=self.temp[:n];sites=self.site[:n]
            inside=(abs(p[:,0])<.35)&(p[:,1]>.065)&(p[:,1]<.55)&(p[:,2]>.41)&(p[:,2]<.62)
            self.oven_seconds[:n]+=dt*inside
            air=np.where(inside,self.oven,ROOM)
            rim,base,core,skin,choc,inclusion=t.T
            contact=self.contact_N[:n]
            frac=contact/np.maximum(1e-10,contact.sum(1)[:,None])
            qsheet=.095*(self.pan-base[:,None])*frac[:,TRAY0:TRAY1+1]
            pan_heat-=qsheet.sum(0)
            qsteel=.065*(self.blade_C-base)*frac[:,BLADE]
            qwire=.027*(self.rack_C-base)*frac[:,WIRE]
            qdish=.071*(self.plate_C-base)*frac[:,DISH]
            self.blade_C+=dt*(.25*(ROOM-self.blade_C)-qsteel.sum())/19.
            self.rack_C+=dt*(2.1*(ROOM-self.rack_C)-qwire.sum())/179.
            self.plate_C+=dt*(.65*(ROOM-self.plate_C)-qdish.sum())/240.
            qr=.097*(rim-core);qb=.113*(base-core);qs=.142*(skin-core)
            qc=.051*(choc-skin);qi=.035*(choc-inclusion);qj=.17*(inclusion-core)
            power=np.column_stack((.069*(air-rim)-qr,
                qsheet.sum(1)+qsteel+qwire+qdish+.030*(air-base)-qb,qr+qb+qs+qj,
                .042*(air-skin)-qs+qc,.018*(air-choc)-qc-qi,qi-qj))
            cap=np.maximum(self.zone_g[:n],.00001)*[3.15,3.15,3.55,3.15,1.87,1.87]
            t+=dt*power/cap
            ev=np.minimum(self.water[:n],np.maximum(t-100,0)*cap/2257)
            self.zone_g[:n]-=ev;self.water[:n]-=ev;self.vapor[:n]+=ev.sum(1);t-=ev*2257/cap
            self.flux+=float(ev.sum()/self.heat_dt)
            self.set[:n]+=(1-self.set[:n])*(-np.expm1(-dt*.00055*np.maximum(t-60,0)))
            self.brown[:n]+=(1-self.brown[:n])*(-np.expm1(-dt*.00017*np.maximum(t-119,0)))
            self.spread[:n]+=(1-self.spread[:n])*(-np.expm1(-dt*.00065*np.maximum(rim-33,0)*(1-self.set[:n,2])))
            melt=np.clip((choc-27)/8,0,1);self.melt[:n]+=(melt-self.melt[:n])*(-np.expm1(-dt*.24))
            strain=np.maximum(rim-core,skin-core)
            self.crack[:n]=np.maximum(self.crack[:n],self.set[:n,0]*self.spread[:n]*np.clip(strain/40,0,1))
        self.pan+=dt*pan_heat/(.34*870)
    def resistance(self,i,z):
        # Estimated tangent stiffness and onset load for a 9 x 14 mm punch.
        # Set alone saturates before evaporation. Water plasticises the crumb
        # even at full set, and the hot fat softens both crust and interior.
        wet=self.water[i,z]/max(1e-8,self.zone_g[i,z])
        dry=math.exp(-wet/.044)
        solid=self.set[i,z]*(1-.37*np.clip((self.temp[i,z]-30)/70,0,1))
        toast=self.brown[i,z]
        k=55+solid*(136+322*dry+132*toast)
        strength=.105+solid*(.51+.46*dry+.14*toast)
        return dict(zone=ZONES[z],wet_fraction=wet,temp_C=self.temp[i,z],set=self.set[i,z],
                    browning=toast,k_N_m=k,onset_N=strength,force_at_1mm_N=.001*k)
    def compress(self,i,z,d):
        local=self.resistance(i,z)
        k=local['k_N_m'];onset=local['onset_N']
        old=self.damage[i]
        # Irreversible cohesive opening driven by excess elastic energy.
        excess=max(0.,.5*(k*d*d-onset*onset/k))
        damage=max(old,1.-math.exp(-excess/(onset*.00095)))
        self.damage[i]=damage
        dissipated=.5*k*d*d*.57*(damage-old)
        self.snap_j+=dissipated
        return dict(**local,indent_m=d,force_N=min(2.4,k*d*(1-.57*damage)),
                    dissipation_J=dissipated,damage=damage)
    def probe_contact(self,centre,substep):
        self.contact_tip=None;self.press_n=0.
        if self.probe_job is None:return 0.
        i,rest=self.probe_job
        if self.site[i]!=WIRE:return 0.
        tip=centre.astype(float)-[0,0,.002]
        xy=tip[:2]-self.pos[i,:2]
        fraction=np.linalg.norm(xy)/self.radius()[i]
        if fraction>1.:return 0.
        z=0 if fraction>=.775 else 2
        d=max(0.,rest-tip[2])
        if not d:return 0.
        self.contact_tip=(i,tip)
        obs=self.compress(i,z,d)
        self.press_n=obs['force_N']
        self.probe_trace.append(dict(id=i+1,substep=substep,tip_m=tip,offset_m=xy,
            rest_z_m=rest,rack_extra_N=self.press_n,live=obs,
            extra_bake_same_depth=self.twin.compress(i,z,d) if self.twin is not None else None))
        return self.press_n
    def advance(self,xyz,angle,speed):
        self.clock+=DT;self.events=[];self.stream=0.;self.shear_w=0.;self.flux=0.
        self.feed(xyz,angle,speed);self.mix(xyz['Wood'],speed['Wood']);self.scoop(xyz,angle)
        self.transport(xyz,angle,speed)
        steps=math.ceil(self.heat_dt/.25)
        twin=self.twin
        if twin is not None:
            # Matched support fractions and native boundary path, independent
            # pan, oven, rack, moisture, evaporation, thermal and strength fields.
            twin.pos[:]=self.pos;twin.site[:]=self.site;twin.heat_dt=self.heat_dt
            twin.contact_N[:]=self.contact_N*(twin.net()/self.net())[:,None]
            twin.clock+=DT;twin.flux=0.
        if steps>1 and self.n:
            from .batch_ops import heat_steps
            heat_steps(self,xyz,angle,self.heat_dt/steps,steps)
            if twin is not None:heat_steps(twin,xyz,angle,self.heat_dt/steps,steps)
            return
        for _ in range(steps):
            self.heat(xyz,angle,self.heat_dt/steps)
            if twin is not None:twin.heat(xyz,angle,self.heat_dt/steps)
    def snapshot(self):
        n=self.n
        return dict(raw_g=self.raw,bowl_g=self.bowl,loose_g=self.loose,bound_g=self.bound,binding_work_J=self.mixing_work,
                    flight_g=sum((f[2] for f in self.flights),np.zeros(9)),supported_g=self.loads(),
                    total_g=self.lots[:n].sum(0),shear_J=self.shear,oven_C=self.oven,tray_C=self.pan,
                    zones=ZONES,material_s=self.material_clock,control_s=self.clock,knife_C=self.blade_C,
                    probe_N=self.press_n,probe_substeps=self.probe_trace,fracture_J=self.snap_j,
                    rack_C=self.rack_C,plate_C=self.plate_C,contact_substeps=self.contact_log,
                    cookies=[dict(id=i+1,xyz=self.pos[i],velocity=self.vel[i],support=SURFACES[self.site[i]],
                          lots_g=self.lots[i],net_g=self.lots[i].sum()-self.vapor[i],zone_g=self.zone_g[i],
                          support_N=dict(zip(SURFACES,self.contact_N[i])),blade_load_s=self.blade_load_s[i],
                          blade_deflection_m=self.indent[i],max_deflection_m=self.peak_indent[i],rack_s=self.wire_s[i],
                          edge_base_core_C=self.temp[i,:3],zone_C=self.temp[i],water_g=self.water[i],vapor_g=self.vapor[i],
                          oven_s=self.oven_seconds[i],spread=self.spread[i],browning=self.brown[i],set=self.set[i],
                          chip_melt=self.melt[i],microcrack=self.crack[i],fracture=self.damage[i]) for i in range(n)])
