"""Contact-work fracture, viscous transfer and finite-volume heat/moisture."""
from spec import *
from math import pi
from heat import heat_step
from bath import Bath

class Material:
    def __init__(self):
        self.source=dict(LOT);self.source['egg']=sum(EGG)
        self.phase_bath=Bath()
        self.egg=np.array(EGG);self.bath={k:0. for k in BATH_LOTS}
        self.soaked={k:0. for k in BATH_LOTS};self.drips={k:0. for k in BATH_LOTS}
        self.waste_shell=np.array(SHELL_G)
        self.cut=np.zeros((7,32),bool); self.final=np.zeros((4,32),bool)
        self.kerf=np.zeros((4,32,24),bool)
        self.tooth_previous=None
        self.pickup=[]
        self.load_probe=None
        self.shear=np.zeros((3,24))
        self.run_position=np.zeros((8,5))
        self.cream_temperature=np.full(8,21.)
        self.landed=[]
        self.edge_z=None
        self.cream_runs=np.zeros((8,5))
        self.cut_work=np.zeros(7);self.final_work=np.zeros(4)
        self.egg_work=np.zeros(2);self.cracked=np.zeros(2,bool)
        self.adhesion=np.zeros(3);self.mixing=0.;self.blade=np.zeros(2)
        self.spread=np.zeros((8,31,31));self.cream=np.zeros((8,2,31,31))
        self.oil=0.;self.food_oil=np.zeros(8);self.paper_oil=0.;self.plate_cream=0.
        self.wet=np.zeros((8,6)); self.absorbed=np.zeros((8,6)); self.last_drain=0.
        self.exposure=np.zeros((8,6));self.temps=np.full((8,7),21.);self.pan=21.
        self.oil_J=np.zeros((8,6));self.peak=self.temps.copy()
        self.brown=np.zeros((8,6));self.steam=np.zeros((8,6));self.pan_time=np.zeros((8,6))
        self.water=np.full((8,6),.58);self.set_fraction=np.zeros((8,6))
        self.evaporated=0.;self.pressure=0.;self.stove=False;self.valves=set()
        self.flow={};self.airborne=[];self.lastpoint={};self.flow_rate={}
        self.centres=np.stack(np.meshgrid(np.linspace(-W/4,W/4,31),np.linspace(-L/2,L/2,31)),-1)
        self.sounds={};self.events=[];self.bath_h=0.
    def emit(self,name,value):
        if value>0:self.sounds[name]=self.sounds.get(name,0.)+float(value)
    def advance(self,t,h,p,r,vel,kitchen):
        self.sounds={};self.flow={};self.flow_rate={};self.last_drain=0.
        reaction=np.zeros_like(p)
        def mark(name,amt,start,end):
            if amt<=0:return
            self.flow[name]=(start.copy(),end.copy());self.flow_rate[name]=amt/h
            self.emit('flow',amt/h)
        for key in self.valves:
            out=min(self.source[key],h*max(LOT[key]/1.2,.15))
            self.source[key]-=out
            if key=='vegetable_oil': self.oil+=out;end=PAN.copy()
            else:self.bath[key]+=out;end=BOWL+xyz(0,0,self.bath_h)
            start=kitchen.feedpos[key];end[:2]=start[:2];mark(key,out,start,end)
        for j in range(2):
            ids=[12+2*j,13+2*j];mid=p[ids].mean(0)
            rim=abs(np.linalg.norm(mid[:2]-BOWL[:2])-.108)<.018
            penetration=.028+BOWL[2]+.032-mid[2]
            if rim and 0<penetration<.027 and not self.cracked[j]:
                f=min(4.,penetration*850);self.egg_work[j]+=f*max(.001,-vel[ids,2].mean())*h
                reaction[ids,2]+=f/2
                if self.egg_work[j]>.002:self.cracked[j]=True;self.events.append([t,'shell fracture',j]);self.emit('fracture',f)
            gap=np.linalg.norm(p[ids[1]]-p[ids[0]])-.022
            if self.cracked[j] and gap>.002 and np.linalg.norm(mid[:2]-BOWL[:2])<.095:
                out=min(self.egg[j],h*gap*1600);self.egg[j]-=out;self.source['egg']-=out
                self.phase_bath.feed(j,out,mid[:2]-BOWL[:2])
                self.bath['egg']+=out;mark('egg'+str(j),out,mid-xyz(0,0,.012),np.r_[mid[:2],BOWL[2]+self.bath_h])
        self.phase_bath.advance(self,h,p,r,vel,reaction)
        blade=K['serrated'];q=p[blade];speed=np.linalg.norm(vel[blade,:3]);self.blade_work=0.
        def saw(row,coord,f,record,work,index):
            if not 0<=coord<=1 or f<=0:return
            dW=f*speed*h;work[index]+=dW;self.blade_work+=dW
            if dW>3e-6:
                locus=int(np.clip(coord*32,0,31));row[max(0,locus-1):min(32,locus+2)]=True
                reaction[blade]-=f*vel[blade,:3]/max(speed,1.e-7);self.emit('scrape',dW/h)
        for j in range(3):
            plane=.5*(p[j*2:j*2+2].mean(0)+p[j*2+2:j*2+4].mean(0))
            err=abs(q[2]-plane[2]); along=(q[0]-plane[0])/W+.5
            if abs(q[1]-plane[1])<.025 and abs(r[blade,2,2])>.85:
                saw(self.cut[j],along,min(1.5,max(0,.004-err)*260),self.cut,self.cut_work,j)
        # Track the actual downward serration tips in the blade frame. Rasterize
        # their swept path in each slice, including the ends of the 121 mm seam.
        R=r[blade]
        edge=q+R@xyz(-TOOTH,0,0)
        self.edge_z=float(edge[2])
        if R[2,0]>.975 and abs(R[1,1])>.97 and np.linalg.norm(q[:2]-PLATE[:2])<.04:
            # One spatial cell spans 5.04 mm. Only count a tooth whose tip
            # is inside that cell, using the same serrations as the visible mesh.
            tips=TOOTH_Y[1::2]
            new=edge+tips[:,None]*R[:,1]
            mids=p[:8].reshape(4,2,3).mean(1)
            prev,old_mids=(new,mids) if self.tooth_previous is None else self.tooth_previous
            self.tooth_previous=(new,mids)
            ys=((np.arange(24)+.5)/24-.5)*L
            for j in range(4):
                ids=slice(2*j,2*j+2);mid=p[ids].mean(0)
                span=mid[1]+ys
                tooth=np.abs(span[:,None]-new[:,1]).argmin(1)
                overlap=(abs(new[tooth,1]-span)<=L/48)&(abs(new[tooth,0]-mid[0])<.002)
                if not overlap.any():continue
                z=new[tooth,2]-mid[2]
                old_z=prev[tooth,2]-old_mids[j,2]
                bins=((np.arange(32)+.5)/32-.5)*H
                swept=(bins[:,None]>=np.minimum(z,old_z)-H/64)&(bins[:,None]<=np.maximum(z,old_z)+H/64)
                swept &= overlap[None,:]
                if not swept.any():continue
                relative=vel[blade,:3]-vel[ids,:3].mean(0)
                load=min(.64,.19+.09*self.set_fraction[ids].max()+.22*self.brown[ids].max())
                drag=-load*.55*np.tanh(relative[1]/.025)
                force=xyz(0,drag,load if relative[2]<0 else 0.)
                reaction[blade]+=force;reaction[ids]-=.5*force
                work=max(0.,-float(force@relative)*h)
                if work>0:
                    self.blade_work+=work;self.final_work[j]+=work;self.emit('scrape',work/h)
                    if work>3.e-6:
                        self.kerf[j] |= swept
                        self.final[j]=self.kerf[j].all(1)
                        # On the inverted stack the filling is on the lower
                        # edge of each slice. Resolve fresh drag at that edge.
                        if j<3:
                            self.shear[j] += swept[:2].any(0)*abs(relative[1])*h
        else:self.tooth_previous=None
        spreader=K['spreader'];q=p[spreader]
        # Estimated yield-limited paste pickup. Compute the wetted width
        # and projected swept volume, never debit the pot for a hovering blade.
        self.load_probe=None
        tip=q+r[spreader]@SPATULA_TIP
        vt=vel[spreader,:3]+np.cross(vel[spreader,3:],tip-q)
        for j,k in enumerate(PASTE):
            dx,dy,z=tip-POTS[j]
            if abs(dx)>.035 or abs(dy)>.035 or z>.032:continue
            depth=paste_depth(self.source[k],j)
            width=max(0.,min(.01092,np.sqrt(max(0.,WELL**2-dy*dy))-abs(dx)))*2
            immersion=max(0.,depth-z) if z>=0. else 0.
            slide=abs(vt[1])
            moved=0.
            if width>0. and immersion>0. and r[spreader,2,1]>.90:
                # Edge displaces a plug of paste, entraining a thin film behind it.
                swept=width*immersion*slide*h
                moved=min(self.source[k],max(0.,(9.98 if j==0 else LOT[k])-self.blade[j]),
                          1.55*DENSITY[j]*1e6*swept)
                drag=-min(.12,width*immersion*1050.)*np.tanh(vt[1]/.012)
                reaction[spreader,1]+=drag
                self.emit('scrape',-drag*vt[1])
                self.source[k]-=moved
                self.blade[j]+=moved
            self.load_probe=dict(time_s=t,lot=k,tip_xyz_m=tip.copy(),tip_above_floor_m=z,
                                 depth_before_m=depth,wet_width_m=width if immersion else 0.,
                                 slide_m_s=slide,moved_g=moved,remaining_g=self.source[k],
                                 reaction_N=reaction[spreader].copy())
            if moved>0:self.pickup.append(self.load_probe)
        # Only the upward-facing, exposed bread in the swept blade footprint
        # receives paste. Use the same finite edge on both sides of the kerf.
        for i in range(6):
            j=int(i//2==1)
            if self.blade[j]<1.e-9 or r[spreader,2,2]<.99:continue
            if (p[i+2]-p[i])@r[i,:,2]<H+.024:continue
            a=r[i].T@(q-p[i]);clearance=a[2]-H/2-.0013
            film=self.blade[j]*1.e-6/(DENSITY[j]*.023*.066)
            d=.00068+film-clearance
            if d>0 and clearance>-.003 and abs(a[0])<W/4+.013 and abs(a[1])<L/2+.048:
                slide=np.linalg.norm(vel[spreader,:2]-vel[i,:2])
                force=min(1.25,450*d)
                f=force*r[i,:,2]*.12;reaction[i]-=f;reaction[spreader]+=f
                delta=self.centres-a[:2]
                shape=np.exp(-.5*((delta[:,:,0]/.009)**2+((delta[:,:,1]+.010)/.028)**2))
                shape*=((abs(delta[:,:,0])<=.013)&(abs(delta[:,:,1])<=.048))
                if not shape.any():continue
                mass=min(self.blade[j]*(1-np.exp(-150*slide*h)),6.5*h*min(1,slide/.035))
                self.spread[i]+=mass*shape/shape.sum();self.blade[j]-=mass;self.emit('scrape',force*slide)
        for j in range(3):
            low=p[2*j:2*j+2];high=p[2*j+2:2*j+4]
            gap=(high[:,2]-low[:,2]).mean()-H
            filling=self.spread[2*j:2*j+2].sum()
            if filling>2 and -.004<gap<.0025 and np.linalg.norm((high-low)[:,:2],axis=1).max()<.006:
                load=max(0.,(.0025-gap)*1800);self.adhesion[j]=min(1.,self.adhesion[j]+h*load*.7)
                self.pressure=load/(W*L)
                # Pressure spreads the trapped paste laterally, conserving the
                # interface's dispensed mass. Grid retains the original smear.
                if self.adhesion[j]<1.:
                    layer=self.spread[2*j:2*j+2]
                    # Pressure pushes paste into a band inside the perimeter.
                    # Keep a nonuniform smear and a thicker centre at the cut.
                    x,y=self.centres.transpose(2,0,1)
                    centre=1.-(abs(x[None]+np.array([-.25,.25])[:,None,None]*W)/(W*.5))**2
                    band=(.19+centre)*(1.-.54*(y/(L*.5))**4)
                    band*=1+.14*np.sin(474*y+j)*np.cos(212*x+427*y)
                    layer += (band*(layer.sum()/band.sum())-layer)*min(.58,load*h*1.5)
        # Subsurface conduction across each half and the joined interfaces. All times are 1x.
        contacts=np.zeros((8,6),bool);towel=contacts.copy()
        for i in range(8):
            for axis,sgn in [(0,-1),(0,1),(1,-1),(1,1),(2,-1),(2,1)]:
                face=axis*2+int(sgn>0);n=r[i,:,axis]*sgn
                pos=p[i]+n*SIZE[i,axis]/2
                # Skip interior butt faces and intact filling interfaces.
                internal=(axis==0 and ((sgn==1)==(i%2==0)) and not self.final[i//2].all()) or (axis==2 and ((sgn<0 and i>=2) or (sgn>0 and i<6)))
                bath=np.linalg.norm(pos[:2]-BOWL[:2])<.096 and not internal
                depth=np.clip((BOWL[2]+self.bath_h-pos[2])/.003,0,1) if bath else 0.
                if depth>0 and self.mixing>.2:
                    self.exposure[i,face]+=depth*h;avail=sum(self.bath.values())
                    capacity=(5.2 if axis==2 else .65)
                    uptake=min(avail, max(0.,capacity-self.absorbed[i,face])*depth*.76*h)
                    film=min(max(0.,avail-uptake),max(0.,.31-self.wet[i,face])*depth*2*h)
                    for k in self.bath:
                        frac=self.bath[k]/max(1.e-12,avail);x=(uptake+film)*frac
                        self.bath[k]-=x;self.soaked[k]+=x
                    self.wet[i,face]+=film;self.absorbed[i,face]+=uptake
                    # Acoustic excitation from the rate of kinetic energy
                    # transferred to wetting liquid and returning drops (SI).
                    self.emit('wet_contact',.0005*(uptake+film)*float(vel[i,:3]@vel[i,:3])/h)
                elif bath and self.wet[i,face]>0:
                    drain=self.wet[i,face]*h*.85;self.wet[i,face]-=drain;self.last_drain+=drain
                    self.emit('return_drip',.001*drain*G*max(0.,pos[2]-BOWL[2]-self.bath_h)/h)
                    scale=sum(self.soaked.values())
                    for k in self.bath:
                        x=drain*self.soaked[k]/max(1.e-12,scale);self.soaked[k]-=x;self.drips[k]+=x;self.bath[k]+=x
                contacts[i,face]=np.linalg.norm(pos[:2]-PAN[:2])<.091 and abs(pos[2]-PAN[2])<.00125 and n[2]<-.985 and self.oil>0
                towel[i,face]=np.linalg.norm(pos[:2]-PAPER[:2])<.104 and abs(pos[2]-PAPER[2])<.004 and n[2]<-.80
                if towel[i,face]:self.emit('paper',np.linalg.norm(vel[i,:3])*.25)
        # Surface rendering and the ledger both describe the end of this
        # interval, after all immersed faces and returning drops have exchanged mass.
        self.bath_h=self.phase_bath.level(self)
        heat_step(self,h,p,r,contacts,towel)
        if 'drizzle' in getattr(self,'opened',set()):
            nozzle=p[K['nozzle']]+r[K['nozzle']]@xyz(0,0,-.053)
            out=min(self.source['condensed_milk'],h*6.0)
            self.source['condensed_milk']-=out
            if out>0:self.airborne.append([nozzle.copy(),0.,out])
        flying=[]
        for pos,vz,mass in self.airborne:
            start=pos.copy();vz-=G*h;pos[2]+=vz*h
            hits=[]
            for i in range(8):
                a=r[i].T@(pos-p[i])
                if abs(a[0])<=W/4+.001 and abs(a[1])<=L/2+.001:
                    sign=1 if r[i,2,2]>0 else -1;z=p[i,2]+abs(r[i,2,2])*H/2
                    if pos[2]<=z<=start[2]+.001:hits.append((z,i,sign,a))
            if hits:
                z,i,sign,a=max(hits,key=lambda x:x[0]);b=int(sign>0)
                kernel=np.exp(-.5*np.sum(((self.centres-a[:2])/.0038)**2,axis=-1))
                before=self.cream[i].sum()+self.cream_runs[i].sum()
                self.cream_temperature[i]=(before*self.cream_temperature[i]+mass*21.)/(before+mass)
                self.cream[i,b]+=mass*kernel/kernel.sum()
                self.landed.append([t,i,b,a[0],a[1],mass])
                self.emit('flow',mass/h)
            elif pos[2]<=PLATE[2]:self.plate_cream+=mass
            else:flying.append([pos,vz,mass])
        self.airborne=flying
        # Finite film, adjacent cells exchange volume down the height
        # gradient. Saturated edges feed pendant runs at their mass centroid.
        for i in np.flatnonzero(self.cream.sum((1,2,3))>0):
            b=int(r[i,2,2]>0)
            field=self.cream[i,b]
            for axis,rate in [(0,.37),(1,1.95)]:
                a=np.swapaxes(field,0,axis)
                flow=(a[1:]-a[:-1])*h*rate
                a[:-1]+=flow
                a[1:]-=flow
            # Exchange heat with the supporting shell. Specific heat in J/g/K.
            film_mass=field.sum()+self.cream_runs[i].sum()
            heat=h*.28*(self.temps[i,4+b]-self.cream_temperature[i])*min(1.,film_mass/3.)
            self.cream_temperature[i]+=heat/(2.95*film_mass)
            self.temps[i,4+b]-=heat/(850*W*.5*L+1.1*self.absorbed[i,4+b])
            seam=field[:,-2:] if i%2==0 else field[:,:2]
            edges=[(field[:2],self.centres[:2,:,0]),(field[-2:],self.centres[-2:,:,0])]
            if self.final[i//2].all() and np.linalg.norm(p[i]-p[i^1])>W/2+.002:
                for a,c in [(0,9),(9,21),(21,31)]:
                    edges.append((seam[a:c],self.centres[a:c,:2,1]))
            for k,(edge,coord) in enumerate(edges):
                old=self.cream_runs[i,k]
                # Pinned contact line, overflow above a ~0.25 mm residual film.
                available=np.maximum(0.,edge-.0022)
                portion=min(max(0.,.57-old),available.sum()*h*(.68 if k<2 else 1.25))
                if portion>0:
                    runoff=available*portion/available.sum()
                    self.run_position[i,k]=(old*self.run_position[i,k]+np.sum(runoff*coord))/(old+portion)
                    edge-=runoff
                    self.cream_runs[i,k]+=portion
                    self.emit('flow',.10*portion/h)
        return reaction
    def mass_kg(self):
        m=MASS.copy()
        m[:8]+=(self.spread.sum((1,2))+self.cream.sum((1,2,3))+self.cream_runs.sum(1)+self.food_oil+self.absorbed.sum(1)+self.wet.sum(1)-(3.48-self.water.sum(1)))*.001
        for j in range(2):m[12+2*j:14+2*j]=(self.egg[j]+SHELL_G[j])/2000
        m[K['spreader']]+=self.blade.sum()/1000
        m[K['nozzle']]-=(LOT['condensed_milk']-self.source['condensed_milk'])/1000
        return m
    def ledger(self):
        # The well-mixed bath has a common composition at uptake. Surface
        # liquid is separate from served absorption. Returned drops are
        # already included in bath_remaining_g.
        retained=sum(self.soaked.values())
        fraction=self.absorbed.sum()/retained if retained else 0.
        return dict(absorbed_lot_g={k:v*fraction for k,v in self.soaked.items()},
            film_lot_g={k:v*(1.-fraction) for k,v in self.soaked.items()},input_g=LOT,measured_egg_piece_g=[57.,60.],shell_g=SHELL_G,
            in_shell_g=self.egg.tolist(),reservoir_g={k:v for k,v in self.source.items() if k!='white_loaf'},
            crumb_start_g=(1000*MASS[:8]).tolist(),crust_offcuts_g=(MASS[8:12]*1000).tolist(),
            bath_remaining_g=self.bath,retained_bath_g=self.soaked,drips_returned_to_bath_g=self.drips,
            on_blade_g=self.blade.tolist(),seam_g=self.spread.sum((1,2)).reshape(4,2).sum(1).tolist(),
            food_oil_g=self.food_oil.sum(),pan_oil_g=self.oil,towel_oil_g=self.paper_oil,
            drizzle_food_g=self.cream.sum()+self.cream_runs.sum(),drizzle_top_g=self.cream.sum(),cut_drizzle_g=self.cream_runs[:,2:].sum(),runoff_g=self.cream_runs,drizzle_plate_g=self.plate_cream,
            drizzle_in_flight_g=sum(q[2] for q in self.airborne),vapour_g=self.evaporated)
