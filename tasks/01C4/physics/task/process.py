"""01C4 physical ledgers. SI, degrees C and joules. No command labels enter these laws."""
from .scene import *
from . import contact
from .film import Film
def clip(v,a,b):return min(max(v,a),b)
class BodyEffects:
    def __init__(self,m):
        self.s=np.array([Section(i)for i in range(N)])
        self.mass=np.array([m[k]['mass']for k in FOODS])
        self.waste=np.array([m[k]['peel_mass']for k in FOODS])
        self.peel=np.zeros(N);self.peel_work=np.zeros(N);self.cut=np.zeros(N-1);self.cut_work=np.zeros(N-1)
        self.normal=np.zeros(N);self.scores=np.zeros(N)
        self.tracks=[contact.Tracks() for _ in FOODS];self.fork_C=21.
        self.grip=0.;self.fork_work=0.
        self.forces={};self.gas=0.;self.t=0.;self.elapsed_low=0.;self.steam=0.
        self.bath=np.zeros(4);self.loads=np.array(list(DOSES.values()));self.spill=np.zeros(4)
        self.flight=[];self.coat=np.zeros((N,4));self.vapour=0.;self.drops=0.;self.vaporRate=0.
        self.heater_J=0.;self.air_loss_J=0.;self.phase_J=0.
        self.spoon_C=21.;self.liquid_C=21.;self.lid_C=21.;self.burner_C=21.
        self.cells=np.full((N,9),21.);self.soft=np.zeros_like(self.cells)
        self.pot=0.;self.stir=0.;self.lidtime=0.
        self.history=[];self.active=np.zeros(N,bool);self.lid=False;self.height=0.;self.sugar=0.
        self.audio=[];self.press=0.
        self.splash=0.;self.wake_pos=np.zeros(2);self.drag_J=0.
        self.spoon_samples=[];self.tine_samples=[]
        self.film=Film()
    def peeled(self):
        return self.mass-np.minimum(self.peel,1.)*self.waste
    def carried(self):
        return self.peeled()+self.coat.sum(1)
    def integrity(self):
        # Residual unconverted pectin supports the fibre network. Below
        # a few percent, transverse strength falls rapidly (estimate).
        p=1.-self.soft[:,4]
        return .035+.965*p*p/(p*p+.016**2)
    def tray(self,h):
        # Include a stacked piece only while a contact path reaches the dish.
        nodes=set(FOODS+['herb_sprig','plate'])
        supported={'plate'}
        edges=[pair.split('|') for pair,v in h.contact_summary.items()
               if v[0]>1.e-5 and set(pair.split('|'))<=nodes]
        for _ in range(len(edges)):
            last=len(supported)
            for x,y in edges:
                if x in supported or y in supported:supported.update([x,y])
            if last==len(supported):break
        keep=np.array([k in supported for k in FOODS])
        herb=h.mass['herb_sprig'] if 'herb_sprig' in supported else 0.
        runoff=self.film.dish.sum()
        edible=self.peeled()[keep].sum()
        glaze=self.coat[keep].sum()
        load=sum(h.vertical['|'.join([x,y])] for x,y in edges if 'plate' in (x,y))
        counters={pair:n for pair,n in h.vertical.items() if 'plate' in pair.split('|')
                  and not (set(pair.split('|'))-{'plate'}).intersection(h.paths)}
        tare=h.meta['plate']['mass']
        counter_N=sum(counters.values())
        expected=9.81*(edible+glaze+runoff+herb)
        return dict(supported=sorted(supported-{'plate'}),carrot_g=1000*edible,
                    glaze_g=1000*glaze,runoff_g=1000*runoff,herb_g=1000*herb,
                    net_g=1000*(edible+glaze+runoff+herb),contact_N=load,
                    expected_contact_N=expected-9.81*runoff,runoff_N=9.81*runoff,
                    plate_tare_g=1000*tare,wet_plate_g=1000*h.mass['plate'],counter_contacts_N=counters,
                    counter_N=counter_N,net_counter_N=counter_N-9.81*tare,expected_rest_N=expected,
                    unsupported_round_g=1000*self.carried()[~keep].sum())
    def emit(self,h,kind,loc,force,work,f):
        if force<=0 and work<=0:return
        self.audio.append((h.sub,kind,np.array(loc).tolist(),float(force),float(work),float(f)))
    def seam(self,h,j):
        # Sample this boundary on BOTH matching rims in the current body frames.
        left,right=FOODS[j:j+2]
        l=self.s[j].rim[0][-len(T):]@h.R[left].T+h.x[left]
        r=self.s[j+1].rim[0][:len(T)]@h.R[right].T+h.x[right]
        return .5*(l+r)
    def incision(self,h,dt):
        k=h.x['knife']
        basis=h.R['knife']
        up=basis[:,2]
        if up[2]<.98:return
        for j,done in enumerate(self.cut):
            if done>=1:continue
            left,right=FOODS[j:j+2]
            center=(h.x[left]+h.x[right])*.5
            if abs(center[0]-k[0])>.002 or abs(center[2]-k[2])>.024:continue
            profile=(self.seam(h,j)-k)@basis
            if abs(profile[:,0]).max()>.00165 or abs(profile[:,1]).max()>EDGE_HALF:continue
            if abs(h.R[left][0,2])<.99 or abs(h.R[right][0,2])<.99:continue
            top=profile[:,2].max()
            height=top-profile[:,2].min()
            if top<=0 or height<.015:continue
            # Contact at the actual cross-section. The support impulse can
            # compress the very last fibres through a finite compliant zone.
            y=float((profile[:,1].min()+profile[:,1].max())*.5)
            point=k+y*basis[:,1]
            edge_v=h.v['knife']+np.cross(h.omega['knife'],point-k)
            speed=float(((h.v[left]+h.v[right])*.5-edge_v)@up)
            compression=min(.00045,h.board_N/3600.)
            if speed<=0 and not compression:continue
            advance=clip(top+compression-done*height,0.,height*(1.-done))
            if advance<=0 or advance>.0035:continue
            # Variable force along the chord. Work is limited to available
            # kinetic energy and downward drive, including end compression.
            f=done+.5*advance/height
            chord=2*height*math.sqrt(max(0.,f*(1.-f)))
            strength=.235+36.*chord
            work=.5*h.mass['knife']*max(0.,speed)**2+max(0.,h.down_N)*advance
            dx=min(advance,work/strength)
            if dx<=0:continue
            force=strength*up
            h.load('knife',force,'blade resistance',np.cross(point-k,force))
            for key in (left,right):
                h.load(key,-.5*force,'knife',np.cross(point-h.x[key],-.5*force))
            # Integrate work over the swept material only. No stroke count,
            # target coordinate, or commanded operation enters fracture.
            self.cut[j]=min(1.,done+dx/height)
            self.cut_work[j]+=dx*strength
            # Estimate half the dissipated work stays in the food, split
            # between opposing surface cells. Most raw readings round to 21 C.
            dQ=.25*dx*strength
            self.cells[j,-1]+=dQ*9/(3790.*self.mass[j])
            self.cells[j+1,0]+=dQ*9/(3790.*self.mass[j+1])
            self.emit(h,'slice',point,strength,dx*strength,820+140*j/N)
            h.interactions.append(['incision',j,self.cut[j],strength,dx])
    def tool(self,h,dt):
        x=h.x;A=h.R;v=h.v
        self.incision(h,dt)
        for i,name in enumerate(FOODS):
            d=x['peeler']-x[name]
            if abs(d[2])<.009 and abs(d[1])<.006 and 0<d[0]<.026 and self.peel[i]<1.02:
                # The held round rotates against a fixed vertical scraper.
                t=math.atan2((A[name].T@X)[1],(A[name].T@X)[0])%(2*pi)
                rr=.5*(float(radius(i,t))+float(radius(i+1,t)))
                speed=-h.omega[name][2]*rr
                depth=rr-d[0]+.0007
                if depth>0 and speed>.002 and abs(((t-self.peel[i]*2*pi+pi)%(2*pi))-pi)<.46:
                    n=clip(depth*2.,0,.007)
                    ds=speed*dt
                    h.load(name,-n*X,'scraper compression',.44*n*rr*Z)
                    h.load('peeler',n*X,'peel',-.44*n*rr*Z)
                    travel=min(dt*speed/(2*pi*rr),1.02-self.peel[i])
                    self.peel[i]+=travel
                    self.peel_work[i]+=n*ds
                    self.emit(h,'scrape',x['peeler'],n,n*ds,1790)
                    h.interactions.append(['rind',i,float(travel),n,ds])
        contact.pierce(self,h,dt)
    def decant(self,h,dt):
        for i,k in enumerate(DOSES):
            if self.loads[i]<=0.:continue
            up=h.R[k][:,2]
            ratio=max(0.,.32-up[2])
            if ratio==0:continue
            edge=h.R[k]@np.array([RAD[k],0.,HT[k]])
            src=h.x[k]+edge
            m=min(self.loads[i],DOSES[k]*ratio*3.85*dt)
            self.loads[i]-=m
            h.discharge(k,self.loads[i],m)
            self.flight.append([i,m,src,h.v[k]+np.cross(h.omega[k],edge)+.105*h.R[k][:,0]])
        current=[]
        for i,m,p,v in self.flight:
            p+=v*dt-Z*4.905*dt**2;v-=Z*9.81*dt
            if p[2]<=P[2]+.006+self.height:
                in_pot=np.linalg.norm((p-P)[:2])<.114
                (self.bath if in_pot else self.spill)[i]+=m
                self.emit(h,list(DOSES)[i],p,m*np.linalg.norm(v)/dt,m*float(v@v)/2,325 if i==0 else 2320)
                h.interactions.append(['arrival',i,m,bool(in_pot)])
            else:current.append([i,m,p,v])
        self.flight=current
    def contacts(self,h,dt):
        self.tool(h,dt)
        self.lid=np.linalg.norm((h.x['lid']-P)[:2])<.010 and abs(h.x['lid'][2]-P[2]-.072)<.0025
        contact.stir(self,h,dt)
    def heat(self,h,period):
        Xpos=np.array([h.x[k]for k in FOODS])-P
        wet=(np.linalg.norm(Xpos[:,:2],axis=1)<.118)&(Xpos[:,2]>.002)&(Xpos[:,2]<.011+.00025+self.height)
        self.active=wet
        if self.bath.sum()==0 and self.gas==0:
            # Dry diffusion through the nine axial layers before wet cooking.
            q=np.diff(self.cells,axis=1)*(1.55e-7*period/(W/9)**2)
            self.cells[:,:-1]+=q
            self.cells[:,1:]-=q
            return
        # Thermal steps never exceed a quarter second, including compressed simmering.
        steps=math.ceil(period/.2)
        dt=period/steps;total_boil=0.
        mass=self.peeled()
        cp=mass*3790./9.
        conduct=mass*1.55e-7*3790./(.01**2)*9.
        area=np.pi*R[:-1]**2
        boundary=None
        top=np.where(wet,area*(125.+(112. if self.lid else 33.)),area*10.8)
        for _ in range(steps):
            self.t+=dt
            T=self.liquid_C
            a=self.cells
            S=self.bath.sum()
            self.sugar=self.bath[1]/max(S,1.e-9)
            self.height=S/max(.0254+.0032*self.sugar,.01)/1040.
            # Heat capacity of the clad saucepan and the instantaneous solution.
            # Material control can include an additional dispersed fat
            # component. It contributes heat capacity and no dissolved sugar.
            cap=301.+self.bath@[4182.,1380.,864.,1100.,2050.][:len(self.bath)]
            conductance=np.where(wet,area*(344.+340.*min(1.,self.height/.003)),area*10.8)
            ambient=np.where(wet,T,21.)
            q0=conductance*(ambient-a[:,0]);q1=top*(ambient-a[:,-1])
            transfer=(q0[wet]+q1[wet]).sum()
            # Symmetric finite-volume fluxes and direct loss from exposed free faces.
            q=(a[:,1:]-a[:,:-1])*conduct[:,None]
            flux=np.zeros_like(a)
            flux[:,:-1]+=q;flux[:,1:]-=q
            flux[:,0]+=q0;flux[:,-1]+=q1
            a+=flux*(dt/cp)[:,None]
            self.soft+=(1-self.soft)*(-np.expm1(-dt*.0041*np.clip((a-56)/42,0,1.25)**2.3))
            loss=(T-21.)*(.73 if self.lid else 1.29)
            self.air_loss_J+=dt*loss
            self.heater_J+=dt*self.gas
            incoming=dt*(self.gas-loss-transfer)
            saturation=100.+2.5*self.sugar+1.6*(self.bath[2]+self.bath[3])/max(S,.001)
            evaporation=dt*max(0,T-52)*.00000029
            evaporation+=max(0.,incoming+cap*(T-saturation)-evaporation*2260000.)/2260000.
            evaporated=min(self.bath[0],evaporation)
            self.bath[0]-=evaporated
            self.liquid_C+= (incoming-2260000.*evaporated)/cap
            self.phase_J+=2260000.*evaporated
            self.steam+=evaporated
            total_boil+=evaporated
            collected=evaporated*(.92 if self.lid else 0.)
            self.vapour+=evaporated-collected
            self.lid_C+=(collected*2260000.-dt*1.75*(self.lid_C-21.))/236.
            self.drops+=collected
            back=max(0.,self.drops-.00023)*(-math.expm1(-dt*.66))if self.lid else 0.
            self.drops-=back;self.bath[0]+=back
            self.liquid_C+=(self.lid_C-self.liquid_C)*back*4182./cap
            if self.lid and T>=94.:self.elapsed_low+=dt
            add=np.zeros(N)
            if T>30 and S>.0001:
                # Thin film exchanges with the bulk. Concentration changes adsorption
                # and apparent viscosity. Transport continues away from the bath.
                total=self.bath.sum()
                target=area*(.058+.395*self.sugar+.033*min(self.stir,1.))
                delta=(target-self.coat.sum(1))*(-math.expm1(-dt*.38))*wet
                add=np.maximum(0.,delta)
                if add.sum()>total*.8:add*=total*.8/add.sum()
                move=add[:,None]*self.bath[None,:]/max(total,1.e-9)
                self.bath-=move.sum(0);self.coat+=move
                # Solute and water exchange continuously at the liquid boundary.
                ratio=dt*.40
                q=np.minimum(self.coat*ratio,self.coat)*wet[:,None]
                self.bath+=q.sum(0);self.coat-=q
                massq=q.sum(1)
                redistributed=massq[:,None]*self.bath[None,:]/max(self.bath.sum(),1.e-9)
                self.coat+=redistributed;self.bath-=redistributed.sum(0)
            if self.coat.any():
                if boundary is None:boundary=self.film.boundary(h)
                self.film.step(self,boundary,dt,add)
        # Lumped spoon including the grip. Convection only on wetted triangles.
        wet_area=sum(r[3] for r in self.spoon_samples)*1e-6/SUBSTEPS
        self.spoon_C+=period*(wet_area*625*(self.liquid_C-self.spoon_C)+.105*(21-self.spoon_C))/(.043*1660)
        self.height=self.bath.sum()/(.0254+.0032*self.sugar)/1040.
        self.vaporRate=total_boil/period
        if self.vaporRate>4.e-5:
            energy=total_boil*2260000.
            self.emit(h,'covered boil' if self.lid else 'open boil',P+Z*.016,self.vaporRate*120,energy*8.e-7,155 if self.lid else 286)
    def record(self):
        flight=np.zeros(4)
        for i,m,_,_ in self.flight:flight[i]+=m
        ledger=self.film.dish.sum(0)+self.loads+flight+self.bath+self.coat.sum(0)+self.spill+np.array([self.vapour+self.drops,0,0,0])
        return dict(cut=self.cut.tolist(),fracture_J=self.cut_work.tolist(),peeled=self.peel.tolist(),peel_J=self.peel_work.tolist(),
          peel_kg=float(self.waste@np.minimum(1.,self.peel)),shot_g=(self.loads*1000).tolist(),
          inflight_g=(flight*1000).tolist(),spill_g=(self.spill*1000).tolist(),bulk_g=(self.bath*1000).tolist(),
          coating_g=(self.coat*1000).tolist(),mass_error_g=((ledger-np.array(list(DOSES.values())))*1000).tolist(),
          evaporation_g=self.vapour*1000,lid_water_g=self.drops*1000,stir_m=float(self.stir),covered=bool(self.lid),
          lid_C=self.lid_C,liquid_C=self.liquid_C,heat_s=self.t,covered_hot_s=self.elapsed_low,
          heat_W=self.gas,heater_J=self.heater_J,latent_J=self.phase_J,air_J=self.air_loss_J,
          sugar_fraction=self.sugar,immersed=self.active.tolist(),C=self.cells.tolist(),conversion=self.soft.tolist(),
          edible_g=(self.peeled()*1000).tolist(),carried_g=(self.carried()*1000).tolist(),
          integrity=self.integrity().tolist(),fork_C=self.fork_C,
          tracks={k:dict(cut_mm=(t.cut*1000).tolist(),work_J=t.work.tolist(),
                  axial_N=t.pull.tolist(),limit_N=t.cap.tolist(),slip_mm=(t.slip*1000).tolist(),
                  holes_mm=(t.holes*1000).tolist()) for k,t in zip(FOODS,self.tracks) if t.work.any()},
          fork_peak_N=self.press,fork_grip_peak_N=float(self.grip),fork_work_J=self.fork_work,
          drag_J=self.drag_J,pan_depth_mm=self.height*1000,dish_runoff_g=(1000*self.film.dish).tolist(),
          film_residual_g=(1000*(self.film.cell.sum((1,2))-self.coat.sum(1))).tolist(),
          film_transport_g=(1000*self.film.flow).tolist())



def _native_json(x, **opts):
    import numpy as np
    def scalar(y):
        if isinstance(y, np.generic): return y.item()
        raise TypeError(type(y).__name__)
    return json.dumps(x, default=scalar, **opts)
