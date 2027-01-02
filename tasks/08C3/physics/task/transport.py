"""Finite charges, ballistic transport, adhesion and wet shear."""
from .solver import *
class Transport(Kitchen):
    def lip(self):
        d=self.b[self.ix['spoon']]
        # Low rim of the 35 x 24 mm elliptic ladle, in its body frame.
        return d[:3]+Rotation.from_euler('xyz',[d[R],0,d[H]]).apply([0,-.024,.023])
    def vessel(self,n,m):
        r=RAD[n]*min(1,max(.00000001,m/(DENS[n]*np.pi*RAD[n]**2*.008))**(1/3))
        return r,m/(DENS[n]*np.pi*r*r)
    def log(self,a,b,lot,m):
        self.transfer.append(dict(tick=self.tick,source=a,dest=b,lot=lot,kg=float(m)))
    def emit(self,n,m,p,v,src,portion=-1):
        self.flight.append((n,m,np.array(p,float),np.array(v,float),src,portion))
    def fly(self):
        flight=self.flight;self.flight=[]
        for n,m,p,v,src,portion in flight:
            prev=p.copy();p+=.05*v+[0,0,-.0122625];v[2]-=.4905
            dest=None;z=-1;idx=-1
            if np.linalg.norm(p[:2]-DRESS[:2])<.069 and n in self.pool:
                z=DRESS[2]+.005+sum(self.pool.values())/(990*np.pi*.057**2)
                dest='dressing_bowl'
            elif n=='shaved' and src=='parmesan':
                if abs(p[0]-SHAVE[0])<.14 and abs(p[1]-SHAVE[1])<.047:
                    z=BLOCK+.001+sum(q[1] for q in self.chips if q[0]==portion)/2.2;dest='shaving_mat'
            else:
                a=self.b[1:49];dx,dy=(p[:2]-a[:,:2]).T
                c=np.cos(a[:,H]);s=np.sin(a[:,H])
                overlap=(abs(c*dx+s*dy)<a[:,RX])&(abs(c*dy-s*dx)<a[:,RY])
                tops=a[:,Z]+np.where(np.cos(a[:,R])>=0,a[:,HI],a[:,LO])
                overlap&=tops<prev[2]+.004
                if overlap.any():
                    idx=1+np.argmax(np.where(overlap,tops,-10));z=tops[idx-1];dest=self.names[idx]
            if dest is None and n in ('shaved','grated','dressing'):
                for j,plate in enumerate(PLATES):
                    if np.linalg.norm(p[:2]-plate[:2])<.116:
                        z=BLOCK+.005;dest='plate_'+str(j);break
                if np.linalg.norm(p[:2]-SALAD[:2])<.165:
                    z=BLOCK+.005;dest='bowl_residue'
            if dest and p[2]<=z:
                p[2]=z
                if dest=='dressing_bowl':self.pool[n]+=m
                elif dest=='shaving_mat':self.chips.append((portion,m,p.copy()))
                elif idx<0:self.captured.setdefault(dest,[]).append((n,m,p.copy()))
                else:
                    self.deposit(idx,n,m,p,velocity=v)
                self.log(src,dest,n,m)
                self.signal.append((p.tolist(),min(.08,m*19),'flow' if n not in ('shaved','grated','parmesan') else 'fracture'))
            elif p[2]<.912:
                self.waste[n]=self.waste.get(n,0)+m;self.log(src,'residue',n,m)
            else:self.flight.append((n,m,p,v,src,portion))
    def deposit(self,i,n,m,pos,velocity=None,temperature=21.):
        if velocity is not None:
            self.v[i]+=m/(self.b[i,M]+m)*(velocity-self.v[i])
        self.dose[n][i]+=m;self.b[i,M]+=m;self.h[i,18]+=m
        if n=='olive_oil':self.b[i,DOSE]=min(1.,self.dose[n][i]/.001)
        if n in ('shaved','grated','dressing','black_pepper','olive_oil','salt'):
            # Preserve material coordinates through tossing and release.
            local=Rotation.from_euler('xyz',[self.b[i,R],0,self.b[i,H]]).inv().apply(pos-self.p[i])
            self.film.append([i,n,m,local])
            if n in ('dressing','shaved','grated'):
                j=int(n!='dressing')
                old=self.coat_mass[i,j].sum()
                self.coat_C[i,j]+=(temperature-self.coat_C[i,j])*m/(old+m)
                self.coat_mass[i,j,int(local[2]<0)]+=m
                self.wet_cells.add((i,j))
    def inlet(self):
        q=self.link;n=self.stock;d=self.b[self.ix['spoon']]
        m=q[22];avail=q[12]+m
        if m>0:
            if n=='dressing':
                for x in self.pool:self.pool[x]*=q[12]/avail
            else:self.reserve[n]=q[12]
            self.spoon[n]+=m
            self.log('bowl' if n=='dressing' else 'cup','spoon',n,m)
        self.tool_data=dict(lot=n,level_m=q[29] if m else q[5]+q[6],angle_rad=q[30] if m else d[R],
            rim_m=[q[32],q[33],q[28]] if m else self.lip().tolist(),final_rim_m=self.lip().tolist(),
            final_surface_m=q[5]+q[6],tip_m=d[:3].tolist(),food_N=q[31],food_impulse_Ns=q[20],
            force_N=(q[25:28]*20).tolist(),reaction_N=(-q[25:28]*20).tolist(),work_J=q[21],
            deep_m=q[23],wet_width_m=q[24],source_before_kg=avail,source_after_kg=q[12],
            admitted_kg=m,loaded_kg=d[M],crossed=bool(q[10]))
        if q[20]>0:
            self.event('scoop',**self.tool_data)
            self.signal.append((self.lip().tolist(),min(.11,2*q[20]+7*m),'flow'))
    def scoop(self,n,src,avail,limit,record):
        if n=='dressing' and self.stir<.12:return 0.
        t='spoon';d=self.b[self.ix[t]];r,h=self.vessel(n,avail)
        self.stock=n;self.spoon[n]=0.
        # Incline until the leading edge is the lowest point of the bowl,
        # draw the wetted edge across the pool, then roll back to retain it.
        roll=1.18
        offset=.024*math.cos(roll)+.023*math.sin(roll)
        floor=.005+.024*math.sin(roll)-.023*math.cos(roll)
        start=min(.009,r*.4)
        self.carry({t:[*(src+[0,offset+start,.068]),roll,0.]},True,.07)
        q=self.link;q.fill(0)
        q[:15]=[1,self.ix[t],-1,*src[:2],src[2]+.005,h,r,DENS[n],
            self.ledger['mix']['viscosity_Pa_s'] if n=='dressing' else .11,0,limit,avail,
            DENS[n]*np.pi*RAD[n]**2*.008,RAD[n]]
        if record and self.sensor and self.sensor.pace:self.sensor.begin('transfer',src+[0,.012,.038],.245,26)
        self.move({t:src+[0,offset+start,floor+.001]},.32)
        self.move({t:src+[0,offset-.26*r,floor-.00025]},.45)
        if q[11]>1e-9:
            self.move({t:src+[0,offset,floor-.00025]},.35)
            self.wait(.22)
        # Keep bottom tangent to the ceramic while rotating the mouth upward.
        for a in np.linspace(roll,0,10)[1:]:
            y=min(1.,.024*np.tan(a)/.046)
            z=.024*y*np.sin(a)-.023*y*y*np.cos(a)
            self.move({t:[*(src+[0,offset*a/roll,.005+z]),a,0.]},.05)
        q[0]=0
        self.move({t:src+[0,0,.126]},.34)
        return self.spoon[n]
    def dose_spoon(self,n,amount,spots):
        src=DRESS if n=='dressing' else CUPS[n]
        t='spoon';d=self.b[self.ix[t]]
        capacity=.000030*DENS[n]
        left=amount
        for batch in range(math.ceil(amount/capacity-1e-9)+3):
            avail=sum(self.pool.values()) if n=='dressing' else self.reserve[n]
            if min(avail,left)<(1.e-6 if n in ("salt","black_pepper") else 8.e-6):break
            charge=self.scoop(n,src,avail,min(capacity,avail,left),n=='dressing' and not self.adhesion and batch==0)
            if charge<1e-10:break
            left-=charge
            routes=spots if n!='dressing' else spots[batch::4]+spots[(batch+2)%4::4]
            if not routes:routes=spots
            for j,dst in enumerate(routes):
                if isinstance(dst,str):
                    f=self.b[self.ix[dst]]
                    goal=f[:3]+[0,0,max(f[LO],f[HI])+.064]
                else:goal=dst+[0,0,.092]
                goal[1]+=.024*math.cos(1.30)+.023*math.sin(1.30)
                if j==0:self.carry({t:[*goal,0,0]},True,.094)
                else:
                    self.move({t:[*goal,0,0]},.26);self.wait(.14)
                self.move({t:[*goal,1.30,0]},.14)
                def drain():
                    m=min(self.spoon[n],charge/len(routes)/4*min(1.,max(0.,(math.sin(d[R])-.22)/.52)))
                    if m>1e-12:
                        self.spoon[n]-=m;d[M]-=m
                        self.emit(n,m,self.lip(),d[VX:VZ+1],'spoon')
                self.wait(.20,drain)
                if n=='dressing' and j==0 and batch==0:self.camera('drizzle_'+str(len(self.adhesion)),SALAD+[0,0,.085],.50)
                if n=='dressing':self.adhesion[self.tick]=float(self.dose['dressing'].sum())
            self.wait(.2)
            if self.spoon[n]>1e-10:
                self.waste[n]=self.waste.get(n,0)+self.spoon[n]
                self.log('spoon','utensil_residue',n,self.spoon[n])
            d[M]-=self.spoon[n]
            self.spoon[n]=0.
        self.park(t)
    def spread(self,pairs):
        # Shear transfer between actual contacting surfaces on impact.
        for n,a in pairs:
            if a not in self.ix or n not in self.ix:continue
            i,j=self.ix[n],self.ix[a]
            if not (1<=i<=48 and 1<=j<=48):continue
            available=self.coat_mass[i,0]-self.bound[i]
            other=self.coat_mass[j,0]-self.bound[j]
            if available.sum()<other.sum():i,j,available,other=j,i,other,available
            impulse=pairs[n,a][0]
            # Contact squeezing and relative sliding drive redistribution.
            coupling=min(.36,1-math.exp(-6*impulse-1.8*np.linalg.norm(self.v[i]-self.v[j])))
            m=coupling*(available.sum()-other.sum())
            if m<.00001:continue
            scale=1.-(m/available.sum())*available/np.maximum(1.e-15,self.coat_mass[i,0])
            for item in self.film:
                if item[0]==i and item[1]=='dressing':item[2]*=scale[int(item[3][2]<0)]
            self.b[i,M]-=m;self.h[i,18]-=m;self.dose['dressing'][i]-=m
            self.coat_mass[i,0]*=scale
            contact=.5*(self.p[i]+self.p[j])
            contact[2]=self.p[j,2]+(self.b[j,HI] if self.p[j,2]<self.p[i,2] else -self.b[j,LO])
            self.deposit(j,'dressing',m,contact,velocity=self.v[i],temperature=self.coat_C[i,0])
            self.log(self.names[i],self.names[j],'dressing',m)
    def blade(self,n,op):
        i=self.ix[n];f=self.b[i];t='knife';d=self.b[self.ix[t]];q=self.link
        probe=op=='probe';yaw=(-1 if n.startswith('breastA') else 1)*math.pi/2
        self.pitch_target=.96 if probe else 0.
        if probe:
            p=f[:3].copy();p[2]+=f[LO]
            low=f[Z]-.006
        else:
            # Local left interface is paired with the preceding strip.
            seam=self.geo[n]['Inside'][0][:self.seam_size]
            seam=Rotation.from_quat(self.q[i]).apply(seam)+f[:3]
            bottom=seam[:,2].min();low=max(BOARD[2],bottom)-.006
            p=np.array([seam[:,0].mean(),np.mean([seam[:,1].min(),seam[:,1].max()])-.05*np.sign(yaw),seam[:,2].max()])
        self.carry({t:[*(p+[0,0,.031]),0,yaw]},True,.052)
        q.fill(0);q[:3]=[4 if probe else 3,self.ix[t],i]
        if not probe:q[3:7]=[p[0],min(seam[:,1]),max(seam[:,1]),p[2]]
        d[TOUCH]=i;d[STIFF]=94 if probe else 121
        work=imp=penetration=0.
        def measure():
            nonlocal work,imp,penetration
            if d[TOOLJ]<=0:return
            depth=p[2]-d[Z];imp+=d[TOOLJ]
            work+=max(0.,depth-penetration)*d[TOOLJ]*20
            penetration=max(penetration,depth)
            self.tool_data=dict(tool=t,cell=n,op=op,tip_m=d[:3].tolist(),
                heel_m=(d[:3]+Rotation.from_quat(self.q[self.ix[t]]).apply([.1,0,0])).tolist(),
                Ns=d[TOOLJ],work_J=work,penetration_m=penetration,edge_yaw_rad=d[H],
                seam=None if probe else [*q[3:7],bottom],pitch_rad=self.pitch)
            self.event('blade',**self.tool_data)
        if not probe and n=='breastA_05' and self.sensor:
            self.sensor.begin('slice',f[:3]+[0,0,.016],.199,16,'cut')
        self.move({t:[p[0],p[1],low]},.43,measure);self.wait(.14,measure)
        if probe and penetration>=f[LO] and imp>0:
            self.probes[n]=dict(tick=self.tick,center_C=self.h[i,1],depth_m=penetration,
                 thickness_m=f[LO]+f[HI],opacity=self.h[i,13],impulse_Ns=imp)
            self.camera('probe_'+n,p,.29)
        if not probe and work>.003 and p[2]-penetration<=bottom+.0002:
            self.break_at(n,work,t)
            loss=f[M]*.007*self.h[i,13]
            self.juice[n]=loss;self.h[i,7]-=loss/f[INITIAL];self.h[i,17]+=loss
            self.log(n,'board_juice','chicken_water',loss)
            self.pending_fracture=self.signal[-1] if self.signal else None
        d[TOUCH]=-1;q[0]=0
        self.move({t:p+[0,0,.062]},.25)
        self.pitch_target=0.
        return work
    def press(self,t,n,op,loc=None):
        if op in ('slice','probe'):return self.blade(n,op)
        if op in ('bash','crush','mash'):
            from .prep import stroke
            return stroke(self,t,n,op)
        i=self.ix[n];j=self.ix[t];d=self.b[j];f=self.b[i]
        tip=f[:3].copy() if loc is None else loc.copy()
        top=f[HI] if math.cos(f[R])>0 else f[LO]
        tip[2]=f[Z]+top
        self.carry({t:[*(tip+[0,0,.035]),0,0]},True,.05)
        d[TOUCH]=i;d[STIFF]=440
        depth=.006
        work=0.;penetration=0.;imp=0.
        def load():
            nonlocal work,penetration,imp
            imp+=d[TOOLJ]
            if d[TOOLJ]<=0:return
            new=max(0.,f[Z]+top-d[Z])
            work+=max(0.,new-penetration)*d[TOOLJ]/.05+d[RUB]
            penetration=max(penetration,new)
        self.move({t:tip+[0,0,-depth]},.30,load);self.wait(.1,load)
        self.move({t:tip+[.012 if op in ('mash','rub') else 0,0,-depth]},.15,load)
        self.event('contact',tool=t,cell=n,op=op,Ns=imp,work_J=work,penetration_m=penetration,tip_m=d[:3].tolist())
        d[TOUCH]=-1;self.move({t:tip+[0,0,.061]},.22)
        return work
    def break_at(self,n,work,tool):
        d=self.b[self.ix[n]]
        if d[WELD]==self.ix[n]:return
        self.broken.append(n);d[WELD]=self.ix[n]
        self.event('fracture',piece=n,tool=tool,work_J=work)
        self.signal.append((d[:3].tolist(),min(.21,work*12),'fracture'))
    def abrade(self,tool,amount,staging,lot,portion=-1):
        # A spring-loaded cutter travels tangentially over the same progressively
        # thinning block. Removal is limited by measured frictional work.
        i=self.ix['parmesan'];f=self.b[i];d=self.b[self.ix[tool]]
        start=f[M];energy=0.;take=0.;goal=min(start,amount)
        ratio=1 if lot=='shaved' else 1.25
        sign=1
        self.carry({tool:f[:3]+[-.045,0,f[HI]+.022]},True,.065)
        d[TOUCH]=i;d[STIFF]=820
        def rasp():
            nonlocal energy,take
            energy+=d[RUB]
            m=min(max(0.,goal-take),d[RUB]*.021/ratio)
            if m<1e-10:return
            take+=m;f[M]=max(1e-9,start-take)
            # Plane successive lamellae off the top. The base stays seated.
            f[HI]=(f[LO]+.01836)*f[M]/.120-f[LO]
            self.signal.append((d[:3].tolist(),min(.13,d[RUB]*1.8),'fracture'))
            if staging is not None:
                d[M]+=m
                self.pending.append((lot,m,portion))
            else:
                self.emit(lot,m,d[:3]+[0,.008*np.sin(self.tick),.001],d[VX:VZ+1]*.14,'parmesan',portion)

        if self.sensor and lot=='grated' and portion==3:
            self.sensor.begin('sprinkle',PLATES[3]+[0,0,.108],.441,14,'garnish')
        for j in range(36):
            depth=.013 if tool=='grater' else .017
            self.move({tool:f[:3]+[sign*.045,0,f[HI]-depth]},.28,rasp)
            sign*=-1
            if take>=goal-1e-8:break
        self.event('abrasion',tool=tool,lot=lot,removed_kg=take,work_J=energy,remaining_kg=f[M])
        d[TOUCH]=-1
        if staging is not None:
            self.carry({tool:staging+[0,0,.073]},True,.076)
            self.move({tool:[*(staging+[0,0,.073]),1.24,0]},.16)
            if math.sin(d[R])>.62:
                for x,m,num in self.pending:
                    d[M]-=m
                    self.emit(x,m,d[:3].copy(),self.rng.uniform([-.071,-.061,0],[.071,.061,.02]),'parmesan',num)
                self.pending.clear()
            self.wait(.22)
        self.park(tool)
