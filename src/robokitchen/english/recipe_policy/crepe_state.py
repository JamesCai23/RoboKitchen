"""Scalar checks for the 12-sector bowl and the three-node pancake sheets."""
from math import atan2, dist, exp, expm1, hypot, isclose, isfinite, pi, sqrt, cos
from .physical import hit
from .pour import TOOLS

BATCH=(100.,110.,300.,14.,.4)
DOSE=sum(BATCH)/12
BASE_MASS=.524/12  # kilograms, salt affects the ingredient ledger only
AREA=pi*.061**2
LAYERS=tuple(f*BASE_MASS for f in (.2,.2,.6))
AVAILABLE=tuple(f*BASE_MASS for f in (.046,.046,.27))
RACK=(-.923,2.355,1.117)


def match(x,y,label):
    if not isfinite(x) or not isclose(x,y,abs_tol=1.e-5,rel_tol=1.e-8):
        raise ValueError('inconsistent pancake '+label)


def relative(row,i,frame):
    return tuple(a-b for a,b in zip(row['pieces'][i]['xyz'],row[frame]))


def reset_cells():
    edges=[sum(BATCH[:i]) for i in range(6)]
    return [[max(0.,min(edges[k+1],(j+1)*DOSE)-max(edges[k],j*DOSE))
             for k in range(5)] for j in range(12)]


class Bowl:
    """Independent conservative exchange of flour, egg, milk, oil and salt."""
    def __init__(self,meta):
        self.cells=reset_cells()
        if any(dist(x,y)>1.e-6 for x,y in zip(self.cells,meta['initial_sector_g'])):
            raise ValueError('pre-mixed or changed bowl reset')
        self.lumps=[cell[0] for cell in self.cells]
        self.travel=self.angle=0.
        self.draws=[]
        self.dose_angles=[]
        self.cv,self.lump=self.uniformity()
        self.charged=0.
        self.jets=0

    def uniformity(self):
        ratios=[[x/max(sum(row),1.e-12) for x in row] for row in self.cells]
        largest=0.
        for column in zip(*ratios):
            mean=sum(column)/12
            deviation=sqrt(sum((x-mean)**2 for x in column)/12)
            largest=max(largest,deviation/max(mean,1.e-12))
        return largest,min(1.,sum(self.lumps)/max(sum(v[0] for v in self.cells),1.e-10))

    def mix(self,travel,angle):
        self.travel+=travel
        delta=[[0.]*5 for _ in range(12)]
        for j in range(12):
            w=travel*(.7+.3*cos(j*pi/6-angle))
            k=(j+1)%12
            amount=-.42*expm1(-14*w)
            self.lumps[j]*=exp(-3.4*w)
            for i in range(5):
                flow=amount*(self.cells[k][i]-self.cells[j][i])
                delta[j][i]+=flow
                delta[k][i]-=flow
        self.cells=[[x+d for x,d in zip(row,change)] for row,change in zip(self.cells,delta)]
        self.cv,self.lump=self.uniformity()

    def step(self,prev,row):
        speed=0.
        if prev:
            dt=row['time_s']-prev['time_s']
            inventory=sum(map(sum,self.cells))
            depth=.001*inventory/(1030*pi*.088**2)
            w=relative(row,0,'prep_xyz')
            whisk,_,cup=row['pieces'][:3]
            immersed=min(1.,max(0.,(depth+.012-w[2])/.012))
            if (immersed and .008<w[2] and hypot(*w[:2])<.069 and whisk['nz']>.75
                    and hypot(*whisk['force_N'])>.005):
                travel=immersed*dist(w[:2],relative(prev,0,'prep_xyz')[:2])
                speed=travel/dt
                self.mix(travel,atan2(w[1],w[0]))
            pressure=hit(row,'ENMeasure','ENMix')/dt
            match(pressure,row['intake_N'],'intake force')
            c=relative(row,2,'prep_xyz')
            if (inventory>1.e-8 and pressure>.02 and cup['nz']>.92 and c[2]<.021
                    and hypot(*c[:2])<.052 and self.charged<DOSE-1.e-8):
                head=pressure/(9.81*1030*.0013)+depth
                dose=min(inventory,DOSE-self.charged,dt*.64*.00034*1030000*sqrt(19.62*head))
                scale=max(0.,1.-dose/inventory)
                self.cells=[[g*scale for g in v] for v in self.cells]
                self.lumps=[g*scale for g in self.lumps]
                self.charged+=dose
                self.jets+=1
            x,y,z=relative(row,2,'pan_xyz')
            u,v,_=relative(prev,2,'pan_xyz')
            if self.charged>.1 and z<.14 and .003<hypot(x,y)<.032 and hypot(u,v)>.003:
                delta=atan2(u*y-v*x,u*x+v*y)
                if abs(delta)<.7:
                    self.angle+=delta
            if self.charged>.01 and cup['nz']<-.55 and prev['airborne_g']==0:
                self.charged=0.
            if row.get('deposit'):
                d=row['deposit']
                match(abs(self.angle),d['swirl_rad'],'orbital discharge')
                if abs(self.angle)<3.2 or dist(d['lots_g'],[g/12 for g in BATCH])>.001:
                    raise ValueError('incorrect pancake volume, attribution or swirl')
                self.dose_angles.append(abs(self.angle))
                self.draws.append(dict(time_s=row['time_s'],cv=self.cv,lump_frac=self.lump))
                self.angle=0.
        match(sum(map(sum,self.cells)),row['bowl_g'],'pressure-driven volume')
        match(self.charged,row['cup_load_g'],'metered mass')
        match(self.cv,row['food_signals']['batter_composition_cv'],'mixing variance')
        match(self.lump,row['food_signals']['batter_lump_frac'],'lump fraction')
        return speed


class Sheet:
    """Two crusts and a core. Track evaporated mass and total stored energy."""
    def __init__(self,angle):
        self.angle=angle
        self.temperatures=[21.]*3
        self.loss=[0.]*3
        self.setting=[0.]*3
        self.dwell=[0.]*2
        self.brown=[0.]*2
        self.coverage=.34
        self.heat=self.max_residual=0.
        self.turned=self.lifted=self.plated=False
        self.first=self.flip=self.delivered=None

    def set_fraction(self):
        return .2*(self.setting[0]+self.setting[1])+.6*self.setting[2]

    def ready(self,i):
        return self.dwell[i]>=45. and self.setting[i]>=.84 and .07<=self.brown[i]<=.90

    def thickness(self):
        return .004*(1-sum(self.loss)/BASE_MASS)/self.coverage

    def integrate(self,heat,dt):
        self.heat+=sum(heat)
        conductance=AREA*self.coverage*dt/(.4*self.thickness())
        for j in range(2):
            flux=(.49-.2*self.loss[j]/AVAILABLE[j])*conductance*(self.temperatures[j]-self.temperatures[2])
            heat[j]-=flux
            heat[2]+=flux
        for j in range(3):
            heat_cap=(LAYERS[j]-self.loss[j])*3200.
            surplus=(self.temperatures[j]-100.)*heat_cap+heat[j]
            if surplus>0.:
                vapor=min(AVAILABLE[j]-self.loss[j],surplus/2.26e6)
                self.loss[j]+=vapor
                surplus-=2.26e6*vapor
            t=100.+surplus/((LAYERS[j]-self.loss[j])*3200.)
            self.temperatures[j]=t
            self.setting[j]-=(1.-self.setting[j])*expm1(-.19*dt*min(1.,max(0.,(t-58.)/20.))**2)
            if j<2:
                self.brown[j]-=(1.-self.brown[j])*expm1(-.016*dt*(max(0.,t-110.)/25.)**1.65)
        enthalpy=sum((t-21.)*3200.*(m-v) for t,m,v in zip(self.temperatures,LAYERS,self.loss))
        out=sum(self.loss)*(2.26e6+3200.*79.)
        self.max_residual=max(self.max_residual,abs(self.heat-enthalpy-out))
        if self.max_residual>.0001:
            raise ValueError('pancake energy imbalance')

    def check(self,p):
        for x,y,label in [(self.temperatures,p['faces_C']+[p['core_C']],'layer temperatures'),
                          (self.dwell,p['faces_s'],'contact duration'),(self.brown,p['color'],'browning')]:
            match(dist(x,y),0.,label)
        match(self.set_fraction(),p['set_frac'],'coagulation')
        match(self.coverage,p['spread_frac'],'spread')
        match(self.thickness(),p['thickness_m'],'sheet height')
        match(1000*sum(self.loss),p['vapor_g'],'mass loss')
        match(DOSE-p['vapor_g'],p['mass_g'],'retained mass')


class Pancakes:
    def __init__(self,meta):
        self.bowl=Bowl(meta)
        self.sheets=[]
        self.plate=22.
        self.dish_heat=self.pan_heat=self.air_heat=self.rack_heat=0.
        self.loads={}
        self.hold=self.longest=0.
        self.active=None

    def limits(self,row):
        caps=dict(zip(TOOLS[:4],(4.232,3.864,5.658,4.968)))
        caps['ENWarmer']=20*(.39+.0437*len(self.sheets))
        for tool,p in zip(TOOLS[:4],row['pieces'][:4]):
            if not 0<=p['peak_N']<=caps[tool]+1.e-5 or hypot(*p['force_N'])>p['peak_N']+1.e-5:
                raise ValueError('unbounded preparation utensil')
        if row.get('fixture'):
            f=row['fixture']
            body=f['body']
            if (body not in caps or abs(f['cap_N']-caps[body])>1.e-5 or
                    not 0<=f['peak_N']<=caps[body]+1.e-5 or hypot(*f['force_N'])>f['peak_N']+1.e-5):
                raise ValueError('unbounded tray or utensil')
            self.loads[body]=max(self.loads.get(body,0.),f['peak_N'])

    def step(self,prev,row,oven,power,seated,pan_contact):
        t=row['time_s']
        dt=t-prev['time_s'] if prev else 0.
        self.limits(row)
        speed=self.bowl.step(prev,row)
        pieces=row['pieces'][10:]
        if len(pieces)!=len(self.sheets) or sum(pan_contact)>1:
            raise ValueError('unexplained or overlapping pancake')
        if seated!=oven['seated']:
            raise ValueError('inconsistent warmer support')
        match(power,oven['power_W'],'oven power')
        near=dist(row['oven_xyz'],RACK)<.12
        air=oven['air_C']
        qair=dt*.94*(air-self.plate) if near else 0.
        qrack=dt*3.*(oven['rack_C']-self.plate) if seated and near else 0.
        tray=qair+qrack if near else dt*.94*(22.-self.plate)
        pan=0.
        names=['ENRound%02d'%i for i in range(len(pieces))]
        lower=[]
        for i,p in enumerate(pieces):
            j=max((k for k,a in enumerate(pieces) if a['xyz'][2]<p['xyz'][2]-.001
                   and hit(row,names[i],names[k])>1.e-9),default=None,key=lambda k:pieces[k]['xyz'][2])
            lower.append(-1 if hit(row,names[i],'ENWarmer')>1.e-9 else j)
        stack=set()
        for i in sorted(range(len(pieces)),key=lambda k:pieces[k]['xyz'][2]):
            if lower[i]==-1 or lower[i] in stack:
                stack.add(i)
                if self.sheets[i].delivered is None:
                    self.sheets[i].delivered=t
        if stack and seated and oven['door']<.04 and air>=40. and self.plate>35.:
            if self.active is None:
                self.active=t
            self.longest=max(self.longest,t-self.active)
            self.hold+=dt
        else:
            self.active=None
        heats=[[0.]*3 for _ in pieces]
        for i,(p,f) in enumerate(zip(pieces,self.sheets)):
            if prev and len(prev['pieces'])>10+i:
                if dist(p['xyz'],prev['pieces'][10+i]['xyz'])>dt*2.4:
                    raise ValueError('discontinuous pancake transport')
            j=int(p['nz']<0.)
            if (abs(p['nz'])<.6 and p['xyz'][2]-row['pan_xyz'][2]>.065 and
                    row['tool_seal']==names[i]):
                f.lifted=True
            if p['nz']<-.85 and f.flip is None:
                if not f.lifted or f.set_fraction()<.84 or not f.ready(0):
                    raise ValueError('reversed pancake without cooked face and loaded lift')
                f.flip=t
            if f.flip is not None and p['nz']>.85:
                raise ValueError('pancake turned back')
            if pan_contact[i]:
                if f.delivered is not None:
                    raise ValueError('served pancake returned to pan')
                if f.first is None:
                    f.first=t
                k=(1-f.set_fraction())**2*(.75+.07*min(12.,f.angle))
                f.coverage-=(1-f.coverage)*expm1(-dt*k)
                transfer=dt*400.*AREA*f.coverage*(row['pan_C']-f.temperatures[j])
                heats[i][j]+=transfer
                pan+=transfer
                f.dwell[j]+=dt
            elif lower[i]==-1:
                transfer=dt*.87*(self.plate-f.temperatures[j])
                tray-=transfer
                heats[i][j]+=transfer
            elif lower[i] is not None:
                other=lower[i]
                k=int(pieces[other]['nz']>=0.)
                transfer=dt*.83*(self.sheets[other].temperatures[k]-f.temperatures[j])
                heats[i][j]+=transfer
                heats[other][k]-=transfer
            inside=dist(p['xyz'],RACK)<.14
            for k in (0,1):
                if (k==j and (pan_contact[i] or lower[i] is not None)) or (k!=j and i in lower):
                    continue
                transfer=dt*18.*AREA*((air if inside else 22.)-f.temperatures[k])
                heats[i][k]+=transfer
                if inside:
                    qair+=transfer
        for f,h,p in zip(self.sheets,heats,pieces):
            f.integrate(h,dt)
            f.check(p)
        self.plate+=tray/(390*.85)
        self.dish_heat+=tray
        self.pan_heat+=pan
        self.air_heat+=qair
        self.rack_heat+=qrack
        match(self.plate,row['food_signals']['tray_C'],'warmer temperature')
        match(pan,row['heat_J'],'pan energy')
        match(qair,row['oven_air_J'],'air energy')
        match(qrack,row['oven_rack_J'],'rack energy')
        if row.get('deposit'):
            self.sheets.append(Sheet(self.bowl.dose_angles[-1]))
        return speed,stack

    def finish(self,info,errors):
        if any(not (f.ready(0) and f.ready(1)) or f.flip is None or
               f.delivered is None or f.flip>=f.delivered for f in self.sheets):
            errors.append('unverified face or transfer')
        info['metered_sheet_audit']=dict(
            bowl_shear_m=self.bowl.travel,meter_intakes=self.bowl.jets,loaded_turns_rad=self.bowl.dose_angles,
            dose_states=self.bowl.draws,peak_forces_N=self.loads,pan_to_food_J=self.pan_heat,
            to_tray_J=self.dish_heat,from_oven_air_J=self.air_heat,from_rack_J=self.rack_heat,
            longest_warm_interval_s=round(self.longest,4),total_warm_exposure_s=round(self.hold,4),
            sheets=[dict(first_hot_contact_s=f.first,flip_s=f.flip,stacked_s=f.delivered,
                         core_C=f.temperatures[-1],faces_C=f.temperatures[:2],face_brown=f.brown,
                         set_fraction=f.set_fraction(),faces_s=f.dwell,evaporated_g=1000*sum(f.loss),
                         max_balance_residual_J=f.max_residual) for f in self.sheets])
