"""Independent inventory, metering, gravity and seal checks for 07C1 revision B2."""
import math
from collections import Counter
from .physical import hit

TOOLS=['ENWhisk','ENPaper','ENMeasure','ENTurner','ENMix']
GARNISH=['ENWedge'+str(i) for i in range(4)]+['ENCaster']
IDS=(0,1,2,3,6)


class Portions:
    def __init__(self,meta):
        self.pours=[]
        self.meta=meta
        self.names=[d['name'] for d in meta['parts']]
        self.lots=meta['lot_ids']
        self.allocation=meta['piece_inputs_g']
        n=len(meta['deposits'])
        self.seals=[0]*n
        self.garnish=set()
        self.damage=[0.]*n
        self.velocity=[(0.,0.,0.)]*n
        self.flight=None
        self.charged=0.
        if (n>12 or self.names!=TOOLS+GARNISH+[f'ENRound{i:02d}' for i in range(n)]
                or set(self.names[5:])!=set(self.allocation)):
            raise ValueError('wrong B2 utensil, garnish or pancake manifest')
        if self.lots!=[v['id'] for v in meta['inputs']] or len(self.lots)!=8:
            raise ValueError('wrong B2 ingredient order')
        self.mass={v['id']:v['mass_g'] for v in meta['inputs']}
        self.fate={v['id']:v for v in meta['outputs']}
        for p in meta['parts'][5:]:
            grams=self.allocation[p['name']]
            if min(grams.values())<0 or abs(sum(grams.values())-p['input_g'])>.001:
                raise ValueError('wrong B2 piece mass')
        if abs(meta['reservoir_g']['ENPaper'][self.lots[-1]]-self.mass[self.lots[-1]])>.001:
            raise ValueError('wrong paper oil charge')
        for i in (4,5):
            lot=self.lots[i]
            names=GARNISH[:4] if i==4 else GARNISH[4:]
            if abs(sum(self.allocation[x][lot] for x in names)-self.mass[lot])>.001:
                raise ValueError('wrong B2 garnish quantity')

    def transfer(self,prev,row):
        dt=self.meta['dt_s']
        cup=row['pieces'][2]
        if prev and row['bowl_g']<prev['bowl_g']-.00001:
            d=[x-y for x,y in zip(cup['xyz'],row['prep_xyz'])]
            if (hit(row,'ENMeasure','ENMix')/dt<=.02 or cup['nz']<=.92 or
                    d[2]>=.021 or math.hypot(*d[:2])>=.052):
                raise ValueError('batter removed without metering contact')
            self.charged+=prev['bowl_g']-row['bowl_g']
        if prev and cup['nz']<-.55 and self.charged>.01 and self.flight is None:
            t=row['time_s']
            u,v=cup['xyz'],prev['pieces'][2]['xyz']
            velocity=[((x-a)-(y-b))/dt for x,y,a,b in zip(u,v,row['pan_xyz'],prev['pan_xyz'])]
            h=max(0.,u[2]-row['pan_xyz'][2]-.01)
            duration=(velocity[2]+math.sqrt(velocity[2]**2+2*9.81*h))/9.81
            xy=[u[i]+duration*velocity[i] for i in (0,1)]
            self.flight=(t,t+duration,xy,h,velocity,self.charged)
            self.charged=0.
        if abs(row['cup_load_g']-self.charged)>.001:
            raise ValueError('unbalanced ladle')
        dep=row.get('deposit')
        if dep:
            if self.flight is None:
                raise ValueError('round appeared without inverted ladle')
            start,end,xy,h,velocity,mass=self.flight
            if (abs(dep['release_s']-start)>.00001 or not -.00001<=row['time_s']-end<dt+.00001
                    or math.dist(dep['xy'],xy)>.00001 or math.dist(xy,row['pan_xyz'][:2])>.022
                    or abs(dep['release_height_m']-h)>.00001
                    or math.dist(dep['launch_velocity_m_s'],velocity)>.00001 or abs(mass-dep['g'])>.001):
                raise ValueError('inconsistent ballistic release')
            expected=self.allocation[dep['body']]
            if (dep!=self.meta['deposits'][len(self.pours)]
                    or math.dist([expected[self.lots[i]] for i in IDS],dep['lots_g'])>.00001):
                raise ValueError('inconsistent portion ingredient vector')
            self.pours.append(dep)
            self.flight=None
        if row['spill_g']>.001 or abs(row['airborne_g']-(self.flight[-1] if self.flight else 0.))>.001:
            raise ValueError('unbalanced released portion')

    def step(self,prev,row):
        dt=self.meta['dt_s']
        ps=row['pieces']
        for name,p in zip(self.names,ps):
            x,y,z,w=p['quat']
            if (abs(math.hypot(x,y,z,w)-1.)>.00001 or abs(1-2*(x*x+y*y)-p['nz'])>.00001
                    or p['xyz']!=row['xyz_m'][name]):
                raise ValueError('inconsistent B2 pose')
        self.transfer(prev,row)
        seal=row['tool_seal']
        if seal is not None:
            if prev is None or seal not in self.names[5:len(ps)]:
                raise ValueError('seal on absent portion')
            if prev['tool_seal']!=seal:
                if hit(prev,'ENTurner',seal)<=1e-9:
                    raise ValueError('turner attachment without contact')
                if seal in GARNISH:
                    self.garnish.add(seal)
                else:
                    self.seals[self.names.index(seal)-10]+=1
        for i,p in enumerate(ps[10:]):
            if len(prev['pieces'])<=10+i:
                continue
            prior=prev['pieces'][10+i]
            vel=[(x-y)/dt for x,y in zip(p['xyz'],prior['xyz'])]
            if seal==self.names[10+i]:
                acceleration=[(x-y)/dt for x,y in zip(vel,self.velocity[i])]
                acceleration[2]+=9.81
                mass=.524/12-prior['vapor_g']*.001
                capacity=2*math.pi*.014*prior['thickness_m']*(50+12000*prior['set_frac']**3)
                self.damage[i]=max(self.damage[i],mass*math.hypot(*acceleration)/capacity)
            self.velocity[i]=vel
        if math.dist(self.damage[:len(self.pours)],row['load_capacity_ratio'])>.0001:
            raise ValueError('inconsistent perimeter tear load')

    def finish(self,ps,supported,landed,row,info,errors):
        info.update(peak_tear_load_ratio=self.damage,seal_counts=self.seals,
                    garnish_carried=sorted(self.garnish),metered_doses=len(self.pours))
        if (len(self.pours)!=len(self.seals) or set(GARNISH)!=self.garnish
                or any(x<2 for x in self.seals) or any(x>=1 for x in self.damage)):
            errors.append('missing assisted transfer or damaged pancake')
        served,evaporated=Counter(),Counter()
        for i,p in enumerate(ps):
            contribution=self.pours[i]['lots_g']
            weights=[0.,contribution[1]*.75,contribution[2]*.88,0.,0.]
            for j,m,w in zip(IDS,contribution,weights):
                loss=p['vapor_g']*w/sum(weights)
                evaporated[self.lots[j]]+=loss
                if landed and i in supported:
                    served[self.lots[j]]+=m-loss
        for name in GARNISH:
            if landed and max(hit(row,name,t) for t in ('ENDish','ENWarmer'))>1e-9:
                served.update(self.allocation[name])
        for k in self.lots:
            actual=self.fate[k]
            if (abs(served[k]-actual['served_g'])>.001 or
                    abs(evaporated[k]-actual['evaporated_g'])>.001 or actual['waste_g']>.001):
                errors.append('B2 final measured fate mismatch '+k)
