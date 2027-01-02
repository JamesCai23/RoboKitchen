"""Serving-spoon liquid. Lengths in m, masses in g, temperatures in C.

Each material packet is either in flight, in a mobile film, or pinned.
Counter totals and moments are reductions, never separate inventories.
"""
from collections import Counter
import math
import numpy as np
from lens import names,rotation
from support import PourBed
from loading import seated_chain
from scoop import volume

PLATES=tuple(names.index('plate'+str(h)) for h in range(2))
DIRECTIONS=np.column_stack([np.cos(np.arange(12)*np.pi/6),np.sin(np.arange(12)*np.pi/6)])

class Parcel:
    def __init__(self,serial,mix,point,speed,temperature):
        self.serial=serial
        self.mix=mix
        self.p=point.copy()
        self.speed=speed
        self.temp=temperature
        self.owner=None
        self.previous=None
        self.plate=None
        self.direction=np.zeros(2)
        self.head=0.
        self.down=0.
        self.contact=None
        self.on_beef=False

class Dressing:
    def __init__(self):
        self.active=[]
        self.serial=0
        self.pinned=[Counter() for _ in names]
        self.moment=np.zeros((len(names),3))
        self.bound=np.zeros(len(names))
        self.centres=np.zeros((len(names),3))
        self.pool_C=np.full(2,21.)
        self.pool_xy=np.zeros((2,2))
        self.first=Counter()
        self.via=Counter()
        self.traces=[]
        self.poured=Counter()
        self.last_plate=np.full(len(names),-1,dtype=int)

    def launch(self,w,lip,flux,mix,head):
        # Integrate the actual 48 mouth strips in six lateral bands. Each
        # band carries its fraction of the entire homogeneous mixture.
        self.poured.update(mix)
        for lane in np.array_split(np.arange(len(lip)),6):
            rate=flux[lane]
            if rate.sum()<=0:continue
            p=np.average(lip[lane],weights=rate,axis=0)
            fraction=rate.sum()/flux.sum()
            batch=Counter({k:g*fraction for k,g in mix.items()})
            speed=max(0.,-math.sin(w.pos('spoon')[3]))*math.sqrt(19.62*head)
            a=Parcel(self.serial,batch,p,speed,w.spoon_C)
            self.serial+=1
            self.active.append(a)
            w.event('sauce_exit',a.serial,p.tolist(),dict(batch),a.temp,speed)

    @property
    def flying(self):
        return [a for a in self.active if a.owner is None]

    def local(self,w,i,p):
        local=rotation(*w.q[i,3:]).T@(p-w.q[i,:3])
        if i in w.meat:
            local/=1-min(1.,w.brown[w.meat.index(i)].mean())*np.array([.05,.07,.06])
        return local

    @staticmethod
    def weight(mix,local):
        g=sum(mix.values())
        return np.array([g*local[0],g*local[1],mix['soy_sauce']+.38*mix['chuck_steak']])

    def stick(self,w,a,ratio):
        i=a.owner
        kept=Counter({k:g*ratio for k,g in a.mix.items()})
        local=self.local(w,i,a.p)
        self.moment[i]+=self.weight(kept,local)
        self.pinned[i].update(kept)
        a.mix.subtract(kept)
        return sum(kept.values())

    def exchange(self,w,a,g):
        # Lumped exchange for a wet patch. Use the loaded side of the
        # actual section, retaining sensible heat in the draining fraction.
        i=a.owner
        if i in PLATES:
            h=PLATES.index(i)
            held=sum(self.pinned[i].values())
            self.pool_xy[h]+=(a.p[:2]-w.q[i,:2]-self.pool_xy[h])*g/(g+held)
            self.pool_C[h]+=(a.temp-self.pool_C[h])*g/(g+held)
            a.temp=self.pool_C[h]
            return
        if i in w.meat:
            j=w.meat.index(i)
            z=self.local(w,i,a.p)[2]
            layer=int(np.clip(round(10+z/w.dz[j,0]),0,20))
            c=w.raw[i]*3.45/21
            rim=w.edge_fraction[j]
            t=(1-rim)*w.T[j,layer]+rim*w.edge_T[j,layer]
        else:
            c=w.raw[i]*3.91
            t=w.temp[i]
        fluid=g*3.6
        Q=.63*(a.temp-t)/(1/c+1/fluid)
        a.temp-=Q/fluid
        if i in w.meat:
            w.T[j,layer]+=Q/c
            w.edge_T[j,layer]+=Q/c
        else:
            w.temp[i]+=Q/c
        return Q

    def impact(self,w,a,r,bed,dt):
        i=bed.ids[int(r[0])]
        a.p[2]=r[2]
        g=sum(a.mix.values())
        h=PLATES.index(i) if i in PLATES else int(w.bed[i][-1])
        a.owner=i
        a.plate=h
        first=a.previous is None
        if first:self.first[names[i]]+=g
        if names[i][0] in 'KE':a.contact=names[i]
        if i in w.meat:
            if a.contact and not a.on_beef:self.via[(a.contact,names[i])]+=g
            a.on_beef=True
        self.last_plate[i]=h
        source_C=a.temp
        heat=self.exchange(w,a,g)
        # Dissipate vertical momentum into the actual supported chain.
        # Static weight of the retained portion enters the NEXT solve.
        impulse=.001*g*a.speed
        plate=names[PLATES[h]]
        chain=[] if i in PLATES else seated_chain(w,i,plate)
        if chain is not None:
            for n in chain+[plate]:
                w.load[names.index(n)]+=impulse/dt
            w.J[i,2]+=impulse
            s=w.scales[plate]
            s['impact_Ns']+=impulse
            s['net_N'][2]+=impulse/dt
            s['bench_reaction_N'][2]+=impulse/dt
            s['load_kg']=s['net_N'][2]/9.81
            arm=a.p[:2]-w.q[PLATES[h],:2]
            s['moment_Nm'][0]+=arm[1]*impulse/dt
            s['moment_Nm'][1]-=arm[0]*impulse/dt
        else:
            w.v[i,2]-=impulse/(w.inertia_mass[i]+.001*g)
        w.sound('pour',a.p[0],.6*g*a.speed*a.speed)
        # Thin porous stems roll off more readily than broad cut faces.
        # Adsorption slows as a patch saturates. Inclination reduces hold-up.
        grade=np.linalg.norm(r[3:])
        affinity=.36 if i in w.meat else .14 if names[i][0]=='E' else .23
        adhesion=affinity/(1+.34*sum(self.pinned[i].values()))/(1+.25*grade)
        ratio=1. if i in PLATES or g<.00025 else adhesion
        pinned=self.stick(w,a,ratio)
        hit=dict(parcel=a.serial,first=first,source='spoon' if first else names[a.previous],
                 body=names[i],face=int(r[1]),xyz_m=a.p.tolist(),gradient=r[3:].tolist(),
                 g=g,pinned_g=pinned,mobile_g=sum(a.mix.values()),incoming_C=source_C,
                 film_C=a.temp,into_food_J=heat,impulse_Ns=impulse)
        self.traces.append(hit)
        w.event('sauce_hit',hit)
        a.previous=i
        a.speed=0.
        a.direction=-r[3:]/max(.1,grade)
        a.down=a.p[2]
        a.head=min(.0018,.00012+.0027*math.sqrt(sum(a.mix.values())))
        return ratio<1.

    def slide(self,w,a,bed,dt):
        # Move on the current upper envelope, using less than one stem
        # diameter per step. A free edge starts a new ballistic sweep.
        i=a.owner
        start=a.p.copy()
        g=sum(a.mix.values())
        budget=(.12+.11*min(1.,g/.1))*dt
        state=np.array([*a.p,*a.direction,a.head,a.down],dtype=np.float64)
        action=bed.trace(len(bed.ptr),bed.ptr.ctypes.data,bed.offsets.ctypes.data,
                         bed.ids.index(i),DIRECTIONS.ctypes.data,budget,state.ctypes.data)
        a.p[:]=state[:3]
        a.direction[:]=state[3:5]
        a.head,a.down=state[5:]
        if action==0:
            self.stick(w,a,1.)
            w.event('capillary_stop',a.serial,names[i],a.p.tolist(),g)
            return False
        if action==2:
            a.owner=None
            a.speed=math.sqrt(19.62*max(0.,min(a.head,start[2]-a.p[2])))
            w.event('sauce_edge',a.serial,names[i],start.tolist(),a.p.tolist(),g)
            return True
        w.event('sauce_slide',a.serial,names[i],start.tolist(),a.p.tolist(),g)
        return True

    def advance(self,w,dt):
        self.traces=[]
        if not self.serial:return
        for h,p in enumerate(PLATES):
            g=sum(self.pinned[p].values())
            if g:
                # Exchange with the glazed ceramic (estimated 0.70 W/K).
                Q=dt*.70*(self.pool_C[h]-w.temp[p])
                Q=np.clip(Q,-abs(self.pool_C[h]-w.temp[p])*g*3.6,abs(self.pool_C[h]-w.temp[p])*g*3.6)
                self.pool_C[h]-=Q/(3.6*g)
                w.temp[p]+=Q/320.
        if not self.active:return
        bed=PourBed(w)
        moving=[]
        for a in self.active:
            if a.owner is not None:
                if self.slide(w,a,bed,dt):moving.append(a)
                continue
            r=bed.rays(a.p+[0.,0.,1.e-8])[0]
            fall=a.speed*dt+.5*9.81*dt**2
            if r[0]>=0 and a.p[2]-fall<=r[2]:
                a.speed=math.sqrt(a.speed**2+19.62*max(0.,a.p[2]-r[2]))
                if self.impact(w,a,r,bed,dt):moving.append(a)
            else:
                a.p[2]-=fall
                a.speed+=9.81*dt
                if a.p[2]<0:
                    w.waste.update(a.mix)
                    w.event('sauce_miss',a.serial,a.p.tolist(),dict(a.mix))
                else:moving.append(a)
        self.active=moving
        # Rebuild both serving ledgers from mutually exclusive supports.
        self.bound[:]=[sum(c.values()) for c in self.pinned]
        moments=self.moment.copy()
        for c in w.film:c.clear()
        for i in np.flatnonzero(self.bound):
            w.film[self.last_plate[i]].update(self.pinned[i])
        for a in moving:
            if a.owner is None:continue
            w.film[a.plate].update(a.mix)
            self.bound[a.owner]+=sum(a.mix.values())
            moments[a.owner]+=self.weight(a.mix,self.local(w,a.owner,a.p))
        self.centres=moments/np.maximum(self.bound[:,None],1.e-15)
        w.glaze[:]=self.bound[w.meat]
        w.glaze_moment[:]=moments[w.meat]

    def report(self):
        return dict(hits=self.traces,first_g=dict(self.first),
            mushroom_to_beef_g={a+'>'+b:g for (a,b),g in self.via.items()},
            exit_g=dict(self.poured),on_body_g={names[i]:float(self.bound[i]) for i in np.flatnonzero(self.bound)},
            on_ceramic_g=[dict(self.pinned[i]) for i in PLATES],pool_C=self.pool_C.tolist(),
            centre_xy_m=self.pool_xy.tolist(),
            moving=[dict(id=a.serial,on=names[a.owner] if a.owner is not None else None,
                    xyz_m=a.p.tolist(),g=dict(a.mix),C=a.temp) for a in self.active])
