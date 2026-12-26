"""Reconstruct loaded heat and mixing from room poses and contact impulses."""
from math import dist, expm1, hypot, isfinite
from .physical import local, hit
from .salad import _lid


def close(a,b,field,tol=1.e-5):
    if not isfinite(a) or not isfinite(b) or abs(a-b)>tol:
        raise ValueError('measured '+field+' differs from independent replay')


def check_summary(meta,readings):
    for k,v in readings.items():
        close(meta[k],v,k)


def normal(item):
    q=item['quat']
    if abs(hypot(*q)-1.)>1.e-5 or len(item['xyz_m'])!=3 or not all(map(isfinite,q+item['xyz_m'])):
        raise ValueError('invalid vessel pose')
    x,y,z,w=q
    return (2*(x*z+y*w),2*(y*z-x*w),1.-2*(x*x+y*y))


class Braiser:
    """08C4 accepts the registered frying vessel under the same thermal gates."""
    kinds=('sesame_oil','pork_mince','stir_fry_vegetables','egg_noodles','sweet_chilli_sauce')
    counts=(5,24,22,20,8)
    grams=(41.,350.,320.,350.,60.)

    def __init__(self,meta,lots):
        m=self.record=meta['stir_fry']
        if (meta['key']!='08C4' or meta['pan']!=m['name'] or m['name']!='Braiser'
                or meta['dial']!=m['dial'] or m['dial']!='LeftGas' or meta['dt_s']!=.05
                or ('asset' in meta and not meta['asset'].endswith('kitchen_08/scene.usda'))):
            raise ValueError('wrong Kitchen 08 frying station')
        check_summary(m,dict(rated_W=3200.,coupling=.48,rim_m=.172,floor_m=.007))
        close(meta['floor_radius_m'],.113,'Braiser radius')
        self.names=[p['name'] for p in meta['parts']]
        self.ids={name:i for i,name in enumerate(self.names)}
        self.groups=[]
        self.mobile=[]
        group=[p['group'] for p in meta['components']]
        if group!=[j for j,count in enumerate(self.counts) for _ in range(count)]:
            raise ValueError('wrong stir-fry cluster count or order')
        for j,kind in enumerate(self.kinds):
            w=lots.weights[kind]
            if set(w)!={i for i,k in enumerate(group) if k==j}:
                raise ValueError('wrong stir-fry dose '+kind)
            close(sum(w.values()),self.grams[j],kind)
            self.groups.append(w)
        self.mobile=[(0.,.095,.26,.25,.45)[i] for i in group]
        self.capacity=[p['input_g']**(2./3.) for p in meta['parts']]
        self.sauce=[self.groups[4].get(i,0.) for i in range(len(group))]
        self.work=[0.]*len(group)
        self.core_vapor={i:0. for i in self.groups[1]}
        self.base=self.handle=22.
        self.last=None
        self.power_J=self.worst=self.peak=self.pork_J=self.hot=0.
        self.meat=self.veg=self.meat_best=self.veg_best=self.stir=self.path=0.
        self.qualified=self.meat_contact_s=self.raw_peak=0.
        self.range_C=None

    def source(self,row,dt):
        body=row['tools']['Braiser']
        xyz=body['xyz_m']
        axis=normal(body)
        close(dist(row['pan_xyz'],[a+b*.007 for a,b in zip(xyz,axis)]),0.,'Braiser floor',1.e-6)
        seated=(axis[2]>=.9 and abs(xyz[2]-.958)<.014 and dist(xyz[:2],(-.235,.179))<.095)
        watts=row['power_W']
        if not 0.<=watts<=3200.+1.e-6 or not 0.<=row['knob']<=1.:
            raise ValueError('invalid gas or dial reading')
        close(watts,3200.*row['knob'] if row['knob']>.025 else 0.,'LeftGas input')
        incoming=watts*.48 if seated else 0.
        # The native station updates once per measurement. Its two metal
        # nodes exchange heat before the recorded body-to-food debit.
        link=.1304*(self.base-self.handle)
        self.handle+=dt*(link-.45*(self.handle-22.))/(597.38*.12)
        self.base+=dt*(incoming-link-2.5*(self.base-22.))/(597.38*.88)
        close(row['pan_C'],self.base,'Braiser energy',.0001)
        self.worst=max(self.worst,abs(row['pan_C']-self.base))
        self.base-=row['heat_J']/(597.38*.88)
        self.power_J+=incoming*dt
        return body,seated,incoming

    def step(self,s,row,inside,served,graph,dt):
        body,seated,incoming=self.source(row,dt)
        ps=row['pieces']
        xyz=[local(p['xyz'],body['xyz_m'],body['quat']) for p in ps]
        delta=[dist(a,b) for a,b in zip(xyz,self.last or xyz)]
        self.last=xyz
        contact=[inside[i] and 'Braiser' in graph[n] for i,n in enumerate(self.names)]
        present=seated and any(contact)
        reported=row.get('food_signals',{})
        temp=row['pan_C']
        self.peak=max(self.peak,temp if present else 0.)
        def fraction(group,fn):
            w=self.groups[group]
            return min(1.,sum(g for i,g in w.items() if fn(i))/sum(w.values()))
        pork,veg,noodles=(fraction(g,inside.__getitem__) for g in (1,2,3))
        touching=fraction(1,contact.__getitem__)
        loaded=present and pork>=.85
        self.meat=self.meat+dt if loaded and temp>=100. and veg<=.02 else 0.
        self.veg=self.veg+dt if loaded and temp>=90. and veg>=.85 and noodles<=.02 else 0.
        self.meat_best=max(self.meat_best,self.meat)
        self.veg_best=max(self.veg_best,self.veg)
        self.hot+=dt if loaded and temp>=145. else 0.
        # The worker's time counter allows any loaded contact. A pork
        # reading here additionally requires an actual metal-to-meat pair.
        s.pop('wok_C',None)
        if loaded and touching>0.:
            self.meat_contact_s+=dt
            self.pork_J+=sum(ps[i]['heat_J'] for i in self.groups[1] if contact[i])
            if temp<100. or (self.power_J>0. and self.pork_J>0.):
                s['wok_C']=temp
                self.raw_peak=max(self.raw_peak,temp)
                self.qualified+=dt
                self.range_C=[min(temp,(self.range_C or [temp])[0]),self.raw_peak]
        moved=0.
        for i,name in enumerate(self.names):
            if inside[i] and graph[name].get('ENPaddle',0.)>.00002:
                self.work[i]+=min(.015,delta[i])
                if delta[i]>.00032:
                    moved+=delta[i]
        if dt and moved:
            self.stir+=dt
            self.path+=moved
        if noodles>0. and any(inside[i] and g for i,g in enumerate(self.sauce)):
            edges=[]
            for pair,force in row['contacts_Ns'].items():
                i,j=(self.ids.get(a) for a in pair.split('/'))
                if i is not None and j is not None and inside[i] and inside[j] and force>=.00002:
                    edges.append((i,j))
            for i,j in sorted(edges):
                if min(ps[i]['C'],ps[j]['C'])<46.:
                    continue
                amount=min(.26,.012+24.*(delta[i]+delta[j]))
                a,b=self.capacity[i],self.capacity[j]
                flux=amount*(self.sauce[i]*b-self.sauce[j]*a)/(a+b)
                self.sauce[i]-=flux
                self.sauce[j]+=flux
        close(sum(self.sauce),60.,'sauce conservation')
        if min(self.sauce)<0.:
            raise ValueError('negative sauce tracer')
        def here(i):
            return inside[i] or served[i]
        measured=dict(pork_wok_frac=pork,vegetable_wok_frac=veg,noodle_wok_frac=noodles,
            braiser_seated=float(seated),estimated_delivered_W=incoming,
            direct_metal_fraction=sum(contact)/len(contact),
            pork_cooked_frac=fraction(1,lambda i:here(i) and ps[i]['core_C']>=68.),
            pork_browned_frac=fraction(1,lambda i:here(i) and ps[i]['brown']>.04),
            pork_stirred_frac=fraction(1,lambda i:self.work[i]>.001),
            vegetable_in_dish_frac=fraction(2,served.__getitem__),
            noodle_coated_frac=fraction(3,lambda i:here(i) and self.sauce[i]>.014*self.capacity[i]),
            paddle_loaded_s=self.stir,stir_work_path_m=self.path)
        for name,value in dict(measured,wok_C=temp).items():
            if name in reported:
                close(reported[name],value,name)
        s.update(measured,pork_metal_fraction=touching)

    def finish(self,info):
        values=dict(heat_input_integral_J=self.power_J,peak_loaded_C=self.peak,
                    longest_pork_window_s=self.meat_best,longest_vegetable_window_s=self.veg_best,
                    loaded_heat_over_145_s=self.hot,stir_s=self.stir,stir_m=self.path,trace_total_g=sum(self.sauce))
        check_summary(self.record,values)
        end=self.record['sauce_tracer_g']
        if len(end)!=len(self.sauce):
            raise ValueError('wrong number of sauce tracers')
        for a,b in zip(end,self.sauce):
            close(a,b,'sauce share')
        info['frying_vessel']=dict(values,name='Braiser',dial='LeftGas',rated_W=3200.,coupling=.48,
            capacity_J_K=597.38,metal_residual_C=self.worst,direct_pork_s=self.meat_contact_s,
            direct_pork_net_J=self.pork_J,verified_pork_s=self.qualified,range_with_pork_C=self.range_C,
            pork_core_vapor_g=sum(self.core_vapor.values()),
            unresolved=['noodle soaking and straining','slurry preparation','mince breakup'])


def coverage(row):
    lid,pan=(row['tools'][k] for k in ('CasseroleLid','Casserole'))
    x,y,z=local(lid['xyz_m'],pan['xyz_m'],pan['quat'])
    upright=normal(pan)
    cosine=sum(a*b for a,b in zip(upright,normal(lid)))
    shade=min(1.,_lid(x,y,.112,.099)*abs(cosine)) if .101<=z<=.185 else 0.
    force=hit(row,'CasseroleLid','Casserole')/.05
    held=(row.get('fixture') or {}).get('body') in ('CasseroleLid','Casserole')
    supported=force>.4 and abs(z-.105)<.0035 and cosine>.992 and upright[2]>.985 and not held
    return force,shade,shade if supported else 0.


class Simmer:
    """04C3 needs actual lid weight, hot liquid and both lentils in the pot."""
    def __init__(self,meta,lots):
        m=self.record=meta['lid_simmer']
        if (meta['key']!='04C3' or meta['pan']!=m['vessel'] or m['vessel']!='Casserole'
                or m['lid']!='CasseroleLid' or meta['dt_s']!=.05 or meta['dial']!='Knob4'):
            raise ValueError('wrong casserole or lid')
        check_summary(m,dict(rim_m=.105,radius_m=.112,open_radius_m=.099))
        self.initial=[p['input_g'] for p in meta['parts']]
        self.names=[p['name'] for p in meta['parts']]
        self.w=dict(lots.weights)
        self.w['brine']={i:g for i,g in self.w['canned_kidney_beans'].items()
                         if meta['parts'][i]['group']=='bean liquor'}
        for name,grams in [('brine',160.),('canned_kidney_beans',400.),('puy_lentils',70.),
                           ('red_lentils',30.),('vegetable_stock',800.),('chopped_tomatoes',400.)]:
            close(sum(self.w[name].values()),grams,name)
        self.liquid=[self.w['vegetable_stock'].get(i,0.)+self.w['chopped_tomatoes'].get(i,0.)
                     for i in range(len(self.initial))]
        self.dose=[0.]*len(self.initial)
        self.covered=self.peak=self.gap=self.moving=self.stir=self.open=self.best=0.
        self.boiled=self.seated=False
        self.start=self.spoon=None
        self.cycles=0

    def step(self,s,row,inside,served,graph,dt,geometry):
        load,shade,rest=geometry
        ps=row['pieces']
        remain=[p['mass_g']/g for p,g in zip(ps,self.initial)]
        def fraction(k,plate=False):
            w=self.w[k]
            return min(1.,sum(g*remain[i] for i,g in w.items() if inside[i] or
                              (plate and served[i]))/sum(w.values()))
        stock=fraction('vegetable_stock')
        lime=fraction('lime')
        brine=fraction('brine')
        wet=[g*remain[i] if inside[i] else 0. for i,g in enumerate(self.liquid)]
        sauce=sum(g*p['C'] for g,p in zip(wet,ps))/sum(wet) if sum(wet)>0. else None
        loaded=stock>=.72 and lime<=.02 and min(brine,fraction('puy_lentils'),fraction('red_lentils'))>=.85
        if loaded:
            self.peak=max(self.peak,sauce)
            self.boiled|=sauce>=95.
        hot=loaded and self.boiled and rest>=.95 and 88.<=sauce<=102. and row['pan_C']>=88.
        t=row['time_s']
        if hot:
            if self.start is None:
                self.start=t-dt
            self.covered+=dt
        self.cycles+=int(rest>=.95 and not self.seated)
        self.seated=rest>=.95
        if stock>.55:
            for i,p in enumerate(ps):
                if inside[i]:
                    self.dose[i]+=dt*min(1.,max(0.,(p['core_C']-75.)/16.))
        xy,center=(row['tools'][k]['xyz_m'] for k in ('ENPaddle','Casserole'))
        pos=[a-b for a,b in zip(xy,center)]
        speed=dist(pos,self.spoon)/dt if self.spoon is not None and dt else 0.
        self.spoon=pos
        force=sum(graph[n].get('ENPaddle',0.) for i,n in enumerate(self.names) if inside[i])/.05
        moving=(.012<speed<.75 and force>.035 and hypot(*pos[:2])<.099 and 0.<pos[2]<.105 and shade<.1)
        if self.start is not None and self.covered<5399.99:
            self.gap=max(self.gap,t-self.start)
            self.moving=self.moving+dt if moving else 0.
            if self.moving>=.1:
                self.start=t
                self.stir+=dt
        uncovered=(self.covered>=5300. and shade<=.1 and sauce is not None and sauce>=80. and lime<=.02)
        self.open=self.open+dt if uncovered else 0.
        self.best=max(self.best,self.open)
        tender=sum(-g*expm1(-self.dose[i]/1500.) for k in ('puy_lentils','red_lentils')
                   for i,g in self.w[k].items() if inside[i] or served[i])/100.
        observed=dict(lid_contact_N=load,lid_cover_frac=shade,lid_seated_frac=rest,
                      bean_brine_pan_frac=brine,lime_pan_frac=lime,lime_pan_or_served_frac=fraction('lime',True),
                      lentil_soft_frac=min(1.,tender),carrot_pan_frac=fraction('carrot'),stock_pan_frac=stock,
                      loaded_paddle_N=force,loaded_stir_s=self.stir,sauce_near_boil=float(self.boiled),
                      uncovered_reduction_s=self.best,longest_stir_gap_s=self.gap)
        if sauce is not None:
            observed['sauce_C']=sauce
        # An empty vessel and a missing lid trial do not measure a zero-second
        # simmer. A laden cold pot under a resting lid does.
        if (loaded and self.cycles) or self.covered>0.:
            observed['covered_simmer_s']=self.covered
        for name,value in observed.items():
            if name in row.get('food_signals',{}):
                close(row['food_signals'][name],value,name)
        s.update(observed)

    def finish(self,info):
        readings=dict(covered_simmer_s=self.covered,peak_liquid_C=self.peak,
                      longest_stir_gap_s=self.gap,loaded_stir_s=self.stir,
                      uncovered_reduction_s=self.best,seatings=self.cycles)
        check_summary(self.record,readings)
        info['simmer']=dict(readings,boil_observed=self.boiled,brine_input_g=160.,
                            unresolved=['skin removal','whole-aubergine charring','rice plating'])
