"""01C1, independently integrate heat, motion-driven exchange and serving contact."""
import math
from .review import _number

TOL = 2.e-5


def _match(v, expected, label, tolerance=TOL):
    if not _number(v) or abs(v-expected)>tolerance:
        raise ValueError('wet '+label+' does not follow measured inputs')


def _neighbors(positions, radius):
    for i, point in enumerate(positions):
        for j in range(i):
            gap=math.dist(point, positions[j])
            if gap<=radius:
                yield i,j,gap


class WetState:
    """Verify the finite-volume model using a scalar, pairwise implementation."""
    def __init__(self, meta, initial):
        self.meta=meta
        self.names=[p['name'] for p in meta['parts']]
        if self.names!=['ENWet%02d'%i for i in range(38)]+['ENButter'] or meta['dt_s']!=.05:
            raise ValueError('unrecognized wet control resolution or body manifest')
        self.names.pop()
        self.weights=[p['input_g'] for p in meta['parts']]
        self.prev=None
        self.prev_cup=None
        self.prev_lots=initial
        self.reset_cv=None
        self.bowl_C=22.
        self.power_J=self.bowl_J=self.draw_J=0.
        self.peak_residual=self.peak_allocation=self.peak_temp_error=0.
        self.mix_samples=0
        self.returned=None
        self.fold_peaks=[]
        self.above=False

    def _mix(self,row,lots,local_points,in_cup,touched):
        # Pairwise, equal and opposite exchanges. Reject whole-cup translation
        # and apparent homogenisation without a submerged stroke.
        last=self.prev_lots
        dt=self.meta['dt_s']
        expected=last
        if self.prev_cup and touched:
            pts=[local_points[n] for n in self.names]
            vel=[[(z-q)/dt for z,q in zip(local_points[n],self.prev_cup[n])] for n in self.names]
            contributions=[]
            degree=[0.]*len(pts)
            for i,j,gap in _neighbors(pts,.031):
                if self.names[i] not in in_cup or self.names[j] not in in_cup:
                    continue
                shear=max(0.,math.dist(vel[i],vel[j])-.003)
                w=min(.32,dt*shear/max(.008,gap))
                if w:
                    contributions.append((i,j,w))
                    degree[i]+=w
                    degree[j]+=w
            expected=[v.copy() for v in last]
            for i,j,w in contributions:
                rate=w/max(1.,max(degree[i],degree[j])*1.42)
                for k in range(4):
                    transfer=rate*(last[j][k]-last[i][k])
                    expected[i][k]+=transfer
                    expected[j][k]-=transfer
            self.mix_samples+=bool(contributions)
        delta=max(math.dist(a,b) for a,b in zip(expected,lots))
        if delta>1.e-6:
            raise ValueError('wet lot attribution inconsistent with local shear')
        self.peak_allocation=max(self.peak_allocation,delta)
        self.prev_lots=lots
        self.prev_cup=local_points

    def _heat(self,row,edges):
        now=row['pieces']
        earlier=self.prev['pieces'] if self.prev else None
        dt=self.meta['dt_s']
        q=[0.]*len(now)
        prior=[p['C'] for p in earlier] if earlier else [22.]*len(now)
        links=[0.]*len(now)
        pos=[p['xyz'] for p in now[:-1]]
        for i,j,_ in _neighbors(pos,.022):
            f=(prior[j]-prior[i])*.34*dt
            links[i]+=f
            links[j]-=f
        received=0.
        for i,n in enumerate(self.names):
            p=now[i]
            if self.meta['pan'] in edges[n]:
                q[i]=.39*dt*(p['input_C']-prior[i])
            if self.meta['plate'] in edges[n]:
                debit=.39*dt*(prior[i]-self.bowl_C)
                received+=debit
                links[i]-=debit
            prev=earlier[i] if earlier else {}
            cap=self.weights[i]*3.47
            before_loss=prior[i]+(q[i]+links[i]-.005*dt*(prior[i]-22.))/cap
            prior_vapour=prev.get('vapor_g',0.)
            allowance=max(0.,row['lot_g'][i][1]*.4-prior_vapour)
            vapor=min(max(0.,before_loss-99.)*cap/2257.,allowance)
            temp=before_loss-vapor*2257./cap
            self.peak_temp_error=max(self.peak_temp_error,abs(p['C']-temp))
            _match(p['C'],temp,'surface temperature')
            _match(p['core_C'],temp,'core temperature')
            _match(p['vapor_g'],prior_vapour+vapor,'cream evaporation')
            for channel,level,coefficient in [('set_frac',56.,.0052),('brown',118.,.002)]:
                fraction=1.-(1.-prev.get(channel,0.))*math.exp(-dt*coefficient*max(0.,temp-level))
                _match(p[channel],fraction,channel,1.e-7)
        self.bowl_C+=received/265.
        _match(row['bowl_C'],self.bowl_C,'serving bowl temperature')
        _match(row['bowl_input_J'],received,'heat transfer to bowl')
        self.bowl_J+=received
        # Butter has a separate latent melting plateau and surface/core pair.
        p=now[-1]
        old=earlier[-1] if earlier else {}
        m=self.weights[-1]
        capacity=m*2.1
        area=math.pi*self.meta['parts'][-1]['radius_m']**2
        old_skin=prior[-1]
        old_core=old.get('core_C',22.)
        if self.meta['pan'] in edges['ENButter']:
            q[-1]=1800.*area*dt*(p['input_C']-old_skin)
        conduction=(old_skin-old_core)*capacity*dt/5.
        skin=old_skin+(q[-1]-conduction-(old_skin-22.)*area*18.*dt)/(.4*capacity)
        old_melt=old.get('set_frac',0.)
        latent=min(max(0.,skin-33.)*.4*capacity,(1.-old_melt)*m*46.)
        skin-=latent/(.4*capacity)
        _match(p['C'],skin,'butter surface')
        _match(p['core_C'],old_core+conduction/(.6*capacity),'butter core')
        _match(p['set_frac'],old_melt+latent/(m*46.),'butter melting')
        _match(p['brown'],1.-(1.-old.get('brown',0.))*math.exp(-dt*.0017*max(0.,skin-116.)),
               'butter browning')
        _match(row['heat_J'],sum(q),'heat transfer from pan')
        self.peak_residual=max(self.peak_residual,abs(row['heat_J']-sum(q)))
        self.draw_J+=sum(q)
        self.power_J+=row['power_W']*dt if earlier else 0.
        if self.draw_J>self.power_J+.5:
            raise ValueError('net heat to eggs exceeds the heater input')

    def check(self,row,edges,in_cup,in_pan,local_points,touched,s):
        if self.prev is None:
            self.reset_cv=s['egg_composition_cv']
            if self.reset_cv<.5:
                raise ValueError('mixture already uniform at reset')
        self._mix(row,row['lot_g'],local_points,in_cup,touched)
        self._heat(row,edges)
        if self.meta.get('revision')=='F':
            over=[n for n in self.names if n in in_pan]
            central=sum(math.dist(row['xyz_m'][n][:2],row['pan_xyz'][:2])<.055 for n in over)
            if row['pan_distribution']!=dict(central_parcels=central,supported_parcels=len(over)):
                raise ValueError('inconsistent curd collection tally')
        if self.meta.get('revision') in ('E','F'):
            def upright(body):
                q=row['tools'][body]['quat']
                return 1.-2.*(q[0]**2+q[1]**2)>.95
            rest=not row.get('fixture') and all(
                'board' in edges[n] and upright(n) for n in ('ENMix','ENMilkPan','ENRest'))
            rest=rest and 'ENRest' in edges['ENSpoon'] and 'ENMix' not in edges['ENSpoon']
            if not rest:
                self.returned=None
            elif self.returned is None:
                self.returned=row['time_s']
        if s['spoon_contact_N']>=.08 and s['egg_lift_mm']>=2:
            if not self.above:
                self.fold_peaks.append([row['time_s'],row['time_s'],s['egg_lift_mm']])
            self.fold_peaks[-1][1]=row['time_s']
            self.fold_peaks[-1][2]=max(self.fold_peaks[-1][2],s['egg_lift_mm'])
            self.above=True
        else:
            self.above=False
        self.prev=row

    def finish(self, info, errors):
        d=self.prev['time_s']-self.returned if self.returned is not None else 0.
        if self.meta.get('revision') in ('E','F') and d<1.-1.e-6:
            errors.append('utensils not supported and upright for the last second')
        if not self.mix_samples:
            errors.append('no measured mixer exchange')
        info['wet_material']=dict(
            cup_shear_samples=self.mix_samples,reset_composition_cv=self.reset_cv,
            peak_exchange_error_g=self.peak_allocation,peak_temperature_error_C=self.peak_temp_error,
            peak_metal_heat_error_J=self.peak_residual,pan_to_food_J=self.draw_J,
            serving_bowl_received_J=self.bowl_J,appliance_input_J=self.power_J,
            final_bowl_C=self.bowl_C,tools_returned_s=d,
            loaded_lifts_s_mm=[a for a in self.fold_peaks if a[1]-a[0]>=.1-1.e-6])
