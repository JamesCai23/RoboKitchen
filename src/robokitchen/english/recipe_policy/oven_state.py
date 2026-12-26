"""Contact-dependent heat accounting for the native 390 g baking tray."""
import math

from .physical import hit
from .review import _number


def _exchange(hot, cold, area):
    # Equivalent linearised radiative conductance plus free-convection term.
    a,b=hot+273.15,cold+273.15
    return area*(hot-cold)*(11.+.87*5.67e-8*(a+b)*(a*a+b*b))


class OvenState:
    """Check the complete thermal circuit independently from the controller."""
    def __init__(self,meta):
        self.parts=meta['parts']
        self.meta=meta
        self.rack=meta['native_oven']['rack_xyz']
        self.tray='ENMix'
        self.peak=0.
        self.energy=0.
        self.escaped=0.
        self.vapor=0.
        self.maxima={}
        self.seated_at=None
        self.loaded=[]
        self.peak_steps={}
        self.force_limit=min(112.,20.*(.390+sum(p['input_g'] for p in self.parts)*.001))
        self.issue=None
        if not all('radius_m' in p and 'height_m' in p for p in self.parts):
            self.issue='missing food thermal geometry'

    def _equal(self,a,b,label):
        if not _number(a) or not _number(b):
            raise ValueError('invalid oven '+label)
        delta=abs(a-b)
        if delta>1.e-4:
            raise ValueError('inconsistent oven '+label)
        self.maxima[label]=max(self.maxima.get(label,0.),delta)

    def sample(self,previous,row,seated):
        if self.issue:
            return
        o=row['oven']
        if 'air0_C' not in o or 'rack0_C' not in o:
            self.issue='missing measured furnace inlet temperatures'
            return
        dt=self.meta['dt_s'] if previous else 0.
        ps=row['pieces']
        if len(ps)!=len(self.parts):
            raise ValueError('oven part count changed')
        plate=previous['oven']['tray_C'] if previous else 22.
        air,rack=o['air0_C'],o['rack0_C']
        if o['tray_peak_N']<0 or not 0<=o['tray_cap_N']<=self.force_limit+1.e-5:
            raise ValueError('unregistered tray force cap')
        if (o['tray_peak_N']>o['tray_cap_N']+1.e-5
                or math.hypot(*o['tray_force_N'])>o['tray_peak_N']+1.e-5):
            raise ValueError('unbounded tray force')
        self.peak=max(self.peak,o['tray_peak_N'])
        if seated and self.seated_at is None:
            self.seated_at=row['time_s']
        inside=math.dist(row['oven_xyz'],self.rack)<.15
        to_tray=_exchange(air,plate,.056)*dt if inside else 0.
        conduct=3.*(rack-plate)*dt if seated else 0.
        to_room=0. if inside else _exchange(plate,22.,.056)*dt
        self._equal(o['air_to_dish_J'],to_tray,'air to tray')
        self._equal(o['rack_to_dish_J'],conduct,'rack to tray')
        heat=air_draw=debit=lost=0.
        # A fillet or dumpling shades and exchanges heat with its measured bed.
        shading=[0.]*len(ps)
        links=[0.]*len(ps)
        before=previous['pieces'] if previous else [dict(C=22.,core_C=22.,vapor_g=0.) for _ in ps]
        if dt and self.meta.get('key') in ('04C5','05C1'):
            factor=.58 if self.meta['key']=='05C1' else .82
            for i in range(1,len(ps)):
                impulse=hit(row,self.parts[0]['name'],self.parts[i]['name'])
                if impulse<=1.e-9 or ps[i]['xyz'][2]<=ps[0]['xyz'][2]:
                    continue
                load=min(1.,impulse/(self.parts[i]['input_g']*.001*9.81*dt))
                area=math.pi*self.parts[i]['radius_m']**2*factor*math.sqrt(load)
                shading[0]+=area
                links[i]=95.*area*dt*(before[0]['C']-before[i]['C'])
                links[0]-=links[i]
        for i,(p,part,old) in enumerate(zip(ps,self.parts,before)):
            xyz=p['xyz']
            if row['xyz_m'][part['name']]!=xyz:
                raise ValueError('oven tracked position mismatch')
            if p['peak_N'] or any(p['force_N']) or any(p.get('moment_Nm',())):
                raise ValueError('direct oven food loading')
            x,y,z=[a-b for a,b in zip(xyz,self.rack)]
            here=abs(x)<.17 and abs(y)<.17 and -.003<z<.123
            supported=hit(row,part['name'],self.tray)>1.e-9
            radius,height=part['radius_m'],part['height_m']
            area=math.pi*radius**2
            wall=2.*math.pi*radius*height
            skin=old['C']
            core=old['core_C']
            air_J=_exchange(air,skin,max(0.,area-shading[i])+.6*wall)*dt if here else 0.
            plate_J=105.*dt*area*(plate-skin) if supported else 0.
            loss_J=0. if here else _exchange(skin,22.,area+wall)*dt
            self._equal(p['air_J'],air_J,'air transfer')
            self._equal(p['tray_J'],plate_J,'contact transfer')
            self._equal(p.get('food_contact_J',0.),links[i],'interlayer transfer')
            self._equal(p['loss_J'],loss_J,'heat loss')
            expected=air_J+plate_J+links[i]
            self._equal(p['heat_J'],expected,'total heat')
            capacity=part['input_g']*3.32
            vapor=p['vapor_g']-old['vapor_g']
            if vapor < -1.e-6 or not 0<=p['vapor_g']<=part['input_g']:
                raise ValueError('invalid oven vapor')
            stored=capacity*(.4*(p['C']-skin)+.6*(p['core_C']-core))
            self._equal(stored+vapor*2257.+loss_J,expected,'food enthalpy')
            # The high-moisture crumble has separate topping and fruit reservoirs.
            if 'crumb_vapor_g' in p:
                self._equal(p['crumb_vapor_g']+p['apple_vapor_g'],p['vapor_g'],'crumble vapor')
                vapor_core=p['apple_vapor_g']-old.get('apple_vapor_g',0.)
                vapor_surface=p['crumb_vapor_g']-old.get('crumb_vapor_g',0.)
                if min(vapor_core,vapor_surface)<-1.e-6:
                    raise ValueError('reversed crumble evaporation')
                core_input=plate_J+.85*dt*(skin-core)-2257.*vapor_core
            else:
                core_input=(skin-core)*2.*area*.49*dt/max(.001,.25*height)
            self._equal((p['core_C']-core)*capacity*.6,core_input,'core transfer')
            if 'brown' in p:
                target=1.-(1.-old.get('brown',0.))*math.exp(-dt*.00015*max(0.,p['C']-120.))
                self._equal(p['brown'],target,'browning fraction')
            air_draw+=air_J
            debit+=plate_J
            heat+=expected
            lost+=loss_J
            self.vapor+=vapor
        self._equal(row['heat_J'],heat,'batch heat')
        self._equal(o['ambient_loss_J'],lost+to_room,'ambient loss')
        self._equal((o['tray_C']-plate)*390.*.85,to_tray+conduct-debit-to_room,'tray storage')
        self._equal((air-o['air_C'])*3100.,to_tray+air_draw,'furnace air debit')
        rack_cap=self.meta['native_oven'].get('rack_capacity',640.)
        self._equal((rack-o['rack_C'])*rack_cap,conduct,'furnace rack debit')
        self.energy+=heat
        self.escaped+=lost+to_room

    def finish(self, info, errors):
        if self.issue:
            errors.append(self.issue)
            return
        info['oven_material']=dict(peak_tray_force_N=self.peak,tray_force_limit_N=self.force_limit,
            first_rack_s=self.seated_at,net_food_heat_J=self.energy,ambient_loss_J=self.escaped,
            evaporated_g=self.vapor,maximum_absolute_residual=self.maxima)
