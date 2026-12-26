"""Track measured mass vectors along actual component paths."""
from collections import defaultdict
import math

# Only identified ingredient mass supported inside the vessel can contribute.
# A temperature is a mass-weighted core reading, never a dial or a phase tag.
THERMOMETERS={
    '01C2':('sauce_C',('coconut_milk','chicken_stock')),
    '01C4':('jam_C',('hulled_strawberry','jam_sugar')),
    '02C2':('broth_C',('vegan_stock',)),
    '03C3':('sauce_C',('cherry_tomato_can',)),
    '04C4':('cream_peak_C',('double_cream',)),
    '05C2':('water_C',('potato_water',)),
    '05C3':('soup_C',('vegetable_stock','milk')),
    '06C1':('sauce_C',('chopped_tomatoes','water')),
    '07C2':('braise_C',('red_wine','cider_vinegar')),
    '08C1':('rice_C',('long_grain_rice',)),
    '09C1':('rice_C',('risotto_rice',)),
    '09C3':('sauce_C',('rice_wine_vinegar','soy_sauce','sweet_chilli_sauce','ketchup','sauce_water')),
    '09C4':('soup_C',('fish_stock','milk','single_cream')),
    '10C3':('sauce_C',('coconut_milk','water')),
}


class Tracers:
    def __init__(self,meta):
        self.key=meta['key']
        self.inputs={v['kind']:v for v in meta['inputs']}
        ids=meta['lot_ids']
        if set(ids)!={d['id'] for d in self.inputs.values()} or len(ids)!=len(self.inputs):
            raise ValueError('invalid prepared component vectors')
        self.parts=meta['parts']
        self.weights=defaultdict(dict)
        for i,p in enumerate(self.parts):
            v=meta['ingredient_piece_g'][p['name']]
            if (len(v)!=len(ids) or any(x<0 for x in v)
                    or not math.isclose(sum(v),p['input_g'],abs_tol=1e-6)):
                raise ValueError('invalid particle breakdown')
            for k,d in self.inputs.items():
                amount=v[ids.index(d['id'])]
                if amount:
                    self.weights[k][i]=amount
        for k,d in self.inputs.items():
            if not math.isclose(sum(self.weights[k].values()),d['mass_g'],abs_tol=.0001):
                raise ValueError('lot mass mismatch '+k)
        self.seen=set()
        self.times=defaultdict(float)
        self.ladles=set()
        self.cover=defaultdict(float)
        self.soft=defaultdict(float)
        self.wilt=defaultdict(float)
        self.peak={}
        self.pan=meta.get('pan')

    def step(self,s,ps,in_pan,served,dt,speeds,graph):
        self.seen.update(i for i,yes in enumerate(in_pan) if yes)
        def share(k,mask):
            return min(1.,sum(g for i,g in self.weights[k].items() if mask(i))/self.inputs[k]['mass_g'])
        here={k:share(k,lambda i:in_pan[i]) for k in self.weights}
        ever={k:share(k,self.seen.__contains__) for k in self.weights}
        mapping={'red_onion':'onion_pan_frac','onion':'onion_pan_frac','egg':'egg_pan_frac',
                 'vegan_red_curry_paste':'paste_pan_frac','long_grain_rice':'rice_pan_frac',
                 'chicken_thigh':'chicken_pan_frac','cumin_seed':'spice_pan_frac',
                 'ginger':'ginger_pan_frac','garlic_clove':'garlic_pan_frac','greek_yogurt':'yogurt_pan_frac',
                 'dried_shiitake':'mushroom_stock_frac','cherry_tomato_can':'tomato_pan_frac',
                 'spinach':'spinach_pan_frac','tikka_paste':'paste_pan_frac',
                 'chicken_breast':'chicken_pan_frac','chicken':'chicken_wok_frac',
                 'chestnut_mushroom':'mushroom_pan_frac','red_cabbage':'cabbage_pan_frac',
                 'pork_mince':'pork_wok_frac','stir_fry_vegetables':'vegetable_wok_frac',
                 'split_red_lentils':'lentil_pan_frac','minute_steak':'beef_wok_frac',
                 'cooked_shellfish':'shellfish_pan_frac','ripe_tomato':'tomato_pan_frac'}
        for k,v in mapping.items():
            if k in here:
                s[v]=here[k]
        volumes={'water':('water_added_ml',ever),'rice_water':('rice_water_added_ml',ever),
                 'coconut_milk':('coconut_milk_pan_ml',here),'olive_oil':('oil_pan_ml',here)}
        if self.key=='09C1':
            volumes['vegetable_stock']=('stock_added_ml',ever)
        if self.key=='09C3':
            volumes['sauce_water']=('sauce_water_ml',ever)
        if self.key=='09C4':
            volumes['single_cream']=('cream_pan_ml',here)
        if self.key=='02C1':
            volumes['chicken_stock']=('stock_added_ml',ever)
        for k,(v,present) in volumes.items():
            if k in self.inputs:
                lot=self.inputs[k]
                if lot['unit'] in ('ml','tbsp','tsp'):
                    s[v]=present[k]*lot['quantity']*{'ml':1,'tbsp':15,'tsp':5}[lot['unit']]
        if self.key in THERMOMETERS:
            name,kinds=THERMOMETERS[self.key]
            # Avoid inheriting a temperature from an unrelated prepared group.
            s.pop(name,None)
            if all(here.get(k,0)>0 for k in kinds):
                observed=[(i,w*ps[i]['mass_g']/self.parts[i]['input_g']) for k in kinds
                          for i,w in self.weights[k].items() if in_pan[i]]
                temp=sum(ps[i]['core_C']*w for i,w in observed)/sum(w for i,w in observed)
                self.peak[name]=max(temp,self.peak.get(name,temp))
                s[name]=self.peak[name] if name=='cream_peak_C' else temp
        vessel=(self.pan or '').lower()
        frying=vessel.startswith('wok') or vessel in ('skillet','blueskillet','frypan','fryingpan')
        if self.key in ('08C4','09C3') and frying and any(in_pan):
            s['wok_C']=s['pan_C']
        if self.key=='10C1' and all(k in here for k in ('onion','carrot','celery_stick')):
            s['aromatic_pan_frac']=min(here[k] for k in ('onion','carrot','celery_stick'))
        if self.key=='10C4' and here.get('pancetta',0)>0:
            subset=[(i,w) for i,w in self.weights['pancetta'].items() if in_pan[i]]
            if all('brown' in ps[i] for i,w in subset):
                s['pancetta_brown_frac']=sum(ps[i]['brown']*w for i,w in subset)/sum(w for i,w in subset)
        clocks={
            '08C1':[('onion','ground_coriander','onion_prefry_s'),('ground_coriander','long_grain_rice','spice_fry_s')],
            '09C1':[('onion','garlic_clove','onion_prefry_s'),('garlic_clove','risotto_rice','garlic_prefry_s'),
                    ('risotto_rice','cherry_tomatoes','rice_toast_s')],
            '10C3':[('onion','garlic_clove','onion_prefry_s'),
                    ('garlic_clove','vegan_red_curry_paste','garlic_ginger_s')]
        }
        for k,next_kind,channel in clocks.get(self.key,[]):
            if k in here and next_kind in ever:
                if s['pan_C']>=75 and here[k]>=.85 and ever[next_kind]<.05:
                    self.times[channel]+=dt
                s[channel]=self.times[channel]
        if self.key=='09C1':
            if s['spoon_contact_N']>.05 and any(in_pan[i] and v>.006 for i,v in enumerate(speeds)):
                self.times['loaded_stir_s']+=dt
            s['loaded_stir_s']=self.times['loaded_stir_s']
        if self.key=='10C3' and {'sweet_potato','spinach','lime','vegan_red_curry_paste','coconut_milk'}<=here.keys():
            chunks=self.weights['sweet_potato']
            paste={self.parts[i]['name'] for i in self.weights['vegan_red_curry_paste'] if in_pan[i]}
            s['sweet_potato_chunk_count']=sum(in_pan[i] for i in chunks)
            for i in chunks:
                if in_pan[i]:
                    if not ever['coconut_milk'] and s['spoon_contact_N']>.05 and paste.intersection(graph[self.parts[i]['name']]):
                        self.cover[i]+=dt
                    self.soft[i]+=max(0,ps[i]['core_C']-68)*dt
            for i in self.weights['spinach']:
                if in_pan[i]:
                    self.wilt[i]+=max(0,ps[i]['C']-42)*dt
            # Contact history is not a measured coating field.
            s['paste_contact_frac']=share('sweet_potato',lambda i:self.cover[i]>.1)
            s['sweet_potato_soft_frac']=share('sweet_potato',lambda i:self.soft[i]>12000)
            s['spinach_wilt_frac']=share('spinach',lambda i:self.wilt[i]>180)
            s['lime_juice_in_dish_frac']=share('lime',lambda i:served[i])

    def finish(self,ps,served,retained,meta,info,errors):
        outputs={x['id']:x for x in meta['outputs']}
        sinks={}
        for k,weights in self.weights.items():
            lot=self.inputs[k]['id']
            d=sinks[lot]=dict(served_g=0.,retained_g=0.,evaporated_g=0.,waste_g=0.)
            for i,g in weights.items():
                vapour=g*ps[i]['vapor_g']/self.parts[i]['input_g']
                d['evaporated_g']+=vapour
                d['served_g' if served[i] else 'retained_g' if retained[i] else 'waste_g']+=g-vapour
            if any(abs(v-outputs[lot][field])>.001 for field,v in d.items()):
                errors.append('recomputed ingredient fate differs '+lot)
        info['measured_mass']=sinks
        info['supported_lot_peaks_C']=self.peak
        info['tracer_limits']=['proportional evaporation within each prepared group',
                               'co-located lots move together',
                               'root softness and leaf wilt are thermal dose estimates']
