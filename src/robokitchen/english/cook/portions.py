"""Measured inventories for shared stove experiments. No mass for absent side dishes."""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
from pathlib import Path
import json
import numpy as np

# Aligned to recipe_policy lots. g quantities are exact, items and spoons
# use explicit prepared weight assumptions. A repeated lot is apportioned.
GROUPS = {
 '01C2':[{15:300},{16:45},{17:500},{15:500,18:100},{19:22.5,20:8,21:1,22:50,23:100,24:8}],
 '01C4':[{1:1000},{2:750},{3:36}],
 '02C1':[{1:13.5,2:360},{3:120},{4:145,5:9,6:75,7:10},{8:250},{9:400,10:350}],
 '04C3':[{2:13.5,3:120,4:160},{1:210},{5:70,6:30,7:240},{8:45,9:400,11:.5,12:2,13:4,14:4,15:2,16:2,21:.4},{10:20},{18:15},{17:800},{7:160}],
 '04C4':[{1:27,2:15,3:120},{4:250},{5:4},{6:100},{7:200,8:4,9:200},{10:300,12:410,13:2},{11:10,14:.5}],
 '05C2':[{1:800},{9:1200,10:3}],
 '06C3':[{1:27,2:600},{3:320,4:1,5:6},{6:320,7:16},{8:320},{9:600,10:60,15:.5}],
 '07C2':[{1:900},{2:120},{3:70,4:70,5:150,6:25,8:1,9:.25},{7:4}],
 '07C3':[{1:50,2:14},{3:1000},{4:4},{5:16},{6:16},{7:250},{8:1300}],
 '08C4':[{1:41},{2:350},{4:15,5:15,6:320},{3:350,10:180},{7:60,8:16,9:60,11:30}],
 '09C3':[{1:350,4:91},{2:24,3:4},{5:120,6:15,7:60,8:8,9:15},{10:60,11:15,12:30,13:30,16:30}],
 '09C4':[{1:14,2:150,3:100},{4:8},{5:600},{6:225},{7:.3,8:.3,9:300},{10:320},{11:60,12:250,15:.5,16:.2}],
 '10C1':[{2:120,3:80,4:43,5:27},{6:11.4,7:.6},{1:1100},{8:1},{9:1200,10:.3,11:.5}],
 '10C4':[{1:100},{6:10,7:50},{5:350,10:420},{2:50,3:50,4:150,9:.6},{8:5,10:46}],
 '02C2':[{1:7.5,2:15,3:22.5,4:15,5:15},{6:1000,7:30},{12:155,13:30}],
 '03C3':[{1:13.5,2:240,3:12,4:4,5:5},{6:800,7:4},{8:220},{5:7}],
 '05C3':[{1:4.6,2:.4},{3:27},{4:600},{5:140},{6:1000,7:125,10:1}],
 '06C1':[{1:27,2:120},{3:9,4:15},{5:720},{6:45},{7:400,12:250,13:.8},{8:100,9:10,10:50}],
 '08C1':[{7:27,8:153},{9:2,10:3,11:4,14:1},{12:300},{13:600}],
 '09C1':[{1:27,2:120},{3:6},{4:175},{5:400,10:.5},{6:300},{6:100},{6:100},{6:100},{7:30,8:30,9:10}],
 '10C3':[{1:14,2:120},{3:9,4:15},{5:45,6:16},{7:500},{8:400,13:200},{9:200},{10:27,14:1}],
}

def configure(spec):
    key=spec['id']
    if key not in GROUPS or spec.get('ledger'):
        return
    rules=_recipe_rules()[key]
    inputs=rules['lots']
    if key=='05C2':
        # Liquid is a different phase from the sixteen solid potatoes.
        spec['groups'].append(dict(name='salted water',mass_g=1203.,add_s=1,cut=False,
                                  source_lines=[],rgb=[.791,.88,.91]))
        # Make an independent allocation rather than placing water inside potatoes.
    if key=='03C3':
        spec['groups'][0]['source_lines']=[1,2,3,4,5]
        spec['groups'].append(dict(name='coriander leaves',rgb=[.253,.585,.081],
            mass_g=7.,source_lines=[5],add_s=spec['duration_s']-1,cut=True))
    if key=='01C2':
        spec['groups'][1]['name']='prepared curry paste'
        spec['groups'][1]['source_lines']=[16]
    if key=='01C4':
        spec['groups'][1]['add_s']=1
        spec['groups'][2]['add_s']=2
    if key=='04C3':
        # Keep the nominal 400 g can, including a modeled 160 g liquid
        # phase. The full can is delivered in a single vessel. Dose the
        # vegetable stock separately after the chocolate and spices.
        groups=spec['groups']
        groups[2].update(name='lentils and kidney beans',add_s=1051)
        groups[3].update(name='tomatoes, soy and spices',add_s=1052,source_lines=[8,9,11,12,13,14,15,16,21])
        groups[4].update(add_s=1053)
        groups.extend([dict(name='vegetable stock',mass_g=800.,add_s=1054,cut=False,
                     source_lines=[17],rgb=[.79,.55,.24]),
                     dict(name='bean liquor',mass_g=160.,add_s=1051,cut=False,
                     source_lines=[7],rgb=[.55,.29,.17])])
    if key=='05C3':
        for g,sec in zip(spec['groups'][2:],(61,62,63)):
            g['add_s']=sec
    for g,weight in zip(spec['groups'],GROUPS[key],strict=True):
        g['mass_g']=sum(weight.values())
        g['breakdown_g']={inputs[j-1]['id']:v for j,v in weight.items()}
    spec['mass_g']=sum(g['mass_g'] for g in spec['groups'])
    lots=[]; excluded=[]
    for l in inputs:
        mass=sum(g['breakdown_g'].get(l['id'],0.) for g in spec['groups'])
        if not mass:
            excluded.append(dict(id=l['id'],kind=l['kind'],required=not l['optional']))
            continue
        if l['unit']=='g' and abs(l['quantity']-mass)>.001:
            raise ValueError(f"wrong weight for {l['kind']}")
        entry=dict(l,mass_g=mass)
        if l['unit']=='ml' and abs(l['quantity']-mass)>.05*l['quantity']:
            entry.update(quantity=mass,quantity_basis='retained water in prepared pasta only')
        lots.append(entry)
    spec['ledger']=dict(inputs=lots,excluded=excluded,recipe_url=rules['source']['recipe_url'],
                        basis='Prepared masses in g, assumed weights for count and volumetric units.')
    if key=='10C3':
        spec['groups'][4]['name']='coconut milk and 200 ml water'
    if key=='06C1':
        spec['groups'][4]['name']='chopped tomatoes and 250 ml water'

def allocation(spec,records):
    ids=[g['id'] for g in spec['ledger']['inputs']]
    rows=[]
    for part in records:
        g=spec['groups'][part['group']]
        rows.append([g['breakdown_g'].get(k,0.)*part['grams']/g['mass_g'] for k in ids])
    w=np.asarray(rows)
    if not np.allclose(w.sum(0),[i['mass_g'] for i in spec['ledger']['inputs']]):
        raise ValueError('lot mass mismatch')
    return ids,w

def manifest(spec,records,parts,plated,retained):
    if not spec.get('ledger'):
        return {}
    ids,w=allocation(spec,records)
    ratio=np.array([p.vapor/p.grams for p in parts])
    vapor=ratio[:,None]*w
    fate=w-vapor
    out=[dict(id=lot,served_g=float(fate[plated,j].sum()),retained_g=float(fate[retained&~plated,j].sum()),
              waste_g=float(fate[~(plated|retained),j].sum()),evaporated_g=float(vapor[:,j].sum())) for j,lot in enumerate(ids)]
    return dict(**spec['ledger'],outputs=out,ingredient_piece_g=dict(zip([p.name for p in parts],w)),lot_ids=ids,
                loss_model='Subgrid evaporation distributed proportionally within each prepared parcel.')

class Observations:
    """Accumulate consecutive heating and transfers from supported lots only."""
    def __init__(self,spec,records):
        self.key=spec['id']
        _,self.w=allocation(spec,records)
        self.keys=[x['kind'] for x in spec['ledger']['inputs']]
        self.grams=self.w.sum(0)
        self.exposure=np.zeros(len(records))
        self.pot_s=np.zeros(len(self.keys))
        self.first=np.zeros(len(records),bool)
        self.onion_s=self.spice_s=self.garlic_s=self.loaded_s=self.rice_s=0.
        self.soft=np.zeros(len(records))
        self.protein_exposure=np.zeros(len(records))
        self.blended=np.zeros(len(records),bool)
        self.wilt=np.zeros(len(records))
        self.positions=None

    def step(self,xyz,c,core,in_pan,in_plate,contact,pan_C,dt,signals):
        mass=in_pan@self.w
        fractions=np.minimum(1.,mass/self.grams)
        self.first|=in_pan
        self.exposure+=in_pan*dt
        self.pot_s+=(fractions>=.85)*(pan_C>70.)*dt
        def idx(k):
            return self.keys.index(k)
        def mask(k):
            return self.w[:,idx(k)]>0
        def frac(k):
            return float(fractions[idx(k)])
        def reached(k):
            return float(self.first@self.w[:,idx(k)])/self.grams[idx(k)]
        def bed(k):
            m=self.w[:,idx(k)]*in_pan
            return float(c@m/m.sum()) if m.any() else 22.
        moving=self.positions is not None and in_pan.any() and np.linalg.norm(xyz-self.positions,axis=1)[in_pan].max()>.0003
        if contact>=.05 and moving:self.loaded_s+=dt
        self.positions=xyz.copy()
        hot=pan_C>=75.
        if self.key in ('08C1','10C3','06C1','09C1'):
            next_lot='ground_coriander' if self.key=='08C1' else 'garlic_clove'
            if hot and frac('onion')>=.85 and reached(next_lot)<.05:self.onion_s+=dt
            signals['onion_prefry_s']=self.onion_s
            if self.key=='08C1':
                if hot and frac(next_lot)>=.85 and reached('long_grain_rice')<.05:self.spice_s+=dt
                signals.update(spice_fry_s=self.spice_s,rice_pan_frac=frac('long_grain_rice'),
                    rice_water_added_ml=600*reached('rice_water'),rice_C=bed('long_grain_rice'))
            else:
                next_lot={'09C1':'risotto_rice','10C3':'vegan_red_curry_paste','06C1':'chicken_thigh'}[self.key]
                if hot and frac('garlic_clove')>=.85 and reached(next_lot)<.05:self.garlic_s+=dt
                if self.key=='09C1':
                    if hot and frac('risotto_rice')>.85 and reached('cherry_tomatoes')<.05:self.rice_s+=dt
                    signals.update(garlic_prefry_s=self.garlic_s,rice_toast_s=self.rice_s,
                        rice_C=bed('risotto_rice'),stock_added_ml=reached('vegetable_stock')*600,loaded_stir_s=self.loaded_s)
                else:
                    signals['garlic_ginger_s']=self.garlic_s
        if self.key=='10C3':
            # The separate coating reducer requires physical pair impulses
            # and pan-relative shear before it can assign coating credit.
            potatoes=mask('sweet_potato')
            self.soft+=np.maximum(core-68.,0.)*in_pan*dt
            self.wilt+=np.maximum(c-42.,0.)*in_pan*dt
            lime=mask('lime')
            signs=dict(sweet_potato_chunk_count=int((potatoes&in_pan).sum()),paste_coated_frac=0.,
             coconut_milk_pan_ml=400*frac('coconut_milk'),sauce_C=bed('coconut_milk'),
             water_added_ml=200*reached('water'),spinach_pan_frac=frac('spinach'),
             sweet_potato_soft_frac=float((self.soft[potatoes]>12000.).mean()),
             spinach_wilt_frac=float((self.wilt[mask('spinach')]>180.).mean()),
             lime_juice_in_dish_frac=float(in_plate[lime].mean()))
            signals.update(signs)
        elif self.key=='06C1':
            # Receiving heat through the centre is necessary. A nearby
            # tomato-based liquid and measured stirring witness incorporation.
            meat=mask('chicken_thigh')
            self.protein_exposure+=meat*in_pan*dt*np.maximum(0.,core-59.)*.00045
            sauce=in_pan&mask('chopped_tomatoes')
            if sauce.any() and contact>.05 and moving:
                distance=np.linalg.norm(xyz[:,None]-xyz[sauce][None,:],axis=2)
                self.blended|=in_pan&(distance.min(1)<.036)
            def incorporated(label):
                mass=self.w[:,idx(label)]
                return float((mass@(self.blended&(in_pan|in_plate)))/mass.sum())
            signals.update(chicken_pan_frac=frac('chicken_thigh'),sauce_C=bed('chopped_tomatoes'),
                onion_pan_frac=frac('onion'),ginger_pan_frac=frac('ginger'),garlic_pan_frac=frac('garlic_clove'),
                paste_pan_frac=frac('tikka_paste'),yogurt_in_sauce_frac=incorporated('greek_yogurt'),
                almond_in_sauce_frac=incorporated('ground_almond'),
                chicken_cooked_frac=float(np.mean(-np.expm1(-self.protein_exposure[meat]))),
                water_added_ml=250*reached('water'),yogurt_pan_frac=frac('greek_yogurt'))
        elif self.key=='05C3':
            signals.update(spice_pan_frac=frac('cumin_seed'),oil_pan_ml=30*frac('olive_oil'),broth_C=bed('vegetable_stock'))
        elif self.key=='02C2':
            signals.update(broth_C=bed('vegan_stock'),mushroom_stock_frac=frac('dried_shiitake'))
        elif self.key=='02C1':
            signals.update(chicken_pan_frac=frac('chicken_breast'),rice_pan_frac=frac('long_grain_rice'),
                           rice_C=bed('long_grain_rice'),stock_added_ml=350*reached('chicken_stock'))
        elif self.key=='03C3':
            signals.update(onion_pan_frac=frac('red_onion'),stalk_pan_frac=float(in_pan[mask('red_onion')].mean()),
                        tomato_pan_frac=frac('cherry_tomato_can'),sauce_C=bed('cherry_tomato_can'),egg_pan_frac=frac('egg'))
