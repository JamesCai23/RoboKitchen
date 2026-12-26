"""Small synthetic measurement packets. No real evidence is written or changed."""
import gzip
import hashlib
import json
import unittest
import tempfile
from pathlib import Path
from .adapter import inspect_run, _rules, OVEN_KEYS, COMPONENT_KEYS
from .oven import LOADS
from .salad import _lid


def packet(folder,key,variant,parts,extra,rows):
    dst=Path(folder)/key
    dst.mkdir(exist_ok=True)
    source=_rules()[key]['source']
    plan=dict(id=key,source=dict(url=source['recipe_url'],card_sha256=source['en_recipe_sha256'],
                                 notes_sha256=source['note_sha256']))
    (dst/'plan.json').write_text(json.dumps(plan))
    with gzip.open(dst/'trace.jsonl.gz','wt') as stream:
        for i,row in enumerate(rows):
            print(json.dumps(dict(row,t=i*.05,time_s=i*.05,phase="finished",success=True)),file=stream)
    def digest(name):
        return hashlib.sha256((dst/name).read_bytes()).hexdigest()
    meta=dict(key=key,task_id=key,variant=variant,parts=parts,dt_s=.05,elapsed_s=i*.05,samples=i,
              complete=True,recipe_url=source['recipe_url'],pan='pan',plate='ENDish',
              trace_sha256=digest('trace.jsonl.gz'),plan_sha256=digest('plan.json'))
    meta.update(extra)
    (dst/'measurements.json').write_text(json.dumps(meta))
    return inspect_run(dst)


def item(position):
    return dict(xyz=position,quat=[0,0,0,1],C=22.,core_C=22.,vapor_g=0.,peak_N=0.,
                force_N=[0.,0.,0.],air_J=0.,tray_J=0.,heat_J=0.,loss_J=0.,internal_J=0.)


def sample(parts):
    coords={p['name']:[.05*(i%6-2.5),.05*(i//6-2),.025] for i,p in enumerate(parts)}
    return dict(xyz_m=coords,pieces=[item(p) for p in coords.values()],power_W=0.,
                contacts={},contacts_Ns={},pan_C=22.,heat_J=0.,pan_xyz=[0.,0.,0.],
                plate_xyz=[1.,1.,.01],food_signals=dict(success=1,oven_effective_C=220,
                dimple_count=100,icing_on_top_frac=1,cake_count=16,glaze_pass_count=5))


class PhysicalFormats(unittest.TestCase):
    def test_registered_branches(self):
        last={'01C1','03C4','05C5','07C1','07C4'}
        self.assertEqual(set(_rules()),OVEN_KEYS|COMPONENT_KEYS|last)
        self.assertFalse(OVEN_KEYS&COMPONENT_KEYS)
        self.assertEqual(len(OVEN_KEYS),18)
        self.assertEqual(len(COMPONENT_KEYS),27)
        self.assertAlmostEqual(_lid(0,0),1.)
        self.assertEqual(_lid(.25,0.),0.)
        self.assertTrue(.2<_lid(.10,.02)<.9)

    def test_oven_packets_cannot_use_controller_claims(self):
        with tempfile.TemporaryDirectory() as folder:
            for key in OVEN_KEYS:
                with self.subTest(key=key):
                    kind,n,*_=LOADS.get(key,('unknown',1))
                    parts=[dict(name=f'part{i}',group=kind,input_g=10) for i in range(n)]
                    row=sample(parts)
                    row.update(oven_xyz=[0.,0.,.005],
                               oven=dict(oven_J=0.,air_C=22.,door=0.,tray_nz=1.,tray_peak_N=0.,
                                         tray_cap_N=0.,tray_force_N=[0.,0.,0.],tray_C=22.,tray_seated=True))
                    extra=dict(native_oven=dict(rack_xyz=[0,0,0]))
                    variant='preassembled-oven-load-2' if key in LOADS else 'oven-dish-1'
                    result=packet(folder,key,variant,parts,extra,[row]*3)
                    self.assertFalse(result['passed'])
                    self.assertEqual(result.get('samples'),3,result['errors'])
                    self.assertTrue(result['missing'])
                    self.assertIn('no loaded rack contact',result['errors'])
                    self.assertEqual(result['raw']['peak_air_C'],22)
                    self.assertNotEqual(result['raw']['last_signals'].get('dimple_count'),100)
                    if key=='09C2':
                        self.assertAlmostEqual(result['raw']['initial_gap_mm'],8.)
                    if key=='04C2':
                        self.assertEqual(result['raw']['minimum_thermal_stage_dwell_s'],1750.)
                    self.assertFalse(any(r['status']=='ordered' for r in result['stage_evidence']))

    def test_partial_component_packets(self):
        with tempfile.TemporaryDirectory() as folder:
            parts=[dict(name='cell',group='mixed group',input_g=25,radius_m=.01)]
            extra=dict(components=[dict(lot='mixed group',group=0,grams=25,sources=[1,2])],
                       measured_group_mass_g=[25])
            row=sample(parts)
            row['pieces'][0].update(source_group=0,mass_g=25,in_pan=False,in_plate=False,
                                    ingredient='mixed group')
            for key in COMPONENT_KEYS:
                with self.subTest(key=key):
                    result=packet(folder,key,'component',parts,extra,[row]*3)
                    self.assertFalse(result['passed'])
                    self.assertEqual(result.get('samples'),3,result['errors'])
                    self.assertEqual(result['raw']['component_groups'][0]['unserved_g'],25)
                    self.assertTrue(result['missing'])
                    self.assertTrue(result['missing_input_lots'])
            row['pieces'][0].update(in_pan=True)
            result=packet(folder,'02C1','component',parts,extra,[row]*3)
            self.assertIn('unsupported pan or plate assignment',result['errors'])

    def test_full_tray_clock_resets_after_contact_loss(self):
        import copy
        with tempfile.TemporaryDirectory() as folder:
            parts=[dict(name='pie'+str(i),group='mince_pie',input_g=90.) for i in range(16)]
            row=sample(parts)
            row.update(oven_xyz=[0.,0.,.005],oven=dict(oven_J=100.,air_C=220.,door=0.,
                       tray_nz=1.,tray_peak_N=0.,tray_cap_N=0.,tray_force_N=[0.,0.,0.],tray_C=180.))
            for name in ['rack']+[p['name'] for p in parts]:
                key='ENMix/'+name
                row['contacts_Ns'][key]=.1
                row['contacts'][key]=[.1,[0.,0.,0.]]
            split=copy.deepcopy(row)
            for k in ('contacts','contacts_Ns'):
                del split[k]['ENMix/pie2']
            cold=copy.deepcopy(row)
            cold['oven'].update(air_C=22.,tray_C=22.,oven_J=0.)
            x=packet(folder,'06C2','preassembled-oven-load-2',parts,
                     dict(native_oven=dict(rack_xyz=[0,0,0])),[cold]+[row]*4+[split]+[row]*6)
            self.assertFalse(x['passed'])
            self.assertEqual(x['raw']['in_band_contiguous_s'],.25)
            self.assertEqual(x['raw']['in_band_total_s'],.40)
            self.assertEqual(x['raw']['last_signals']['pie_in_oven_count'],16)
            self.assertEqual(x['stage_evidence'][3]['status'],'unmet')
            self.assertIn('sealed_lid_count',x['raw']['absent_channels'])

    def test_blocked_packets(self):
        with tempfile.TemporaryDirectory() as folder:
            for key,variant in [('01C3','oven-dish-1'),('05C5','mousse-reset')]:
                r=packet(folder,key,variant,[],dict(oven_blocked='missing cavity'),[sample([])]*2)
                self.assertIn('unavailable process equipment',r['errors'])
                self.assertFalse(r['passed'])
                self.assertEqual(len(r['missing']),len(_rules()[key]['stages']))

    def test_microwave_unpowered_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            key='05C5'
            lot=_rules()[key]['lots'][0]
            parts=[dict(name=f'c{i}',input_g=10.,group='dark_chocolate') for i in range(15)]
            extra=dict(inputs=[dict(lot,mass_g=150.)],ingredient_piece_g={p['name']:[10.] for p in parts},
                       outputs=[dict(id=lot['id'],served_g=0.,retained_g=150.,evaporated_g=0.,waste_g=0.)],
                       virtual_source_J=0.,absorbed_J=0.)
            row=sample(parts)
            row.update(micro=dict(power_W=0.))
            row['tools']={t:dict(xyz_m=[1.,2.,3.],quat=[0,0,0,1]) for t in
                          ('miniOven','ENMicroDoor','ENMicroPower','ENChocolatePaddle','ENMix')}
            for p in row['pieces']:
                p.update(melt_frac=0.)
            result=packet(folder,key,'mousse-microwave',parts,extra,[row]*3)
            self.assertEqual(result.get('samples'),3,result['errors'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['raw']['pulses_s'],[])
            self.assertEqual(result['raw']['measured_stirs'],0)
            self.assertIn('microwave fixture only',result['errors'])

    def test_prepared_lot_vectors_follow_dish_support(self):
        with tempfile.TemporaryDirectory() as folder:
            key='06C1'
            lot=_rules()[key]['lots'][4]
            parts=[dict(name='cell',group='chicken chunks',input_g=100.,radius_m=.015)]
            row=sample(parts)
            row['pieces'][0].update(source_group=0,mass_g=100.,in_pan=False,in_plate=False,
                                    ingredient='chicken chunks')
            extra=dict(inputs=[dict(lot,mass_g=100.)],ingredient_piece_g={'cell':[100.]},
                       outputs=[dict(id=lot['id'],served_g=0.,retained_g=0.,evaporated_g=0.,waste_g=100.)],
                       lot_ids=[lot['id']],assisted_bodies=['ENMix'],measured_group_mass_g=[100.],
                       components=[dict(lot='chicken chunks',group=0,grams=100.,sources=[5])],
                       floor_radius_m=.12)
            result=packet(folder,key,'component',parts,extra,[row]*3)
            self.assertEqual(result.get('samples'),3,result['errors'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['raw']['measured_mass'][lot['id']]['waste_g'],100.)
            self.assertNotIn('chicken_pan_frac',result['raw']['absent_channels'])
            self.assertIn('warm_naan_count',result['raw']['absent_channels'])
            extra['outputs'][0].update(served_g=100.,waste_g=0.)
            result=packet(folder,key,'component',parts,extra,[row]*3)
            self.assertIn('recomputed ingredient fate differs '+lot['id'],result['errors'])

    def test_salad_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            k='07C4'
            names=('grain','stock','onion','pepper','cucumber','feta','pesto','nuts')
            counts=(10,16,16,8,16,10,4,14)
            parts=[dict(name=f'{g}{i}',input_g=1.,group=g) for g,n in zip(names,counts) for i in range(n)]
            row=sample(parts)
            row['tools']={t:dict(xyz_m=[1.,2.,3.],quat=[0,0,0,1])
                          for t in ['ENLid','ENBlade','ENFork','ENCuttingTray','Saucier','ENDish']}
            row['absorbed_g']=[0]*len(parts)
            v=[d['id'] for d in _rules()[k]['lots']]
            inputs=[dict(lot,mass_g=n) for lot,n in zip(_rules()[k]['lots'],counts)]
            outputs=[dict(id=l,served_g=0.,retained_g=0.,waste_g=n,evaporated_g=0.) for l,n in zip(v,counts)]
            allocation={p['name']:[float(p['group']==g) for g in names] for p in parts}
            extra=dict(inputs=inputs,outputs=outputs,lot_ids=v,ingredient_piece_g=allocation,heat_from_saucier_J=0.)
            result=packet(folder,k,'salad',parts,extra,[row]*2)
            self.assertFalse(result['passed'])
            self.assertEqual(result.get('samples'),2,result['errors'])
            self.assertEqual(result['raw']['blade_fractures'],0)
            self.assertIn('missing fork or blade interaction',result['errors'])


    def test_salmon_v3_uses_v2_lengths(self):
        with tempfile.TemporaryDirectory() as folder:
            k='03C4'
            parts=[dict(name='fillet'+str(i),input_g=100,group='fish') for i in range(4)]
            row=sample(parts)
            row.update(oven_xyz=[0.,0.,.005],
                       oven=dict(oven_J=0.,air_C=22.,door=0.,tray_nz=1.,tray_peak_N=0.,
                                 tray_cap_N=0.,tray_force_N=[0.,0.,0.],tray_C=22.))
            for p in row['pieces']:
                p['brown']=0.
            fish=next(i for i in _rules()[k]['lots'] if i['kind']=='salmon_fillet')
            extra=dict(native_oven=dict(rack_xyz=[0,0,0]),inputs=[dict(fish,mass_g=400)],
                       outputs=[dict(id=fish['id'],served_g=0.,retained_g=400.,evaporated_g=0.,waste_g=0.)])
            # Probe the positive tip of a 151 mm body, outside the shorter 144 mm body.
            x,y,z=row['pieces'][0]['xyz']
            pair='ENBastingBrush/fillet0'
            row['contacts'][pair]=[.03,[x,y+.079,z+.008]]
            row['contacts_Ns'][pair]=.03
            for version in (1,2,3):
                result=packet(folder,k,'brushed-salmon-'+str(version),parts,extra,[row]*3)
                self.assertFalse(result['passed'])
                self.assertEqual(result.get('samples'),3,result['errors'])
                self.assertEqual(result['raw']['brush_cells'],[int(version>1),0,0,0])
                self.assertEqual(result['raw']['measured_seam_mm'],[0.]*4)

    def test_bread_press_requires_distinct_sites_before_baking(self):
        from .bread import Bread
        b=Bread('10C5')
        name='dough'
        row=dict(time_s=1.,pieces=[item([0.,0.,0.])],contacts_Ns={'ENMix/dough':.01})
        def press(x,seated=False):
            pt=[x,0.,.013]
            row['tools']={'ENDoughTip':dict(xyz_m=pt,quat=[0,0,0,1])}
            row['contacts']={'ENDoughTip/dough':[.06,pt]}
            return b.tick(row,name,seated,.05)['dimple_count']
        self.assertEqual([press(.01),press(.01),press(.014),press(.04),press(.04)],[0,1,1,1,2])
        self.assertEqual(press(.10,True),2)
        self.assertEqual(press(.10),2)
        self.assertEqual(press(.10),2)
        with tempfile.TemporaryDirectory() as folder:
            for k in ('06C5','10C5'):
                parts=[dict(name='dough',input_g=250.,group=LOADS[k][0])]
                s=sample(parts)
                s.update(oven_xyz=[0.,0.,.005],
                         oven=dict(oven_J=0.,air_C=22.,door=0.,tray_nz=1.,tray_peak_N=0.,
                                   tray_cap_N=0.,tray_force_N=[0.,0.,0.],tray_C=22.))
                result=packet(folder,k,'tool-formed-bread-1',parts,dict(native_oven=dict(rack_xyz=[0,0,0])),[s]*2)
                self.assertFalse(result['passed'])
                signals=result['raw']['last_signals']
                self.assertEqual(signals['cross_depth_mm' if k=='06C5' else 'dimple_count'],0)

    def test_layered_oven_portions_needing_direct_bed_contact(self):
        with tempfile.TemporaryDirectory() as folder:
            for k,top,n in [('04C5','tray_fillet',2),('05C1','dumpling',8)]:
                parts=[dict(name='base',group=LOADS[k][0],input_g=450.)]
                parts.extend(dict(name='food'+str(i),group=top,input_g=40.) for i in range(n))
                s=sample(parts)
                s.update(oven_xyz=[0.,0.,.005],
                         oven=dict(oven_J=0.,air_C=22.,door=0.,tray_nz=1.,tray_peak_N=0.,
                                   tray_cap_N=0.,tray_force_N=[0.,0.,0.],tray_C=22.))
                for i,p in enumerate(parts):
                    xyz=[.034*((i-1)%4-1.5),.04*((i-1)//4-.5),.06] if i else [0.,0.,.02]
                    s['xyz_m'][p['name']]=xyz
                    s['pieces'][i]['xyz']=xyz
                pairs=['ENMix/rack','ENMix/base']+['base/food'+str(j) for j in range(n)]
                for pair in pairs:
                    s['contacts_Ns'][pair]=.1
                    s['contacts'][pair]=[.1,[0.,0.,0.]]
                for lost in (False,True):
                    if lost:
                        for field in ('contacts','contacts_Ns'):
                            del s[field][pairs[-1]]
                    result=packet(folder,k,'preassembled-oven-load-2',parts,
                                  dict(native_oven=dict(rack_xyz=[0,0,0])),[s]*3)
                    self.assertEqual(result.get('samples'),3,result['errors'])
                    self.assertFalse(result['passed'])
                    self.assertEqual(result['raw']['last_supported_on_bed'],n-int(lost))
                    self.assertEqual(result['raw']['all_layer_contact_s'],0. if lost else .1)
                    self.assertEqual('no loaded rack contact' in result['errors'],lost)

    def test_meter_without_backend_fails_closed(self):
        import sys
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(sys.modules,{'robokitchen.english.cook.plans.pudding_eval':None}):
                result=packet(folder,'04C1','yorkshire-meter-1',[],{},[sample([])]*2)
            self.assertFalse(result['passed'])
            self.assertEqual(result['raw']['required_backend'],'robokitchen.english.cook.plans.pudding_eval.judge')
            self.assertEqual(len(result['missing']),len(_rules()['04C1']['stages']))


    def test_partial_frying_never_relabels_expected_inventory(self):
        from .hot import FRY
        with tempfile.TemporaryDirectory() as folder:
            for k,(count,per_batch,height) in FRY.items():
                parts=[dict(name='ENTurner',group='tool',input_g=198.)]
                parts.extend(dict(name=f'ENFry{i:02d}',group='food',input_g=65.) for i in range(count))
                row=sample(parts)
                for p in row['pieces'][1:]:
                    p.update(support=None,nz=1.,pigment=[0.,0.])
                extra=dict(expected_recipe_lots=_rules()[k]['lots'])
                result=packet(folder,k,'fry',parts,extra,[row]*2)
                self.assertEqual(result.get('samples'),2,result['errors'])
                self.assertFalse(result['passed'])
                self.assertTrue(result['missing_input_lots'])
                self.assertIn('missing measured inputs',result['errors'])
                self.assertEqual(result['raw']['last_signals']['batch_count'],0)

    def test_indirect_bath_no_steam_credit_from_hints(self):
        with tempfile.TemporaryDirectory() as folder:
            for k in ('02C4','02C5'):
                groups=(['dough']*18 if k=='02C4' else ['lemon']*5+['sugar']*7+['butter']*4+['egg']*7)
                parts=[dict(name=f'ENBath{i:02d}',group=g,input_g=5.) for i,g in enumerate(['bath']*19+groups)]
                row=sample(parts)
                row['tools']={t:dict(xyz_m=[0.,0.,0.],quat=[0,0,0,1])
                              for t in ['Steamer1','ENMix','ENStack1','ENStack2']}
                row['food_signals']['steam_C']=100.
                for p in row['pieces']:
                    p.update(set_frac=0.)
                lot=_rules()[k]['lots'][0]
                mass=len(parts)*5.
                extra=dict(pan='Steamer1',inputs=[dict(lot,mass_g=mass)],lot_ids=[lot['id']],
                           ingredient_piece_g={p['name']:[5.] for p in parts},bath_input_J=0.,
                           outputs=[dict(id=lot['id'],served_g=0.,retained_g=mass,evaporated_g=0.,waste_g=0.)])
                result=packet(folder,k,'steam_stage',parts,extra,[row]*2)
                self.assertEqual(result.get('samples'),2,result['errors'])
                self.assertFalse(result['passed'])
                self.assertTrue(result['missing_input_lots'])
                self.assertNotIn('steam_C',result['raw']['last_signals'])
                self.assertEqual(result['raw']['last_signals']['support_fraction'],0.)


    def test_pressure_charge_and_ballistic_landing(self):
        from .pour import Portions, TOOLS, GARNISH, IDS
        k='07C1'
        ids=[v['id'] for v in _rules()[k]['lots']]
        masses=[100.,110.,300.,14.,48.,12.,.4,5.52]
        lots=[masses[i]/12. for i in IDS]
        dose=sum(lots)
        name='ENRound00'
        mapping={n:{ids[4 if i<4 else 5]:12.} for i,n in enumerate(GARNISH)}
        mapping[name]={ids[i]:m for i,m in zip(IDS,lots)}
        dep=dict(body=name,lots_g=lots,g=dose,release_s=.1,xy=[0.,0.],release_height_m=.09,
                 launch_velocity_m_s=[0.,0.,0.])
        meta=dict(parts=[dict(name=n,input_g=12. if n!=name else dose) for n in TOOLS+GARNISH+[name]],
                  deposits=[dep],lot_ids=ids,piece_inputs_g=mapping,dt_s=.05,
                  reservoir_g={'ENPaper':{ids[7]:masses[7]}},outputs=[],
                  inputs=[dict(id=n,mass_g=g) for n,g in zip(ids,masses)])
        def frame(t,loaded=0.,air=0.,tilt=1.):
            return dict(time_s=t,pieces=[{}, {},dict(xyz=[0.,0.,.10],nz=tilt)],
                        bowl_g=dose if not t else 0.,pan_xyz=[0.,0.,0.],prep_xyz=[0.,0.,.09],
                        cup_load_g=loaded,airborne_g=air,spill_g=0.,contacts_Ns={})
        reset=frame(0.)
        start=frame(.05,dose)
        p=Portions(meta)
        with self.assertRaisesRegex(ValueError,'without metering contact'):
            p.transfer(reset,start)
        start['contacts_Ns']={'ENMeasure/ENMix':.05}
        p.transfer(reset,start)
        release=frame(.1,0.,dose,-1.)
        p.transfer(start,release)
        with self.assertRaisesRegex(ValueError,'ballistic release'):
            p.transfer(release,dict(frame(.25),deposit=dict(dep,xy=[.2,0.])))
        p.transfer(release,dict(frame(.25),deposit=dep))
        self.assertEqual(p.pours,[dep])
