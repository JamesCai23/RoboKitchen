"""CPU-only contract tests. All samples below are synthetic and never saved as benchmark data."""
import json
import gzip
from pathlib import Path
import tempfile
import unittest
HERE = Path(__file__).parent
from .review import review, _rules
from .adapter import inspect_run, _link
from .wet import wet_rows
from .salmon import salmon_rows
from .crepe import crepe_rows
from .physical import local, seated


def egg_example():
    # Independent numbers exercise the relay between continuous observations and dwell gates.
    rows = []
    def sample(n, watts, **signals):
        for _ in range(n):
            rows.append({'time_s':len(rows)/10,
                         'signals':dict(active_power_W=watts,**signals)})
    sample(2, 0, pan_C=22.)
    sample(4, 0, mix_speed_m_s=.2, egg_composition_cv=.1)
    sample(602, 400, pan_C=85., butter_liquid_frac=.95, butter_brown_frac=0.)
    sample(201, 200, pan_C=88, egg_pan_frac=1., spoon_contact_N=0.)
    sample(4, 100, spoon_contact_N=.15, egg_lift_mm=9)
    sample(101, 150, pan_C=85, egg_pan_frac=1., spoon_contact_N=0.)
    sample(4, 35, spoon_contact_N=.13, egg_lift_mm=10)
    sample(12, 0, egg_set_frac=.75, egg_mean_C=67)
    sample(4, 0, spoon_contact_N=.15, egg_pan_frac=.9)
    sample(11, 0, egg_set_frac=.82, egg_brown_frac=.02, egg_plate_frac=1,
           unheld_fraction=1., support_fraction=1.,max_speed_m_s=.002)
    lots = [dict(id='01C1.L0'+str(i),kind=k,quantity=q,unit=u,mass_g=m)
            for i,(k,q,u,m) in enumerate([('egg',2,'count',110), ('single_cream',6,'tbsp',90),
                                         ('butter',8,'g',8), ('salt',.4,'g',.4)],1)]
    out = [dict(id=d['id'], served_g=d['mass_g']*.9, evaporated_g=d['mass_g']*.1,
                retained_g=0., waste_g=0.) for d in lots]
    return dict(task_id='01C1', recipe_url=_rules()['01C1']['source']['recipe_url'],
                inputs=lots, outputs=out, rows=rows)


class RegistryTests(unittest.TestCase):
    def test_registry(self):
        specs = _rules()
        self.assertEqual(set(specs),{f'{r:02d}C{n}' for r in range(1,11) for n in range(1,6)})
        self.assertEqual(50,len({v['source']['en_recipe_sha256'] for v in specs.values()}))
        self.assertEqual(50,len({v['source']['recipe_url'] for v in specs.values()}))
        plans = json.loads((HERE/'plans.json').read_text())
        self.assertEqual([d['id'] for d in plans],list(specs))
        self.assertNotIn('all_of',(HERE/'plans.json').read_text())
        for key, card in specs.items():
            with self.subTest(key=key):
                self.assertTrue(card['required_delivery_lots'])
                self.assertTrue(card['near_miss'])
                self.assertGreaterEqual(len(card['stages']),4)
                self.assertTrue(card['stages'][-1]['through_end'])
                temp = False
                for stage in card['stages']:
                    self.assertGreater(stage['dwell_s'],0)
                    bounds = {}
                    for name,op,value in stage['all_of']:
                        self.assertNotIn(name,('phase','success','reward','cmd','action'))
                        temp |= name.endswith('_C') and op=='>=' and value>=40
                        lo,hi = bounds.get(name,(-1e12,1e12))
                        if op in ('>=','='):
                            lo=max(lo,value)
                        if op in ('<=','='):
                            hi=min(hi,value)
                        self.assertLessEqual(lo,hi)
                        bounds[name]=(lo,hi)
                self.assertTrue(temp)
                self.assertFalse(review(key,{'task_id':key,'recipe_url':card['source']['recipe_url'],
                         'inputs':[], 'outputs':[], 'rows':[]})['passed'])

    def test_omissions_and_intermediate(self):
        self.assertEqual(_rules()['01C2']['lots'][11]['quantity'],1)
        self.assertTrue(_rules()['01C2']['lots'][15]['derived'])
        self.assertEqual(_rules()['06C1']['lots'][11]['quantity'],250)
        self.assertEqual(_rules()['10C5']['lots'][6]['quantity'],375)
        self.assertEqual(_rules()['01C4']['stages'][1]['dwell_s'],43200)


class ReplayTests(unittest.TestCase):
    def test_happy_path(self):
        verdict = review('01C1',egg_example())
        self.assertTrue(verdict['passed'], verdict)
        self.assertEqual(len(verdict['witnesses']),9)

    def test_mutants(self):
        for name,change in [
            ('wrong material',lambda d:d['inputs'][0].update(kind='cooked_egg')),
            ('wrong count',lambda d:d['inputs'][0].update(quantity=1)),
            ('wrong unit',lambda d:d['inputs'][1].update(unit='ml')),
            ('missing seasoning',lambda d:d['inputs'].pop()),
            ('wrong recipe',lambda d:d.update(recipe_url='elsewhere')),
            ('wrong lot',lambda d:d['outputs'][0].update(id='01C1.L04')),
            ('implausible cream',lambda d:d['inputs'][1].update(mass_g=.1)),
            ('negative waste',lambda d:d['outputs'][0].update(waste_g=-1)),
            ('mass loss',lambda d:d['outputs'][1].update(served_g=7)),
            ('cream withheld',lambda d:d['outputs'][1].update(served_g=0,waste_g=81)),
            ('burnt butter',lambda d:[r['signals'].update(butter_brown_frac=.65) for r in d['rows']]),
            ('continuous stir',lambda d:[r['signals'].update(spoon_contact_N=.2) for r in d['rows']]),
            ('early',lambda d:d['rows'].pop()),
            ('clock jump',lambda d:d['rows'].pop(26)),
            ('duplicate time',lambda d:d['rows'][1].update(time_s=0)),
            ('fake dwell',lambda d:d['rows'][1]['signals'].update(covered_simmer_s=500)),
            ('no heat',lambda d:[r['signals'].update(active_power_W=0) for r in d['rows']]),
            ('boolean',lambda d:d['rows'][-1]['signals'].update(support_fraction=True)),
            ('NaN',lambda d:d['rows'][-1]['signals'].update(egg_plate_frac=float('nan'))),
            ('too fast',lambda d:d['rows'][-1]['signals'].update(max_speed_m_s=.09)),
            ('supported briefly',lambda d:d['rows'][-2]['signals'].update(support_fraction=.8)),
            ('held',lambda d:d['rows'][-1]['signals'].update(unheld_fraction=.5)),
            ('active at reset',lambda d:d['rows'][0].update(signals=d['rows'][-1]['signals'])),
            ('wrong order',lambda d:[r['signals'].update(egg_lift_mm=0) for r in d['rows'][:812]]),
            ('partial first rest',lambda d:d['rows'][612]['signals'].update(egg_pan_frac=0)),
            ('labels',lambda d:[r.update(phase='finished',success=True,signals={'active_power_W':0})
                                for r in d['rows']])]:
            with self.subTest(name=name):
                d=egg_example()
                change(d)
                self.assertFalse(review('01C1',d)['passed'],name)

    def test_raw_failure_and_measured_support(self):
        with tempfile.TemporaryDirectory() as parent:
            self.assertFalse(inspect_run(Path(parent)/'01C1')['passed'])
        parts=[dict(name='a'),dict(name='b')]
        pieces=[dict(support='plate',xyz=[0,0,0]),dict(support=0,xyz=[0,0,.01])]
        hits={'b/a':.03,'plate/a':.05}
        self.assertTrue(_link(1,pieces,parts,hits,'plate','plate'))
        self.assertFalse(_link(1,pieces,parts,{},'plate','plate'))
        pieces[0]['support']=1
        self.assertFalse(_link(1,pieces,parts,hits,'plate','plate'))

    def test_wet_reduction_ignores_asserted_phase_and_signals(self):
        lots = [[100,0,0,0],[10,90,0,.4],[0,0,8,0]]
        names = ['a','b','f']
        ids = [v['id'] for v in _rules()['01C1']['lots']]
        meta = dict(lot_ids=ids,pan='skillet',plate='bowl',dt_s=.05,samples=0,elapsed_s=0,
                    parts=[dict(name=n,radius_m=.0081,group='butter' if n=='f' else 'mixture',
                                input_g=sum(v)) for n,v in zip(names,lots)],
                    ingredient_piece_g=dict(zip(names,lots)),final_lot_g=dict(zip(names,lots)),
                    outputs=[dict(id=k,served_g=0,waste_g=0,evaporated_g=0,retained_g=sum(v))
                             for k,v in zip(ids,zip(*lots))])
        xyz={n:[0.,0.,.01] for n in names}
        impulses={'a/ENMix':.1,'a/b':.1,'skillet/f':.1}
        raw=dict(phase='success',food_signals={'egg_set_frac':1, 'egg_plate_frac':1},
                 t=0,time_s=0,lot_g=lots,xyz_m=xyz,pan_xyz=[0,0,0],prep_xyz=[1,1,1],
                 plate_xyz=[2,2,2],tools={'ENMix':dict(quat=[0,0,0,1])},power_W=0,pan_C=22,
                 contacts_Ns=impulses,contacts={k:[v,None] for k,v in impulses.items()},
                 pieces=[dict(xyz=xyz[n],core_C=22,set_frac=0,brown=0,force_N=[0,0,0],
                              peak_N=0,vapor_g=0) for n in names])
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent)/'unit.gz'
            def write():
                with gzip.open(path,'wt') as f:
                    print(json.dumps(raw),file=f)
            write()
            info,errors={},[]
            rows=list(wet_rows(path,meta,info,errors))
            self.assertEqual(rows[0]['signals']['egg_set_frac'],0)
            self.assertEqual(rows[0]['signals']['egg_plate_frac'],0)
            self.assertIn('no measured mixing cup tilt over pan',errors)
            self.assertEqual(info['measured_mass'][ids[0]]['retained_g'],110)
            raw['pieces'][0]['peak_N']=1.
            write()
            with self.assertRaisesRegex(ValueError,'direct load'):
                list(wet_rows(path,meta,{},[]))

    def test_contact_frame(self):
        import math
        q=math.sqrt(.5)
        x,y,z=local([4,6,6],[4,5,6],[0,0,q,q])
        self.assertAlmostEqual(x,1)
        self.assertAlmostEqual(y,0)
        self.assertAlmostEqual(z,0)
        row=dict(oven_xyz=[0,0,.005],contacts={'rack/tray':[.01,[0,0,0]]})
        self.assertTrue(seated(row,'tray',[0,0,0],{'tray_nz':1}))
        row['contacts']={}
        self.assertFalse(seated(row,'tray',[0,0,0],{'tray_nz':1}))

    def test_empty_pilot_traces(self):
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent)/'unit.gz'
            def write(row):
                with gzip.open(path,'wt') as f:
                    print(json.dumps(row),file=f)
            p=dict(xyz=[0.,0.,.01],core_C=22.,brown=0.,peak_N=0.,force_N=[0.,0.,0.],vapor_g=0.)
            o=dict(oven_J=0.,air_C=22.,door=0.,tray_nz=1.,tray_peak_N=0.)
            row=dict(t=0,time_s=0,contacts_Ns={},contacts={},oven_xyz=[0.,0.,0.],
                     pieces=[p]*4,oven=o,signals={'salmon_served_count':4})
            meta=dict(dt_s=.05,elapsed_s=0.,samples=0,parts=[dict(name=str(i),input_g=150) for i in range(4)],
                      native_oven={'rack_xyz':[0.,0.,0.]},
                      inputs=[dict(kind='salmon_fillet',mass_g=600,id='fish')],
                      outputs=[dict(id='fish',evaporated_g=0)])
            write(row)
            info,errors={},[]
            list(salmon_rows(path,meta,info,errors))
            self.assertEqual(info['last_signals']['salmon_served_count'],0)
            self.assertEqual(info['brush_cells'],[0]*4)
            doses=[100.,110.,300.,14.,.4]
            mass=dict(plain_flour=100.,egg=110.,milk=300.,sunflower_oil=14.,salt=.4,frying_oil=5.52)
            meta.update(initial_sector_g=[[x/12 for x in doses]]*12,
                        inputs=[dict(kind=k,mass_g=v) for k,v in mass.items()],diagnostic=True)
            row.update(oven_b=o,pieces=[p]*10,prep_xyz=[0]*3,pan_xyz=[0]*3,power_W=0,pan_C=22.,
                       food_signals=dict(batter_composition_cv=1,batter_lump_frac=1,
                                         distinct_pancake_count=12),
                       bowl_g=524.4,cup_load_g=0.,airborne_g=0.,spill_g=0.,tool_seal=None)
            write(row)
            list(crepe_rows(path,meta,info,errors))
            self.assertEqual(info['last_signals']['distinct_pancake_count'],0)
            self.assertIn('diagnostic portion limit',errors)
