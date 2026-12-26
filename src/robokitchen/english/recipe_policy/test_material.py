"""Tool causality and per-lot thermometer tests using small numeric fixtures."""
import unittest
from .crepe_state import BATCH, Bowl, Sheet, reset_cells
from .ledger import Tracers, THERMOMETERS
from .cooking_state import CRITERIA


def lot_sample(key,kinds):
    ids=[key+'.L%02d'%(i+1) for i,_ in enumerate(kinds)]
    amounts=[10.*(i+1) for i in range(len(kinds))]
    pieces=[dict(name='body%d'%i,input_g=m) for i,m in enumerate(amounts)]
    inputs=[dict(kind=kind,id=k,mass_g=g,quantity=g,unit='g') for kind,k,g in zip(kinds,ids,amounts)]
    mapping={p['name']:[0. if j!=i else p['input_g'] for j in range(len(kinds))]
             for i,p in enumerate(pieces)}
    return dict(key=key,inputs=inputs,lot_ids=ids,parts=pieces,ingredient_piece_g=mapping,
                pan='Wok' if key=='08C4' else 'pan')


class MaterialReplay(unittest.TestCase):
    def test_mixing_requires_actual_travel(self):
        meta=dict(initial_sector_g=reset_cells())
        bowl=Bowl(meta)
        self.assertEqual(bowl.lump,1.)
        self.assertGreater(bowl.cv,3.)
        bowl.mix(0.,.6)
        self.assertEqual(bowl.lump,1.)
        for n in range(250):
            bowl.mix(.02,n*.2)
        self.assertLess(bowl.lump,.02)
        self.assertLess(bowl.cv,.15)
        for col,q in zip(zip(*bowl.cells),BATCH):
            self.assertAlmostEqual(sum(col),q)
        with self.assertRaises(ValueError):
            Bowl(dict(initial_sector_g=[[v/12 for v in BATCH]]*12))

    def test_neither_ambient_nor_one_warm_face_is_a_ready_sheet(self):
        sheet=Sheet(5.)
        for _ in range(200):
            sheet.integrate([0.,0.,0.],.05)
        self.assertFalse(sheet.ready(0))
        self.assertEqual(sheet.set_fraction(),0.)
        sheet.dwell[0]=60.
        sheet.setting[0]=1.
        sheet.brown[0]=.33
        self.assertTrue(sheet.ready(0))
        self.assertFalse(sheet.ready(1))
        self.assertLess(sheet.set_fraction(),.84)

    def test_thermometers_require_supported_ingredients(self):
        for key,(channel,kinds) in THERMOMETERS.items():
            with self.subTest(key=key):
                self.assertEqual(CRITERIA[key].signal,channel)
                meta=lot_sample(key,kinds)
                cells=[dict(core_C=30+10*i,mass_g=p['input_g'],C=90.)
                       for i,p in enumerate(meta['parts'])]
                tracers=Tracers(meta)
                support=[True]*len(kinds)
                def measure(mask):
                    s=dict(pan_C=140.,spoon_contact_N=0.)
                    tracers.step(s,cells,mask,[False]*len(mask),.05,[],{})
                    return s
                self.assertNotIn(channel,measure([False]+support[1:]))
                expected=sum(v['core_C']*v['mass_g'] for v in cells)/sum(v['mass_g'] for v in cells)
                self.assertAlmostEqual(measure(support)[channel],expected)
                if key=='04C4':
                    cells[0]['core_C']=22.
                    self.assertEqual(measure(support)[channel],expected)

    def test_cold_empty_wok_and_wrong_vessel_are_ineligible(self):
        for vessel,in_pan,known in [('Wok',False,False),('Saucepan',True,False),('Wok',True,True)]:
            m=lot_sample('08C4',['pork_mince'])
            m['pan']=vessel
            s=dict(pan_C=41.)
            Tracers(m).step(s,[dict(core_C=30.)],[in_pan],[False],.05,[],{})
            self.assertEqual('wok_C' in s,known)
