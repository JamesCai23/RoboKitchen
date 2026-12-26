"""Unit tests of the private cooking-state reducer, with invented numeric samples only."""
import unittest
from .cooking_state import CRITERIA, cooking_state, evaluate_contrast


def readings(**channels):
    for i in range(41):
        yield {'time_s':i/20, 'signals':dict(channels,
            active_power_W=250. if i<8 else 0., max_speed_m_s=0.,
            support_fraction=1., unheld_fraction=1.)}


def salmon(opaque, char, *, minimum=None):
    return cooking_state('03C4', readings(min_core_opaque_frac=opaque,
        salmon_char_frac=char, least_brown_frac=char if minimum is None else minimum,
        flake_displacement_mm=3., salmon_served_count=4, oil_covered_fillets_count=4))


class ProbeStateTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(set(CRITERIA), {f'{i:02d}C{k}' for i in range(1,11) for k in range(1,6)})
        for key,c in CRITERIA.items():
            self.assertGreater(c.minimum,0)
            self.assertGreater(c.dwell_s,0)
            if c.maximum is not None:
                self.assertLess(c.minimum,c.maximum)
            with self.subTest(key=key):
                state=cooking_state(key,readings())
                self.assertIsNone(state['target_failure_observed']['raw'])
                self.assertTrue(state['state'] in ('unobserved','both_faces_unconfirmed'))

    def test_salmon_response_is_not_binary(self):
        self.assertEqual(salmon(.05,0.)['state'],'underdone_core')
        self.assertEqual(salmon(.90,.03)['state'],'opaque_and_flaking')
        self.assertEqual(salmon(.98,.04)['state'],'overbrowned')
        self.assertEqual(salmon(.98,.85)['state'],'burnt')
        self.assertEqual(salmon(.98,.85,minimum=.2)['state'],'overbrowned')
        self.assertEqual(salmon(.05,.86)['state'],'overbrowned_surface_and_underdone_core')
        self.assertTrue(salmon(.89,0.)['target_failure_observed']['raw'])
        self.assertFalse(salmon(.90,.03)['target_failure_observed']['burnt'])

    def test_terminal_outcome_and_registered_target_are_separate(self):
        for opaque,brown,expected in [(.1,0.,'underdone_core'),(.9,0.,None),(.92,.86,'excessive_browning'),
                                      (.2,.86,'overbrowned_surface_and_underdone_core')]:
            r=salmon(opaque,brown,minimum=brown)
            self.assertEqual(r['failure_type'],expected)
            self.assertEqual(r['registered_raw_failure'],'underdone_core')
            self.assertEqual('first_excess_browning_s' in r['first_observed_s'],brown>.03)
            self.assertEqual('all_severely_browned_s' in r['first_observed_s'],brown>=.85)
        self.assertIsNone(cooking_state('03C4',readings())['failure_type'])

    def test_scramble_thresholds(self):
        for setting,browning,expected in [(.57,0.,'under_set'),(.58,.1,'soft_set'),
                                         (.98,.1,'soft_set'),(.981,0,'over_set'),
                                         (.97,.1001,'overbrowned')]:
            r=cooking_state('01C1',readings(egg_set_frac=setting,egg_brown_frac=browning))
            self.assertEqual(r['state'],expected)
            self.assertEqual(r['target_failure_observed']['raw'],setting<.58)

    def test_reset_only_and_incomplete_are_not_rejections(self):
        observed=salmon(.28,0.)
        flags=dict(complete=True,ordinary_rejected=True,independent_rejected=True,
                   mechanisms_ok=True,target_reached=True)
        self.assertTrue(evaluate_contrast('03C4',observed,'raw',**flags)['rejection_observed'])
        self.assertFalse(evaluate_contrast('03C4',observed,'burnt',**flags)['rejection_observed'])
        self.assertFalse(evaluate_contrast('03C4',salmon(.1,.96),'burnt',**flags)['rejection_observed'])
        for field in flags:
            changed=dict(flags,**{field:False})
            self.assertFalse(evaluate_contrast('03C4',observed,'raw',**changed)['rejection_observed'])
        observed['released_s']=.95
        self.assertFalse(evaluate_contrast('03C4',observed,'raw',**flags)['rejection_observed'])

    def test_oven_dwell_uses_loaded_intervals(self):
        r=list(readings(oven_effective_C=180.))
        self.assertIsNone(cooking_state('01C3',r)['criterion']['met'])
        for i,x in enumerate(r):
            x['signals']['closed_loaded_oven_frac']=float(i!=16)
        c=cooking_state('01C3',r)['criterion']
        self.assertAlmostEqual(c['longest_dwell_s'],1.15)
        self.assertAlmostEqual(c['observed_duration_s'],1.90)
        self.assertFalse(c['met'])
        self.assertEqual(c['observed_samples'],40)

    def test_garnish_case_requires_cooked_dozen(self):
        flags=dict(complete=True,ordinary_rejected=True,independent_rejected=True,
                   mechanisms_ok=True,target_reached=True)
        ready=dict(sugar_plate_frac=0.,lemon_plate_frac=1.,distinct_pancake_count=12,
            intact_pancake_count=12,both_faces_browned_count=12,min_pancake_C=55.,
            min_crepe_set_frac=.91,min_face_brown_frac=.21,max_face_brown_frac=.46)
        state=cooking_state('07C1',readings(**ready))
        self.assertTrue(evaluate_contrast('07C1',state,'raw',**flags)['rejection_observed'])
        self.assertEqual(state['state'],'set_and_browned')
        for name in ('distinct_pancake_count','intact_pancake_count','both_faces_browned_count'):
            state=cooking_state('07C1',readings(**dict(ready,**{name:11})))
            self.assertFalse(evaluate_contrast('07C1',state,'raw',**flags)['rejection_observed'])

    def test_reject_bad_time_or_infeasible_values(self):
        for v in [True,1.1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                salmon(v,0.)
        for t in [.02,.2,0]:
            r=list(readings())[0:2]
            r[1]['time_s']=t
            with self.assertRaises(ValueError):
                cooking_state('03C4',r)

    def test_mixed_clock_missing_terminal_and_untrusted_release(self):
        r=list(readings(min_core_opaque_frac=.3,salmon_char_frac=0.))
        r[2]['time_s']=.15
        with self.assertRaises(ValueError):
            cooking_state('03C4',r[:3])
        r[2]['time_s']=.10
        del r[-1]['signals']['min_core_opaque_frac']
        state=cooking_state('03C4',r)
        self.assertEqual(state['state'],'unobserved')
        self.assertIsNone(state['target_failure_observed']['raw'])
        for k,v in [('support_fraction',True),('unheld_fraction',1.01),
                    ('food_vapor_g',-1.),('max_speed_m_s',-1.)]:
            with self.assertRaises(ValueError):
                cooking_state('03C4',[dict(time_s=0.,signals=dict(active_power_W=0.,**{k:v}))])

    def test_all_fifty_shortfalls_are_distinguishable_from_missing_channels(self):
        for key,rule in CRITERIA.items():
            values=dict(closed_loaded_oven_frac=1.,pan_food_frac=1.,onion_pan_frac=1.,
                        chicken_pan_frac=1.,mushroom_pan_frac=1.,aromatic_pan_frac=1.,
                        pork_wok_frac=1.,vegetable_wok_frac=0.,face_a_contact_frac=1.,
                        stock_in_grain_ml=200.,salmon_char_frac=0.,egg_brown_frac=0.)
            values[rule.signal]=0.
            with self.subTest(key=key):
                r=cooking_state(key,readings(**values))
                self.assertIs(r['target_failure_observed']['raw'],True)
                del values[rule.signal]
                r=cooking_state(key,readings(**values))
                self.assertIsNone(r['target_failure_observed']['raw'])

    def test_empty_pan_and_wrong_load_have_no_negative_credit(self):
        for k in ('02C1','06C3','07C3','08C4','10C1'):
            r=cooking_state(k,readings(pan_C=42.,wok_C=42.,pan_food_frac=1.))
            self.assertIsNone(r['target_failure_observed']['raw'])

    def test_overbrowning_is_distinct_from_burnt_intervention(self):
        flags=dict(complete=True,ordinary_rejected=True,independent_rejected=True,
                   mechanisms_ok=True,target_reached=True)
        r=salmon(.95,.85,minimum=.84)
        self.assertTrue(r['target_failure_observed']['burnt'])
        self.assertFalse(evaluate_contrast('03C4',r,'burnt',**flags)['rejection_observed'])
        r=salmon(.95,.85)
        self.assertTrue(evaluate_contrast('03C4',r,'burnt',**flags)['rejection_observed'])
