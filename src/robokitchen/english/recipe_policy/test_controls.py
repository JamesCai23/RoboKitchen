"""No fixture is started. All examples in this module are isolated unit tests."""
import copy
import unittest
from .review import review, _rules
from .counterfactuals import Tape, attach, cases
from .test_policy import egg_example


def run(example):
    tape = Tape()
    data = dict(example, rows=tape.observe(example['rows']))
    result = review(example['task_id'], data)
    attach(result, tape, data)
    return result


class Controls(unittest.TestCase):
    def test_named_contrasts_for_every_dish(self):
        self.assertEqual(set(cases()), set(_rules()))
        for k, choices in cases().items():
            with self.subTest(k=k):
                self.assertEqual(set(choices), {'wrong_operation','task_near_miss'})
                self.assertEqual(len({c[0] for c in choices.values()}), 2)
                for channel, direction, bound, stages in choices.values():
                    self.assertTrue(stages)
                    self.assertIsInstance(bound, float)
                    if channel.endswith('_count'):
                        self.assertEqual(int(bound), bound)
                    if channel.endswith('_frac'):
                        self.assertTrue(0 <= bound <= 1)
                    if channel.endswith('_s'):
                        self.assertEqual(direction, 'ceiling')

    def test_rejections_preserve_baseline(self):
        d = egg_example()
        original = copy.deepcopy(d)
        r = run(d)
        self.assertEqual(original, d)
        self.assertTrue(r['passed'])
        self.assertTrue(r['controls_passed'],r)
        results = r['observation_mutations']
        self.assertEqual(len(results), 6)
        for name, control in results.items():
            self.assertTrue(control['changed'] > 0)
            self.assertTrue(control['rejected'], name)
        self.assertEqual(results['release_rebound']['ordered_stages'], 8)
        self.assertEqual(results['wrong_operation']['ordered_stages'], 2)
        self.assertEqual(results['task_near_miss']['ordered_stages'], 6)
        self.assertEqual(results['missing_core_lot']['ordered_stages'], 9)
        self.assertNotIn('unbalanced', str(results))

    def test_failed_baseline_has_no_credit(self):
        d = egg_example()
        d['rows'].pop()
        result = run(d)
        self.assertFalse(result['controls_passed'])
        self.assertFalse(result['observation_mutations'])
        self.assertIn('baseline', result['controls_skipped'])

    def test_missing_signal_is_not_reconstructed(self):
        d = egg_example()
        t = Tape()
        self.assertEqual(list(t.observe(d['rows'])),d['rows'])
        self.assertEqual(list(t.rows()),d['rows'])
        r = review('01C1', d)
        t.columns['egg_pan_frac'][-40] = .1
        t.columns['egg_plate_frac'][-1] = 0.
        attach(r,t,d)
        self.assertFalse(r['controls_passed'])
        self.assertIn('tape',r['controls_skipped'])
