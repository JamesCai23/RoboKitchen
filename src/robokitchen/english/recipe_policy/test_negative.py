"""Private registry and matched-comparison tests. No synthetic trajectory is credited."""
import copy
import unittest
from collections import defaultdict
from .negative import compare
from .negative_batch import index_cases, summarize
from .cooking_state import CRITERIA
from .review import _rules


def assignments():
    tasks = {}
    for key, rule in CRITERIA.items():
        cases = []
        for mode in (('raw', 'burnt') if key == '03C4' else ('raw',)):
            n = 4 if mode == 'burnt' else rule.stage
            stage = _rules()[key]['stages'][n-1]
            target = ['salmon_char_frac','<=',.03] if mode == 'burnt' else [rule.signal,'>=',rule.minimum]
            cases.append(dict(id=key, mode=mode, expected_failure=dict(stage,stage=n,required=target)))
        tasks[key] = dict(cases=cases)
    return dict(version=1,tasks=tasks)


def record(mode, source='one', trajectory=None):
    return dict(id='03C4', mode=mode, run=mode+source,
                trace_sha256=trajectory or mode+source, plan_sha256='same', source_sha256=source,
                reset_sha256='same', data_revision='same', evaluator_sha256='same',
                independent_passed=mode=='positive', worker_passed=mode=='positive',
                mechanisms_ok=True, attempted=True, complete=True, target_measured=mode!='positive',
                rejection_observed=mode!='positive')


class PrivateControlTests(unittest.TestCase):
    def test_every_clause_matches_private_rules(self):
        controls = assignments()
        self.assertEqual(len(index_cases(controls)),51)
        for key in CRITERIA:
            with self.subTest(key=key):
                copy_controls=copy.deepcopy(controls)
                copy_controls['tasks'][key]['cases'][0]['expected_failure']['dwell_s']+=1
                with self.assertRaises(ValueError):
                    index_cases(copy_controls)
        controls['tasks']['03C4']['cases'].pop()
        with self.assertRaises(ValueError):
            index_cases(controls)

    def test_wrong_operator_missing_stage_and_duplicate(self):
        for mutation in ['operator', 'duplicate', 'task']:
            spec=assignments()
            target=spec['tasks']['07C1']['cases'][0]
            if mutation=='operator':
                target['expected_failure']['required'][1]='<='
            elif mutation=='duplicate':
                spec['tasks']['07C1']['cases'].append(target)
            else:
                target['id']='08C1'
            with self.assertRaises(ValueError):
                index_cases(spec)

    def test_comparison_requires_two_different_valid_trajectories(self):
        base,negative=record('positive'),record('raw')
        self.assertTrue(compare(base,negative)['qualified'])
        for field in ('attempted','worker_passed','independent_passed','complete','mechanisms_ok'):
            self.assertFalse(compare(dict(base,**{field:False}),negative)['qualified'])
        for field in ('id','plan_sha256','source_sha256','reset_sha256','data_revision','evaluator_sha256'):
            self.assertFalse(compare(dict(base,**{field:'other'}),negative)['qualified'])
        self.assertFalse(compare(base,record('raw',trajectory=base['trace_sha256']))['qualified'])
        self.assertFalse(compare(base,record('positive','two'))['qualified'])

    def test_salmon_requires_one_common_positive(self):
        cases=index_cases(assignments())
        inputs=defaultdict(list)
        baselines=[record('positive'),record('positive','two')]
        inputs[('03C4','raw')].append(record('raw'))
        inputs[('03C4','burnt')].append(record('burnt','two'))
        r=summarize(cases,inputs,baselines)
        self.assertEqual(r['paired_cases'],2)
        self.assertEqual(r['paired_tasks'],0)
        inputs[('03C4','burnt')].append(record('burnt'))
        r=summarize(cases,inputs,baselines)
        self.assertEqual(r['paired_cases'],2)
        self.assertEqual(r['paired_tasks'],1)
        self.assertEqual(r['task_baselines'],{'03C4':['positiveone']})
        self.assertEqual(r['counts']['pending'],49)
