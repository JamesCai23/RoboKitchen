"""Offline contract tests over synthetic normalized inputs, never physical evidence."""
from math import ceil
import unittest
from .review import _rules, review
from .cooking_state import CRITERIA


def witness(spec,mode):
    """Procedural boundary fixtures with a 10 Hz clock and one specified fault."""
    criterion=CRITERIA[spec['id']]
    fault=(4,'salmon_char_frac',.95) if mode=='burnt' else (criterion.stage,criterion.signal,0.)
    index=0
    yield dict(time_s=0.,signals=dict(active_power_W=0.))
    index+=1
    # Preheating alone cannot qualify for a food step.
    yield dict(time_s=.1,signals=dict(active_power_W=100.,heater_C=50.))
    index+=1
    for n,stage in enumerate(spec['stages'],1):
        inputs={}
        for k,op,value in stage['all_of']:
            if op=='<=':
                inputs.setdefault(k,0.)
            else:
                inputs[k]=value
        inputs.setdefault('active_power_W',0.)
        required=max((v for k,v in inputs.items() if k.endswith('_s')
                      and not k.endswith(('_m_s','_g_s','_Pa_s','error_abs_s','margin_s'))),default=0.)
        while index<ceil(10*required):
            yield dict(time_s=index/10,signals=dict(active_power_W=0.))
            index+=1
        # The short oven intervention removes *both* loaded roast periods.
        # A later valid roast is otherwise a legitimate first-stage witness.
        repeated=(spec['id']=='07C5' and n==5 and mode=='raw')
        if mode and (n==fault[0] or repeated):
            inputs[fault[1]]=fault[2]
        for _ in range(1+ceil(10*stage['dwell_s'])):
            yield dict(time_s=index/10,signals=inputs)
            index+=1


def fixture(spec,mode):
    inputs=[]
    outputs=[]
    for item in spec['lots']:
        if item['derived'] or item['optional']:
            continue
        g=item['quantity']*{'tbsp':15.,'tsp':5.,'count':100.}.get(item['unit'],1.)
        inputs.append(dict(item,mass_g=g))
        outputs.append(dict(id=item['id'],served_g=g,waste_g=0.,retained_g=0.,evaporated_g=0.))
    return dict(task_id=spec['id'],recipe_url=spec['source']['recipe_url'],inputs=inputs,
                outputs=outputs,rows=witness(spec,mode))


class OrderedContract(unittest.TestCase):
    def test_basting_cannot_precede_a_valid_roast(self):
        spec=_rules()['07C5']
        failed=review('07C5',fixture(spec,'only_first_half'))
        self.assertFalse(failed['passed'])
        self.assertEqual(failed['witnesses'][-1]['stage'],3)
        self.assertEqual(failed['errors'],['missing or short stage 4 (Baste with tray oil)'])

    def test_complete_witness_and_single_stage_failure(self):
        for key,spec in _rules().items():
            with self.subTest(key=key):
                passing=review(key,fixture(spec,None))
                self.assertTrue(passing['passed'],passing['errors'])
                self.assertEqual(len(passing['witnesses']),len(spec['stages']))
                for mode in (('raw','burnt') if key=='03C4' else ('raw',)):
                    n=4 if mode=='burnt' else CRITERIA[key].stage
                    failed=review(key,fixture(spec,mode))
                    self.assertEqual(failed['samples'],passing['samples'])
                    self.assertFalse(failed['passed'])
                    self.assertEqual(failed['witnesses'],passing['witnesses'][:n-1])
                    self.assertEqual(failed['errors'],['missing or short stage %d (%s)'%
                                                       (n,spec['stages'][n-1]['effect'])])
