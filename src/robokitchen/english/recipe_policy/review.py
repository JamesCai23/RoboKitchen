"""Independent replay of measured food state. This never signs off a task."""
from pathlib import Path
from functools import lru_cache
import json
import math

FATES = ('served_g', 'retained_g', 'waste_g', 'evaporated_g')


@lru_cache(maxsize=1)
def _rules():
    return json.loads(Path(__file__).with_name('rules.json').read_text())


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _single_index(records, label):
    indexed = {}
    for d in records:
        if not isinstance(d, dict) or not isinstance(d.get('id'), str) or d['id'] in indexed:
            raise ValueError('invalid or duplicate ' + label)
        indexed[d['id']] = d
    return indexed


def _lots(card, evidence, errors):
    actual = _single_index(evidence['inputs'], 'input lot')
    out = _single_index(evidence['outputs'], 'output lot')
    specs = {v['id']: v for v in card['lots'] if not v['derived']}
    if set(actual) - specs.keys() or set(out) != set(actual):
        errors.append('unexpected input or mismatched output lot set')
    edible = []
    for key, spec in specs.items():
        if key not in actual:
            if not spec['optional']:
                errors.append('missing ' + key)
            continue
        d = actual[key]
        qty, mass = d['quantity'], d['mass_g']
        if not _number(qty) or not _number(mass) or min(qty, mass) <= 0:
            errors.append('invalid amount ' + key)
            continue
        if (d.get('kind'), d.get('unit')) != (spec['kind'], spec['unit']):
            errors.append('identity/unit mismatch ' + key)
        tolerance = 0 if spec['unit'] == 'count' else 0.05 * spec['quantity']
        if abs(qty - spec['quantity']) > tolerance + 1e-7:
            errors.append('amount outside band ' + key)
        if spec['unit'] == 'g' and not math.isclose(mass, qty, rel_tol=0.01):
            errors.append('measured mass mismatch ' + key)
        if spec['unit'] in ('ml','tsp','tbsp'):
            volume = qty * {'ml':1,'tsp':5,'tbsp':15}[spec['unit']]
            if not 0.025 <= mass / volume <= 2.5:
                errors.append('implausible bulk density ' + key)
        if key not in out:
            continue
        fate = out[key]
        if not all(_number(fate[name]) and fate[name] >= 0 for name in FATES):
            errors.append('invalid mass sink ' + key)
            continue
        if not math.isclose(sum(fate[name] for name in FATES), mass, rel_tol=0.015, abs_tol=0.001):
            errors.append('unbalanced ' + key)
        if key in card['required_delivery_lots'] and fate['served_g'] < 0.25 * mass:
            errors.append('missing core ingredient at service ' + key)
        if not spec['optional'] and 'water' not in spec['kind']:
            edible.append((mass, fate['served_g']))
    if sum(served for mass, served in edible) < 0.20 * sum(mass for mass, served in edible):
        errors.append('insufficient edible mass served')
    if sum(served >= mass * 0.01 for mass, served in edible) < 2:
        errors.append('single input or empty dish')


def _met(test, signals):
    name, op, target = test
    if name not in signals:
        return False
    value = signals[name]
    if op == '>=':
        return value >= target
    if op == '<=':
        return value <= target
    return value == target


def _replay(card, rows, result):
    stages = card['stages']
    errors, hits = result['errors'], result['witnesses']
    index = 0
    start = last = None
    energy = 0.0
    missing = set()
    ticks = 0
    hot = False
    for row in rows:
        t, signals = row['time_s'], row['signals']
        if (not _number(t) or not isinstance(signals, dict) or
                (last is None and t != 0) or
                (last is not None and not 0 < t - last <= 0.100001)):
            raise ValueError('invalid clock, gap or sensor mapping')
        for name, x in signals.items():
            if not isinstance(name, str) or not _number(x):
                raise ValueError('every signal must be finite and numeric')
            if name.endswith(('_frac', '_fraction')) and not 0 <= x <= 1:
                raise ValueError('bad fraction ' + name)
            if name.endswith('_count') and (x < 0 or x % 1):
                raise ValueError('bad count ' + name)
            if name.endswith(('_N','_ml','_g','_cv','_mm','_W','_s')) and x < 0:
                raise ValueError('negative magnitude ' + name)
            if (name.endswith('_s') and not name.endswith(('_m_s','_g_s','_Pa_s','margin_s','error_abs_s'))
                    and x > t + 1e-5):
                raise ValueError('duration exceeds elapsed time ' + name)
        if 'active_power_W' not in signals:
            raise ValueError('missing appliance power')
        if last is not None:
            energy += signals['active_power_W'] * (t - last)
        hot |= any(v >= 40 for k, v in signals.items() if k.endswith('_C'))
        if not ticks and any(all(_met(test, signals) for test in s['all_of']) for s in stages):
            raise ValueError('process or endpoint already active at reset')
        last = t
        ticks += 1
        stage = stages[index]
        tests = stage['all_of']
        absent = {name for name, _, _ in tests if name not in signals}
        if absent or not all(_met(test, signals) for test in tests):
            missing = absent
            start = None
            continue
        missing = set()
        if start is None:
            start = t
        if not stage['through_end'] and t - start + 1e-6 >= stage['dwell_s']:
            hits.append(dict(stage=index+1, from_s=start, to_s=t))
            index += 1
            start = None
    result.update(samples=ticks, duration_s=last, appliance_energy_J=energy)
    if energy <= 0 or not hot:
        errors.append('no measured heat input or hot state')
    if not ticks:
        errors.append('no samples')
    stage = stages[index]
    if stage['through_end'] and start is not None and last-start+1e-6 >= stage['dwell_s']:
        hits.append(dict(stage=index+1, from_s=start, to_s=last))
    else:
        errors.append('missing or short stage %d (%s)' % (index+1, stage['effect']))
        result['absent_at_stop'] = sorted(missing)


def review(task_id, evidence):
    """Return a JSON-compatible recipe verdict. rows may be a generator."""
    result = dict(id=task_id, passed=False, errors=[], witnesses=[], scope='recipe_signals_only')
    card = _rules().get(task_id)
    if not card:
        result['errors'].append('unknown recipe')
        return result
    errors = result['errors']
    try:
        if evidence['task_id'] != task_id or evidence['recipe_url'] != card['source']['recipe_url']:
            errors.append('wrong task or recipe URL')
        _lots(card, evidence, errors)
        _replay(card, evidence['rows'], result)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        errors.append('invalid evidence ' + str(exc))
    result['passed'] = not errors
    return result
