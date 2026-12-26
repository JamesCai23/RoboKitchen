"""Private streaming inventory of independently scored physical cooking interventions.

No simulation, repair, scoring change, release approval or evidence write occurs.
Tags only locate pending work. Only closed, marked recordings can earn credit.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from .negative import (_read, _reset, _content_hash, _trial, validate_case, inspect_negative,
                       compare)
from .cooking_state import CRITERIA


def index_cases(manifest):
    if manifest['version'] != 1 or set(manifest['tasks']) != set(CRITERIA):
        raise ValueError('intervention catalog identity differs')
    cases = {}
    for number, task in manifest['tasks'].items():
        for case in task['cases']:
            key = number, case['mode']
            if key in cases or case['id'] != number:
                raise ValueError('duplicate or inconsistent physical intervention')
            validate_case(case)
            cases[key] = case
    expected = {(key, 'raw') for key in CRITERIA} | {('03C4', 'burnt')}
    if cases.keys() != expected:
        raise ValueError('incomplete physical intervention coverage')
    return cases


def _fingerprint(folder):
    """Cheap candidate selection only. _trial rechecks all accepted inputs."""
    meta = _read(folder/'measurements.json')
    return (folder.name, meta['plan_sha256'], meta['version'],
            _content_hash(_read(folder/'entry_sources.json')), _reset(folder, meta))


def _identity(record):
    return tuple(record.get(f) for f in
                 ('id', 'plan_sha256', 'data_revision', 'source_sha256', 'reset_sha256'))


def summarize(cases, outcomes, positives):
    """Keep unsuccessful attempts and distinct modes separate from task totals."""
    rows, totals, tasks = [], Counter(), defaultdict(list)
    for token, case in sorted(cases.items()):
        trials = outcomes[token]
        pairs = set()
        for result in trials:
            if not result.get('rejection_observed'):
                continue
            matches = [compare(baseline, result) for baseline in positives
                       if _identity(baseline) == _identity(result)]
            accepted = {x['baseline'] for x in matches if x['qualified']}
            result.update(pairs=matches, qualified=bool(accepted))
            pairs.update(accepted)
        tasks[token[0]].append(pairs)
        if pairs:
            status = 'paired'
        elif any(t.get('rejection_observed') for t in trials):
            status = 'measured_rejection'
        elif any(t.get('target_measured') for t in trials):
            status = 'partial_observation'
        elif not trials:
            status = 'pending'
        else:
            status = 'unconfirmed'
        totals[status] += 1
        rows.append(dict(id=token[0], mode=token[1], target=case['expected_failure']['required'],
                         stage=case['expected_failure']['stage'], state=status, trials=trials,
                         baseline_runs=sorted(pairs)))
    # Both salmon challenges must have a common positive recording.
    paired_tasks = {k:sorted(set.intersection(*sets)) for k, sets in tasks.items()}
    return dict(scope='physical cooking trials only, no media or release approval',
                registered_tasks=len(tasks), registered_cases=len(cases),
                completed_cases=sum(any(t.get('complete') for t in r['trials']) for r in rows),
                target_measured_cases=sum(any(t.get('target_measured') for t in r['trials']) for r in rows),
                rejected_cases=totals['measured_rejection']+totals['paired'],
                paired_cases=totals['paired'], paired_tasks=sum(map(bool, paired_tasks.values())),
                task_baselines={k:v for k,v in paired_tasks.items() if v}, counts=dict(totals),
                cases=rows, positives=positives)


def inspect_batch(proof, manifest=Path(__file__).with_name('negatives.json'), ids=()):
    """Review all completed negative trials and read each potential matched baseline once."""
    proof = Path(proof)
    if not proof.is_dir():
        raise ValueError('no proof root')
    cases = index_cases(_read(Path(manifest)) if not isinstance(manifest, dict) else manifest)
    if ids:
        if set(ids)-set(CRITERIA):
            raise ValueError('unknown recipe filter')
        cases = {t:c for t,c in cases.items() if t[0] in ids}
    outcomes = defaultdict(list)
    problems, candidates, baselines = [], [], []
    targets = {k for k,_ in cases}
    exceptions = (KeyError, ValueError, TypeError, OSError, IndexError, ArithmeticError,
                  EOFError, StopIteration, AttributeError)
    for end in sorted(proof.glob('*/end.json')):
        run = end.parent
        for folder in sorted(run.glob('??C?')):
            if not folder.is_dir() or folder.name not in targets:
                continue
            try:
                marker = folder/'intervention.json'
                if _read(end).get('status') != 'recorded':
                    if marker.exists():
                        problems.append(dict(run=run.name, id=folder.name, error='incomplete intervention'))
                    continue
                if marker.exists():
                    token = folder.name, _read(marker)['mode']
                    if token not in cases:
                        raise ValueError('unrecognized mode')
                    outcomes[token].append(inspect_negative(folder, cases[token]))
                elif _read(folder/'measurements.json').get('negative_control'):
                    raise ValueError('missing intervention marker')
                else:
                    candidates.append(folder)
            except exceptions as exc:
                problems.append(dict(run=run.name, id=folder.name, error=str(exc)))
    required = {_identity(result) for group in outcomes.values() for result in group
                if result.get('rejection_observed')}
    ids_with_trials = {identity[0] for identity in required}
    for folder in candidates:
        if folder.name not in ids_with_trials:
            continue
        try:
            if _fingerprint(folder) in required:
                baselines.append(_trial(folder))
        except exceptions as exc:
            problems.append(dict(run=folder.parent.name, id=folder.name, error=str(exc)))
    return dict(summarize(cases, outcomes, baselines), inventory_issues=problems)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proof', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('negatives.json'))
    parser.add_argument('--id', action='append', default=[])
    args = parser.parse_args()
    print(json.dumps(inspect_batch(args.proof, args.manifest, args.id), indent=2, allow_nan=False))
