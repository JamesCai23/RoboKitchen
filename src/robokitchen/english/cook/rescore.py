"""Offline replay. Operator labels, desired poses, commands and caption text are never evidence."""
import gzip
import json
from pathlib import Path
import numpy as np
from .runtime import digest
from .material import heat


def evaluate(dest):
    meta = json.loads((dest/'measurements.json').read_text())
    trace = dest/'trace.jsonl.gz'
    if digest(trace)!=meta['trace_sha256'] or digest(dest/'plan.json')!=meta['plan_sha256']:
        raise ValueError('trace or plan changed')
    def replay():
        with gzip.open(trace,'rt') as f:
            for s in f:
                yield json.loads(s)
    key = meta['key']
    if key=='01C1' and meta.get('variant') in ('B','C'):
        from .wet.audit import judge
        result,neg = judge(meta,replay)
    elif key=='07C1' and meta.get('variant')=='B':
        from .pancake.crepe_b import score,negatives
        result,neg = score(replay()),negatives(replay())
    elif meta.get('variant')=='fry':
        from .pancake.fry import judge
        result,neg = judge(meta,replay)
    elif meta.get('variant')=='steam_stage':
        from .bath import judge
        result,neg = judge(meta,json.loads((dest/'plan.json').read_text()),replay)
    elif key=='07C4' and meta.get('variant')=='salad':
        from .couscous.audit import judge
        result,neg = judge(meta,replay)
    elif key=='05C5':
        from .pancake.mousse import score,negatives
        result,neg = score(replay()),negatives(replay())
    elif meta.get('variant')=='component' and meta.get('inputs'):
        from .hot_audit import judge
        result,neg = judge(replay(),json.loads((dest/'plan.json').read_text()),meta)
    elif json.loads((dest/'plan.json').read_text())['mode']=='oven':
        from .plans.oven import score
        result,neg = score(json.loads((dest/'plan.json').read_text()),meta,replay())
    else:
        from .courses import judge
        result,neg = judge(replay(),json.loads((dest/'plan.json').read_text()))
    result.update(counterfactual_success=neg,negative_type='offline trace edits and prefixes',
                  all_rejected=not any(neg.values()),key=key,limitations=meta['limitations'])
    result['success'] = bool(result['success'] and result['all_rejected'] and meta['complete'])
    return result


if __name__=='__main__':
    import sys
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2))
