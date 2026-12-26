"""Recompute scores from untouched records, using documented aliases at the policy boundary."""
from pathlib import Path
import gzip,json
import math
from .common import review

def replay(key,rows):
    verdict=review(key,rows)
    from ..operation_policy.scoring import score
    judge=rows  # operation_policy.worker.normalize maps the original force/actor identities.
    verdict['external']=score(key,judge)
    failed={}
    def check(name,source):
        result=score(key,source)
        failed[name]=dict(rejected=not result['goal_pass'],failed=result['failed'])
    check('idle',judge[:11])
    check('short',judge[:len(rows)//2])
    check('contact_loss',[dict(r,contacts_Ns={},contact_m={}) for r in judge])
    # Perturb one terminal measured channel across the released window.
    # Do not infer a completed task from telemetry retained before release.
    from ..operation_policy.contracts import contract
    c=contract(key)
    dwell=1+round(c['dwell_s']*20)
    if c['final']:
        name,(lower,upper)=next(iter(c['final'].items()))
        miss=upper+max(.01,.01*abs(upper)) if upper is not None else lower-max(.01,.01*abs(lower))
        check('terminal_'+name,[*judge[:-dwell],*(dict(r,metrics={**r['metrics'],name:miss}) for r in judge[-dwell:])])
    pieces=judge[0].get('policy_pieces',judge[0].get('pieces'))
    if pieces and isinstance(pieces,dict):
        # Remove only terminal support, retaining the physical paths and all
        # other actors. Even an apparently correct allocation must be supported.
        n=max(pieces,key=lambda a:math.dist(judge[-1]['xyz_m'][a],judge[0]['xyz_m'][a]))
        ids={n}|{raw for raw,v in judge[0].get('aliases',{}).items() if v==n}
        def unsupported(row):
            return {**row,**{field:{k:v for k,v in row.get(field,{}).items() if ids.isdisjoint(k.split('/'))}
                             for field in ('contacts_Ns','contact_m')}}
        check('unsupported_piece',[*judge[:-dwell],*map(unsupported,judge[-dwell:])])
    verdict['external_negatives']=failed
    return verdict
