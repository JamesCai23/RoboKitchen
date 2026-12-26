"""Report individual observed conditions separately from ordered success."""
from .review import _met


class Coverage:
    def __init__(self, card):
        self.stages = card['stages']
        self.required = [{k for k, _, _ in stage['all_of']} for stage in self.stages]
        self.seen = set()
        self.started = [None]*len(self.stages)
        self.longest = [0.]*len(self.stages)
        self.windows = [None]*len(self.stages)
        self.last = 0.

    def observe(self, stream):
        for row in stream:
            t, s = row['time_s'], row['signals']
            self.seen.update(s)
            self.last = t
            for i, stage in enumerate(self.stages):
                if not self.required[i].issubset(s) or not all(_met(test,s) for test in stage['all_of']):
                    self.started[i] = None
                    continue
                if self.started[i] is None:
                    self.started[i] = t
                duration = t-self.started[i]
                if duration > self.longest[i]:
                    self.longest[i] = duration
                    self.windows[i] = [self.started[i], t]
            yield row

    def report(self, result, meta):
        stages = []
        ordered = {w['stage'] for w in result['witnesses']}
        for i, stage in enumerate(self.stages):
            missing = sorted(self.required[i]-self.seen)
            measured = self.longest[i]
            if stage['through_end']:
                measured = self.last-self.started[i] if self.started[i] is not None else 0.
            status = ('missing' if missing else 'ordered' if i+1 in ordered else
                      'observed_only' if measured+1e-6 >= stage['dwell_s'] else 'unmet')
            d = dict(stage=i+1, effect=stage['effect'], status=status, missing=missing,
                     required_s=stage['dwell_s'], observed_s=round(measured,5))
            if self.windows[i] and not stage['through_end']:
                d['longest_window_s'] = self.windows[i]
            stages.append(d)
        result['stage_evidence'] = stages
        result['missing'] = [d for d in stages if d['status']=='missing']
        result['raw']['absent_channels'] = sorted(set.union(*self.required)-self.seen)
        result['raw']['variant'] = meta.get('variant')
