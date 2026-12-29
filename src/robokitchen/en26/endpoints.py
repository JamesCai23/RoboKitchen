"""Numeric reset and terminal guards for the private judge. Never award success from counts alone."""
from math import ceil
if __package__:
    from .registry import check
    from .physical import missed
else:
    from registry import check
    from physical import missed


def endpoints(contract, start, tail):
    initial, last = (contract["checkpoints"][idx] for idx in (0,-1))
    check(initial["id"]=="reset" and last["id"] in {"released","served"}, "unknown endpoint")
    required = ceil(contract["timing"]["release_s"]*contract["timing"]["control_hz"])
    reset_errors = missed(start,initial["limits"])
    errors = set()
    for row in tail[-required:]:
        errors.update(missed(row,last["limits"]))
    return dict(reset_errors=reset_errors, final_errors=sorted(errors), short_tail=len(tail)<required,
                release_ticks=required)


def guarded_judge(contract, readout, judge):
    """Readout must be a trusted simulator projection. Structural failures give no score."""
    def evaluate(record, rows):
        check(contract["id"]==record["task_id"], "wrong task")
        check(all(row["tick"]==i for i,row in enumerate(rows)), "non-contiguous control samples")
        check(len(rows)>0, "no reset")
        n=ceil(contract["timing"]["release_s"]*contract["timing"]["control_hz"])
        fields=[readout(row) for row in rows[max(1,len(rows)-n):]]
        flags=endpoints(contract,readout(rows[0]),fields)
        if flags["reset_errors"]:
            return None
        result=judge(record,rows)
        if result is None:
            return None
        key=contract["checkpoints"][-1]["id"]
        check(type(result["success"]) is bool and type(result["witnesses"][key]) is bool, "invalid verdict")
        valid=not flags["short_tail"] and not flags["final_errors"]
        return dict(success=valid and result["success"],
                    witnesses={**result["witnesses"],key:valid and result["witnesses"][key]})
    return evaluate


def boundary_tests(contract):
    """Exercise each scalar on a synthetic bound and just outside. These are interface tests."""
    cases=0
    for cp in (contract["checkpoints"][0], contract["checkpoints"][-1]):
        limits=cp["limits"]
        values={k:lo if lo is not None else hi for k,(lo,hi) in limits.items()}
        check(bool(limits) and not missed(values,limits), "invalid contract bounds")
        for k,(lo,hi) in limits.items():
            for bound,delta in [(lo,-1),(hi,1)]:
                if bound is not None:
                    check(missed(dict(values,**{k:bound+delta}),limits)==[k], "missed boundary")
                    cases+=1
    return cases
