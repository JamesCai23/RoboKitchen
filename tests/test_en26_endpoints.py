import pytest

from robokitchen.en26.registry import TASKS, ROOT, IDS, read, resolve
from robokitchen.en26.endpoints import boundary_tests, guarded_judge

pytestmark = pytest.mark.skipif(not (TASKS / "06M" / "criteria.json").is_file(),reason="requires installed task contracts")


@pytest.fixture(scope="module")
def registry():
    return resolve()


@pytest.mark.parametrize("task",IDS)
def test_endpoint_guards(registry, task):
    r=registry[task]
    c=read(ROOT/r["paths"]["contract"])
    assert boundary_tests(c)>0

    def at_boundary(cp):
        return {k:lo if lo is not None else hi for k,(lo,hi) in cp["limits"].items()}

    def all_true(record,rows):
        return dict(success=True,witnesses=dict.fromkeys(record["progress_milestones"],True))

    guard=guarded_judge(c,lambda row:row["fields"],all_true)
    first,end=c["checkpoints"][0],c["checkpoints"][-1]
    n=int(20*r["release_s"])
    rows=[dict(tick=0,fields=at_boundary(first))]
    rows.extend(dict(tick=i+1,fields=at_boundary(end)) for i in range(n))
    assert guard(r,rows)["success"]
    assert not guard(r,rows[:-1])["success"]
    key,(lo,hi)=next(iter(end["limits"].items()))
    rows[-1]["fields"][key]=lo-1 if lo is not None else hi+1
    assert not guard(r,rows)["success"]
    assert not guard(r,rows)["witnesses"][end["id"]]
    key,(lo,hi)=next(iter(first["limits"].items()))
    rows[0]["fields"][key]=lo-1 if lo is not None else hi+1
    assert guard(r,rows) is None
