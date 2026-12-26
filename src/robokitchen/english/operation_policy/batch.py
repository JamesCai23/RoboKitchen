"""Index local trace checks without changing or selecting preferred runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from .__main__ import unique, nonfinite
from .contracts import S
from .native import audit
from .native_controls import native_tests
from .geometry import inspect_geometry
from .scoring import score


def tests(key,rows):
    # Single-copy trace perturbations, evaluated only against a passing baseline.
    outcomes={}
    def bad(name,mutation):
        value=score(key,mutation)
        outcomes[name]=dict(rejected=not value["goal_pass"],failed=value["failed"])
    bad("idle",[dict(rows[0],time_s=r["time_s"],sim_s=r["sim_s"]) for r in rows])
    bad("truncated",rows[:len(rows)//2])
    bad("no_contact",[dict(r,contacts_Ns={}) for r in rows])
    names=S[key]["movers"][1:]
    single=[]
    for r in rows:
        frozen=set(names)|{actor for actor,alias in r.get("aliases",{}).items() if alias in names}
        xyz=dict(r["xyz_m"])
        for name in frozen:
            xyz[name]=rows[0]["xyz_m"][name]
        single.append(dict(r,xyz_m=xyz))
    bad("single_mover",single)
    k,(lo,hi)=next(iter(S[key]["final"].items()))
    altered=list(rows)
    x=dict(rows[-2]["metrics"])
    x[k]=lo-.001 if lo is not None else hi+.001
    altered[-2]=dict(rows[-2],metrics=x)
    bad("relapse",altered)
    return outcomes


def read_rows(path):
    path=Path(path)
    reader=gzip.open if path.suffix==".gz" else open
    with reader(path,"rt",encoding="utf-8") as stream:
        return [json.loads(line,object_pairs_hook=unique,parse_constant=nonfinite) for line in stream]


def inspect_rows(path,rows,controls=False):
    """Inspect a local trace. Keep observation, geometry and release gates separate."""
    path=Path(path)
    key=path.parent.name
    result=dict(run=path.parent.parent.name,id=key,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                eligible_for_release=False,physical_verified=False,joint_observations_pass=False,
                controls_pass=False,controls_requested=bool(controls))
    result["score"]=score(key,rows)
    result["native"]=audit(key,rows)
    native=result["native"]
    result["joint_observations_pass"]=bool(result["score"]["goal_pass"]
        and native.get("observed_checks_pass") and not native["missing_fields"])
    try:
        result["geometry"]=inspect_geometry(path,key,rows,result["trace_sha256"])
    except (ValueError,OSError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError) as exc:
        result["geometry"]=dict(status="fail",error=str(exc))
    if controls and result["score"]["goal_pass"]:
        result["observation_mutations"]=tests(key,rows)
        if native.get("observed_checks_pass"):
            try:
                cases,independent=native_tests(key,rows,native)
                result["native_mutations"]=cases
                result["label_independent"]=independent
                generic=result["observation_mutations"]
                result["controls_pass"]=bool(result["joint_observations_pass"] and
                     independent and len(generic)>=5 and all(c["rejected"] for c in generic.values())
                     and len(cases)>=2 and all(c["outcome"]=="rejected" for c in cases.values()))
            except (ValueError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError,StopIteration) as exc:
                result["controls_error"]=str(exc)
    return result


def inspect(path,controls=False):
    path=Path(path)
    try:
        return inspect_rows(path,read_rows(path),controls)
    except (ValueError,OSError,EOFError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError) as exc:
        return dict(run=path.parent.parent.name,id=path.parent.name,error=str(exc),
                    eligible_for_release=False,physical_verified=False,
                    joint_observations_pass=False,controls_pass=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Directory of RUN/ID/trace.jsonl.gz")
    p.add_argument("--keys",nargs="+",choices=sorted(S),default=sorted(S))
    p.add_argument("--controls",action="store_true")
    args=p.parse_args()
    files=sorted(f for f in args.root.glob("*/*/trace.jsonl*")
                 if f.parent.name in args.keys and f.name in ("trace.jsonl.gz","trace.jsonl"))
    if not files:p.error("no matching operation traces")
    for path in files:
        print(json.dumps(inspect(path,args.controls),allow_nan=False))


if __name__=="__main__":
    main()
