"""Inspect operation definitions and replay submitted traces locally."""
import argparse
import gzip
import json
from pathlib import Path
from .contracts import S,contract
from .scoring import score


def nonfinite(value):
    raise ValueError("invalid JSON number "+value)


def unique(values):
    result={}
    for key,value in values:
        if key in result:
            raise ValueError("duplicate key "+key)
        result[key]=value
    return result


def replay(key,path):
    read=gzip.open if path.suffix==".gz" else open
    try:
        with read(path,"rt",encoding="utf-8") as stream:
            rows=[json.loads(line,object_pairs_hook=unique,parse_constant=nonfinite) for line in stream]
    except (OSError,ValueError,EOFError) as exc:
        return dict(id=key,failed=["read:"+str(exc)],goal_pass=False,
                    eligible_for_release=False,physical_verified=False)
    return score(key,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("export","replay"))
    p.add_argument("--keys",nargs="+",choices=sorted(S),default=sorted(S))
    p.add_argument("--traces",type=Path,help="Parent directory of <id>/trace.jsonl[.gz]")
    p.add_argument("--out",type=Path,help="Existing parent. New ID directories only")
    args=p.parse_args()
    if args.mode=="replay" and not args.traces:
        p.error("--traces is required with replay")
    if args.out and not args.out.is_dir():
        p.error("--out must be an existing directory")
    failed=False
    for key in args.keys:
        if args.mode=="export":
            data=contract(key)
        else:
            path=args.traces/key/"trace.jsonl.gz"
            data=replay(key,path if path.exists() else path.with_suffix(""))
            failed|=not data["goal_pass"]
        if args.out:
            target=args.out/key
            target.mkdir()
            name="contract.json" if args.mode=="export" else "observation_checks.json"
            with (target/name).open("x",encoding="utf-8") as stream:
                json.dump(data,stream,indent=2,ensure_ascii=False,allow_nan=False)
                stream.write("\n")
        else:
            print(json.dumps(data,ensure_ascii=False,allow_nan=False))
    return int(failed)


if __name__=="__main__":
    raise SystemExit(main())
