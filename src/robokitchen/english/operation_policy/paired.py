"""Compare one recorded control trial with one executed physical intervention.

Run as a module with --positive RUN/ID --negative RUN/ID or --root PROOF.
Discovery uses run order and never selects on scores. No action or evaluator
from the trajectory generator is imported. An accepted pair here demonstrates
a targeted rejection under bounded assistance. Visual and sensor sign-off are
external gates and remain false in every result.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import re

from .__main__ import unique, nonfinite
from .batch import inspect_rows, read_rows
from .contracts import S
from .negative_witness import FAILURES, witness
from .observers import rotation_travel
from .scoring import require

CASES=json.loads(Path(__file__).with_name("negative_orders.json").read_bytes(),
                 object_pairs_hook=unique,parse_constant=nonfinite)
if set(CASES)!=set(S) or any(case.get("key")!=key or case.get("mode")!="physical-action"
        or case.get("revision")!="n1" or not case.get("failure") or not case.get("trigger")
        for key,case in CASES.items()):
    raise RuntimeError("Invalid physical intervention catalog.")

DIGEST=re.compile("[a-f0-9]{64}")
ERRORS=(OSError,EOFError,ValueError,TypeError,AttributeError,KeyError,ArithmeticError,
        IndexError,StopIteration)
# Modules used exclusively for independent observation replay can change
# between captures. Both trial digests are still retained for provenance.
OFFLINE={"ops/replay.py","ops/measure_replay.py"}
NEGATIVE_ONLY={"ops/appliance/neg.py","ops/fresh/neg.py","ops/appliance/__init__.py",
               "ops/fresh/__init__.py"}
COMMON=("clock","contact_stream","joint_stream","body_frames","zone_frames","arm_clearance","release",
        "held_consistent","continuity","bounded_assist")


def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique,parse_constant=nonfinite)


def digest(path):
    h=sha256()
    with path.open("rb") as fp:
        for block in iter(lambda:fp.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def source_name(name):
    """Portable identity for paths under the operation or observer package."""
    require(isinstance(name,str) and name and ".." not in Path(name).parts,"sources:name")
    parts=Path(name).parts
    for segment in ("ops","modal","operation_policy","scene_detail"):
        if segment in parts:return "/".join(parts[parts.index(segment):])
    return name


def normalized(values):
    data={}
    for path,value in values.items():
        logical=source_name(path)
        require(logical not in data and isinstance(value,str) and DIGEST.fullmatch(value),
                "sources:malformed_or_duplicate")
        data[logical]=value
    return data


def compare_sources(positive,negative):
    """Require identical executed sources except explicit action-only patches."""
    p,n=positive["deps"],negative["deps"]
    changes=[]
    ignored=[]
    patched=[]
    for name in sorted(set(p)|set(n)):
        if p.get(name)==n.get(name):continue
        if name.startswith("operation_policy/") or name in OFFLINE:
            ignored.append(name)
        elif (name in NEGATIVE_ONLY and name not in p and name in n and
              positive["launch"].get(name)==negative["launch"].get(name)==n[name]):
            patched.append(name)
        else:changes.append(name)
    return dict(changed=changes,offline_differences=ignored,intervention_only=patched)


def verify_order(key,task):
    order=S[key]["order"]
    require(task["id"]==key and task["kitchen"]==key[:2] and task["category"]=="kitchen_operation"
            and all(task[n]==order[name] for n,name in (
                  ("title","title"),("initial","initial"),("instruction","goal"),("procedure","sequence")))
            and task["equipment"]==order["equipment"].split(", "),"pair:order_mismatch")


def read_bundle(folder,negative):
    folder=Path(folder)
    key=folder.name
    require(key in CASES,"pair:unknown_task")
    run=folder.parent
    origin=load(run/"origin.json")
    end=load(run/"end.json")
    require(end["status"]=="recorded" and type(end["returncode"]) is int and end["returncode"]==0,
            "pair:incomplete")
    require(origin["task"]==key and (run.name==origin["tag"] or
            run.name.startswith(origin["tag"]+"-")),"pair:launch_identity")
    task=load(folder/"input.json")
    verify_order(key,task["task"])
    require(bool(task["reset"]),"pair:empty_reset")
    spec=load(folder/"evidence.json")
    require(spec["key"]==key and spec["mode"]=="force_assisted_isaac" and spec["autonomous"] is False
            and spec["backend"]=="Isaac Sim / PhysX" and spec["sample_hz"]==20
            and spec["trace"]=="trace.jsonl.gz","pair:backend_or_task")
    record=folder/"intervention.json"
    if negative:
        require(record.is_file() and load(record)==spec.get("negative_intervention")==CASES[key],
                "pair:wrong_intervention")
    else:
        require(not record.exists() and spec.get("negative_intervention") is None and
                "-negative-" not in run.name,"pair:baseline_marked_negative")
    hashes={}
    for name,filename in (("trace","trace.jsonl.gz"),("geometry","geometry.json"),
                          ("dependencies","dependencies.json")):
        hashes[name]=digest(folder/filename)
        require(hashes[name]==spec[name+"_sha256"],"pair:bad_digest/"+name)
    hashes["input"]=digest(folder/"input.json")
    deps=normalized(load(folder/"dependencies.json"))
    launch=normalized(origin["files"])
    require("ops/run.py" in deps and "ops/negative.py" in deps,"pair:missing_action_sources")
    stale=[name for name,v in deps.items() if
           ((name.startswith("ops/") and name not in OFFLINE) or
            (name.startswith(("modal/","scene_detail/")) and name in launch))
           and launch.get(name)!=v]
    return dict(key=key,folder=folder,run=run.name,negative=negative,hashes=hashes,
                period=(spec["sample_hz"],spec["integration_hz"]),input=task,
                geometry=load(folder/"geometry.json"),deps=deps,launch=launch,stale=sorted(stale))


def check_initial(a,b):
    fields=("pieces","zones","policy_pieces","policy_zones","mass_g","fresh_kg",
            "aliases","alias_offset_m","contact_aliases","waste")
    require(all(a.get(n)==b.get(n) for n in fields),"pair:changed_inventory")
    names=set(a["rot"])
    require(names and names==set(b["rot"]) and set(a["xyz_m"])==set(b["xyz_m"]),
            "pair:changed_actors")
    delta=max(dist(p,b["xyz_m"][name]) for name,p in a["xyz_m"].items())
    rotation=max(rotation_travel(a["rot"][name],b["rot"][name]) for name in names)
    require(delta<=.001 and rotation<=.5,"pair:initial_pose")
    return dict(max_start_distance_mm=1000.*delta,max_start_rotation_deg=rotation)


def findings(bundle):
    """Read one full trace at a time. Retain only the reset and compact verdict."""
    key=bundle["key"]
    trace=bundle["folder"]/"trace.jsonl.gz"
    rows=read_rows(trace)
    analysis=inspect_rows(trace,rows,controls=not bundle["negative"])
    require(analysis["trace_sha256"]==bundle["hashes"]["trace"],"pair:trace_changed")
    native=analysis["native"]
    require("error" not in native and not native["missing"] and not native["missing_fields"],
            "pair:invalid_native_stream")
    raw=native["stages"]
    common={n:raw.get("stream_"+n,raw[n])["status"] for n in COMMON}
    signal=witness(key,rows,native)
    summary=dict(run=bundle["run"],hashes=bundle["hashes"],source_drift=bundle["stale"],
        frames=len(rows),duration_s=rows[-1]["time_s"],stream=common,geometry=analysis["geometry"],
        generic_goal=analysis["score"]["goal_pass"],generic_failures=analysis["score"]["failed"],
        joint_observations_pass=analysis["joint_observations_pass"],native_failures=native["failed"],
        target=FAILURES[key][0],target_status=raw[FAILURES[key][0]]["status"],
        symptom=signal,calibration_gaps=native["calibration_gaps"])
    if not bundle["negative"]:
        summary["memory_controls_pass"]=analysis["controls_pass"]
        summary["memory_controls_count"]=len(analysis.get("observation_mutations",{}))+len(
            analysis.get("native_mutations",{}))
    return summary,rows[0]


def verdict(key,a,b):
    """List independent blockers. A detector hit on an invalid baseline is insufficient."""
    issues=[]
    if not (a["joint_observations_pass"] and a["generic_goal"] and
            a["target_status"]=="pass" and not a["symptom"]["observed"]):
        issues.append("positive baseline not clean")
    if not a["memory_controls_pass"]:issues.append("baseline controls incomplete")
    if b["generic_goal"] or b["joint_observations_pass"]:issues.append("negative escaped replay")
    if b["target_status"]!="fail" or FAILURES[key][0] not in b["native_failures"]:
        issues.append("expected native claim did not fail")
    if a["native_failures"]:issues.append("positive native failures")
    if not b["symptom"]["observed"]:issues.append("specified physical symptom absent")
    stray=sorted(set(b["native_failures"])-set(FAILURES[key]))
    if stray:issues.append("unrelated native failures: "+", ".join(stray))
    for side,data in (("positive",a),("negative",b)):
        invalid=[n for n in COMMON if data["stream"].get(n)!="pass"]
        if invalid:issues.append(side+" invalid stream: "+", ".join(invalid))
        if data["source_drift"]:issues.append(side+" source changed during run")
        geometry=data["geometry"]
        if geometry["status"]!="pass" or geometry.get("protocol")!="substep-peak-2":
            issues.append(side+" unverified substep geometry")
    return issues


def pending(key):
    return dict(id=key,intervention=CASES[key],target=FAILURES[key][0],issues=[],
                paired_rejection=False,approved=False,eligible_for_release=False,
                physical_verified=False,visual_checked=False,modal_checked=False)


def compare(positive,negative):
    """Validate an explicit trial pair. Missing or corrupt evidence fails closed."""
    key=Path(positive).name
    if key not in CASES:
        return dict(id=key,issues=["unknown positive task"],paired_rejection=False,approved=False,
                    eligible_for_release=False,physical_verified=False)
    result=pending(key)
    issues=result["issues"]
    try:
        require(Path(negative).name==key and Path(positive).resolve()!=Path(negative).resolve(),
                "pair:distinct_matching_tasks_required")
        p,n=read_bundle(positive,False),read_bundle(negative,True)
        require(p["hashes"]["trace"]!=n["hashes"]["trace"],"pair:same_trace")
        require(p["period"]==n["period"] and p["input"]==n["input"],"pair:reset_parameters")
        require(p["geometry"]==n["geometry"],"pair:changed_geometry")
        sources=compare_sources(p,n)
        result["sources"]=sources
        if sources["changed"]:issues.append("executed sources differ")
        a,first=findings(p)
        result["positive"]=a
        b,second=findings(n)
        result["negative"]=b
        result["reset"]=check_initial(first,second)
        issues.extend(verdict(key,a,b))
        result["paired_rejection"]=not issues
    except ERRORS as exc:
        issues.append("pair validation: "+str(exc))
    return result


def latest(root,key):
    """Only use recorded attempts. Never fall back from a failed current pair."""
    found=[[],[]]
    for candidate in Path(root).glob("*/"+key):
        end=candidate.parent/"end.json"
        if not end.is_file():continue
        try:
            process=load(end)
            if process["status"]!="recorded" or process.get("returncode")!=0:continue
        except ERRORS:
            continue
        tag=candidate.parent.name
        negative=(candidate/"intervention.json").is_file() or "-negative-" in tag
        stamp=tag.rsplit("-",1)[-1]
        found[int(negative)].append((int(stamp) if stamp.isdigit() else end.stat().st_mtime_ns,
                                     tag,candidate))
    pair=[max(items)[2] if items else None for items in found]
    if all(pair):return compare(*pair)
    result=pending(key)
    result["issues"].extend("awaiting "+side+" execution" for side,path in
                             zip(("positive","negative"),pair) if path is None)
    result["available"]=[path.parent.name if path else None for path in pair]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--root",type=Path,help="Proof directory holding one directory per run")
    modes.add_argument("--positive",type=Path,help="Explicit positive RUN/ID directory")
    parser.add_argument("--negative",type=Path,help="Explicit intervention RUN/ID directory")
    parser.add_argument("--keys",nargs="+",choices=sorted(CASES),default=sorted(CASES))
    args=parser.parse_args()
    if (args.positive is not None)!=(args.negative is not None):
        parser.error("--positive and --negative must be specified together")
    if args.root and not args.root.is_dir():parser.error("missing proof directory")
    reports=([compare(args.positive,args.negative)] if args.positive else
             (latest(args.root,key) for key in args.keys))
    failed=False
    for result in reports:
        print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        failed|=not result["paired_rejection"]
    return int(failed)


if __name__=="__main__":
    raise SystemExit(main())
