"""Independent replay of the reviewed body-local measurement points."""
import json
from math import dist
from pathlib import Path
from .scoring import require,vector

POINTS=json.loads(Path(__file__).with_name("anchors.json").read_text(encoding="utf-8"))


def rotation_ok(R):
    if not isinstance(R,(list,tuple)) or len(R)!=3 or not all(vector(v) for v in R):
        return False
    # Orthonormal rows and positive determinant. Reflections cannot encode
    # a rigid transform in the world frame.
    for i in range(3):
        for j in range(i+1):
            if abs(sum(x*y for x,y in zip(R[i],R[j]))-int(i==j))>2e-5:
                return False
    (a,b,c),(d,e,f),(g,h,i)=R
    return abs(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-g*e)-1.)<=3e-5


def anchored(key,row):
    expected=POINTS.get(key,{})
    observed=row.get("alias_offset_m",{})
    require(isinstance(observed,dict) and set(observed)==set(expected),"anchors:inventory")
    good=set()
    for actor,entry in expected.items():
        name=entry["role"]
        v=entry["anchor_m"]
        require(row.get("aliases",{}).get(actor)==name and vector(observed[actor])
                and dist(observed[actor],v)<=1e-8,"anchors:definition/"+actor)
        raw=row["xyz_m"].get(actor)
        measured=row["xyz_m"].get(name)
        require(vector(raw) and vector(measured),"anchors:pose/"+actor)
        R=row.get("rot",{}).get(actor)
        require(rotation_ok(R),"anchors:rotation/"+actor)
        expected_point=[p+sum(x*y for x,y in zip(axis,v)) for p,axis in zip(raw,R)]
        require(dist(expected_point,measured)<=.001,"anchors:world_position/"+actor)
        good.add((actor,name))
    return good
