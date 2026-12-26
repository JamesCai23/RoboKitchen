"""Lossless normalization of explicitly declared worker aliases.

No synthesis of a missing force, position, event or private measurement.
"""
from math import dist
from .scoring import require, vector, number


from .offsets import anchored


def normalize(rows,task_id=None):
    if not rows or not isinstance(rows[0],dict):
        return rows
    first=rows[0]
    if not any(k in first for k in ("aliases","contact_aliases","policy_pieces","policy_zones","alias_offset_m")):
        return rows
    aliases=first.get("aliases",{})
    extra=first.get("contact_aliases",{})
    require(isinstance(aliases,dict) and isinstance(extra,dict),"aliases:schema")
    # Toe and Heel are articulating leaves on a single tortilla. Counting
    # either as an extra actor would duplicate both food and contact identities.
    leaf={a for a,n in aliases.items() if a in (n+"Toe",n+"Heel")
          and n.startswith("Tortilla") and a in first.get("flexures",{})}
    rigid=[v for a,v in aliases.items() if a not in leaf]
    require(len(set(rigid))==len(rigid),"aliases:duplicate_body")
    normal=[]
    offsets={}
    for row in rows:
        require(row.get("aliases",{})==aliases and row.get("contact_aliases",{})==extra,
                "aliases:changed")
        checked=anchored(task_id,row)
        r=dict(row)
        for name in ("pieces","zones"):
            if "policy_"+name in row:
                r[name]=row["policy_"+name]
            elif name not in r:
                r[name]=first.get("policy_"+name,first.get(name))
        ids=r["xyz_m"]
        zones=r["zones"]
        roles={actor:{name} for actor,name in aliases.items()}
        for actor,names in extra.items():
            require(isinstance(names,list),"aliases:contact_list")
            roles.setdefault(actor,set()).update(names)
        for actor,names in roles.items():
            for name in names:
                require(actor in ids and name in ids and vector(ids[name]) and vector(ids[actor]),
                        "aliases:missing_pose")
                offset=dist(ids[name],ids[actor])
                if (actor,name) in checked:
                    continue
                if actor in leaf:
                    require(actor in row.get("flexures",{}) and offset<.0855,"aliases:flexure")
                elif name in zones:
                    baseline=offsets.setdefault((actor,name),offset)
                    require(abs(offset-baseline)<=.002,"aliases:moving_frame")
                else:
                    require(offset<=.001,"aliases:actor_offset")
        # A complete spare fruit can be both a scored material ID and a
        # moving actor. Keep a single measured contact accessible under both.
        for actor,name in aliases.items():
            if actor in r["pieces"]:
                roles.setdefault(actor,set()).update((actor,name))
                roles.setdefault(name,set()).update((actor,name))
        mapped={}
        for pair,impulse in row["contacts_Ns"].items():
            require(pair.count("/")==1 and number(impulse) and impulse>=0,"aliases:contact")
            a,b=pair.split("/")
            for left in roles.get(a,{a}):
                for right in roles.get(b,{b}):
                    if left!=right:
                        key="/".join(sorted((left,right)))
                        mapped[key]=mapped.get(key,0.)+impulse
        r["contacts_Ns"]=mapped
        if "held_all" in row:
            actors=row["held_all"]
            f=row.get("load") or {}
            items=f.get("items",[f] if f else [])
            require(sorted(actors)==sorted(i["body"] for i in items),"aliases:load")
            holders=actors+[aliases.get(a,a) for a in actors]
            require(row["held"] in holders if actors else row["held"] is None,"aliases:holder")
            for item in items:
                require(number(item["peak_N"]) and 0<=item["peak_N"]<=item["cap_N"]+1e-6
                        and number(item["work_J"]),"aliases:force")
        normal.append(r)
    return normal
