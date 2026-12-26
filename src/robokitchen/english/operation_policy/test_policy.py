"""Algebraic scorer fixtures only. Never use any row here as physical evidence."""
import copy
import math
import unittest
from pathlib import Path
from .contracts import contract,S
from .scoring import score


def _within(limits):
    return {k:hi if lo is None else lo if hi is None else (lo+hi)/2
            for k,(lo,hi) in limits.items()}


def _fixture(key,hz=10):
    c=contract(key)
    m={x:.37 for x in c["required_metrics"]}
    m.update(_within(c["always"]))
    samples=[dict(m,**_within(c["initial"]))]
    for step in c["ordered"]:
        reps=1+round(step["hold_s"]*hz)
        if key=="09E" and step["stage"]=="dip":
            reps+=12
        samples.extend(dict(m,**_within(step["limits"])) for _ in range(reps))
    samples.extend(dict(m,**_within(c["final"])) for _ in range(1+round(hz*c["dwell_s"])))
    if key=="09E":
        for i,m in enumerate(samples):
            active=i>=1+round(.1*hz)+1
            t=i-(2+round(.1*hz))
            n=min(3,max(0,(t+1)//4))
            cup=20 if active and n<3 else 0
            if n<3 and t%4==3:
                cup=0
            # Three fill and pour pairs. No dynamics or measured event is claimed.
            completed=min(3,max(0,(t+1)//4))
            states=[20 if j<completed else 0 for j in range(3)]
            m.update(pot_ml=150-cup-sum(states),ladle_ml=cup,spill_ml=0,
                     a_ml=states[0],b_ml=states[1],c_ml=states[2],
                     ladle_pitch_deg=35)
    pieces={}
    destinations={}
    sources={}
    zone_names=[]
    for g in c["groups"]:
        for z in (g["zone"],g["start"]):
            if z!="-" and z not in zone_names:
                zone_names.append(z)
        qty=g["min"]
        if key=="04E":qty=4
        if key=="05E":qty=8
        if key=="06P" and ((g["zone"]=="bowl_a")== (g["kind"]=="floret")):qty=12
        for i in range(qty):
            name="cell"+str(len(pieces))
            shape=c["rules"].get("shape_mm",{}).get(g["kind"],[[5,6]]*3)
            dims=[sum(mm)/2000 for mm in shape]
            mass=10.
            if key=="03E":mass=40.
            if key=="04P":mass=80.
            if key=="09P" and g["kind"]=="rice_portion":
                mass={"box_a":80,"box_b":110,"box_c":140}[g["zone"]]
            pieces[name]=dict(kind=g["kind"],source=g["origins"][len(pieces)%len(g["origins"])],
                              mass_g=mass,dims_m=dims)
            destinations[name]=g["zone"]
            sources[name]=g["start"]
    scale={}
    for pid,p in pieces.items():
        key_name=c["rules"].get("compare_g",{}).get(destinations[pid])
        if key_name:
            scale[key_name]=scale.get(key_name,0.)+p["mass_g"]
    for m in samples:
        m.update(scale)
    zones={z:[.25,.25,.2] for z in zone_names}
    rows=[]
    for tick,m in enumerate(samples):
        alpha=min(tick/5,1.)
        xyz={z:[.26*(i%3),.26*(i//3),0.] for i,z in enumerate(zone_names)}
        force={}
        for i,a in enumerate(c["movers"]):
            if a not in xyz:xyz[a]=[0.,-.5,i*.1]
            xyz[a][2]+=.05*alpha
            force[a+"/tool"]=.02
        for i,pid in enumerate(pieces):
            src=sources[pid]
            dst=destinations[pid]
            start=xyz[src] if src!="-" else xyz[dst]
            end=xyz[dst]
            t=min(tick/5,1.)
            xyz[pid]=[x+(y-x)*t for x,y in zip(start,end)]
            xyz[pid][1]+=(i%20-10)*.003
            xyz[pid][2]+=.04*math.sin(math.pi*t)+.004*(i//20)
            force[pid+"/"+dst]=.011
            if "carrier" in c["rules"] and 1<=tick<=4:
                force[pid+"/"+c["rules"]["carrier"]]=.01
        rows.append(dict(time_s=tick/hz,q=[0.,.1],held=None,metrics=m,
                         drive_N=1. if 0<tick<5 else 0.,xyz_m=xyz,contacts_Ns=force))
    rows[0].update(pieces=pieces,zones=zones)
    return rows


class Checks(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(set(S),{f"{i:02d}{letter}" for i in range(1,11) for letter in "PME"})
        for key,c in S.items():
            self.assertGreaterEqual(len(set(c["movers"])),2)
            self.assertGreaterEqual(len(c["ordered"]),2)
            self.assertTrue(c["order"]["reject"] and c["visual"])
            c2=contract(key)
            c2["movers"].clear()
            self.assertTrue(c["movers"])

    def test_algebraic_paths(self):
        for key in S:
            with self.subTest(key=key):
                result=score(key,_fixture(key))
                self.assertTrue(score(key,_fixture(key,20))["goal_pass"])
                self.assertTrue(result["goal_pass"],result)
                self.assertFalse(result["eligible_for_release"])
                self.assertFalse(result["physical_verified"])

    def test_controls(self):
        for key,c in S.items():
            with self.subTest(key=key):
                rows=_fixture(key)
                self.assertFalse(score(key,rows[:len(rows)//2])["goal_pass"])
                idle=[dict(rows[0],time_s=r["time_s"]) for r in rows]
                self.assertFalse(score(key,idle)["goal_pass"])
                single=copy.deepcopy(rows)
                for r in single:
                    for obj in c["movers"][1:]:
                        r["xyz_m"][obj]=single[0]["xyz_m"][obj]
                self.assertIn("motion:missing_actor",score(key,single)["failed"])
                no_contacts=[dict(r,contacts_Ns={}) for r in rows]
                self.assertFalse(score(key,no_contacts)["goal_pass"])
                # Delete the whole first event while preserving final values.
                bad=copy.deepcopy(rows)
                name,(lo,hi)=next(iter(c["ordered"][0]["limits"].items()))
                for r in bad[1:]:
                    r["metrics"][name]=lo-1 if lo is not None else hi+1
                self.assertFalse(score(key,bad)["goal_pass"])
                # A single-frame relapse inside the last second is a near miss.
                altered=copy.deepcopy(rows)
                name,(lo,hi)=next(iter(c["final"].items()))
                altered[-3]["metrics"][name]=lo-.001 if lo is not None else hi+.001
                self.assertFalse(score(key,altered)["goal_pass"])
                if c["groups"]:
                    fewer=copy.deepcopy(rows)
                    del fewer[0]["pieces"][next(iter(fewer[0]["pieces"]))]
                    self.assertFalse(score(key,fewer)["goal_pass"])

    def test_pilot_guards(self):
        for key in ("06E","09E"):
            rows=_fixture(key)
            for r in rows:
                r["phase"]="SUCCESS"
                r["success"]=True
            self.assertTrue(score(key,rows)["goal_pass"])
            rows[3]["held"]="cell0"
            self.assertIn("carrier:hand",score(key,rows)["failed"])
            rows[3]["held"]=None
            rows[4]["drive_N"]=float("nan")
            self.assertIn("force:range",score(key,rows)["failed"])
            self.assertFalse(score(key,rows[:2]+rows[3:])["goal_pass"])
        soup=_fixture("09E")
        soup[-1]["metrics"]["a_ml"]+=12
        self.assertIn("flow:balance",score("09E",soup)["failed"])
        soup=_fixture("09E")
        for r in soup:r["metrics"]["ladle_pitch_deg"]=.5
        self.assertIn("flow:missing_tip",score("09E",soup)["failed"])
        blade=_fixture("06E")
        blade[-1]["contacts_Ns"].clear()
        self.assertTrue(score("06E",blade)["goal_pass"])
        blade[-2]["contacts_Ns"].clear()
        self.assertFalse(score("06E",blade)["goal_pass"])


    def test_spare_fruit_contact_alias(self):
        from .worker import normalize
        for pair in ("OtherApple/ProduceDrawer","apple_spare/drawer"):
            rows=[dict(aliases={"OtherApple":"apple_spare","ProduceDrawer":"drawer"},
                       xyz_m={"OtherApple":[0,0,0],"apple_spare":[0,0,0],
                              "ProduceDrawer":[0,0,.2],"drawer":[0,0,.2]},
                       zones={"drawer":[.2,.2,.2]},pieces={"OtherApple":{}},
                       contacts_Ns={pair:.08})]
            contacts=normalize(rows)[0]["contacts_Ns"]
            self.assertIn("OtherApple/drawer",contacts)
            self.assertIn("apple_spare/drawer",contacts)

    def test_schema_failure(self):
        for key in S:
            with self.subTest(key=key):
                rows=_fixture(key)
                rows[2]["q"]=[]
                self.assertIn("joints:schema",score(key,rows)["failed"])
                rows[2]["q"]=[.1]
                field=S[key]["required_metrics"][0]
                rows[2]["metrics"][field]=True
                self.assertIn("metrics:incomplete_or_nonfinite",score(key,rows)["failed"])

    def test_airborne_fixture_requires_support_elsewhere(self):
        rows=_fixture("06M")
        for i,r in enumerate(rows):
            if 0<i<5:
                del r["contacts_Ns"]["heavy/tool"]
                r["load"]=dict(body="heavy",peak_N=5.,cap_N=8.,work_J=.1)
        self.assertTrue(score("06M",rows)["goal_pass"])
        for r in rows:r["contacts_Ns"].pop("heavy/tool",None)
        self.assertIn("motion:missing_actor",score("06M",rows)["failed"])
