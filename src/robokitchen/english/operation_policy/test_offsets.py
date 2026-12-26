"""Numeric consistency tests only. No generated samples are simulator evidence."""
from copy import deepcopy
import unittest
from .offsets import POINTS
from .scoring import score
from .test_policy import _fixture


def numeric_trace(key):
    rows=_fixture(key,20)
    for row in rows:
        row["aliases"]={}
        row["alias_offset_m"]={}
        row["rot"]={}
        for n,item in POINTS[key].items():
            role=item["role"]
            row["aliases"][n]=role
            row["alias_offset_m"][n]=list(item["anchor_m"])
            row["rot"][n]=[[0,0,1],[1,0,0],[0,1,0]]
            x,y,z=item["anchor_m"]
            pos=row["xyz_m"].setdefault(role,[.2,.3,.4])
            row["xyz_m"][n]=[pos[0]-z,pos[1]-x,pos[2]-y]
    return rows


class LocalFrames(unittest.TestCase):
    def test_consistency(self):
        self.assertEqual(len(POINTS),8)
        for key in POINTS:
            with self.subTest(task=key):
                rows=numeric_trace(key)
                report=score(key,rows)
                self.assertTrue(report["goal_pass"],report)
                self.assertFalse(report["physical_verified"])
                self.assertFalse(report["eligible_for_release"])

    def test_mismatch(self):
        for key,items in POINTS.items():
            baseline=numeric_trace(key)
            for actor in items:
                with self.subTest(task=key,body=actor):
                    def bad(**updates):
                        rows=baseline[:]
                        rows[2]=dict(rows[2],**updates)
                        self.assertFalse(score(key,rows)["goal_pass"])
                    x=deepcopy(baseline[2]["xyz_m"])
                    x[actor][1]+=.002
                    bad(xyz_m=x)
                    v=deepcopy(baseline[2]["alias_offset_m"])
                    v[actor][0]-=.002
                    bad(xyz_m=x,alias_offset_m=v)
                    b=deepcopy(baseline[2]["rot"])
                    b[actor][1][0]=-1
                    bad(rot=b)
                    b[actor][1][0]=float("nan")
                    bad(rot=b)
                    bad(alias_offset_m={})
                    a=deepcopy(baseline[2]["aliases"])
                    a[actor]="other"
                    bad(aliases=a)
    def test_no_offsets_elsewhere(self):
        rows=_fixture("06E")
        rows[0]["alias_offset_m"]={"turner":[0.,0.,.05]}
        self.assertIn("anchors:inventory",score("06E",rows)["failed"])
