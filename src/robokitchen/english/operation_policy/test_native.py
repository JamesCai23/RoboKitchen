"""Unit tests only. None of these data represent an executed physical trial."""
import unittest
from math import pi

from .contracts import S
from .native import NATIVE_KEYS, PILOTS, audit
from .native_controls import PAIRS, drift, remove
from .native_rinse import spinner_rpm, lots_for
from .cut_checks import CUT_TASKS, cuts
from .native_fresh import groups, seal
from .observers import local, point, supported
from .test_policy import _fixture
from .scoring import score


ROT=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
EYE=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]


class NativeTests(unittest.TestCase):
    def test_routes_and_controls_cover_the_catalog(self):
        expected={f"{i:02d}{letter}" for i in range(1,11) for letter in "PME"}
        self.assertEqual(expected,set(S))
        self.assertEqual(tuple(sorted(expected)),NATIVE_KEYS)
        self.assertEqual(set(PAIRS)|set(PILOTS),expected)
        for task,items in PAIRS.items():
            self.assertTrue(items and (len(items)>=2 or task in CUT_TASKS))

    def test_generic_fixtures_cannot_certify_a_native_run(self):
        for key in NATIVE_KEYS:
            with self.subTest(key=key):
                rows=_fixture(key)
                self.assertTrue(score(key,rows)["goal_pass"])
                result=audit(key,rows)
                self.assertFalse(result["observed_checks_pass"])
                self.assertFalse(result["physical_verified"] or result["eligible_for_release"])

    def test_body_local_offsets(self):
        record={"xyz_m":{"box":[.2,.3,.4],"food":[.18,.34,.41]},"rot":{"box":ROT}}
        offset=local(record,"food","box")
        for actual,expected in zip(offset,(.04,.02,.01)):self.assertAlmostEqual(actual,expected)
        for actual,expected in zip(point(record,"box",offset),record["xyz_m"]["food"]):
            self.assertAlmostEqual(actual,expected)

    def test_lid_needs_actual_support_orientation_and_clearance(self):
        base={"xyz_m":{"box":[0.,0.,0.],"lid":[0.,0.,.083]},
              "rot":{"box":ROT,"lid":ROT},"contacts_Ns":{"box/lid":.001}}
        def ok(row):
            return seal([row]*21,"lid","box",.083,20,("food",))["status"]=="pass"
        self.assertTrue(ok(base))
        self.assertFalse(ok(dict(base,rot={"box":ROT,"lid":EYE})))
        self.assertFalse(ok(dict(base,contacts_Ns={})))
        self.assertFalse(ok(dict(base,contacts_Ns={"box/lid":.001,"food/lid":.01})))

    def test_sustained_contact_requirement(self):
        sample={"contacts_Ns":{"food/box":.01,"other/box":.1}}
        dropped=remove([sample]*4,"food","box")
        self.assertTrue(supported(dropped[:3]+[sample],"food","box"))
        self.assertFalse(supported(dropped+[sample],"food","box"))
        self.assertIn("food/box",sample["contacts_Ns"])
        self.assertIn("other/box",dropped[0]["contacts_Ns"])

    def test_perturbations_leave_input_unchanged(self):
        row={"metrics":{"nested":{"energy":2.},"other":-1.},"phase":"done"}
        out=drift(row,["metrics","nested","energy"])
        self.assertEqual(row["metrics"]["nested"]["energy"],2.)
        self.assertEqual(out["metrics"]["nested"]["energy"],3.)
        self.assertEqual(out["phase"],row["phase"])

    def test_spin_uses_physical_rotation(self):
        self.assertAlmostEqual(spinner_rpm(ROT,EYE),300.)
        self.assertAlmostEqual(spinner_rpm(EYE,ROT),-300.)
        self.assertAlmostEqual(spinner_rpm(ROT,ROT),0.)

    def test_source_ledger(self):
        for key,count in (("01P",2),("07P",10),("08P",14),("10P",4)):
            names=set().union(*(v[2] for v in cuts(key,False).values()))
            lots=lots_for(key,names)
            self.assertEqual(len(lots),count)
            self.assertEqual(sum(len(x) for x in lots.values()),len(names))
        self.assertEqual(len(cuts("05E",True)),18)
        self.assertEqual(len({j[0] for j in cuts("05E",True).values()}),1)

    def test_quantity_integrity(self):
        assigned={"Slice%d_%02d"%(lot,j):int(j>3) for lot in range(2) for j in range(8)}
        self.assertEqual(groups("04E",assigned)["status"],"pass")
        assigned["Slice1_00"]=1
        self.assertEqual(groups("04E",assigned)["status"],"fail")
        del assigned["Slice1_00"]
        self.assertEqual(groups("04E",assigned)["status"],"fail")
