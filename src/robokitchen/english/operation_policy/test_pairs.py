"""Unit regressions for physical-pair bookkeeping and substep validation."""
import copy
import unittest
from math import sqrt

from .contact_witness import check_peak, gap, planes, slab_hit, verify_peaks
from .contracts import S
from .negative_witness import FAILURES
from .paired import CASES, COMMON, check_initial, compare, compare_sources, verify_order, verdict
from .test_native import EYE, ROT


def summary(negative):
    return dict(joint_observations_pass=not negative,generic_goal=not negative,
            target_status="fail" if negative else "pass",symptom={"observed":negative},
            memory_controls_pass=not negative,native_failures=["clean_knife"] if negative else [],
            stream=dict.fromkeys(COMMON,"pass"),source_drift=[],
            geometry={"status":"pass","protocol":"substep-peak-2"})


def contact_frames():
    # A 10 mm local cube centred at the origin. Its x axis is scaled by
    # two, and rotates into world y. The second actor is outside this trace.
    shape={"min_m":[-.005]*3,"max_m":[.005]*3,
           "to_body_row_matrix":[[0.,2.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]}
    geometry={"food":{"colliders":[shape]}}
    base={"rot":{"food":EYE},"xyz_m":{"food":[0.,0.,0.]},"time_s":0.,"sim_s":1.}
    peak={"actors":["table","food"],"normal":[0.,0.,1.],"impulse_Ns":.015,
          "impulse_vector_Ns":[0.,0.,.015],"point_m":[0.,.01,0.],"substep":6,
          "sim_s":1.05,"pose_before":{"food":[[0.,0.,0.],EYE]},
          "pose_after":{"food":[[0.,0.,0.],EYE]}}
    tick=dict(base,time_s=.05,sim_s=1.05,contacts_Ns={"food/table":.05},
              peak_contact={"food/table":peak})
    return [base,tick],{"peak_contact":"substep-peak-2","sample_hz":20,"integration_hz":120},geometry


class PairedTests(unittest.TestCase):
    def test_executed_cases_cover_every_order(self):
        self.assertEqual(set(S),set(CASES))
        self.assertEqual(set(S),set(FAILURES))
        self.assertEqual(30,len({entry["trigger"] for entry in CASES.values()}))
        for key,entry in CASES.items():
            self.assertEqual(entry["key"],key)
            self.assertEqual(entry["mode"],"physical-action")
            self.assertTrue(entry["failure"])

    def test_catalog_matches_procedure_and_equipment(self):
        for key,item in S.items():
            order=item["order"]
            task=dict(id=key,kitchen=key[:2],category="kitchen_operation",
                title=order["title"],initial=order["initial"],instruction=order["goal"],
                procedure=order["sequence"],equipment=order["equipment"].split(", "))
            verify_order(key,task)
            with self.assertRaises(ValueError):verify_order(key,dict(task,instruction="done"))

    def test_same_trace_never_counts(self):
        result=compare("same/01P","same/01P")
        self.assertFalse(result["paired_rejection"])
        self.assertFalse(result["physical_verified"])
        self.assertTrue(result["issues"])

    def test_required_target_and_baseline(self):
        a,b=summary(False),summary(True)
        self.assertFalse(verdict("01P",a,b))
        for name,value in (("generic_goal",True),("target_status","pass"),
                           ("symptom",{"observed":False}),("source_drift",["changed"]),
                           ("geometry",{"status":"partial"}),("native_failures",["clean_knife","dock_knife"])):
            self.assertTrue(verdict("01P",a,dict(b,**{name:value})))
        self.assertTrue(verdict("01P",dict(a,memory_controls_pass=False),b))
        self.assertTrue(verdict("01P",dict(a,symptom={"observed":True}),b))
        self.assertTrue(verdict("01P",a,dict(b,stream={"release":"fail"})))
        self.assertTrue(verdict("01P",a,dict(b,stream={})))
        self.assertTrue(verdict("01P",a,dict(b,native_failures=[])))

    def test_source_diff_only_for_controlled_action_modules(self):
        exact={"ops/run.py":"a","ops/fresh/neg.py":"b","ops/fresh/produce.py":"c"}
        a={"launch":exact,"deps":{k:v for k,v in exact.items() if k!="ops/fresh/neg.py"}}
        b={"launch":exact,"deps":exact}
        self.assertEqual(compare_sources(a,b)["intervention_only"],["ops/fresh/neg.py"])
        altered=dict(b,deps={**exact,"ops/fresh/produce.py":"d"})
        self.assertEqual(compare_sources(a,altered)["changed"],["ops/fresh/produce.py"])
        self.assertTrue(compare_sources(dict(a,launch={}),b)["changed"])

    def test_reset_translation_and_rotation(self):
        initial={"rot":{"box":EYE},"xyz_m":{"box":[0.,0.,0.]}}
        self.assertEqual(check_initial(initial,initial)["max_start_distance_mm"],0.)
        with self.assertRaises(ValueError):
            check_initial(initial,dict(initial,rot={"box":ROT}))
        with self.assertRaises(ValueError):
            check_initial(initial,dict(initial,xyz_m={"box":[0.,0.,.0011]}))

    def test_scaled_shape_axes_and_swept_slab(self):
        rows,ref,actors=contact_frames()
        primitive=planes(actors["food"])
        self.assertEqual(gap((0.,.01,0.),(0.,.01,0.),primitive),0.)
        self.assertGreater(gap((.01,0.,0.),(.01,0.,0.),primitive),.0049)
        self.assertTrue(slab_hit((-.03,0.,0.),(.03,0.,0.),primitive[0],0.))
        self.assertFalse(slab_hit((-.03,0.,0.),(0.,.03,0.),primitive[0],0.))

    def test_peak_contact_rejects_bad_time_normal_impulse_pose(self):
        rows,ref,actors=contact_frames()
        self.assertEqual(verify_peaks(rows,ref,actors)["status"],"pass")
        for name,value in (("substep",0),("sim_s",1.06),("normal",[0.,0.,-1.]),
                          ("impulse_vector_Ns",[0.,0.,.016]),("pose_before",{}),
                          ("pose_after",{"food":[[.003,0.,0.],EYE]})):
            broken=copy.deepcopy(rows)
            broken[-1]["peak_contact"]["food/table"][name]=value
            with self.assertRaises(ValueError):verify_peaks(broken,ref,actors)
        rows[-1]["peak_contact"]["food/table"]["point_m"]=[.03,0.,0.]
        self.assertEqual(verify_peaks(rows,ref,actors)["status"],"fail")
        rows[-1]["peak_contact"]={}
        with self.assertRaises(ValueError):verify_peaks(rows,ref,actors)
