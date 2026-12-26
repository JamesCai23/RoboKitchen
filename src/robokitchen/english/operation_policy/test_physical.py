"""Numerical conservation and causal-delay tests. No Isaac data produced."""
import unittest
from copy import deepcopy
from math import pi
from .physical import bowl_departures,liquid_forces,calorimetry,counter_motion,POT,LADLE,BOWLS
from .scoring import Invalid


def hydro():
    # Analytic 6 mL displacement spread across two 5.508 mL potato hulls.
    ids=["Potato00","Potato02"]
    F={n:.003*9.81 for n in ids}
    rows=[]
    for i in range(2):
        levels={n:.012 for n in BOWLS}
        levels[POT]=.01+.001/(pi*.184**2)
        rows.append(dict(hydrostatics=dict(count=i*12,
             upward_Ns={n:v/20 for n,v in F.items()} if i else {}),
             xyz_m={n:[0.,0.,0.] for n in BOWLS|{POT}},
             liquid_ml=dict(pot=1000.,cup=70.,bowls={n:0. for n in BOWLS},level_m=levels,
                            buoyancy_N=F,immersed={n:LADLE for n in ids},cup_displacement_ml=6.)))
    return rows


class Conservation(unittest.TestCase):
    def test_hydro(self):
        data=hydro()
        self.assertEqual(liquid_forces(data,20)["status"],"pass")
        bad=deepcopy(data)
        bad[1]["hydrostatics"]["upward_Ns"]["Potato00"]+=.0005
        self.assertEqual(liquid_forces(bad,20)["status"],"fail")
        bad=deepcopy(data)
        bad[1]["liquid_ml"]["cup_displacement_ml"]=3.
        self.assertEqual(liquid_forces(bad,20)["status"],"fail")
        bad=deepcopy(data)
        bad[1]["liquid_ml"]["level_m"][POT]+=.001
        self.assertEqual(liquid_forces(bad,20)["status"],"fail")
        bad=deepcopy(data)
        bad[0]["liquid_ml"]["buoyancy_N"]["Potato00"]=.10
        with self.assertRaises(Invalid):liquid_forces(bad,20)

    def test_energy(self):
        row={"heat":dict(initial_J=10.,stored_J=8.,ambient_J=1.,spilled_J=1.,
                          liquid_C={n:25. for n in BOWLS}),
             "temperature_C":{"Broth_"+n:25. for n in BOWLS},
             "liquid_ml":{"cup":0.,"pot":0.,"bowls":{n:1. for n in BOWLS}}}
        self.assertEqual(calorimetry([row])["status"],"pass")
        row["heat"]["ambient_J"]=0.
        self.assertEqual(calorimetry([row])["status"],"fail")

    def test_wipe(self):
        stream=[]
        for i in (0,1):
            stream.append(dict(time_s=i/20,metrics=dict(a_ml=20.,b_ml=20.,c_ml=20.,
                    counter_ml=1.-i,cloth_uptake_ml=i,spill_ml=0.),
                    contacts_Ns={"CounterCloth/Worktop0_shape":.04},
                    xyz_m={"CounterCloth":[i*.07,0.,0.]},counter_spots_ml=[(1.-i)/8]*8))
        self.assertEqual(counter_motion(stream)["status"],"pass")
        stream[1]["contacts_Ns"]={}
        self.assertEqual(counter_motion(stream)["status"],"fail")
