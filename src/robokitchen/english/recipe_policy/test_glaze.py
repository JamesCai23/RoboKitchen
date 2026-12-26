"""Physical counterexamples for charged tools and supported pastry lids."""
import math
import unittest
from .glaze import Glaze, BRUSH, FORK, LOADS


def setup(key):
    count={'05C4':1,'06C2':16,'07C5':8,'10C2':8,'10C5':1}[key]
    meta=dict(key=key,dt_s=.05,brush_reservoir_g=LOADS[key][0],
              parts=[dict(name='body%d'%i) for i in range(count)])
    if key=='06C2':
        meta['pie_lids']=dict(version='pie-lid-1')
    identity=[0.,0.,0.,1.]
    row=dict(tools={},pieces=[dict(xyz=[0.,0.,0.],quat=identity) for i in range(count)],
             contacts={},contacts_Ns={'ENMix/body0':.1},time_s=1.)
    return Glaze(meta),row


def touch(g,row,tool,x,y,*,angle=0.,j=.02,on_rack=False):
    q=[0.,0.,math.sin(angle*.5),math.cos(angle*.5)]
    pt=[x,y,.01]
    row['tools'][tool]=dict(xyz_m=pt,quat=q)
    row['contacts']={tool+'/body0':(j,pt)}
    return g.step(row,on_rack)


def stroke(g,row):
    for x in [-.014,.014]:
        for i in range(-8,9):
            out=touch(g,row,BRUSH,x,i*.004)
    return out


class GlazeTests(unittest.TestCase):
    def test_finite_inventory(self):
        for key in LOADS:
            g,row=setup(key)
            self.assertEqual(touch(g,row,BRUSH,0.,0.)['brush_deposited_g'],0.)
            self.assertEqual(touch(g,row,BRUSH,0.,0.)['brush_deposited_g'],0.)
            self.assertEqual(touch(g,row,BRUSH,0.,.003,j=.0002)['brush_deposited_g'],0.)
            s=stroke(g,row)
            self.assertGreater(s['brush_deposited_g'],0.)
            self.assertAlmostEqual(s['brush_deposited_g']+s['brush_retained_g'],g.stock)
            self.assertLessEqual(s['brush_deposited_g'],g.stock/g.n)
            self.assertAlmostEqual(touch(g,row,BRUSH,.1,0.,on_rack=True)['brush_deposited_g'],
                                   s['brush_deposited_g'])
            self.assertAlmostEqual(stroke(g,row)['brush_deposited_g'],s['brush_deposited_g'])

    def test_crimp_positions_and_chronology(self):
        g,row=setup('06C2')
        self.assertEqual((g.separate,g.stock),(55.,32.))
        for _ in range(5):
            self.assertFalse(touch(g,row,FORK,0.,0.)['vented_count'])
        for i in range(4):
            angle=i*math.pi/2
            for _ in range(3):
                out=touch(g,row,FORK,.025*math.cos(angle),.025*math.sin(angle),
                          angle=angle+math.pi/2)
            self.assertEqual(out['sealed_lid_count'], int(i==3))
        for _ in range(5):
            self.assertFalse(touch(g,row,FORK,0.,0.)['vented_count'])
        self.assertEqual(stroke(g,row)['glazed_count'],1)
        for _ in range(5):
            v=touch(g,row,FORK,0.,0.)
        self.assertEqual(v['vented_count'],1)
        self.assertEqual(sum(x>0 for x in g.vents),1)
        self.assertLessEqual(v['brush_deposited_g'],2.)

    def test_misaligned_or_unsupported_fork(self):
        g,row=setup('06C2')
        for _ in range(6):
            touch(g,row,FORK,.025,0.)
        self.assertEqual(max(g.rims[0]),0.)
        row['contacts_Ns'].clear()
        for _ in range(6):
            touch(g,row,FORK,.025,0.,angle=math.pi/2)
        self.assertEqual(max(g.rims[0]),0.)
