"""Small isolated station tests. None are physical trial evidence."""
import math
import unittest
from types import SimpleNamespace
from .conduction import course_heat
from .cooking_state import cooking_state
from .stove_state import Braiser, Simmer, coverage


def fry_fixture():
    weights={}
    parts=[]
    groups=[]
    for j,(k,n,g) in enumerate(zip(Braiser.kinds,Braiser.counts,Braiser.grams)):
        weights[k]={}
        for _ in range(n):
            i=len(parts)
            weights[k][i]=g/n
            parts.append(dict(name='ENCell%02d'%i,input_g=g/n))
            groups.append(dict(group=j))
    meta=dict(key='08C4',pan='Braiser',dial='LeftGas',floor_radius_m=.113,dt_s=.05,parts=parts,
              components=groups,stir_fry=dict(name='Braiser',dial='LeftGas',rated_W=3200.,coupling=.48,
                                             rim_m=.172,floor_m=.007))
    pieces=[dict(xyz=[-.235,.179,.975],C=22.,core_C=22.,heat_J=0.,brown=0.) for p in parts]
    row=dict(tools={'Braiser':dict(xyz_m=[-.235,.179,.958],quat=[0.,0.,0.,1.])},
             pan_xyz=[-.235,.179,.965],pan_C=22.,knob=0.,power_W=0.,heat_J=0.,pieces=pieces,contacts_Ns={})
    supported=[c['group']==1 for c in groups]
    graph={p['name']:{} for p in parts}
    graph['ENCell05']['Braiser']=.02
    return meta,SimpleNamespace(weights=weights),row,supported,graph


class StirFryTests(unittest.TestCase):
    def test_role_requires_actual_contact_and_seating(self):
        meta,lots,row,inside,graph=fry_fixture()
        seen=Braiser(meta,lots)
        def measure():
            s={}
            seen.step(s,row,inside,[False]*len(inside),graph,.05)
            return s
        self.assertEqual(measure()['wok_C'],22.)
        row['tools']['Braiser']['xyz_m'][0]+=.15
        row['pan_xyz'][0]+=.15
        self.assertNotIn('wok_C',measure())
        row['tools']['Braiser']['xyz_m'][0]-=.15
        row['pan_xyz'][0]-=.15
        graph['ENCell05'].clear()
        inside[0]=True
        graph['ENCell00']['Braiser']=.05
        self.assertNotIn('wok_C',measure())
        row['food_signals']={'wok_C':180.}
        with self.assertRaises(ValueError):
            measure()

    def test_bad_source_model(self):
        for name,value in [('pan','Wok'),('dial','RightGas'),('floor_radius_m',.2),('dt_s',.1)]:
            meta,lots,*_=fry_fixture()
            meta[name]=value
            with self.assertRaises(ValueError):
                Braiser(meta,lots)
        for field,v in [('coupling',.84),('rated_W',4000.),('floor_m',0.)]:
            meta,lots,*_=fry_fixture()
            meta['stir_fry'][field]=v
            with self.assertRaises(ValueError):
                Braiser(meta,lots)
        for name,val in [('pan_C',150.),('knob',.5),('power_W',3200.),('pan_xyz',[0.,0.,0.])]:
            meta,lots,row,*_=fry_fixture()
            row[name]=val
            with self.assertRaises(ValueError):
                Braiser(meta,lots).source(row,.05)

    def test_full_source_and_direct_meat_energy(self):
        meta,lots,row,inside,graph=fry_fixture()
        seen=Braiser(meta,lots)
        row.update(knob=1.,power_W=3200.)
        metal=grip=22.
        for _ in range(800):
            link=.1304*(metal-grip)
            grip+=(link-.45*(grip-22.))/(20.*.12*597.38)
            metal+=(1536.-link-2.5*(metal-22.))/(20.*.88*597.38)
            row['pan_C']=metal
            seen.source(row,.05)
        self.assertGreater(metal,100.)
        row['knob']=row['power_W']=0.
        for n in (0,1):
            link=.1304*(metal-grip)
            grip+=(link-.45*(grip-22.))/(20.*.12*597.38)
            metal-=(link+2.5*(metal-22.))/(20.*.88*597.38)
            row['pan_C']=metal
            row['heat_J']=row['pieces'][5]['heat_J']=float(n)
            s={}
            seen.step(s,row,inside,[False]*len(inside),graph,.05)
            self.assertEqual('wok_C' in s,bool(n))
        self.assertAlmostEqual(seen.power_J,61440.)

    def test_stir_requires_a_moving_supported_body(self):
        meta,lots,row,inside,graph=fry_fixture()
        seen=Braiser(meta,lots)
        graph['ENCell05']['ENPaddle']=.002
        for x in (0.,0.,.0001,.0011):
            row['pieces'][5]['xyz'][1]=.179+x
            seen.step({},row,inside,[False]*len(inside),graph,.05)
        self.assertAlmostEqual(seen.path,.001)
        self.assertEqual(seen.stir,.05)

    def test_pork_early_vegetables_and_cold_stock(self):
        for key,values,k,cutoff,invalid in [
            ('08C4',dict(wok_C=22.,pan_food_frac=.8,pork_wok_frac=1.),'vegetable_wok_frac',.02,.021),
            ('07C4',dict(stock_C=22.),'stock_in_grain_ml',180.,179.)]:
            for value,outcome in [(None,None),(invalid,None),(cutoff,True)]:
                s=dict(values,active_power_W=0.)
                if value is not None:
                    s[k]=value
                rows=[dict(time_s=i*.05,signals=s) for i in range(6)]
                self.assertIs(cooking_state(key,rows)['target_failure_observed']['raw'],outcome)

    def test_wet_core_reservoir_and_vapor(self):
        part=dict(input_g=10.,radius_m=.015)
        p=dict(xyz=(0.,0.,0.),C=160.,core_C=99.5,mass_g=9.05,vapor_g=.95)
        cap=9.05*3.6
        exchange=.05*cap*(160.-99.5)/81.
        air=.05*.014*(160.-22.)
        after=dict(p,C=160.-(air+exchange)/(.42*cap),internal_J=0.,heat_J=0.,vapor_g=.95+exchange/2257.)
        loss={0:0.}
        residual=course_heat([part],[after],[p],[True],[False],22.,.05,False,[.095],None,loss)
        self.assertLess(residual,1.e-9)
        self.assertAlmostEqual(loss[0],exchange/2257.)
        self.assertGreater(course_heat([part],[after],[p],[True],[False],22.,.05,False),.05)


class SimmerTests(unittest.TestCase):
    def setUp(self):
        quantities={'canned_kidney_beans':{0:160.,1:240.},'puy_lentils':{2:70.},'red_lentils':{3:30.},
                    'vegetable_stock':{4:800.},'chopped_tomatoes':{5:400.},'lime':{6:15.},'carrot':{7:160.}}
        parts=[dict(name=str(i),input_g=g,group='main' if i else 'bean liquor')
               for i,g in enumerate([160.,240.,70.,30.,800.,400.,15.,160.])]
        meta=dict(key='04C3',pan='Casserole',dt_s=.05,dial='Knob4',parts=parts,
                  lid_simmer=dict(vessel='Casserole',lid='CasseroleLid',rim_m=.105,radius_m=.112,open_radius_m=.099))
        self.state=Simmer(meta,SimpleNamespace(weights=quantities))
        self.row=dict(tools={n:dict(xyz_m=[0.,0.,z],quat=[0.,0.,0.,1.])
                             for n,z in [('Casserole',0.),('CasseroleLid',.105),('ENPaddle',.06)]},
                      contacts_Ns={'Casserole/CasseroleLid':.18},time_s=.05,pan_C=110.,
                      pieces=[dict(C=96.,core_C=88.,mass_g=p['input_g']) for p in parts])
        self.graph={p['name']:{} for p in parts}
        self.inside=[i!=6 for i in range(8)]

    def observe(self):
        s={}
        self.state.step(s,self.row,self.inside,[False]*8,self.graph,.05,coverage(self.row))
        self.row['time_s']+=.05
        return s

    def test_lid_shade_and_load_are_distinct(self):
        self.row['fixture']=dict(body='CasseroleLid')
        self.assertEqual(coverage(self.row)[1:],(1.,0.))
        self.assertNotIn('covered_simmer_s',self.observe())
        self.row.pop('fixture')
        self.row['contacts_Ns'].clear()
        self.assertNotIn('covered_simmer_s',self.observe())
        self.row['contacts_Ns']['Casserole/CasseroleLid']=.16
        self.assertAlmostEqual(self.observe()['covered_simmer_s'],.05)
        self.row['tools']['CasseroleLid']['xyz_m'][2]=.145
        self.assertAlmostEqual(self.observe()['covered_simmer_s'],.05)
        self.row['tools']['CasseroleLid']['xyz_m'][2]=.32
        self.assertEqual(self.observe()['lid_cover_frac'],0.)

    def test_boil_both_lentils_and_liquor_are_required(self):
        for p in self.row['pieces']:
            p['C']=92.
        self.assertEqual(self.observe()['covered_simmer_s'],0.)
        for p in self.row['pieces']:
            p['C']=96.
        self.assertEqual(self.observe()['covered_simmer_s'],.05)
        for i in (0,2,3,4):
            self.inside[i]=False
            self.assertEqual(self.observe()['covered_simmer_s'],.05)
            self.inside[i]=True
        self.assertEqual(self.observe()['covered_simmer_s'],.1)
