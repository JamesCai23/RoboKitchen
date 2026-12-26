"""Contacts and recipe-specific exposure for preassembled oven loads.

These cases start *after* preparation. No peak, delay or ingredient allocation
below may certify a mix, cut, pour, rise, coating, dusting or garnish.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Load:
    # External half-widths, rim height, total number of bodies, dwell in-band,
    # passive cooling time outside. All spatial parameters are metres.
    width: float
    depth: float
    lip: float
    count: int
    dwell: float
    rest: float
    frames: tuple
    observed: str
    dx: float = 0.
    dy: float = 0.


# Contact-sheet samples are indexed at bin centres, not source action durations.
LOADS = {
    '01C3':Load(.111,.111,.037,1,2100.,0.,(8.5, 22.8, 39.2, 50.6, 58.4, 64.8),
                'Flax mixture, chocolate addition, lined square tin and sliced brownies. 20 cm square brownie tin placed on the existing sheet. The native oven extension is an explicit opt-in.'),
    '03C1':Load(.148,.127,.076,2,1450.,0.,(33.2, 88.6, 152.3, 196.6, 227.0, 252.0),
                'The video adds optional wine and shows drained potatoes and a browned mash crust. The fixture omits wine. Two full cottage pies on a divided carrier. The gravy is already reduced at reset.',dx=-.013),
    '04C5':Load(.108,.107,.035,3,1180.,0.,(9.8, 26.1, 44.8, 57.9, 66.8, 74.2),
                'Potatoes boil, rounds fill a shallow pan, then salmon rests above cream and leeks. Two assembled portions in one tray. No separately actuated grill or mid-roast toss.'),
    '05C1':Load(.155,.109,.073,9,1450.,0.,(10.3, 27.5, 47.3, 61.1, 70.5, 78.3),
                'The video shows a red stew in a round green pot, pale dumplings and a browned finish. One aggregate stew supports eight loose dumplings. The simulation uses a rectangular casserole.',dx=-.012),
    '06C4':Load(.116,.116,.05,4,1770.,0.,(8.5, 22.7, 39.1, 50.4, 58.3, 64.6),
                'Hot cream and yolks precede four white ramekins in a rectangular pan and a torch finish. Four custard portions only. Missing hot bath, vent and torch prevent validation.'),
    '06C5':Load(.117,.117,.012,1,1780.,0.,(16.6, 22.1, 27.6, 33.2, 38.7, 44.2, 49.8),
                'The rough round is scored, baked on parchment and cut. One 198 mm preassembled round. A separate tool scores the upper surface. No acoustic tap evidence.'),
    '08C5':Load(.108,.107,.021,1,4750.,900.,(11.8, 31.4, 53.9, 69.6, 80.4, 89.2),
                'The chicken sits on chopped vegetables, then pan juices go into gravy. A trussed aggregate roast on its pan. Drippings and pan gravy are not resolved.',dx=-.012,dy=-.012),
    '09C5':Load(.117,.117,.009,1,3540.,0.,(21.4, 57.0, 97.9, 126.4, 146.0, 162.0),
                'Whipped peaks become a wide, low shell topped with red fruit. The shell cools inside the closed oven after switching off. No cream or berry transfer.'),
    '04C1':Load(.145,.082,.019,8,1180.,0.,(15.7, 42.0, 72.2, 93.2, 107.6, 119.4),
                'The clip uses a twelve-hole tin and pours from a jug. The policy chooses the eight large portions branch. Eight well positions in a coupled carrier. The two tins, oil preheat and fluid batter remain unresolved.'),
    '05C4':Load(.136,.098,.012,1,1750.,600.,(41.3, 110.1, 189.2, 244.3, 282.1, 313.1),
                'The video shows the initial fillet, wrapped beef, yolks and pastry coat. One assembled pastry parcel. The tool deposits a final coat before the oven. Earlier glaze, preparation, first roast and chill remain unresolved.'),
    '08C2':Load(.161,.111,.026,1,2080.,0.,(23.8, 63.4, 108.9, 140.6, 162.3, 180.2),
                'The video shows white chocolate, red compote and pale custard in a marbled pattern before a diagonal drizzle. 20 by 30 cm marbled batter. The tray is offset on the same counter to clear the carafe.',dx=-.068,dy=-.019),
    '10C2':Load(.127,.077,.009,8,585.,0.,(28.6, 35.8, 42.9, 57.2, 64.4),
                'The video folds, stamps and glazes thick rounds for a dark tray. Eight 50 mm rounds, 40 mm deep. No hot-tray loading, folding or jam and cream service.',dx=-.13),
    '03C5':Load(.111,.111,.050,1,2050.,600.,(60.,68.,78.,86.,87.,91.,92.,96.,104.,230.,237.),
                'Apple wedges covered in sandy topping. Four tine grooves at 91–92 s. Oats and cream are separate actions. The middle berry crumble uses a different technique.'),
    '04C2':Load(.126,.066,.048,1,1750.,600.,(156.,180.,204.,228.),
                'Loaf tin, oven shelf and removed loaf. Icing and chips are downstream.'),
    '06C2':Load(.156,.156,.019,16,890.,0.,(27.,33.,45.,51.,57.),
                'A scalloped 7 cm lid and twelve wells appear in one shot. Use sixteen wells for the policy yield.'),
    '07C5':Load(.102,.148,.014,8,1450.,0.,(4.2, 8.4, 12.6, 21.1, 25.3, 29.6, 38.0),
                'Two wooden depth stops flank each potato before oil, garlic and herbs. Many whole potatoes share a tray. Use eight, selected by policy from the 1.5 kg source quantity.'),
    '09C2':Load(.166,.139,.009,30,470.,120.,(40.,88.,120.,152.),
                'Brown dough and dark chips on two sheets. Both sheets share one rigid carrier. No independent sheet motion.'),
    '10C5':Load(.185,.135,.019,1,1175.,0.,(90.,130.,150.,170.,190.),
                'Dimpled surface, rosemary and square portions. A single tool presses the prepared slab, then a loaded brush coats it. Rosemary insertion is not simulated.',
                dx=-.13),
}

# An explicit oven-stage inventory. Numbers are the amounts present at reset,
# not an assertion that the whole upstream packaging was opened or discarded.
# Values = total grams in the aggregate, quantity in the policy unit.
COMPOSITION = {
 '01C3':dict(ground_flaxseed=(14.,2.),flax_water=(90.,6.),dark_chocolate=(200.,200.),
             coffee=(1.,.5),vegan_margarine=(80.,80.),melt_water=(60.,60.),self_raising_flour=(125.,125.),
             ground_almond=(70.,70.),cocoa=(50.,50.),baking_powder=(1.,.25),
             caster_sugar=(250.,250.),vanilla_extract=(7.,1.5)),
 '03C1':dict(beef_mince=(1250.,1250.),onion=(230.,2.),carrot=(180.,3.),
             celery_stick=(150.,3.),garlic_clove=(10.,2.),olive_oil=(41.,3.),plain_flour=(24.,3.),
             tomato_puree=(17.,1.),beef_stock=(343.,343.),worcestershire_sauce=(60.,4.),
             potato=(1800.,1800.),milk=(225.,225.),butter=(25.,25.),cheddar=(200.,200.)),
 '04C5':dict(baby_potato=(250.,250.),olive_oil=(27.,2.),leek=(150.,1.),
             garlic_clove=(5.,1.),capers=(12.,1.),chives=(5.,1.),double_cream=(70.,70.),
             sauce_water=(75.,75.),salmon_fillet=(300.,2.)),
 '05C1':dict(chicken_thigh=(960.,8.),olive_oil=(27.,2.),onion=(120.,1.),garlic_clove=(8.,2.),
             chilli_flakes=(2.,1.25),tomato_pesto=(64.,4.),chicken_stock=(250.,250.),
             chopped_tomatoes=(800.,800.),sugar=(9.,2.),butter=(80.,80.),self_raising_flour=(150.,150.),
             parmesan=(80.,80.),milk=(50.,50.)),
 '06C4':dict(double_cream=(426.,426.),whole_milk=(100.,100.),egg_yolk=(90.,5.),caster_sugar=(50.,50.)),
 '06C5':dict(white_flour=(250.,250.),wholemeal_flour=(250.,250.),porridge_oats=(100.,100.),
             bicarbonate=(5.,1.),salt=(5.,1.),butter=(25.,25.),buttermilk=(500.,500.)),
 '08C5':dict(onion=(125.,1.),carrot=(160.,2.),whole_chicken=(1500.,1500.),lemon=(102.,1.),
             thyme=(8.,8.),butter=(25.,25.)),
 '09C5':dict(vinegar=(10.,2.),vanilla_extract=(10.,2.),cornflour=(6.,2.),egg_white=(132.,4.),
             muscovado=(100.,100.),caster_sugar=(100.,100.),hazelnuts=(25.,25.)),
 '04C1':dict(plain_flour=(140.,140.),egg=(200.,4.),milk=(200.,200.)),
 '05C4':dict(beef_fillet=(1000.,1000.),chestnut_mushroom=(165.,165.),butter=(50.,50.),
             prosciutto_slice=(150.,12.),puff_pastry=(465.,465.)),
 '08C2':dict(salted_butter=(225.,225.),brown_sugar=(200.,200.),batter_caster_sugar=(100.,100.),
             plain_flour=(150.,150.),custard_powder=(50.,50.),baking_powder=(2.,.5),
             egg=(150.,3.),vanilla_extract=(10.,2.),white_chocolate_chips=(150.,150.),
             rhubarb=(160.,160.),fruit_caster_sugar=(75.,75.),custard=(60.,4.)),
 '10C2':dict(self_raising_flour=(350.,350.),baking_powder=(4.,1.),butter=(85.,85.),
             caster_sugar=(38.,3.),milk=(175.,175.),vanilla_extract=(5.,1.),lemon_juice=(5.,5.)),
 '03C5':dict(bramley_apple=(575.,575.),apple_caster_sugar=(25.,2.),plain_flour=(175.,175.),
             crumb_caster_sugar=(110.,110.),butter=(110.,110.),rolled_oats=(5.,1.),demerara_sugar=(13.,1.)),
 '04C2':dict(butter=(140.,140.),caster_sugar=(140.,140.),egg=(110.,2.),self_raising_flour=(140.,140.),
             baking_powder=(4.,1.),banana=(230.,2.)),
 '06C2':dict(fruit_mincemeat=(300.,300.),satsuma=(56.,.8),apple=(82.,.5),lemon=(2.,.5),
             plain_flour=(355.,355.),unsalted_butter=(245.,245.),caster_sugar=(118.,118.),
             egg=(52.,1.)),
 '07C5':dict(floury_potato=(1500.,1500.)),
 '09C2':dict(salted_butter=(150.,150.),muscovado=(80.,80.),granulated_sugar=(80.,80.),
             vanilla_extract=(10.,2.),egg=(55.,1.),plain_flour=(225.,225.),bicarbonate=(2.5,.5),
             salt=(1.5,.25),chocolate_chips=(200.,200.)),
 '10C5':dict(strong_bread_flour=(500.,500.),dry_yeast=(7.,7.),fine_sea_salt=(10.,2.),
             dough_water=(375.,375.),olive_oil=(27.,2.))
}


def inventory(spec,card,parts,served):
    key = spec['id']
    if spec['source']['url']!=card['source']['recipe_url']:
        raise ValueError('wrong oven source')
    by_kind = {lot['kind']:lot for lot in card['lots'] if not lot['derived']}
    recipe = COMPOSITION[key]
    total = sum(p.grams for p in parts)
    if not math.isclose(total,sum(q[0] for q in recipe.values()),abs_tol=.01):
        raise ValueError('composition inconsistent with loaded bodies')
    vapor = sum(p.vapor for p in parts)
    inputs,outputs = [],[]
    for kind,(grams,qty) in recipe.items():
        lot = by_kind[kind]
        inputs.append(dict(lot,mass_g=grams,quantity=qty))
        # Tracer bookkeeping. Lost water is apportioned over initial wet
        # components. It does not imply species-resolved vapour measurement.
        wet = {
          '01C3':('flax_water','melt_water','vegan_margarine','vanilla_extract'),
          '03C1':('beef_mince','beef_stock','potato','milk'),
          '04C5':('leek','baby_potato','double_cream','sauce_water','salmon_fillet'),
          '05C1':('chicken_thigh','chicken_stock','chopped_tomatoes','milk'),
          '06C4':('double_cream','whole_milk','egg_yolk'),
          '06C5':('buttermilk',),
          '08C5':('onion','carrot','lemon','whole_chicken'),
          '09C5':('vinegar','vanilla_extract','egg_white'),
          '04C1':('egg','milk'),
          '05C4':('beef_fillet','chestnut_mushroom'),
          '08C2':('salted_butter','egg','rhubarb','custard'),
          '10C2':('butter','milk','lemon_juice'),
          '03C5':('bramley_apple','butter'),
          '04C2':('banana','egg','butter'),
          '06C2':('satsuma','apple','fruit_mincemeat','egg','unsalted_butter'),
          '07C5':('floury_potato',),
          '09C2':('egg','vanilla_extract','salted_butter'),
          '10C5':('dough_water',)
        }[key]
        lost = vapor*grams/sum(recipe[k][0] for k in wet) if kind in wet else 0.
        if key=='03C5' and getattr(parts[0],'dry_surface',False):
            lost={'bramley_apple':parts[0].apple_vapor,'butter':parts[0].sand_vapor*17.6/35.1,
                  'plain_flour':parts[0].sand_vapor*17.5/35.1}.get(kind,0.)
        mass = grams-lost
        outputs.append(dict(id=lot['id'],served_g=mass if served else 0.,
                            retained_g=0. if served else mass,waste_g=0.,evaporated_g=lost))
    return dict(inputs=inputs,outputs=outputs,inventory_scope='Preassembled principal oven load. Quantities are fixture inputs. Proportional wet-component tracers estimate individual fates. Missing upstream and finishing lots are deliberately absent.')


def supported_inside(key,xy,pos):
    if key in LOADS:
        q = LOADS[key]
        return abs(xy[0]-pos[0])<q.width-.009 and abs(xy[1]-pos[1])<q.depth-.009
    return math.dist(xy[:2],pos[:2])<=.135


class Exposure:
    """Accumulate only continuous in-band time with measured rack and product contacts."""
    def __init__(self,spec):
        self.key = spec['id']
        self.load = LOADS[self.key]
        self.target = spec['setpoint_C']
        self.best = self.run = self.rest = self.total = 0.
        self.initial_gap = None
        self.smallest_gap = math.inf
        self.first_loading = None

    def sample(self,row,seated,supported,landed):
        o = row['oven']
        pieces = row['pieces']
        dt = .05 if row['t'] else 0.
        all_on = len(pieces)==supported==self.load.count
        n = supported if seated else 0
        if seated and self.first_loading is None:
            self.first_loading = o['tray_C']
        if all_on and seated and o['door']<.02 and abs(o['air_C']-self.target)<=15.:
            self.run += dt
            self.total += dt
            self.best = max(self.best,self.run)
        else:
            self.run = 0.
        if self.best>=self.load.dwell and landed and all_on and not seated and o['tray_peak_N']==0.:
            self.rest += dt
        else:
            self.rest = 0.
        frac = n/len(pieces)
        signals = dict(qualified_exposure_s=self.run,rest_on_counter_s=self.rest)
        if self.key=='03C1':
            signals.update(dish_count=supported)
        if self.key=='06C5':
            signals.update(loaf_oven_frac=frac)
        if self.key=='08C5':
            signals.update(chicken_oven_frac=frac,chicken_rest_s=self.rest)
        if self.key=='09C5':
            signals.update(meringue_in_oven_frac=frac)
        if self.key=='05C4':
            signals.update(parcel_in_oven_frac=frac)
        if self.key in ('01C3','08C2'):
            signals.update(batter_tin_frac=supported/len(pieces))
        if self.key=='03C5':
            signals.update(dish_in_oven_frac=frac)
        if self.key=='04C2':
            signals.update(loaf_oven_frac=frac,loaf_tin_frac=supported/len(pieces),bake_contact_s=self.total)
        if self.key=='06C2':
            signals.update(pie_in_oven_count=n)
        if self.key=='07C5':
            signals.update(potato_oven_frac=frac,potato_roast_s=self.total)
        if self.key=='09C2':
            from scipy.spatial import cKDTree
            xy = [p['xyz'][:2] for p in pieces]
            gap = float(cKDTree(xy).query(xy,k=2)[0][:,1].min()-.042)
            if self.initial_gap is None:
                self.initial_gap = gap
            self.smallest_gap = min(self.smallest_gap,gap)
            signals.update(min_gap_mm=max(0.,1000.*gap),scoop_count=supported,
                baking_scoop_count=n,tray_cookie_count=supported)
        if self.key=='10C5':
            signals.update(dough_in_oven_frac=frac)
        return signals

    def checks(self):
        tests = dict(continuous_recipe_exposure=self.best>=self.load.dwell,
                     passive_cooling=self.rest>=self.load.rest)
        if self.key=='09C2':
            tests.update(spacing=self.initial_gap is not None and self.initial_gap>=.008
                         and self.smallest_gap>=-1.e-4)
        return tests


def landing_offset(key):
    return {'03C1':[-.013,0.,.006],'05C1':[-.012,0.,.006],'06C2':[.03,0.,.006],'08C2':[.083,-.014,.006],'08C5':[.06,-.014,.006]}.get(key,[0.,0.,.006])
