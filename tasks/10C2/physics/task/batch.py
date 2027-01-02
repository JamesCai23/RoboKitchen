from .mechanics import *
from .handling import Handling
from .spreads import Service,create_face,report
from .pastry import anatomy,limit
class Batch(Handling,Service,Solver):




    def result(self):
        tests=dict(hot=self.traymin>130,heat=min(z['temp'][1] for z in self.baked)>86,
            layers=min(z['height'] for z in self.baked)>45,glazed=min(z['glaze'] for z in self.baked)>1.,
            golden=min(z['colour'] for z in self.baked)>.28,cut=len(self.cuts)==8,
            stable=self.drift<.01 and not any(q.held for q in self.b.values()),
            balance=self.balance()<1e-6,transferred=abs(self.dish.load-sum(mass(p.lot)+mass(p.top.lot) for p in self.pieces))<1.e-5)
        food=[dict(i=p.index,g=mass(p.lot)+mass(p.top.lot),jam=p.film[0],cream=p.film[1],support=[p.support,p.top.support],end=p.p,top=p.top.p,extent=p.width) for p in self.pieces]
        filled=sum(f['jam']>8 and f['cream']>8 and f['support']==['dish','dish'] for f in food)
        tests.update(filled=filled==8,faces=len(self.faces)==16 and all(f.g.sum(axis=(1,2)).min()>4 for f in self.faces),
                     turns=self.fold==2,hands=self.hand_transfer>.1)
        hand=dict(picked=self.hand_issue,contact_g=self.hand_transfer,dough_scatter_g=self.dough_flour,
                  pad_g=mass(self.b['palm'].lot),finger_g=mass(self.b['fingers'].lot),pot_g=mass(self.b[D].lot))
        return dict(hands=hand,faces=[report(f) for f in self.faces],case=self.case,tests=tests,ticks=self.tick,raw=issue,names=names,filled=filled,cut=self.cuts,minimum_tray_C=self.traymin,oven_seconds=self.oven_time,bake=self.baked,
            service=food,scale_dish_N=self.dish.reaction,drift_mm=self.drift,loss_g=self.vapour,unassigned_g=self.balance(),residues={k:b.lot for k,b in self.b.items() if mass(b.lot)>.0001},
            board_dust=self.dust,wiped=self.remains,segments=self.clock)
