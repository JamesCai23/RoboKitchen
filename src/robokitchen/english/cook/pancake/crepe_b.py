"""07C1 B: the fixture only touches tools and the oven dish.

No body for a pancake exists until a measured dose lands in the actual pan.
The front-counter egg, flour, salt, milk and oil are conserved material fields.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from ..material import debit
from ..plans import oven
from .batter import BASE, DOSE, GARNISH, NAMES, OIL, Process, RACK, TRAY, name, pulse, WEDGES, GARNISH_G
from .kitchen import OFFSET, Tool, parts, seal, setup, skin, spawn_packet
from . import oil,raw
from .policy import inputs, outputs, score, negatives, RULES


class Pancakes:
    plate='ENDish'
    tools=[*NAMES,'Crepe',TRAY,'ENDish']
    limits=[
        'Five separate ingredient inventories start together in the bowl. Sector exchange and flour breakup are reduced-order.',
        'Whisk and paper are rigid. The metering ladle has a pressure intake and discharges one coherent dose on inversion.',
        'A ballistic dose hitting the pan spreads into a rigid disk proxy. No free-surface breakup, droplets, or flexible edges.',
        'A breakaway vacuum pad handles each set pancake. The only externally loaded bodies are the tools and baking tray.',
        'A measured oil-paper footprint and airborne batter charge have renderable volume but no separate contact hull.',
        'Intact means below the modeled perimeter tear load. This is not a fracture simulation.',
        'Raw lemon wedges and a compact sugar portion stand in for garnish preparation and grain flow.',
    ]

    def __init__(self,spec):
        self.spec=spec
        self.parts=parts()
        self.process=Process()
        self.oven=oven.Oven(spec,tray=TRAY)
        self.pending=self.joint=self.grasp=None
        self.seq=0
        self.limit=int(os.environ.get('EN_CREPE_LIMIT','12'))
        if not 1<=self.limit<=12:
            raise ValueError('EN_CREPE_LIMIT outside 1..12')
        self.deposits=[]
        self.spec['mass_g']=sum(x['mass_g'] for x in inputs())
        self.spec['groups'].extend(dict(name=l['kind'],mass_g=l['mass_g'],add_s=0,cut=False)
                                   for l in inputs()[4:])
        self.prev_power=None
        self.initial_cells=self.process.batter.cells.tolist()
        self.tray_grip=None

    def install(self,stage,k,usd_only=False):
        setup(self,stage,usd_only)
        oil.setup(self,stage)

    def paint(self,t):
        from .film_mesh import draw
        info=skin(self)
        draw(self,t)
        info.update(oil.draw(self,t))
        return info

    def measurements(self,t):
        lots=[l['id'] for l in inputs()]
        allocation={GARNISH[i]:{lots[4 if i<WEDGES else 5]:GARNISH_G[i]} for i in range(len(GARNISH))}
        allocation.update({name(i):dict(zip([lots[j] for j in (0,1,2,3,6)],g))
                          for i,g in enumerate(self.process.batter.lots)})
        return dict(**raw.observed(t),variant='B',revision='B2',appearance='irregular-contact-v2',
                    excitation='same-tick-surface',piece_inputs_g=allocation,lot_ids=lots,
                    reservoir_g={NAMES[1]:{lots[7]:OIL}},peak_load_capacity=self.process.damage,task_id='07C1',recipe_url=RULES['source']['recipe_url'],
                    inputs=inputs(),outputs=outputs(self.process),
                    initial_sector_g=self.initial_cells,portion_lots_g=self.process.batter.lots,
                    deposits=self.deposits,diagnostic=self.limit<12,tools=self.tools,
                    food_names=[p.name for p in self.parts[5:]],assisted_bodies=list(NAMES[:4])+[TRAY])

    def respond(self,t,row):
        live=t.k.live
        m=live.model
        state=self.process
        tray,r=t.k.read(TRAY)
        seated=oven._seated(self.oven.site,tray,float(r[2,2]),row['contacts'],TRAY)
        power_W=0. if self.prev_power is None else max(0.,(m.oven_J-self.prev_power)*20.)
        self.prev_power=m.oven_J
        row.update(oven_xyz=tray.tolist(), oven_b=dict(door=float(live.state['BakeDoor']),
                   dial=float(live.state['BakeSelect']),air_C=m.oven_C,rack_C=m.rack_C,
                   tray_nz=float(r[2,2]),seated=bool(seated),oven_J=m.oven_J,power_W=power_W),
                   grasp_index=self.grasp-BASE if self.grasp is not None and self.grasp>=BASE else None,
                   tool_seal=self.parts[self.grasp].name if self.grasp is not None else None)
        for i,p in enumerate(row['pieces'][:4]):
            if p['peak_N']>0:
                row['fixture']=dict(body=NAMES[i],peak_N=p['peak_N'],force_N=p['force_N'],
                                    moment_Nm=p['moment_Nm'],cap_N=float(self.parts[i].grams*.046))
        g=self.tray_grip
        if g is not None and g.n:
            row['fixture']=dict(body=TRAY,peak_N=g.peak,force_N=g.net/g.n,
                                moment_Nm=g.torque/g.n,cap_N=g.cap)
            t.peak=max(t.peak,g.peak)
        packet=state.advance(row)
        debit(t.k,t.pan,state.pan_J)
        m.oven_C-=state.air_J/oven.AIR_CAP
        m.rack_C-=state.rack_J/oven.RACK_CAP
        self.oven._dial(t,self.oven.goal)
        b=state.batter
        self.oil.deposit(row,b.oil)
        row['load_capacity_ratio']=state.damage
        row.update(food_signals=state.signals,heat_J=state.pan_J,
                   oven_air_J=state.air_J,oven_rack_J=state.rack_J,
                   bowl_g=float(b.cells.sum()),cup_load_g=float(b.cup.sum()),
                   intake_N=b.fill_force,airborne_g=0. if b.flight is None else float(sum(b.flight['g'])),
                   spill_g=float(sum(b.spilled)),balance_error_g=float(abs(b.balance_g()).max()))
        if packet is not None:
            i=len(b.lots)-1
            self.pending=(packet,i)
            row['deposit']=dict(t=row['t'],body=name(i),xy=packet['xy'].tolist(),
                                g=float(sum(packet['g'])),lots_g=packet['g'].tolist(),
                                release_height_m=packet['height'],horizontal_m_s=packet['speed'],
                                release_s=packet['release_s'],origin_m=packet['origin'],
                                launch_velocity_m_s=packet['v'].tolist(),
                                pan_floor_m=row['pan_xyz'][2],swirl_rad=b.swirl[-1])
            self.deposits.append(row['deposit'])
        for p,f,a in zip(self.parts[BASE:],state.films,row['pieces'][BASE:]):
            j=int(a['nz']>0)
            p.C,p.core,p.set_frac=f.temp[j],f.temp[2],f.set_frac
            p.brown,p.vapor=f.brown[j],sum(f.losses)*1000
            a.update(faces_C=f.temp[:2],faces_s=f.side_s,color=f.brown,mass_g=p.grams-p.vapor,
                     spread_frac=f.wet,thickness_m=f.height)

    def audio_sources(self,t,row):
        from .acoustics import food_sources
        return food_sources(t,row,range(BASE,len(row['pieces'])),pan_contact=True,
                            stir_m_s=self.process.batter.speed,stir_xyz=row['pieces'][0]['xyz'])

    def stir(self,t):
        tool=Tool(t,0)
        tool.above('submerge',t.pos('ENMix')+[0.,0.,.013])
        for _ in range(4):
            tool.orbit('whisk',.042,7.,5)
            if self.process.batter.cv<.12 and self.process.batter.lump_frac<.015:
                break
        t.capture('smooth','prep')
        tool.park()

    def wipe(self,t):
        tool=Tool(t,1)
        tool.above('press_oiled_paper',t.center()+[0.,0.,.0025])
        tool.orbit('wipe',.037,3.5,2)
        t.capture('oiled')
        tool.park()

    def dose(self,t,i):
        tool=Tool(t,2)
        tool.above('intake',t.pos('ENMix')+[0.,0.,.012])
        for _ in range(35):
            if self.process.batter.cup.sum()>DOSE-.005:
                break
            tool.pause('intake',.1)
        if self.process.batter.cup.sum()<DOSE-.05:
            raise RuntimeError('metering intake missed actual mixture')
        tool.above('meter',t.center()+[0.,0.,.096])
        tool.orbit('swirl',.010,1.9,1.65)
        tool.pause('settle_stream',.25)
        tool.go('tip',tool.xyz,.96,math.pi)
        tool.pause('flow',.42)
        if len(self.process.batter.lots)!=i+1:
            raise RuntimeError('dose missed the pan or did not release')
        tool.park()
        t.capture('dose%02d'%(i+1))

    def pickup(self,t,index):
        tool=Tool(t,3)
        p=self.parts[index]
        target=t.pos(p.name)+[0.,0.,p.height/2+.0021]
        if index<BASE and tool.xyz[0]<0.:
            # The filter and main taps rise above the common transport plane.
            # Cross the worktop in the empty strip in front of both faucets.
            for interim in [np.r_[tool.xyz[:2],1.185],[-.885,-.21,1.185],[1.46,-.21,1.185]]:
                tool.go('cross_front',np.array(interim))
        tool.above('pad_approach',target)
        for _ in range(4):
            if pulse(t.row,p.name,NAMES[3])>1.e-9:
                break
            tool.go('seek_contact',tool.xyz-[0.,0.,.00035],.17)
            tool.pause('press',.15)
        seal(t,index,True)
        tool.g.kg[0,0,0]+=p.grams*.001
        tool.pause('seal',.25)
        return tool

    def release(self,t,tool):
        i=self.grasp
        seal(t,i,False)
        tool.g.kg[0,0,0]-=self.parts[i].grams*.001

    def flip(self,t,i):
        tool=self.pickup(t,BASE+i)
        top=t.center()+[0.,0.,.150]
        tool.go('lift',top)
        tool.go('turn_over',top,2.,math.pi)
        tool.pause('inverted',.35)
        tool.go('lower',t.center()+[0.,0.,.0042])
        tool.pause('at_pan',.25)
        self.release(t,tool)
        tool.go('slip_out',t.center()+[.0755,0.,.0042],.22)
        tool.go('withdraw',t.center()+[.0755,0.,.141])
        tool.park()
        t.capture('turned%02d'%(i+1))

    def warm(self,t,i):
        o=self.oven
        o._open(t,True)
        tool=self.pickup(t,BASE+i)
        rim=np.array(o.site['approach'])
        end=t.pos(TRAY)
        height=end[2] if i==0 else t.pos(name(i-1))[2]+.002
        lift=max(1.214,height+.025)
        route=[np.r_[tool.xyz[:2],1.29],[-.923,.939,1.29],np.r_[rim[:2],lift],
               np.r_[end[:2],lift],np.r_[end[:2],height+.0068]]
        for p in route:
            tool.go('oven_load',np.asarray(p))
        tool.pause('hover',.3)
        self.release(t,tool)
        for p in reversed(route[:-1]):
            tool.go('withdraw',np.asarray(p))
        tool.park()
        t.capture('warm%02d'%(i+1),'oven')
        o._open(t,False)
        o._dial(t,66.)

    def serve(self,t):
        self.oven._open(t,True)
        total=.390+sum(p.grams for p in self.parts[BASE:])*.001
        g=oven.TrayGrip(t,TRAY,total,.109)
        self.tray_grip=g
        # Lift above both sink spouts for access to the serving station.
        start=t.pos(TRAY)
        dest=t.pos(self.plate)+[0.,0.,.0057]
        path=[np.r_[start[:2],1.192],[-.923,1.723,1.192],[-.923,1.717,1.51],
              [1.59,1.717,1.51],[1.59,.43,1.51],dest]
        g.move(t,path,'serve_tray')
        self.tray_grip=None
        t.wait(1.,'tray_release')
        self.oven._open(t,False)
        if hasattr(t,'serving_view'):
            t.serving_view()
        for i in raw.garnish_indices(GARNISH):
            tool=self.pickup(t,5+i)
            tool.go('garnish_lift',np.r_[tool.xyz[:2],1.12])
            end=t.pos(TRAY)+[*OFFSET[i],.021]
            tool.go('garnish_transfer',np.r_[end[:2],1.12])
            tool.go('garnish_lower',end)
            tool.pause('garnish_lower',.15)
            self.release(t,tool)
            tool.go('withdraw',np.r_[end[:2],1.12])
            # Do not drag the tool back through the high faucet.
            tool.go('side_station',np.array([1.464,.086,1.12]))
            tool.go('pad_rest',np.array([1.464,.086,.931]))
            t.wait(.35,'pad_release')
        t.wait(1.6,'final_hold')
        t.capture('served','plate')

    def run(self,t):
        t.wait(1.,'initial')
        self.stir(t)
        self.oven._dial(t,66.)
        t.preheat(170.)
        self.wipe(t)
        for i in range(self.limit):
            t.until('recover',lambda:t.temp()>161.,60.)
            self.dose(t,i)
            f=self.process.films[i]
            t.until('first',lambda:f.done(0) and f.side_s[0]>=58.5 and f.set_frac>=.86,75.)
            t.capture('faceA%02d'%(i+1))
            self.flip(t,i)
            t.until('reverse',lambda:f.done(1) and f.side_s[1]>=57.,75.)
            t.capture('faceB%02d'%(i+1))
            if i==self.limit-1:
                t.target=None
            self.warm(t,i)
        t.until('holding',lambda:self.process.hold>=65.,260.)
        self.serve(t)
