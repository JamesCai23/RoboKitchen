"""Native induction diagnosis and two-temperature gas transfer trials."""
from __future__ import annotations

import math
from .common import (body,carry,consecutive,dist,drive,first,held,impulse,levels,
                     mass,pose,stable,touched,up,wake)
from .readout import Meter
from .meniscus import Water,VERSION
from .common import piece,zone

A,B,C='Crepe','Saucier','AlloyPan'
L,H='Saute','Casserole'
RACK='TwinDrainer'
WATER={A:125.,B:145.,C:125.,L:120.,H:175.}
PLACES={A:(-.589,.295,.937),B:(-.131,.295,.937),C:(-1.278,.411,.947),
        L:(-.42,-1.337,.946),H:(1.01,-1.337,.946)}
READY=(-.987,.411,.947)
B_OFF=(-.250,.295,.937)
GAS={L:(.085,-1.392,.998),H:(.640,-1.394,.998)}
TRIVETS={L:'Jade52',H:'Rust80'}
DIALS={'07M':('FieldNear','FieldFar'),'06M':('Jet0','Jet1')}
PADS={A:(.069,.069,.008),B:(.061,.061,.019),C:(.065,.065,.008),
      L:(.076,.076,.016),H:(.071,.071,.022)}


def diagnosis(r,n):
    name=(A,B)[n]
    if r['fraction'][DIALS['07M'][n]]==0:
        return 'off'
    if r['hob'][name]['received_W']>0:
        return 'heating'
    if n==0 and dist(r,C,PLACES[A])<.02:
        return 'nonmagnetic'
    return 'displaced'


def rack(stage):
    from ..services.bodies import shape,wall
    x,y,z=(-1.1325,.411,.927)
    d=body(stage,RACK,(x,y,z))
    for i in range(12):
        shape(stage,d,'bar%d'%i,(.046*(i-5.5),0,.013),(.018,.244,.014),(.22,.28,.32))
    for i in range(2):
        shape(stage,d,'rail%d'%i,(0,.102*(2*i-1),.003),(.541,.015,.006),(.065,.085,.092))
    p=body(stage,C,(*PLACES[A][:2],.9385),.72+WATER[C]*.001)
    metal=(.54,.217,.102)
    shape(stage,p,'copper',(0,0,.003),(.101,.006),metal)
    wall(stage,p,.096,.005,.046,.005,metal,n=32)
    wall(stage,p,.095,.045,.048,.006,(.62,.66,.68),n=36,contact=False,prefix='steel')
    shape(stage,p,'stem',(-.126,0,.034),(.064,.018,.013),(.42,.41,.40))
    shape(stage,p,'handle',(-.191,0,.036),(.104,.028,.021),(.033,.029,.027))
    h=WATER[C]*1e-6/(math.pi*.095**2)
    shape(stage,p,'water',(0,0,.006+h/2),(.095,h),(.28,.41,.46),alpha=.54,contact=False)


def trivet(stage,n):
    from ..services.bodies import shape
    p=body(stage,TRIVETS[n],(*PLACES[n][:2],.932))
    col=(.038,.199,.186) if n==L else (.47,.11,.045)
    shape(stage,p,'pad',(0,0,.006),(.147,.012),col)
    for i in range(9):
        w=2*math.sqrt(.132**2-(.028*(i-4))**2)
        shape(stage,p,'ridge%d'%i,(0,.028*(i-4),.013),(w,.012,.002),tuple(c*1.4 for c in col))
    for i in range(2 if n==H else 1):
        shape(stage,p,'mark%d'%i,(i*.019,.135,.0125),(.012,.001),(.74,.61,.39),contact=False)


class Action:
    complete=True
    limits=['Bounded external spring loads and private native dial drives. No robot grasp.',
            'Liquid mass loads each rigid vessel. Native Galley equilibrium bulk temperature and evaporation, no free-surface slosh. Clear water uses a volume-matched optical surface with thermal capillary detail.']
    def __init__(self,key,b,spec):
        self.ind=key=='07M'
        self.pans=(A,B) if self.ind else (L,H)
        self.names=(*self.pans,C) if self.ind else self.pans
        self.dials=DIALS[key]
        self.meters={}
        self.pieces=[]
        self.zones=({'induction_'+n:zone(PLACES[n],(.226,.226,.025)) for n in self.pans} if self.ind else
                    {TRIVETS[n]:zone(PLACES[n],(.26,.26,.023)) for n in self.pans})
        if self.ind:
            self.zones[RACK]=zone((-1.1325,.411,.947),(.541,.244,.022))
        self.lamps={}
        self.previous={}
        if self.ind:
            self.limits=self.limits+['Nonmagnetic bare copper pan is excluded from induction coupling. Its water is at ambient temperature. Indicator diagnoses depend on measured dial, alignment and energy. No agent reasoning test.']

    def build(self,stage):
        from ..services.bodies import shape
        from pxr import UsdPhysics as P,UsdGeom as G,Usd
        for n in self.pans:
            v=stage.GetPrimAtPath('/World/'+n)
            wake(v)
            if self.ind:
                from .cookware import hanging_ring
                hanging_ring(stage,v)
            else:
                from .cookware import gas_rim
                gas_rim(stage,v)
            P.MassAPI(v).GetMassAttr().Set(mass(stage,n)+WATER[n]*.001)
        if self.ind:
            rack(stage)
            pose(stage,A,(*READY[:2],READY[2]+.0015))
            pose(stage,B,(*B_OFF[:2],.9385))
            for i,n in enumerate(self.pans):
                x=PLACES[n][0]+.090
                self.meters[n]=Meter(stage,n+'Meter',(x,.555,.940),facing=-1)
                block=body(stage,'Lamp%d'%i,(PLACES[n][0],.475,.937))
                shape(stage,block,'glass',(0,0,.001),(.115,.030,.002),(.010,.015,.018),contact=False)
                for j,(status,rgb) in enumerate([('nonmagnetic',(.96,.05,.021)),('displaced',(.98,.58,.018)),('heating',(.04,.95,.24))]):
                    shape(stage,block,'cup%d'%j,((j-1)*.035,0,.0027),(.010,.0013),(.06,.068,.072),contact=False)
                    lamp=shape(stage,block,'dot%d'%j,((j-1)*.035,0,.0036),(.009,.001),rgb,contact=False)
                    lamp.MakeInvisible()
                    self.lamps[i,status]=lamp
        else:
            for n in self.pans:
                trivet(stage,n)
                self.meters[n]=Meter(stage,n+'Meter',(PLACES[n][0],-1.148,.935),facing=-1)

        cache=G.BBoxCache(Usd.TimeCode.Default(),[G.Tokens.default_,G.Tokens.proxy,G.Tokens.render])
        for n in self.names:
            prim=stage.GetPrimAtPath('/World/'+n)
            bounds=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            self.pieces.append(piece(n,'filled '+n,mass(stage,n)*1000.,bounds.GetSize()))

        self.water=Water(stage,self.names,WATER)

    def initialize(self,t):
        for n in self.pans:
            pot=t.model.pots[n]
            pot.water_g=WATER[n]
            pot.base=pot.handle={H:25.,L:44.}.get(n,22.)
        t.dev.publish()

    def measure(self,t,r):
        levels(t,r,self.dials)
        r['pieces']=self.pieces
        r['zones']=self.zones
        r['water_surface']=VERSION
        r['appliance_revision']='07M-b-open-hangers' if self.ind else '06M-b-clear-water'
        r['hob']={}
        r['metrics']={'vessels':r['hob'],'dials':r['fraction']}
        for i,n in enumerate(self.pans):
            p=t.model.pots[n]
            r['temperature_C'][n]=p.base
            r['hob'][n]=dict(water_g=p.water_g,steam_g=p.steam_g,spill_g=p.escaped_g,
                              received_J=p.heat_J,received_W=p.watts,source_W=t.model.power[i],
                              coupled=t.dev.contacts.get(self.dials[i]),handle_C=p.handle,
                              display_C=self.meters[n].publish(p.base))
        if self.ind:
            r['temperature_C'][C]=22.
            r['incompatible_water_g']=WATER[C]
            r['diagnosis']=[diagnosis(r,i) for i in range(2)]
            r['metrics']['faults']=r['diagnosis']
            r['metrics']['ambient_alloy_pan_water_g']=WATER[C]
            for i,code in enumerate(r['diagnosis']):
                if self.previous.get(i)!=code:
                    for (j,name),lamp in self.lamps.items():
                        if i==j:
                            lamp.MakeVisible() if name==code else lamp.MakeInvisible()
                    self.previous[i]=code

        r['policy_pieces']={}
        r['policy_zones']={}
        r['aliases']=({A:'replacement',B:'displaced',C:'wrong'} if self.ind else {H:'heavy',L:'light'})
        m=r['metrics']
        for i,n in enumerate(self.pans):
            k=('ab'[i] if self.ind else r['aliases'][n])+'_'
            p=r['xyz_m'][n]
            m[k+'offset_mm']=1000.*math.dist(p[:2],PLACES[n][:2])
            m[k+'gap_mm']=1000.*abs(p[2]-PLACES[n][2])
            m[k+'ml']=r['hob'][n]['water_g']
            m[k+'W']=r['hob'][n]['received_W']
            m[k+'J']=r['hob'][n]['received_J']
            m[k+'dial']=r['fraction'][self.dials[i]]
            m[k+'C']=r['temperature_C'][n]
        if self.ind:
            motion=0.
            if t.rows and (any(r['fraction'].values()) or any(t.last['fraction'].values())):
                motion=max(1000.*dist(r,n,t.last['xyz_m'][n]) for n in self.names)
            m.update(wrong_on_zone=int(dist(r,C,PLACES[A])<.013),other_offset_mm=m['b_offset_mm'],
                     wrong_rack_gap_mm=abs(r['xyz_m'][C][2]-PLACES[C][2])*1000.,
                     live_move_mm=motion,min_water_ml=min(m['a_ml'],m['b_ml'],WATER[C]))

    def publish(self,t):
        t.dev.publish()
        self.water.publish(t)

    def view(self,t):
        if self.ind:
            return (-.72,.287,.957),(.03,.71,1.01),69
        return (.278,-1.365,.988),(.04,.79,1.14),74

    def execute(self,t,*,omit_centring=False,heavy_cutoff=82.12):
        a,b=self.dials
        if self.ind:
            t.command(a,.22)
            drive(t,b,.22,'diagnose',40)
            t.mark('faults')
            t.command(a,0.)
            drive(t,b,0.,'isolate',32)
            t.release()
            if (any(t.last['fraction'].values()) or
                    not any(r['diagnosis']==['nonmagnetic','displaced'] for r in t.rows)):
                return
            for n,op,lift in ((C,'reject_pan',.163),(A,'replace_pan',.087),(B,'centre_pot',.061)):
                if n==B and omit_centring:
                    continue
                carry(t,n,(*PLACES[n][:2],PLACES[n][2]+.0022),PADS[n],op,lift,limit=31.)
            t.mark('centred')
            drive(t,a,.72,'near_zone',46)
            drive(t,b,.78,'both_zones',66)
            t.mark('transfer')
            drive(t,a,0.,'far_zone',41)
            drive(t,b,0.,'shutdown',31)
        else:
            t.command(b,1.)
            for i in range(1900):
                th=t.last['temperature_C']
                if th[H]>=72. and a not in t.last['controls']:
                    t.command(a,.81)
                if th[L]>=53.4 and t.last['controls'].get(a,0)>0:
                    t.command(a,0.)
                if th[H]>=heavy_cutoff and t.last['controls'].get(b,0)>0:
                    t.command(b,0.)
                if a in t.last['controls'] and max(t.last['controls'].values())==0:
                    break
                t.tick('synchronise' if th[H]>=72. else 'heavy_first')
            t.command(a,0.)
            drive(t,b,0.,'shutdown',30)
        t.release()
        if not self.ind:
            if any(t.last['fraction'].values()):
                return
            for n in (H,L):
                carry(t,n,(*PLACES[n][:2],PLACES[n][2]+.0022),PADS[n],'trivet_'+n,.078,limit=34.)
            t.tick('simultaneous_hold',111)
            t.mark('off_heat')


# Markings and cookware properties in the public room function/interaction
# descriptors. Recompute using recorded loaded mass, without importing Galley.
# (dry kg, rated W, dry J/kg/K, metal W/m/K)
APPLIANCE={A:(.887,2100.,489.,21.), B:(1.160,1780.,489.,21.),
           L:(.935,2460.,458.,19.), H:(1.123,2250.,403.,206.)}


def energy(rows,n,d,ind):
    dry,rating,cp,k=APPLIANCE[n]
    observed=next(p['mass_g'] for p in rows[0]['pieces'] if p['id']==n)*1e-3-WATER[n]*1e-3
    if abs(observed-dry)>1.e-5:
        return False
    cap=observed*cp
    # No evaporation or lid in either trial. Balance the sensible heat of
    # both metal nodes and all liquid against deposited and lost energy.
    for a,b in zip(rows,rows[1:]):
        tb=a['temperature_C'][n]
        th=a['hob'][n]['handle_C']
        level=b['fraction'][d]
        p=b['hob'][n]
        on=level>.025 and (not ind or bool(p['coupled']))
        if abs(p['source_W']-rating*level*int(on))>.001:
            return False
        transfer=(.08+.003*k)*(tb-th)*.05
        dh=.12*cap*(p['handle_C']-th)
        db=(.88*cap+4.18*WATER[n])*(b['temperature_C'][n]-tb)
        if abs(dh-transfer+.45*(th-22.)*.05)>.0005:
            return False
        if abs(db+transfer+.05*(2.5*(tb-22.)-p['received_W']))>.0005:
            return False
    return True


def score(key,rows):
    ind=key=='07M'
    pair=(A,B) if ind else (L,H)
    ds=DIALS[key]
    start,end=rows[0],rows[-20:]
    out={}
    def off(r):
        return all(r['fraction'][d]==0 and r['raw'][d]<.045 and r['hob'][n]['source_W']==0
                   for d,n in zip(ds,pair))
    out['off_at_finish']=all(off(r) for r in end)
    out['safe_motion']=all(off(r) for r in rows if r.get('load'))
    out['upright']=all(up(r,n)>.96 for r in rows for n in (*pair,C) if n in r['rot'])
    for i,n in enumerate(pair):
        d=ds[i]
        records=[r['hob'][n] for r in rows]
        # Both the incremental power integral and equilibrium energy ledger must agree.
        out['liquid_'+n]=all(abs(p['water_g']-WATER[n])<.01 and p['steam_g']+p['spill_g']<.01 for p in records)
        out['joules_'+n]=all(
            abs(p['received_J']-q['received_J']-.05*p['received_W'])<1e-4 and
            abs(p['received_W']-p['source_W']*(.84 if ind else .48)*(p['coupled']==n))<.001
            for q,p in zip(records,records[1:]))
        out['sensible_heat_'+n]=energy(rows,n,d,ind)
        out['meter_'+n]=all(r['hob'][n]['display_C']==round(r['temperature_C'][n]) for r in rows)
        out['heat_'+n]=consecutive(rows,lambda r:
            r['hob'][n]['received_W']>500 and r['hob'][n]['coupled']==n and
            dist(r,n,(PLACES if ind else GAS)[n])<.018 and impulse(r,n)>.001,34)
        out['move_'+n]=any(held(r,n) and r['xyz_m'][n][2]>(PLACES if ind else GAS)[n][2]+.037 for r in rows)
        out['seat_'+n]=stable(end,n,PLACES[n]) and touched(end,n,'BlackGlassContact' if ind else TRIVETS[n])
    if ind:
        out['fault_geometry']=dist(start,C,PLACES[A])<.012 and dist(start,A,READY)<.012 and dist(start,B,B_OFF)<.012
        out['water_rejected']=all(r['incompatible_water_g']==WATER[C] and r['temperature_C'][C]==22 for r in rows)
        i=first(rows,lambda r:bool(r.get('load')))
        out['low_test']=consecutive(rows[:i],lambda r:
            all(.09<r['fraction'][d]<.34 for d in ds)
            and all(r['hob'][n]['received_W']==0 for n in pair)
            and r['diagnosis']==['nonmagnetic','displaced'] and
            all(impulse(r,n,'BlackGlassContact')>.001 for n in (C,B)),13)
        out['disabled_before_swap']=i>=4 and all(off(r) for r in rows[i-4:i])
        out['indicators']=all(r['diagnosis']==[diagnosis(r,j) for j in range(2)] for r in rows)
        out['reject']=any(held(r,C) and r['xyz_m'][C][2]>1.046 for r in rows) and stable(end,C,PLACES[C]) and touched(end,C,RACK)
        out['dual_transfer']=consecutive(rows,lambda r:all(r['hob'][n]['received_W']>650 for n in pair),40)
        for n,other in (pair,pair[::-1]):
            out['single_'+n]=consecutive(rows,lambda r:r['hob'][n]['received_W']>550 and r['hob'][other]['received_W']==0,16)
            out['gain_'+n]=rows[-1]['temperature_C'][n]-start['temperature_C'][n]>2. and rows[-1]['hob'][n]['received_J']>2600
    else:
        out['residual']=start['temperature_C'][H]<30 and start['temperature_C'][L]>40
        out['staggered']=consecutive(rows,lambda r:r['hob'][H]['received_W']>650 and r['hob'][L]['received_W']==0,60)
        out['both_five_seconds']=len(rows)>101 and all(off(r) and not r.get('load') and
            all(abs(r['temperature_C'][n]-target)<=3 and dist(r,n,PLACES[n])<.012 and
                impulse(r,n,TRIVETS[n])>.001 for n,target in ((L,52),(H,80))) for r in rows[-101:])
    return out
