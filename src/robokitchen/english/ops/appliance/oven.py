"""Native oven door and heater, grip-loaded trays, measured support conductance."""
from __future__ import annotations

import math
import numpy as np
from .common import fixed,shifted
from .common import (body,carry,consecutive,dist,drive,first,grasp,held,impulse,let_go,
                     levels,stable,touched,travel,up)
from .readout import Meter
from .common import piece,zone

UP='UpperGrid'
LO='LowBake'
HI='HighBake'
LEFT,RIGHT='LeftRunner','RightRunner'
MEAL='HotSupper'
EMPTY='ColdDish'
DAMP,DRY='DampPad','CorkPad'
GRIP=(.120,.031,.021)
TRAY09={LO:(-.744,.076,.915),HI:(-.718,.256,.915)}
FINAL09={LO:(0.,.318,.4215),HI:(0.,.334,.619)}
GRID=(0.,.339,.604)
TRAY10={MEAL:(1.44,.324,.5195),EMPTY:(.757,.364,.915),DAMP:(.456,-.114,.915)}
FINAL10={MEAL:(.759,.112,.930),EMPTY:(1.44,.324,.5195),DAMP:(.255,-.49,.915)}
C_HOT=1540.
C_COLD=194.
RACK_CAP=640.
AIR_CAP=3100.
DOOR={'09M':'Door','10M':'Roaster'}
AIR_BAND=(175.,185.)
RACK_BAND=(160.,185.)


def tray(stage,n,p):
    from ..services.bodies import shape
    from pxr import UsdGeom as G,Gf
    hot=n==MEAL
    c=(.225,.236,.277) if n in (LO,MEAL) else (.49,.528,.53)
    x=body(stage,n,(*p[:2],p[2]+.0015),.780 if hot else .285)
    shape(stage,x,'enamel',(0.,0.,.002),(.211,.150,.004),c)
    for j,s in enumerate((-1,1)):
        shape(stage,x,'side%d'%j,(.103*s,0.,.014),(.005,.15,.024),c)
        shape(stage,x,'rim%d'%j,(0.,.0725*s,.014),(.206,.005,.024),c)
        col=(.375,.045,.021) if n in (LO,MEAL) else (.032,.146,.179)
        shape(stage,x,'grip%d'%j,(.119*s,0,.021),(.030,.088,.016),col)
        for k in range(7):
            shape(stage,x,'ridge%d_%d'%(j,k),(.119*s,(k-3)*.012,.029),(.022,.005,.002),tuple(1.6*r for r in col),contact=False)
    if hot:
        shape(stage,x,'potato_gratin',(0.,0.,.011),(.193,.131,.014),(.613,.341,.101))
        for i in range(24):
            chip=G.Sphere.Define(stage,x.GetPath().AppendChild('bake%02d'%i))
            chip.CreateRadiusAttr(.014)
            chip.AddTranslateOp().Set(Gf.Vec3d((i%6-2.5)*.031,(i//6-1.5)*.032,.018))
            chip.AddScaleOp().Set(Gf.Vec3f(1.1,.91,.38+.12*(i%2)))
            chip.CreateDisplayColorAttr([(.589+.15*math.sin(11*i),.236+.16*math.sin(i),.035)])
    return x


def preheat_setup(stage):
    from ..services.bodies import shape
    for j,n in enumerate((LEFT,RIGHT)):
        x=body(stage,n,((j*2-1)*.334,.331,.598))
        shape(stage,x,'rail',(0.,0.,0.),(.036,.467,.012),(.32,.33,.35))
        shape(stage,x,'stop',(0.,.224,.018),(.036,.008,.024),(.32,.33,.35))
    x=body(stage,UP,(0.,.224,.6055),.862)
    for i in range(2):
        shape(stage,x,'runner%d'%i,((i*2-1)*.328,0.,.0075),(.020,.412,.015),(.31,.34,.36))
    for j in range(17):
        shape(stage,x,'slat%d'%j,(0.,.025*(j-8),.0105),(.644,.007,.009),(.54,.56,.58))
    for child in stage.GetPrimAtPath('/World/Cooker').GetChildren():
        if child.GetName().startswith(('DisplaySeg','DisplayRun')):
            child.SetActive(False)


def heat_setup(stage):
    from ..services.bodies import shape
    for n,p,color in ((DAMP,TRAY10[DAMP],(.04,.115,.18)),(DRY,(*FINAL10[MEAL][:2],.915),(.367,.203,.111))):
        x=body(stage,n,(*p[:2],.916 if n==DAMP else .915),.165 if n==DAMP else None)
        shape(stage,x,'mat',(0.,0.,.0075),(.242 if n==DAMP else .286,.174,.015),color)
        for i in range(10):
            shape(stage,x,'rib%d'%i,((i-4.5)*.023,0.,.015),(.005,.168,.0004),tuple(v*1.29 for v in color),contact=False)
        if n==DAMP:
            for j in range(12):
                shape(stage,x,'drop%d'%j,(.064*math.sin(13*j),.061*math.cos(5*j),.0156),(.004+j*.0009,.001),(.154,.292,.378),contact=False,alpha=.53)


def seated(r,n):
    return dist(r,n,FINAL09[n] if n in FINAL09 else FINAL10[n])<.022 and up(r,n)>.987


def rack(r):
    return dist(r,UP,GRID)<.017 and up(r,UP)>.997 and all(impulse(r,UP,n)>.001 for n in (LEFT,RIGHT))


def on_rack(r,n):
    if n in (LO,HI):
        return seated(r,n) and impulse(r,n,UP if n==HI else 'Rack_shape')>.001
    return dist(r,n,TRAY10[MEAL])<.022 and sum(v for pair,v in r['contacts_Ns'].items()
                           if n in pair.split('/') and any(m.startswith('Round') for m in pair.split('/')))>.001


def transfer(temp,air,metal,inside,seat,capacity):
    """Explicit Euler energy exchange. 50 ms timestep and SI J, W, K."""
    wall=(air if inside else 22.)
    convection=.05*(2.6 if inside else 1.35)*(wall-temp)
    conduction=.05*5.3*(metal-temp) if seat else 0.
    return temp+(convection+conduction)/capacity,convection,conduction


class Action:
    complete=True
    limits=['External spring load on loose paired oven clips, tray raised by lip contact. No hand grasp.',
            'Native door and oven dial actuators. Two-node native oven with tray convection and measured rack contact exchange.']
    def __init__(self,key,b,spec):
        self.hot=key=='10M'
        self.door=DOOR[key]
        self.trays=(MEAL,EMPTY) if self.hot else (LO,HI)
        self.names=(*self.trays,self.door,DAMP if self.hot else UP,*(n+'Mitts' for n in self.trays))
        self.temp={n:81. if n==MEAL else 22. for n in self.trays}
        self.front=39. if self.hot else 22.
        self.steam=9. if self.hot else 0.
        self.lost=0.
        self.indicator=None
        self.meters=[]
        self.pieces=[piece(n,'loaded gratin tray' if n==MEAL else 'empty enamel tray',780. if n==MEAL else 285.,(.268,.150,.030))
                     for n in self.trays]
        if self.hot:
            self.pieces.append(piece(DAMP,'wet trivet',165.,(.242,.174,.016)))
            self.zones={DRY:zone(FINAL10[MEAL],(.286,.174,.045)),'HotRail':zone(TRAY10[MEAL],(.641,.448,.211))}
        else:
            self.pieces.append(piece(UP,'sliding oven rack',862.,(.676,.412,.015)))
            self.zones={'Upper':zone(FINAL09[HI],(.644,.408,.130)),'Lower':zone(FINAL09[LO],(.670,.465,.180))}
        self.x=1.44 if self.hot else 0.
        self.limits=self.limits+(
            ['Humidity indicator measures the fraction of a 12 g excess vapour scale. Moisture is a conserved lumped excess vapour inventory. Meal stays in its tray. No food rearrangement or splashing.']
            if self.hot else
            ['The cold upper rack rides new session-only rails. Marked bands chosen here are 175–185 °C air and 160–185 °C steel.'])

    def build(self,stage):
        from ..services.bodies import shape
        (heat_setup if self.hot else preheat_setup)(stage)
        self.fixed=(fixed(stage,DRY,*('DropIn/Round'+str(i) for i in range(36,58)))
                    if self.hot else fixed(stage,'Cooker/Rack_shape'))
        for n in self.trays:
            tray(stage,n,(TRAY10 if self.hot else TRAY09)[n])
            clips(stage,n,(TRAY10 if self.hot else TRAY09)[n])
        y,z=(.031,.810) if self.hot else (-.018,.832)
        for n,s,col in (('Air',1,(1.,.41,.05)),('Metal',-1,(.063,.84,1.))):
            self.meters.append(Meter(stage,n+'Read',(self.x,y,z+.016*s),scale=.467,up=False,color=col))
        if self.hot:
            # Real geometry on the free part of the native fascia. The
            # cyan percent is the excess-vapour gauge, not psychrometric RH.
            # The lower green channel is the cold serving tray temperature.
            self.vapor_display=Meter(stage,'VaporRead',(self.x-.083,y,z+.016),scale=.467,
                                     up=False,color=(.149,.742,1.),suffix='%')
            self.tray_display=Meter(stage,'ServeRead',(self.x-.083,y,z-.016),scale=.467,
                                    up=False,color=(.179,.947,.52))
            from pxr import UsdLux,Gf
            lamp=UsdLux.SphereLight.Define(stage,'/World/OvenShelfLED')
            lamp.AddTranslateOp().Set(Gf.Vec3d(self.x-.214,.160,.711))
            lamp.CreateRadiusAttr(.034)
            lamp.CreateColorAttr(Gf.Vec3f(1.,.843,.671))
            self.shelf_light=lamp.CreateIntensityAttr(0.)
        housing=body(stage,'Indicators',(self.x+.064,y,z))
        shape(stage,housing,'bezel',(0,0,0),(.039,.004,.064),(.026,.035,.043),contact=False)
        self.lamps={}
        if not self.hot:
            shape(stage,housing,'powerPort',(0.,-.003,0.),(.021,.001,.009),(.079,.088,.097),contact=False)
            power=shape(stage,housing,'power',(0.,-.004,0.),(.019,.001,.007),(.981,.183,.011),contact=False)
            power.MakeInvisible()
            self.lamps['power']=power
        for i,n in enumerate(('air','steel')):
            shape(stage,housing,'port'+n,(0,-.003,.016*(1-i*2)),(.020,.001,.012),(.074,.094,.103),contact=False)
            led=shape(stage,housing,n,(0,-.004,.016*(1-i*2)),(.019,.001,.011),(.04,.92,.36) if n=='steel' or not self.hot else (.88,.20,.06),contact=False)
            led.MakeInvisible()
            self.lamps[n]=led

    def initialize(self,t):
        if self.hot:
            t.model.oven_C,t.model.rack_C=154.,136.
        self.previous={}

    def publish(self,t):
        t.dev.publish()
        if self.hot:
            self.shelf_light.Set(330. if t.last['metrics']['door_deg']>4. else 0.)

    def measure(self,t,r):
        levels(t,r,(self.door,'Bake'))
        m=t.model
        x=r['fraction'][self.door]
        q={}
        if t.rows:
            # Galley has already evolved air, rack, and door loss for this 50 ms.
            air,metal=m.oven_C,m.rack_C
            for n in self.trays:
                p=r['xyz_m'][n]
                inside=abs(p[0]-self.x)<.224 and .086<p[1]<.495 and .20<p[2]<.722
                value,conv,cond=transfer(self.temp[n],air,metal,inside,on_rack(r,n),C_HOT if n==MEAL else C_COLD)
                self.temp[n]=value
                if inside:
                    m.oven_C-=conv/AIR_CAP
                m.rack_C-=cond/RACK_CAP
                q[n]={'conv_J':conv,'contact_J':cond,'inside':inside}
            self.front+=.05*((m.oven_C-self.front)*.012+(22.-self.front)*.037)
            vent=self.steam*(1-math.exp(-.05*x*.245))
            self.steam-=vent
            self.lost+=vent
        r['temperature_C'].update(self.temp)
        r['temperature_C'][self.door]=self.front
        if not self.hot:
            r['temperature_C'][UP]=m.rack_C
        if self.hot:
            r['temperature_C'][DAMP]=22.
            r['temperature_C'][DRY]=22.
        r['oven']=dict(air_C=m.oven_C,rack_C=m.rack_C,electric_J=m.oven_J,steam_g=self.steam,
                        vented_g=self.lost,exchange=q,
                        display_C=[meter.publish(v) for meter,v in zip(self.meters,(m.oven_C,m.rack_C))])
        states=([self.steam>.95,m.rack_C>=72.] if self.hot else
                [AIR_BAND[0]<=m.oven_C<=AIR_BAND[1],RACK_BAND[0]<=m.rack_C<=RACK_BAND[1]])
        r['oven']['lights']=states
        r['pieces']=self.pieces
        r['zones']=self.zones
        r['metrics']={'appliance':r['oven'],'controls_measured':r['fraction']}
        r['xyz_m'].update(self.fixed)
        measurements(t,r,self.hot)
        if self.hot:
            r['appliance_revision']='10M-b-vapor-panel'
            r['oven']['display_vapor_pct']=self.vapor_display.publish(r['metrics']['humidity_pct'])
            r['oven']['display_service_C']=self.tray_display.publish(r['temperature_C'][EMPTY])
        r['oven']['powered']=r['metrics']['heater_W']>0.
        states=list(states)
        if not self.hot:
            states.append(r['oven']['powered'])
        for n,state in zip(('air','steel','power'),states):
            if self.previous.get(n)!=state:
                self.lamps[n].MakeVisible() if state else self.lamps[n].MakeInvisible()
                self.previous[n]=state

    def view(self,t):
        phase=t.last['phase']
        if self.hot:
            if phase=='move_damp':
                return (.611,.014,.920),(.424,-.849,.596),68.
            if phase in ('remove_meal','load_'+EMPTY):
                n=MEAL if phase=='remove_meal' else EMPTY
                x,y,z=t.last['xyz_m'][n]
                # Follow the moving tray through the doorway, then up to
                # the counter. Keep the eye outside the whole door sweep.
                high=float(np.clip((z-.600)/.250,0.,1.))
                return (x,y,z+.021),(-.111+.278*high,-.989+.128*high,.207+.323*high),58.
            if phase in ('vent','coast','residual'):
                return (self.x,.138,.671),(.083,-.780,.161),55.
        if phase in ('preheat','recover','vent','coast','residual'):
            return (self.x,.018,.750),(.096,-.596,.055),52.
        if phase in ('idle','reset','move_damp','free_hold'):
            return (self.x-.313,.019,.652),(-.104,-1.056,.465),75.
        return (self.x,.08,.536),(-.218,-.890,.272),72.

    def route(self,t,n,out=False):
        """Reach the low rail past the open door lip before descending."""
        target=(FINAL10 if self.hot else FINAL09)[n]
        base=(TRAY10 if self.hot else TRAY09)[n]
        high=target if out else base
        low=base if out else target
        mid=.596 if self.hot else (.667 if n==HI else .551)
        pts=[(*high[:2],1.072),(high[0],-.252,1.072),(self.x,-.257,1.072),(self.x,-.257,mid),
             (self.x,.016,mid),(self.x,.020,low[2]+.034),(*low[:2],low[2]+.034)]
        grasp(t,n+'Mitts',GRIP,24.)
        t.grip.payload_kg=.780 if n==MEAL else .285
        t.grip.virtual_payload=False
        phase='remove_meal' if out else 'load_'+n
        for p in reversed(pts) if out else pts:
            travel(t,phase,p,speed=.614)
        travel(t,phase,target,speed=.30)
        let_go(t,phase)
        t.mark('seat_'+n)

    def execute(self,t,*,warm_limit=790,heat_limit=9000):
        if self.hot:
            carry(t,DAMP,FINAL10[DAMP],(.077,.064,.007),'move_damp',.086)
            drive(t,self.door,1.,'open',43)
            self.route(t,MEAL,True)
            drive(t,self.door,.31,'vent',30)
            for _ in range(530):
                if self.steam<=.95:
                    break
                t.tick('vent')
            t.mark('humidity')
            if self.steam>.95 or t.model.rack_C<72.:
                return
            drive(t,self.door,1.,'reopen',38)
            self.route(t,EMPTY)
            drive(t,self.door,0.,'seal',41)
            t.release()
            for _ in range(warm_limit):
                if self.temp[EMPTY]>=43.:
                    break
                t.tick('residual')
        else:
            drive(t,self.door,1.,'inspect',46)
            grasp(t,UP,(.301,.143,.008),28.)
            travel(t,'engage_rails',(0.,.224,.625))
            travel(t,'engage_rails',(0.,GRID[1],.625))
            travel(t,'engage_rails',GRID)
            let_go(t,'engage_rails',14)
            t.mark('rails')
            if not rack(t.last):
                t.warnings.append('runner contact failed')
                return
            drive(t,self.door,0.,'close_cold',41)
            if t.last['fraction'][self.door]:
                return
            for phase in ('preheat','recover'):
                old_rate=t.record_rate
                try:
                    # Preserve a common camera budget for both mechanical loads.
                    t.record_rate=min(.105,old_rate)
                    for i in range(heat_limit):
                        if t.model.oven_C>=180. and t.model.rack_C>=163.:
                            break
                        if i%10==0:
                            t.command('Bake',min(1.,max(0.,.435+.095*(182.-t.model.oven_C))))
                        t.tick(phase)
                finally:
                    t.record_rate=old_rate
                drive(t,'Bake',0.,'off_'+phase,29)
                t.mark(phase+'_temperature')
                if not all(t.last['oven']['lights']):
                    return
                if phase=='preheat':
                    drive(t,self.door,1.,'load_open',42)
                    self.route(t,LO)
                    self.route(t,HI)
                    drive(t,self.door,0.,'seal',41)
                    if t.last['fraction'][self.door]:
                        return
            t.release()
        t.tick('coast',1 if warm_limit<=4 else 25)


def check_exchange(rows,key,trays):
    """Reconstruct energy and venting from measured door angle and support.

    Independent of commanded set-points, the script phase and the native
    thermal integrator. All rates are in W, capacity in J/K and mass in g.
    """
    center=1.44 if key=='10M' else 0.
    for a,b in zip(rows,rows[1:]):
        prev,cur=a['oven'],b['oven']
        air,steel=prev['air_C'],prev['rack_C']
        opened=b['fraction'][DOOR[key]]
        watts=2900.*b['fraction']['Bake'] if air<265. else 0.
        if abs(cur['electric_J']-prev['electric_J']-.05*watts)>.001:
            return False
        if abs(cur['steam_g']-prev['steam_g']*math.exp(-.05*opened*.245))>1.e-5:
            return False
        # Native air-to-steel radiative and conductive exchange.
        pair=.05*(5.*(air-steel)+.78*5.67e-8*.28*((air+273.15)**4-(steel+273.15)**4))
        air+=((watts-(8.+125.*opened)*(air-22.))*.05-pair)/3100.
        steel+=pair/640.
        air_cost,steel_cost=0.,0.
        for n in trays:
            x,y,z=b['xyz_m'][n]
            inside=abs(x-center)<.224 and .086<y<.495 and .20<z<.722
            ledger=cur['exchange'][n]
            t=a['temperature_C'][n]
            dq=.05*(2.6*(air-t) if inside else 1.35*(22.-t))
            dg=.05*5.3*(steel-t) if on_rack(b,n) else 0.
            if inside!=ledger['inside'] or abs(dq-ledger['conv_J'])>.001 or abs(dg-ledger['contact_J'])>.001:
                return False
            air_cost+=dq if inside else 0.
            steel_cost+=dg
        if abs((air-cur['air_C'])*3100.-air_cost)>.001 or abs((steel-cur['rack_C'])*640.-steel_cost)>.001:
            return False
    return True


def score(key,rows):
    hot=key=='10M'
    d=DOOR[key]
    z=rows[-20:]
    trays=(MEAL,EMPTY) if hot else (LO,HI)
    target=FINAL10 if hot else FINAL09
    out=dict(
        measured_exchange=check_exchange(rows,key,trays),
        meters=all(r['oven']['display_C']==[round(r['oven'][k]) for k in ('air_C','rack_C')] for r in rows),
        safe_heat=all(r['fraction'][d]==0 or r['fraction']['Bake']==0 for r in rows),
        seal=all(r['raw'][d]<.042 and r['raw']['Bake']<.045 for r in z),
        opened=max(r['fraction'][d] for r in rows)>.88,
        release=all(no.get('load') is None for no in z))
    for n in trays:
        out['grips_'+n]=consecutive(rows,lambda r:held(r,n+'Mitts') and r['xyz_m'][n][2]>1.020 and
              impulse(r,n,n+'Mitts')>.012 and r['load']['peak_N']>1.,7) and not any(held(r,n) for r in rows)
        out['clear_'+n]=all(up(r,n)>.963 and impulse(r,n,d)<.006 for r in rows)
        out['stable_'+n]=stable(z,n,target[n]) and (touched(z,MEAL,DRY) if n==MEAL else all(on_rack(r,n) for r in z))
        out['enthalpy_'+n]=all(abs((b['temperature_C'][n]-a['temperature_C'][n])*(C_HOT if n==MEAL else C_COLD)-
            sum(b['oven']['exchange'][n][k] for k in ('conv_J','contact_J')))<1e-4 and
            (on_rack(b,n) or b['oven']['exchange'][n]['contact_J']==0.)
            for a,b in zip(rows,rows[1:]))
    if hot:
        if rows[0].get('appliance_revision')=='10M-b-vapor-panel':
            out['vapor_panel']=all(r['oven']['display_vapor_pct']==round(100.*r['oven']['steam_g']/12.)
                and r['oven']['display_service_C']==round(r['temperature_C'][EMPTY]) for r in rows)
        meal=first(rows,lambda r: held(r,MEAL+'Mitts'))
        load=first(rows,lambda r: held(r,EMPTY+'Mitts'))
        out.update(
            hot_meal_first=rows[0]['temperature_C'][MEAL]>=70 and meal<load<len(rows) and
              any(on_rack(r,MEAL) for r in rows[1:meal]) and touched(rows[meal:load],MEAL,DRY),
            no_reheat=all(r['oven']['electric_J']==0 and r['raw']['Bake']<.045 for r in rows),
            dry=not touched(rows,MEAL,DAMP) and stable(z,DAMP,target[DAMP]) and touched(z,DAMP)
                and any(held(r,DAMP) for r in rows[:meal]) and dist(rows[meal],DAMP,target[DAMP])<.015,
            vent=consecutive(rows[meal:load],lambda r:.13<r['fraction'][d]<.68,12) and
                rows[0]['oven']['steam_g']>8 and all(abs(r['oven']['steam_g']+r['oven']['vented_g']-9)<1e-5 for r in rows)
                and all(r['oven']['steam_g']<=.95 for r in rows[load:]),
            warm=rows[0]['temperature_C'][EMPTY]<25 and rows[load]['oven']['rack_C']>=72
                and min(r['temperature_C'][EMPTY] for r in z)>40 and
                sum(r['oven']['exchange'][EMPTY]['contact_J'] for r in rows[1:])>1600)
    else:
        power=first(rows,lambda r:r['fraction']['Bake']>.05)
        low=first(rows,lambda r:held(r,LO+'Mitts'))
        high=first(rows,lambda r:held(r,HI+'Mitts'))
        def in_band(r):
            return AIR_BAND[0]<=r['oven']['air_C']<=AIR_BAND[1] and RACK_BAND[0]<=r['oven']['rack_C']<=RACK_BAND[1]
        out.update(
            engage_cold=dist(rows[0],UP,GRID)>.08 and any(held(r,UP) and r['oven']['air_C']<27 for r in rows[:power])
                and all(rack(r) for r in rows[power:]),
            two_levels=power<low<high<len(rows) and all(rows[0]['temperature_C'][n]<25 for n in trays)
                and any(on_rack(r,LO) for r in rows[low:high]),
            preheated=consecutive(rows[power:low],lambda r:in_band(r) and r['raw'][d]<.04,12),
            lost_heat=any(r['oven']['air_C']<170 for r in rows[low:high]),
            recovered=consecutive(rows[high:],lambda r:r['fraction']['Bake']>.5 and all(on_rack(r,n) for n in trays),20)
                and all(in_band(r) for r in z))
    return out


def measurements(t,r,hot):
    """Policy fields are calculated from the measured geometry, joints and loads."""
    from .common import policy,tilt,clearance,gap
    o=r['oven']
    xyz=r['xyz_m']
    names=(MEAL,EMPTY) if hot else (LO,HI)
    first,second=names
    alias=('hot_tray','service_tray') if hot else ('tray_a','tray_b')
    r['aliases']=dict(zip(names,alias))
    r['policy_pieces']={a:policy('tray',src,780. if n==MEAL else 285.,(.268,.150,.030))
                        for n,a,src in zip(names,alias,('meal','serving') if hot else ('tray1','tray2'))}
    # Raw body origins are the undersides of the enamel trays.
    for n,a in zip(names,alias):
        xyz[a]=shifted(r,n,(0.,0.,.015))
    g=r.get('load') or {}
    force=g.get('peak_N',0.)
    r['aliases'][first+'Mitts']='grips'
    drive=sum(impulse(r,n,n+'Mitts')/.05 for n in names if held(r,n+'Mitts'))
    max_tilt=max(tilt(r,n) for n in names)
    db=DOOR[t.key]
    span=abs(t.dev.joints[db][3])
    m=r['metrics']
    m.update(grip_N=drive,heater_W=2900.*r['fraction']['Bake'],rack_C=o['rack_C'],
             door_deg=r['raw'][db]*span,unprotected_hot_N=force if g.get('body') in names else 0.,
             gasket_gap_mm=gap(r['raw'][db],span,.56))
    if hot:
        r['aliases'].update({DAMP:'damp_pad',DRY:'dry_pad'})
        r['contact_aliases']={'Round'+str(i):['rack','service_spot'] for i in range(36,58)}
        r['policy_zones']={'rack':[.640,.450,.226],'service_spot':[.640,.450,.226],'dry_pad':[.286,.174,.045]}
        xyz['rack']=xyz['service_spot']=[1.44,.324,.6325]
        xyz['dry_pad']=[.759,.112,.9525]
        m.update(meal_C=r['temperature_C'][MEAL],tray_C=r['temperature_C'][EMPTY],damp_g=5.,
                 humidity_pct=100.*o['steam_g']/12.,damp_pad_offset_mm=1000.*dist(r,DAMP,TRAY10[DAMP]),
                 hot_gap_mm=clearance(r,MEAL,FINAL10[MEAL]),rack_clearance_mm=clearance(r,EMPTY,FINAL10[EMPTY]),
                 service_gap_mm=clearance(r,EMPTY,FINAL10[EMPTY]),max_tray_tilt_deg=max_tilt,
                 dry_pad_g=0.,hot_damp_N=impulse(r,MEAL,DAMP)/.05)
    else:
        r['aliases'].update({UP:'rack','Rack_shape':'level_a'})
        r['contact_aliases']={UP:['level_b']}
        r['zone_members']={'level_b':[HI]}
        r['policy_zones']={'level_a':[.666,.459,.175],'level_b':[.643,.402,.130]}
        xyz['rack']=xyz[UP]
        xyz['level_a']=[0.,.315,.509]
        xyz['level_b']=[xyz[UP][0],xyz[UP][1],xyz[UP][2]+.080]
        lock=max(0.,min(33.,1000.*(xyz[UP][1]-.300)))
        m.update(air_C=o['air_C'],left_rail_mm=lock if impulse(r,UP,LEFT)>0 else 0.,
                 right_rail_mm=lock if impulse(r,UP,RIGHT)>0 else 0.,
                 trays_inside=sum(abs(xyz[n][0])<.195 and .085<xyz[n][1]<.490 and .245<xyz[n][2]<.692 for n in names),
                 max_tilt_deg=max_tilt,tray_spacing_mm=1000.*(abs(xyz[LO][2]-xyz[HI][2])-.030))


def clips(stage,n,p):
    """One loose steel-and-silicone yoke per tray. Lift by lower lip contact."""
    from ..services.bodies import shape
    owner=body(stage,n+'Mitts',(*p[:2],p[2]+.0015),.374)
    c=(.177,.092,.052)
    metal=(.333,.353,.375)
    for i,s in enumerate((-1.,1.)):
        x=s*.123
        shape(stage,owner,'under%d'%i,(x,0.,.007),(.026,.079,.006),metal)
        shape(stage,owner,'cover%d'%i,(x,0.,.035),(.026,.079,.006),c)
        shape(stage,owner,'spring%d'%i,(s*.140,0.,.021),(.006,.086,.034),c)
        for j,d in enumerate((-1.,1.)):
            shape(stage,owner,'stop%d%d'%(i,j),(x,d*.050,.021),(.032,.006,.028),c)
        shape(stage,owner,'band%d'%i,(s*.140,0.,.040),(.007,.123,.005),metal)
    shape(stage,owner,'bridge',(0.,0.,.040),(.286,.014,.005),metal)
