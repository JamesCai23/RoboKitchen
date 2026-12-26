"""01C1 B: utensil-only external loads, measured stirring, pour and residual heat."""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from robokitchen.english.cook.bodies import Part,ring
from .material import N,R,CUP,SPOON,PLATE,PAN,FOOD,LOT,MASS,composition,Material
from .geometry import particle,cup,spoon
from .utensil import Guide
from .skin import draw

BUTTER_CUP = 'ENMilkPan'


def entry_lane(xy):
    candidates=np.arange(72)*np.pi/36
    u=np.stack((np.cos(candidates),np.sin(candidates)))
    along=xy@u
    cross=abs(xy@np.stack((-u[1],u[0])))
    best=(-np.inf,0.,-.082)
    for start in (-.082,-.064,-.046,-.028,-.010):
        gap=np.hypot(np.maximum(0,abs(along-start)-.026),np.maximum(0,cross-.031))
        blocked=(gap<.009).sum(0)
        ahead=(along>start+.026)&(along<.114)&(cross<.027)
        score=ahead.sum(0)-6*blocked+np.minimum(.015,gap.min(0))*35
        j=int(np.argmax(score))
        if score[j]>best[0]:
            best=(score[j],candidates[j],start)
    return best[1:]


def parts():
    return [Part(name,float(g),R if i<N else .0126,2*R if i<N else .0252,
                 (1.,.65,.13) if i<21 else (1.,.96,.85) if i<N else (1.,.89,.45),
                 'mixture' if i<N else 'butter') for i,(name,g) in enumerate(zip(FOOD,composition().sum(1)))]


class Eggs:
    limits = [
        'Eggs start cracked. Cream and salt start separately distributed in the mixing vessel.',
        '38 rolling liquid parcels approximate the wet phase. Measured relative flow drives local mixing.',
        'Surface thickness comes from local mass. Subgrid shear, wetting and coagulation are reduced-order.',
        'Fixed collision radii do not model fracture or film adhesion. No autonomous robot claim.',
    ]
    tools = [CUP,BUTTER_CUP,SPOON,PAN,PLATE]
    plate = PLATE

    def __init__(self,spec,version="B"):
        self.version = version
        self.strict = version in ("C","D","E","F")
        self.broad = version in ("D","E","F")
        self.cradle = version in ("E","F")
        self.gather = version=="F"
        import os
        self.capture_revision=os.getenv('EN_EGG_CAPTURE') or version
        self.fast=self.capture_revision=='H'
        self.last_touch=None
        self.seated_at=None
        self.tools = list(type(self).tools)
        if self.cradle:
            self.tools.append('ENRest')
        self.spec = spec
        self.parts = parts()
        self.mat = Material(self.strict)
        self.rules = _recipe_rules()['01C1']
        self.spec['mass_g'] = float(MASS.sum())
        self.spec['groups'][0]['mass_g'] = 8.
        self.spec['groups'].append(dict(name='salt',mass_g=.4,add_s=0,cut=False))
        self.spec['assumption'] = 'Two 55 g egg contents. Six 15 ml spoons at 1 g/ml. Recipe policy controls butter and salt.'

    def install(self,stage,k,usd_only):
        from pxr import Gf
        from ....scenes.kitchen.live import pose
        if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
            raise RuntimeError('wet fixtures require session layer')
        stage.GetPrimAtPath('/World/knife').GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.089,.511,.9255))
        if self.strict:
            # Start the empty serving bowl on the front counter. The old site
            # is under panel_0486 at 1.452 m, in the loaded handle sweep.
            stage.GetPrimAtPath('/World/'+PLATE).GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.966,.187,.911))
        board = pose(stage.GetPrimAtPath('/World/board'))[0]
        self.initial = board+[-.029,-.032,.038]
        self.scale = 1.33 if self.strict else 1.
        friction = .03 if self.strict else .18
        self.rest = board+[.132,-.049,.033]
        self.fat = board+[-.151,.096,.038]
        cup(stage,CUP,self.initial,usd_only,self.scale)
        cup(stage,BUTTER_CUP,self.fat,usd_only)
        if self.cradle:
            # Keep the paddle upright in a real weighted rest. It used to
            # fall onto the unoccupied mixing station during the jug pour.
            base=board+[.147,-.042,.038]
            cup(stage,'ENRest',base,usd_only,.86,.78)
            self.rest=base+[0.,0.,.0013]
            from .geometry import brushed_steel
            brushed_steel(stage)
        spoon(stage,SPOON,self.rest,usd_only,broad=self.broad)
        for j in range(2):
            xy = np.vstack([[0.,0.],ring(6,.018,math.pi*j/6),ring(12,.036,math.pi*j/12)])
            for i,offset in enumerate(xy):
                p = self.parts[j*19+i]
                particle(stage,p,self.initial+[*offset,.009+j*.017],usd_only,friction)
        particle(stage,self.parts[-1],self.fat+[0,0,.014],usd_only,friction)

    def paint(self,t):
        return draw(t)

    def audio_sources(self,t,row):
        from robokitchen.english.cook.sound import measured
        # Do not excite a wet source on a dry spoon or curd-only contact.
        if self.mat.in_cup[:-1].any():
            return measured(t,row,tool=SPOON,vessel=CUP,wet=np.flatnonzero(self.mat.in_cup[:-1]))
        wet=np.flatnonzero(self.mat.pan[:-1]&(self.mat.coag<.64))
        return measured(t,row,tool=SPOON,vessel=PAN,wet=wet)

    def measurements(self,t):
        return dict(task_id='01C1',variant='B',revision=self.version,capture_revision=self.capture_revision,recipe_url=self.rules['source']['recipe_url'],
                    inputs=[dict(lot,mass_g=float(mass)) for lot,mass in zip(self.rules['lots'],MASS)],
                    outputs=self.mat.outputs(),lot_ids=LOT,ingredient_piece_g=dict(zip(FOOD,composition())),
                    final_lot_g=dict(zip(FOOD,self.mat.lots)),tools=self.tools,
                    assisted_bodies=[CUP,BUTTER_CUP,SPOON,PAN],contact_particles=N+1)

    def respond(self,t,row):
        pan = t.k.live.pans[PAN]
        c,r = t.k.read(PAN)
        all_ids = {}
        for i,(p,x) in enumerate(zip(self.parts,row['pieces'])):
            if '/'.join(sorted((p.name,PAN))) in row['contacts_Ns']:
                xy = ((np.asarray(x['xyz'])-c)@r)[:2]
                dsq = ((pan.xyz[:,:2]-xy)**2).sum(1)
                idx = np.flatnonzero(dsq < .016**2)
                if not len(idx):
                    idx = np.array([dsq.argmin()])
                all_ids[i] = idx
                x['input_C'] = float(pan.T[idx].mean())
        joules = self.mat.step(self.parts,row)
        if self.fast:
            sig=row['food_signals']
            if self.seated_at is None and sig['egg_pan_frac']>=.90:
                self.seated_at=row['t']
            if sig['egg_pan_frac']>=.85 and sig['spoon_contact_N']>.05:
                self.last_touch=row['t']
        for i,idx in all_ids.items():
            pan.T[idx] -= joules[i]/len(idx)/pan.cap[idx]
        if self.gather:
            q=np.array([p['xyz'][:2] for p in row['pieces'][:-1]])-np.asarray(row['pan_xyz'])[:2]
            radius=np.linalg.norm(q,axis=1)
            row['pan_distribution']=dict(central_parcels=int(((radius<.055)&self.mat.pan[:-1]).sum()),
                                          supported_parcels=int(self.mat.pan[:-1].sum()))
        row['mix_xyz'] = (np.asarray(row['prep_xyz'])+[0,0,.043]).tolist()
        row['butter_xyz'] = (t.pos(BUTTER_CUP)+[0,0,.04]).tolist()

    @staticmethod
    def tool(t):
        return Guide(t,SPOON,.037,[-.013,0,.062],[.022,.019,.094],2.9)

    def route(self,t,g,end,phase,height=1.23):
        points = [np.array([*g.pos[:2],height])]
        if (g.pos[0] < -1.1)!=(end[0] < -1.1):
            via = [[-.81,-.023,height],[-1.41,-.24,height]]
            points += via if g.pos[0]>-1.1 else via[::-1]
        points += [[*end[:2],height],end]
        rush=self.fast and (phase in ('approach','park','serve') or
                             (phase=='pour' and g.payload==0.))
        for index,p in enumerate(points):
            # Bound force as usual. Allow higher transit speed only above
            # the worktops. Land vertically and slowly onto either support.
            transit=0<index<len(points)-1
            speed=(.61 if phase=='serve' else .79) if rush and transit else .45 if rush else .41
            g.go(t,phase,p,speed=speed)

    def pour(self,t,name,kg,phase):
        g = Guide(t,name,.255,[0,0,.036],[.052,.052,.069],10.,payload=kg)
        start = g.pos.copy()
        site = t.center()
        pivot = site+[-.035,0,.096]
        lip = [.062*(self.scale if name==CUP else 1.),0,.093]
        # Clear the pan rim while approaching and then tilt about the pouring lip.
        self.route(t,g,pivot-lip+[0,0,.079],phase)
        g.go(t,phase,pivot-lip+[0,0,.055])
        g.tilt(t,phase,pivot+[0,0,.055],lip,1.1,1.7)
        g.go(t,phase,pivot-g.rot@lip,duration=.65)
        if name==CUP and self.gather:
            # Keep the pour trajectory identical. Add evidence when the
            # moving volume first straddles the two vessels.
            saved=False
            def crossing():
                nonlocal saved
                if not saved and self.mat.pan[:N].any() and self.mat.in_cup[:N].any():
                    t.capture('pour_stream')
                    saved=True
            g.tilt(t,phase,pivot,lip,1.92,1.45,initial=1.1,after_step=crossing)
        else:
            g.tilt(t,phase,pivot,lip,1.92,1.45,initial=1.1)
        t.capture(phase)
        g.pause(t,phase,.7)
        g.payload = 0.
        g.tilt(t,phase,pivot+[0,0,.065],lip,0.,2.2,initial=1.92)
        self.route(t,g,start+[0,0,.001],phase)
        t.wait(.7,'settle')

    def whisk(self,t):
        g = self.tool(t)
        base = t.pos(CUP)
        g.stiff = self.strict
        g.go(t,'whisk',self.rest+[0,0,.143],np.eye(3) if self.cradle else None)
        g.go(t,'whisk',base+[0,0,.136],np.eye(3))
        g.go(t,'whisk',base+[0,0,.008],duration=1.)
        for j in range(240):
            a = 2*math.pi*(j+1)/(18 if self.strict else 24)
            reach = .028 if self.broad else .035 if self.strict else .019
            g.pos = t.pos(CUP)+[reach*math.cos(a),reach*math.sin(a),.007+.006*math.sin(a*2)]
            t.tick('whisk',g)
            if j==90:
                t.capture('mixing','mix')
        g.go(t,'withdraw',t.pos(CUP)+[0,0,.135],np.eye(3))
        g.go(t,'withdraw',self.rest+[0,0,.145])
        g.go(t,'withdraw',self.rest)
        if self.cradle:g.pause(t,'withdraw',.45)
        t.wait(.55,'settle')

    def fold(self,t,g,number):
        center = t.center()
        # Opposite stroke directions collect material along two separate arcs.
        angle = (number%3)*2*np.pi/3
        begin=-.082
        if self.strict:
            g.stiff = True
            # Pick an arc through the densest measured strip. End the stroke
            # against the sloping wall so the curds advance up the broad bevel.
            xy = np.array([p['xyz'][:2] for p in t.row['pieces'][:-1]])-center[:2]
            xy = xy[self.mat.pan[:N]]
            if len(xy):
                candidates = np.arange(24)*np.pi/12
                u = np.c_[np.cos(candidates),np.sin(candidates)]
                lane = np.abs(xy@np.c_[-u[:,1],u[:,0]].T)<.028
                count = (lane & ((xy@u.T)>.0)).sum(0)
                angle = candidates[int(np.argmax(count))]
                if self.cradle:
                    # A blade lowered onto an occupied patch simply presses
                    # the top layer. Enter through a free part of the skillet.
                    angle,begin=entry_lane(np.array([p['xyz'][:2] for p in t.row['pieces']])-center[:2])
        d = Rotation.from_rotvec([0,0,angle]).as_matrix()
        start = center+d@[begin,0,.001]
        g.go(t,'fold',start+[0,0,.069],d,duration=1.25)
        if self.fast and number in (0,1):
            trigger=self.seated_at if number==0 else self.last_touch
            if trigger is not None:
                g.pause(t,'rest',max(0.,trigger+(20.10 if number==0 else 10.10)-t.row['t']))
        g.go(t,'fold',start,duration=.76)
        if self.broad:
            # Advance with the cutting edge almost flush to the base. The
            # sloped rim resists motion so several curds can ride up the lip.
            held=False
            for u in np.linspace(begin,.085,47):
                g.pos = center+d@[u,0.,-.0013]
                t.tick('fold',g)
                sig=t.row['food_signals']
                if not held and sig['spoon_contact_N']>.089 and sig['egg_lift_mm']>2.1:
                    held=True
                    g.pause(t,'fold',.18)
            if self.cradle:
                # Raise the front of the loaded turner as it meets the rim.
                g.go(t,'fold',center+d@[.088,0,.004],
                     d@Rotation.from_rotvec([0,-.13,0]).as_matrix(),duration=.35)
            else:
                g.go(t,'fold',center+d@[.091,0,.002],duration=.32)
            g.pause(t,'fold',.28)
        else:
            g.go(t,'fold',center+d@[.068,0,-.00045],duration=1.45)
        g.go(t,'fold',center+d@[.087,0,.011],d@Rotation.from_rotvec([0,-.49,0]).as_matrix(),duration=.58)
        t.capture('fold%d'%number)
        g.go(t,'fold',center+d@[.023,0,.043],d@Rotation.from_rotvec([0,-.19,0]).as_matrix(),duration=.58)
        g.go(t,'fold',center+d@[.049,0,.108],d,duration=.7)

    def collect(self,t,g):
        # Sweep from the most occupied outer sector to the centre. The flat
        # back of the spoon faces the curds. A second pass targets a fresh
        # sector, measured again after the previous pass has changed the pile.
        angles=np.arange(48)*np.pi/24.
        u=np.stack((np.cos(angles),np.sin(angles)))
        previous=None
        for j in range(2):
            center=t.center()
            q=np.asarray([p['xyz'][:2] for p in t.row['pieces'][:-1]])-center[:2]
            q=q[self.mat.pan[:-1]]
            cross=abs(q@np.stack((-u[1],u[0])))
            along=q@u
            load=np.sum((cross<.033)&(along>.029)&(along<.108),axis=0)
            if previous is not None:
                load=np.where(u[:,previous]@u>.35,-1,load)
            index=int(load.argmax())
            previous=index
            d=Rotation.from_rotvec([0,0,angles[index]]).as_matrix()
            # Feathered lip at the outer rim, broad shoulder scraping inward.
            g.go(t,'collect',center+d@[.079,0,.059],d,duration=1.1)
            g.go(t,'collect',center+d@[.082,0,.0001],d,duration=.74)
            g.go(t,'collect',center+d@[.011,0,-.0008],d,duration=1.18)
            g.pause(t,'collect',.16)
            t.capture('collect%d'%j)
            g.go(t,'collect',center+d@[.016,0,.092],d,duration=.61)

    def serve(self,t):
        g = Guide(t,PAN,1.038,[.0323,0,.02006],[.148,.113,.062],39.,payload=.204)
        home,basis = g.pos.copy(),g.rot.copy()
        sink = t.pos(PLATE)
        pivot = sink+([.045,0,.203] if self.strict else [.025,0,.18])
        lip = basis.T@[-.135,0,.048]
        self.route(t,g,pivot-basis@lip,'serve',height=1.265)
        g.tilt(t,'serve',pivot,lip,-1.88,3.4,basis)
        g.pause(t,'serve',1.1)
        t.capture('decant','plate')
        g.payload = 0.
        g.tilt(t,'return',pivot,lip,0.,3.,basis,initial=-1.88)
        self.route(t,g,home+[0,0,.002],'return',height=1.265)
        t.wait(2.,'released')

    def run(self,t):
        t.wait(.7,'initial')
        self.whisk(t)
        t.capture('whisked','mix')
        if self.capture_revision in ('G','H'):
            from .view import turn
            turn(t)
        t.preheat(98. if self.strict else 109.,minimum=50.)
        self.pour(t,BUTTER_CUP,.008,'butter')
        t.until('melt',lambda:self.parts[-1].set_frac>=.88,58.)
        t.capture('melted')
        import os
        rushed=os.getenv('EN_NEGATIVE')=='raw'
        t.target = None if rushed else 84. if self.cradle else 88. if self.broad else 90. if self.strict else 104.
        self.pour(t,CUP,.2004,'pour')
        t.capture('loaded')
        g = self.tool(t)
        self.route(t,g,t.center()+[0.,0.,.12],'approach')
        # Count quiet time from actual delivery, including utensil transit.
        if self.fast and self.seated_at is not None:
            # Most of the quiet interval elapses while the empty cup is
            # returned and the spoon crosses the counter. Transit to the
            # skillet rim is still clear of food for at least 1.25 s.
            g.pause(t,'rest',max(0.,self.seated_at+18.9-t.row['t']))
        elif self.broad:
            g.pause(t,'rest',.5)
        else:
            t.wait(8.0,'rest')
        self.fold(t,g,0)
        if rushed:
            # Residual heat is still exchanged. Withdraw the real spoon and
            # serve after the first sweep, without any setting waits.
            g.go(t,'park',t.center()+[0,0,.151],np.eye(3),duration=1.3)
            self.route(t,g,self.rest,'park')
            g.pause(t,'park',.3)
            t.capture('before_serve')
            self.serve(t)
            t.capture('served','plate')
            return
        if self.fast and self.last_touch is not None:
            g.pause(t,'still',max(0.,self.last_touch+8.9-t.row['t']))
        else:
            g.pause(t,'still',10.35)
        self.fold(t,g,1)
        for j in range(2,13 if self.strict else 9):
            if self.strict and self.mat.coag.mean()>(.19 if self.cradle else .29):
                t.target = None
            if self.mat.coag.mean()>(.39 if self.cradle else .52):
                break
            g.pause(t,'still',4.)
            self.fold(t,g,j)
        t.target = None
        if self.strict:
            for _ in range(800):
                if self.mat.coag.mean()>=.56:
                    break
                t.tick('carryover',g)
        g.pause(t,'carryover',2.6)
        if self.gather:
            self.collect(t,g)
        else:
            self.fold(t,g,10)
        if self.cradle:
            g.go(t,'park',t.center()+[0,0,.151],np.eye(3),duration=1.3)
        self.route(t,g,self.rest,'park')
        if self.cradle:g.pause(t,'park',.3)
        t.capture('before_serve')
        self.serve(t)
        t.capture('served','plate')
