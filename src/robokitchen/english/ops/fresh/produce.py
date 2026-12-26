"""Session-only preparation. Cohesive seams open only after real, sustained tool loads."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np

from . import room, visual as v, stock, fruit, linear, drying, rinse, kits, carry, chill, sample, surfaces, courgette, washstock
from .handling import common, impulse, loads, Hold, Group, transfer

COVER=('04P','05P','08P','10P')
DIVIDED=('04E','05P','10P')
COLD=('04P','10P')
G=9.81*.05/1000.
PRESS_MASS=.361
ORDERS=('Order0','Order1')
SCALES=('Platform0','Platform1')
LIDS=('Cover0','Cover1')
BASE=('PrepStation','Board','Trimmings')+SCALES+ORDERS
BASIC=('01P','02E','03E','04P','04E','05P','05E','06P','07P','08P','10P')


def group_force(row,tool,parts,base):
    """Load path from knife to stock to board, SI. Remove weight preload."""
    target=tool.targets
    lots={p.lot for p in parts if p.name in target}
    stock_names=[p.name for p in parts if p.lot in lots]
    # Older traces have one cutter per pepper. Preserve the original measured IDs.
    actor=tool.name if tool.name in row['xyz_m'] else tool.actor
    edge=sum(impulse(row,actor,n) for n in target)/.05
    weight=sum(p.g for p in parts if p.lot in lots)*.00981
    support=sum(impulse(row,'Board',n) for n in stock_names)/.05
    if tool.mode=='chicken':support=sample.support(row,tool)
    err=math.dist(row['xyz_m'][actor][:2],base[:2]+tool.center)
    rotation=row['rot'][actor]
    down=max(0.,min(edge,support-weight))
    z=row['xyz_m'][actor][2]-base[2]-room.BOARD
    return dict(contact_N=edge,support_N=support,down_N=down,xy_error_m=err,edge_m=z,
                registered=err<.011 and rotation[2][2]>.966 and abs(z-tool.depth)<.013)


def progress(value,tool,m):
    # Resistance and depth are internal estimates in a pre-scored rigid lot.
    # No action labels or controller commands can release it.
    if not m['registered'] or m['down_N']<3.5:
        return value
    feed=min(.106,max(0.,m['down_N']-2.25)*.016)
    return min(tool.depth,value+.05*feed)


def section_load(part):
    a,b,c=part.size
    if part.form=='sector':
        r=max(.006,min(a,b)*.31)
        return Hold(part.name,part.g*.001,(r,r),4.6)
    return Hold(part.name,part.g*.001,(a*.255,b*.255),4.6)


def common_tools(t,base,tools,phase):
    """Lift dynamic cutters, compress at their edges, then withdraw before separation."""
    if len({u.actor for u in tools})!=len(tools):
        # Sequential pickup, supported press and return of the same implement.
        for j,u in enumerate(tools):
            common_tools(t,base,[u],phase+'_'+str(j))
        return
    holds=[]
    high={}
    ready={}
    edge={}
    stand={}
    back={}
    for tool in tools:
        x,y=tool.center
        r=max(.015,min(.052,tool.shape[0]+.013))
        if tool.mode=='scoop':
            r=min(r,.031)
        holds.append(Hold(tool.actor,PRESS_MASS,(r,r*.65,.018),21.))
        high[tool.actor]=base+[*tool.home,.155]
        stand[tool.actor]=base+[*tool.home,.003]
        ready[tool.actor]=base+[x,y,.155]
        back[tool.actor]=base+[x,y,room.BOARD+tool.depth+.011]
        edge[tool.actor]=base+[x,y,room.BOARD+tool.depth-(.047 if tool.mode=="scoop" else .038)]
    t.grip=g=Group(t.k,holds)
    g.route(t,phase+'_pickup',high,.57)
    g.route(t,phase+'_register',ready,.90)
    g.route(t,phase+'_approach',back,.52)
    g.route(t,phase+'_compress',edge,.38)
    t.tick(phase+'_compress',12)
    for _ in range(54):
        if all(t.last['metrics']['cutting'][u.name]['fracture_m']>=u.depth for u in tools):
            break
        t.tick(phase+'_compress')
    t.tick(phase+'_compress',4)
    t.mark(phase+'_contact')
    g.route(t,phase+'_withdraw',ready,.65)
    g.route(t,phase+'_stow',high,.82)
    g.route(t,phase+'_stow',stand,.58)
    t.tick(phase+'_stow',3)
    t.grip=None
    t.tick(phase+'_release',7)


class Action:
    def __init__(self,key,b,spec):
        self.key=key
        self.base=room.anchor(key)
        self.parts,self.tools=stock.catalog(key)
        if not self.parts or not self.tools: raise ValueError('Stock unavailable '+key)
        self.cover=key in COVER
        self.complete=key in BASIC
        self.limits=[
            'Private grounded preparation table, bounded multipoint assistance and no robot grasp.',
            'Each original lot is bonded from its own rigid sections. Visible cutters press on real outer surfaces. '
            'A supported load advances internal fracture along predefined planes. No continuous knife path through solid material.',
            'Rigid knife insert cuts many registered seams per press. The external fixture lifts the separated pieces.',
            'Scale data use resting contact impulse magnitude, 7-sample LCD and separate lid-free tare.',
            'Prep stock is assumed to be equilibrated to room temperature initially, except chilled lots.',
        ]
        if key=='02E':
            self.limits+=['A thin, bonded strip representing the collected peel is removed by an assisted blade press on each carrot. '
                'Perimeter peel and curling are approximated. Perforated steam trays are staged side by side for loading.']
        if key in ('03E','04E'):
            self.limits+=['Core, stem, seeds and ribs are a single waste plug. The scoop separates the plug by pressing. '
                          'The chef knife is replaced by a radial multi-edge cutter.']
        if self.cover: self.limits+=['A lid is seated by its rigid rim. No airtightness model.']
        if not self.complete: self.limits+=['Partial preparation only. Additional operations must pass before acceptance.']
        self.names=BASE+tuple(p.name for p in self.parts)+tuple(dict.fromkeys(u.actor for u in self.tools))+(LIDS if self.cover else ())
        if key in COLD:
            self.door=b.fn['cold'][0]
            self.names+=(self.door,)
            self.limits+=['Native cold door with private joint drive, original cold shelf. Food temperature follows a lumped '
                          '345-second time constant between cold air and room ambient.']
        if key=='04P':
            self.names+=sample.NAMES
            self.limits+=['Dated packs and box labels are part of the cap geometry. Cutting is inside the package on the dedicated mat. '
                          'Contamination follows a contact-driven pad model, not a pathogen exposure measure.']
        if key=='06P':
            self.names+=carry.NAMES
            self.limits+=['Two low glazed bowls have solid contact rims. Pressed heads retain the tender stems. '
                          'The tray carries its original free carton and both loaded bowls solely by contact.']
        if key in rinse.WET:
            self.names+=rinse.names(key)
            self.limits+=['Portable pressure-triggered spray tanks. Water delivered to contacted lots is distributed uniformly '
                          'through each colander. Dirt and drainage use a conserved flow model, not fluid particles.']
        if key=='05E':
            self.names+=drying.NAMES
            self.limits+=['Accelerated salt extraction and blotting. Fluid and salt are lumped ledgers from pose, speed and contact, '
                'not resolved particles. Small mass transfers do not alter the PhysX inertias. Water surface is illustrative.']
        if key=='05P':
            self.names+=(fruit.DRAWER,)+fruit.SPARE
            self.limits+=['Ripe lots are designated by skin and inventory. No autonomous ripeness perception. '
                          'The removable fruit drawer is staged open on the trolley.']
        self.cam='fridge' if key in COLD else 'wide'
        if key in ('05P','05E'):self.cam='kitchen'
        self.tare=None
        self.depth={u.name:0. for u in self.tools}
        self.joints={u.name:[] for u in self.tools}
        self.released=set()
        self.info=[p.data() for p in self.parts]
        rim=surfaces.STYLE[key]['rim'] if key=='04E' else room.RIM
        self.zones={n:dict(body=n,inside_m=[room.TRAY[0]-.008,room.TRAY[1]-.008,rim-.004],
                          offset_m=[0,0,(rim+.004)/2]) for n in ORDERS}
        self.zones['Trimmings']=dict(body='Trimmings',inside_m=[.512,.163,.064],offset_m=[0,0,.036])
        spec.pop('portion',None)
        if key[:2] not in ('01',):
            x,y,h=b.fn['parking']['tap' if key=='06P' else 'prep']
            spec.update(parking_m=[x,y,0.],heading_rad=h,watch=[],initial={})

    def build(self,stage):
        from ..services.prep_scene import attach
        self.lcd=room.build(stage,self.base,self.key in DIVIDED,self.cover,
            perforated=self.key in ("02E","07P"),outer=carry.DIMS if self.key=='06P' else chill.DIMS if self.key=='10P' else room.TRAY,
            rim=carry.RIM if self.key=='06P' else room.RIM,key=self.key)
        if self.key=='04P':sample.build(self,stage)
        if self.key=='10P':
            chill.measure_handle(stage,self.door)
            chill.mark_shelves(stage)
        if self.key=='06P':carry.build(self,stage)
        if self.key=='05P':fruit.build(stage,self.base)
        if self.key in rinse.WET:rinse.build(self,stage)
        if self.key=='05E':drying.build(self,stage)
        root={}
        self.mud=[]
        for p in self.parts:
            obj=v.body(stage,p.name,chill.start(p) if self.key=='10P' else sample.start(p) if self.key=='04P' else self.base+p.p,p.g*.001)
            root[p.name]=obj
            if self.key=='01P':
                solver=obj.GetAttribute('physxRigidBody:solverPositionIterationCount')
                if solver:solver.Set(48)
            if p.form=='sector':
                stock.sector_collision(stage,obj,p)
                stock.point_surface(stage,obj,p)
            elif p.form=='core':
                stock.core_mesh(stage,obj,p)
            else:
                stock.other_mesh(stage,obj,p)
                if self.key=='08P':self.mud.append(washstock.marks(stage,obj,p,len(root)))
                if self.key=='05E':drying.film(self,stage,obj,p)
        created=set()
        for u in self.tools:
            if u.actor in created:continue
            created.add(u.actor)
            obj=v.body(stage,u.actor,self.base+[*u.home,.0008],PRESS_MASS)
            stock.tool_shape(stage,obj,u)
            if self.key in ('01P','02E','06P','07P','08P','10P') and u.mode not in ('radial','scoop'):surfaces.grips(stage,obj,u)
            if u.mode in ('trim','chicken'):
                from .peninsula import brick
                stand=stage.GetPrimAtPath('/World/PrepStation')
                for sign in (-1,1):
                    brick(stage,stand,'Scabbard'+u.actor+str(sign+1),
                          (u.home[0]+sign*.011,u.home[1],.009),(.012,.085,.018),
                          .004,v.INK,'rubber')
        for p in self.parts:
            first=(courgette.neighbour(self.parts,p) if self.key=='01P'
                   else next(q for q in self.parts if q.lot==p.lot))
            if first is None or p.name==first.name: continue
            cutter=next(u for u in self.tools if p.name in u.targets)
            local=np.array(p.p)-first.p
            hinge=attach(stage,'Bond_'+p.name,root[first.name],root[p.name],local/2,-local/2)
            self.joints[cutter.name].append(hinge.GetJointEnabledAttr())
        self.masses={n:float(stage.GetPrimAtPath('/World/'+n).GetAttribute('physics:mass').Get())*1000.
                     for n in [*root,*ORDERS]}
        if self.cover:
            self.lid_mass=[float(stage.GetPrimAtPath('/World/'+n).GetAttribute('physics:mass').Get())*1000. for n in LIDS]

    def view(self,t):
        if self.cam=='lots':return [1.921,-2.729,1.416],[-.368,-.021,.307],69.
        if self.cam=='kitchen':return self.base+[0.,.0,.144],[.198,-1.161,.608],85.
        if self.cam=='selection':return self.base+[0.,.035,.061],[.119,.307,.155],78.
        if self.cam=='display':
            p=t.k.read(ORDERS[self.detail_index])[0]
            return p+[0.,.054,.035],[.016,.255,.393],76.
        if self.cam=='salt_detail':return self.base+[.43,.235,.071],[.039,.231,.27],74.
        if self.cam=='fridge':
            return ([2.915,-3.033,1.188],[-.933,.144,.224],65.) if self.key=='10P' else ([1.775,-2.731,1.386],[-.948,.183,.288],65.)
        if self.cam=='travel':return t.k.read(self.follow)[0],[-.486,.211,.421],69.
        if self.cam=='carry':return t.k.read(carry.TRAY)[0]+[0,0,.04],[.32,-.43,.633],67.
        if self.cam=='arrive':return carry.GOAL+[0,0,.039],[.063,-.441,.325],65.
        if self.cam.startswith('wash'):return self.base+[0.,rinse.AT[int(self.cam[-1])],.02],[.059,.493,.536],70.
        if self.cam=='knife':
            if self.key=='05P':return self.base+[0.,-.018,.052],[.026,.276,.119],70.
            if self.key=='05E':return self.base+[0.,-.03,.054],[-.038,.269,.174],74.
            if self.key=='03E':return self.base+[0.,-.018,.047],[.078,.149,.202],60.
            if self.key=='04E':return self.base+[0.,-.018,.057],[.093,.286,.22],64.
            if self.key in ('01P','04P','06P','07P','08P','10P'):return self.base+[0.,-.021,.044],[-.046,.286,.266],69.
            if self.key=='02E':return self.base+[0.,-.022,.04],[-.03,.313,.24],68.
            return self.base+[0,-.017,.065],[.083,.313,.385],69.
        if self.cam=='scoop_result':return self.base+[0.,-.139,.05],[.035,.188,.367],75.
        if self.cam=='sort':return self.base+[0,-.095,.06],[.071,.604,.849],74.
        return self.base+[0.,0.,.025],[.045,.531,.951],79.

    def publish(self,t):
        if self.key=='04P':sample.publish(self)
        if self.key=='08P':washstock.update(self)
        if self.key in ('02E','07P'):surfaces.flatten_shavings(t.k.stage,self,t.last)
        if self.key in rinse.WET:rinse.publish(self)
        if self.key=='05E':drying.publish(self)

    def measure(self,t,row):
        for n in self.names:
            row['temperature_C'][n]=22.
        row['cut_actors']={u.name:u.actor for u in self.tools}
        if self.key=='01P':row['revision']='01P-seams-03'
        if self.key in ('04P','06P','07P','08P','10P'):
            row['revision']=self.key+'-tools-04'
        if self.key in ('02E','03E','04E'):
            row['revision']={'02E':'02E-steam-03','03E':'03E-pulp-03','04E':'04E-reuse-03'}[self.key]
        row['pieces']=self.info
        row['zones']=self.zones
        row['mass_g']=self.masses
        row['tare_g']=self.tare
        row['cell_g']=[impulse(row,n,platform)/G for n,platform in zip(ORDERS,SCALES)]
        recent=np.mean([r['cell_g'] for r in t.rows[-6:]]+[row['cell_g']],axis=0)
        net=recent-(self.tare or [0.,0.])
        for screen,val in zip(self.lcd,net):screen.set(val)
        m=row['metrics']=dict(net_g=net.tolist(),display_g=[screen.value for screen in self.lcd],
            cutting={},released=[],enabled_bonds={})
        if self.cover:
            m['display_includes_lid']=[impulse(row,n,lid)>0. for n,lid in zip(ORDERS,LIDS)]
            m['lid_mass_g']=self.lid_mass
        for u in self.tools:
            sig=group_force(row,u,self.parts,self.base)
            self.depth[u.name]=progress(self.depth[u.name],u,sig)
            if self.depth[u.name]>=u.depth and sig['edge_m']>u.depth+.028 and sig['contact_N']<.03:
                if u.name not in self.released:
                    for j in self.joints[u.name]:
                        j.Set(False)
                    self.released.add(u.name)
            sig['fracture_m']=self.depth[u.name]
            m['cutting'][u.name]=sig
            m['enabled_bonds'][u.name]=sum(bool(j.Get()) for j in self.joints[u.name])
        m['released']=sorted(self.released)
        if self.key=='01P':
            m['joint_gap_mm']=courgette.seam_gap_mm(self.parts,row)
        if self.key in COLD:chill.temperature(self,t,row)
        if self.key in rinse.WET:m.update(self.spray.update(row))
        from . import protocol
        protocol.produce(self,t,row)

    def scraps(self,t,parts):
        if not parts:return
        if self.key=='07P' and any(p.form=='root' for p in parts):
            kits.scrap_roots(self,t)
            parts=[p for p in parts if p.form!='root']
        if self.key in ('01P','02E','05E','06P','07P','08P','10P'):
            return linear.scraps(t,self,parts)
        holds=[section_load(p) for p in parts]
        targets={}
        for i,p in enumerate(parts):
            targets[p.name]=self.base+[(i-(len(parts)-1)*.5)*.104,-.291,.009+p.size[2]*.5]
        transfer(t,holds,targets,self.base[2]+.175,'offcuts',durations=(.58,1.05,.62))
        t.mark('removed')

    def serve(self,t,*,leave_on_board=None,cross_aisle=True):
        if self.key=='04P':
            sample.serve(self,t)
            return
        if self.key=='10P':
            chill.divide(self,t)
            return
        if self.key=='06P':
            carry.meal(self,t,cross_aisle=cross_aisle)
            return
        if self.key in ('01P','02E','05E','07P','08P'):
            if self.key=='07P':kits.deliver_07(self,t,leave_on_board=leave_on_board)
            elif self.key=='08P':kits.deliver_08(self,t)
            elif self.key=='05E':
                drying.run(self,t)
                self.cam='salt_detail'
                t.tick('inspect_runoff',6)
                self.cam='wide'
            else:linear.place(t,self,leave_on_board=leave_on_board)
            t.tick('net_weight',18)
            t.mark('net_weight')
            return
        groups=defaultdict(list)
        for p in self.parts:
            if p.dest>=0 and p.name!=leave_on_board:groups[p.lot].append(p)
        for i,(lot,items) in enumerate(groups.items()):
            if self.key=='04E':
                self.lay_strips(t,lot,items)
                continue
            holds=[section_load(p) for p in items]
            goals={}
            for p in items:
                tray=np.asarray(t.k.read(ORDERS[p.dest])[0])
                a=p.angle
                if self.key=='03E':
                    sign=1 if p.dest==0 else -1
                    off=[.109*math.cos(a)-sign*.057,.109*math.sin(a)]
                else:
                    off=[(i-.5)*.133+math.cos(a)*.065-(1 if p.dest==0 else -1)*.04,
                         .106*math.sin(a)]
                goals[p.name]=tray+[*off,.007+p.size[2]/2]
            transfer(t,holds,goals,self.base[2]+.201,'portion_'+lot,durations=(.72,1.48,.76))
        t.tick('net_weight',18)
        t.mark('net_weight')

    def lay_strips(self,t,lot,items):
        """Separate curved lobes before turning them lengthwise on the two dishes."""
        holds=[]
        high=self.base[2]+.209
        targets={}
        above={}
        turn={}
        for p in items:
            c,s=math.cos(p.angle),math.sin(p.angle)
            pads=[[-s*j*.008,c*j*.008,i*.021] for i in (-1,1) for j in (-1,1)]
            holds.append(Hold(p.name,p.g*.001,(.008,.021),4.6,pads=pads))
            # The outer peel points upward. There are four rows in each half dish.
            turn[p.name]=np.array([[0.,0.,-1.],[-s,c,0.],[c,s,0.]])
            tray=np.asarray(t.k.read(ORDERS[p.dest])[0])
            row=math.copysign(.098 if abs(s)>.7 else .033,s)
            target=tray+[-.07225 if p.kind=='red' else .07225,row,.0117]
            targets[p.name]=target
            above[p.name]=[*target[:2],high]
        t.grip=g=Group(t.k,holds)
        phase='portion_'+lot
        g.route(t,phase+'_raise',{p.name:[*t.k.read(p.name)[0][:2],high] for p in items},.75)
        g.route(t,phase+'_spread',above,1.38)
        g.turn=turn
        g.route(t,phase+'_turn',above,1.)
        t.tick(phase+'_turn',5)
        g.route(t,phase+'_lower',targets,.77)
        t.tick(phase+'_lower',3)
        t.grip=None
        t.tick(phase+'_settle',6)

    def seal(self,t):
        targets={lid:np.asarray(t.k.read(box)[0])+[0,0,room.lip(self.key)+.002] for lid,box in zip(LIDS,ORDERS)}
        transfer(t,[Hold(lid,.093,(.052,.043) if self.key=='04P' else (.067,.071),7.) for lid in LIDS],targets,
                 self.base[2]+.199,'seal',durations=(.62,1.17,.76),settle=.6)
        t.mark('sealed')

    def execute(self,t,*,rinse_knives=True,leave_on_board=None,wipe=True,
                cross_aisle=True,clean_rinse=True,return_both=True):
        # Check each scale independently after physically reseating the empty trays.
        if self.key=='04P':
            sample.inspect(self,t)
            initial={n:np.asarray(t.k.read(n)[0])+[0.,0.,.0015] for n in ORDERS}
            transfer(t,[Hold(n,m,(.063,.052,.016),6.) for n,m in zip(ORDERS,room.TARE)],
                     initial,self.base[2]+.078,'place_samples',durations=(.48,.1,.48))
        if self.key=='10P':chill.retrieve(self,t)
        if self.key in ('01P','03E'):
            initial={n:np.asarray(t.k.read(n)[0])+[0.,0.,.0015] for n in ORDERS}
            transfer(t,[Hold(n,m,(.081,.082,.022),6.) for n,m in zip(ORDERS,room.TARE)],
                     initial,self.base[2]+.078,'place_trays',durations=(.48,.1,.48))
        if self.key in ('05P','05E'):
            self.cam='selection' if self.key=='05P' else 'knife'
        t.tick('empty_box',15)
        self.tare=np.mean([r['cell_g'] for r in t.rows[-10:]],axis=0).tolist()
        t.tick('tare',5)
        if self.key=='04P':
            sample.stock_move(self,t,False)
            sample.cap(self,t,False)
        if self.key=='08P':
            self.cam='knife'
            t.tick('inspect_dirty_stock',7)
            t.mark('before_prewash')
        if self.key in rinse.WET:rinse.load(self,t,clean_rinse=clean_rinse)
        if self.key=='05P':
            self.cam='wide'
            fruit.put_away(t,self.base)
            t.mark('ripe_selection')
        self.cam='knife'
        t.mark('stock')
        peel=[u for u in self.tools if u.mode=='peel']
        if peel:
            common_tools(t,self.base,peel,'peel')
            if any(u.name not in self.released for u in peel):
                t.warnings.append('Insufficient peel contact.')
                return
            self.scraps(t,[p for p in self.parts if p.form=='peel'])
        first=[u for u in self.tools if u.mode=='scoop']
        if first:
            common_tools(t,self.base,first,'scoop')
            if any(u.name not in self.released for u in first):
                t.warnings.append('Insufficient measured coring pressure. Stopping before separation.')
                return
            self.scraps(t,[p for p in self.parts if p.form=='core'])
            if self.key in ('03E','04E'):
                self.cam='scoop_result'
                t.mark('empty_cavity_and_seeds')
                self.cam='knife'
        other=[u for u in self.tools if u.mode not in ('scoop','peel')]
        if self.key in ('06P','07P','08P','10P'):
            if self.key=='07P':
                trim=[u for u in other if u.mode=='trim']
                common_tools(t,self.base,trim,'cut_trim')
                if any(u.name not in self.released for u in trim):
                    t.warnings.append('Spear tips still bonded, no length guide.')
                    return
                kits.set_guide(self,t)
                other=[u for u in other if u.mode!='trim']
            for mode in dict.fromkeys(u.mode for u in other):
                common_tools(t,self.base,[u for u in other if u.mode==mode],'cut_'+mode)
        else:
            common_tools(t,self.base,other,'cut')
        if len(self.released)!=len(self.tools):
            t.warnings.append('Insufficient measured cutting dose. Bonded stock remains on board.')
            return
        self.cam='sort'
        self.scraps(t,[p for p in self.parts if p.dest<0 and p.form not in ('peel','fillet') and not (first and p.form=='core')])
        self.serve(t,leave_on_board=leave_on_board,cross_aisle=cross_aisle)
        if self.key in ('01P','05P','05E','04P','07P','08P','10P'):
            self.cam='display'
            for self.detail_index in (0,1):
                t.tick('read_scale_'+str(self.detail_index),6)
                t.mark('net_'+str(self.detail_index))
            self.cam='wide'
        if self.cover:self.seal(t)
        if self.key=='04P':
            sample.stock_move(self,t,True)
            if wipe:sample.clean(self,t)
            else:
                self.cam='knife'
                t.tick('inspect_mat',16)
        if self.key=='10P':chill.return_boxes(self,t,return_both=return_both)
        if self.key=='01P' and rinse_knives:rinse.wash_knife(self,t)
        if self.key not in ('04P','06P','10P'):self.cam='wide'


def inside(row,part):
    box=ORDERS[part.dest] if part.dest>=0 else 'Trimmings'
    p=np.array(row['xyz_m'][part.name])
    R=np.array(row['rot'][box])
    delta=R.T@(p-row['xyz_m'][box])
    dims=room.TRAY if part.dest>=0 else room.WASTE
    if part.dest>=0:
        if carry.TRAY in row['xyz_m']:dims=carry.DIMS
        elif 'FreshDoor' in row['xyz_m']:dims=chill.DIMS
        elif 'ChickenPackA' in row['xyz_m']:dims=room.SAMPLES[part.dest]
    return (abs(delta[0])<.5*dims[0]-.009 and abs(delta[1])<.5*dims[1]-.009 and
            .002<delta[2]<(room.SAMPLE_RIM if 'ChickenPackA' in row['xyz_m'] else room.RIM) and impulse(row,part.name,box)>1e-6)


def evaluate(key,rows):
    parts,tools=stock.catalog(key)
    names=tuple(p.name for p in parts)+tuple(dict.fromkeys(u.actor for u in tools))+ORDERS+(LIDS if key in COVER else ())
    if key=='05P': names+=fruit.SPARE
    result=common(rows,names)
    if not all(result.values()):return result
    base=room.anchor(key)
    result['implemented']=key in BASIC
    if key in ('04P','06P','07P','08P','10P'):
        result['no_robot_contact']=not any(v>0 and any(a.startswith('robot_') for a in pair.split('/'))
            and any(a in names for a in pair.split('/')) for row in rows for pair,v in row['contacts_Ns'].items())
        if rows[0].get('revision','').startswith(key+'-tools-'):
            result['tool_identity']=all(r.get('cut_actors')=={u.name:u.actor for u in tools} for r in rows)

    result['lot_mass']=all(all(abs(r['mass_g'][p.name]-p.g)<1e-3 for p in parts) for r in rows)
    result['whole_lots']=all(math.dist(rows[0]['xyz_m'][p.name],chill.start(p) if key=='10P' else sample.start(p) if key=='04P' else base+p.p)<.005 for p in parts)
    result['unmoved_station']=all(math.dist(r['xyz_m']['PrepStation'],base)<.001 for r in rows)
    first={}
    release={}
    for u in tools:
        actor=u.name if u.name in rows[0]['xyz_m'] else u.actor
        depth=0.
        index=None
        onset=None
        count=0
        applied=0
        for i,r in enumerate(rows):
            m=group_force(r,u,parts,base)
            new=progress(depth,u,m)
            if new>depth:
                count+=1
                if any(f['body']==actor and f['peak_N']>.02 for f in loads(r)):applied+=1
                if onset is None:onset=i
            depth=new
            if u.name in r['metrics']['released'] and index is None:
                index=i
                result[u.name+'_valid_fracture']=depth>=u.depth and m['edge_m']>u.depth+.028 and m['contact_N']<.03
        result[u.name+'_cut']=index is not None and count>=min(5,math.ceil(u.depth/.0053)) and depth>=u.depth
        result[u.name+'_loaded']=applied>=min(3,math.ceil(u.depth/.0053))
        result[u.name+'_independent']=rows[0]['metrics']['enabled_bonds'][u.name]>0 and rows[-1]['metrics']['enabled_bonds'][u.name]==0
        if onset is not None:first[u.name]=onset
        if index is not None:release[u.name]=index
    for u in tools:
        if u.mode=='scoop':
            after=next(q for q in tools if q.lot==u.lot and q.mode=='radial')
            result[u.name+'_before_slice']=u.name in release and after.name in first and release[u.name]<first[after.name] and all(
                inside(rows[first[after.name]],p) for p in parts if p.name in u.targets)
    result['no_pre_cut_loading']=all(
        all(not any(f['body'] in u.targets for f in loads(r)) for r in rows[:release.get(u.name,len(rows))])
        for u in tools)
    if key in rinse.WET:
        result.pop('no_pre_cut_loading')
        result['bond_integrity']=all(all(dist<.019 for dist in
            (abs(math.dist(r['xyz_m'][p.name],r['xyz_m'][q.name])-math.dist(p.p,q.p))
             for r in rows[:release.get(u.name,len(rows))] for p in parts if p.name in u.targets
             for q in [next(item for item in parts if item.lot==p.lot)])) for u in tools)
    if key=='01P' and rows[0].get('revision','').startswith('01P-seams-'):
        gaps=[courgette.seam_gap_mm(parts,r) for r in rows]
        result['joint_replay']=all(abs(h-r['metrics']['joint_gap_mm'])<1.e-5 for h,r in zip(gaps,rows))
        result['whole_before_cut']=max(gaps)<3.
    final=rows[-16:]
    if key in COLD:result.update(chill.validate_door(rows,'ColdDoor' if key=='04P' else 'FreshDoor'))
    if key=='04P':result.update(sample.audit(rows,parts,base))
    else:result['waste_recovered']=all(inside(r,p) for r in final for p in parts if p.dest<0)
    for i,box in enumerate(ORDERS):
        stock_i=[p for p in parts if p.dest==i]
        target=sum(p.g for p in stock_i)
        result[box+'_full_batch']=len(stock_i)>=(1 if key=='04P' else 2) and all(inside(r,p) for r in final for p in stock_i)
        support=carry.TRAY if key=='06P' else SCALES[i]
        result[box+'_supported']=all(impulse(r,box,support)>.005 for r in final)
        if key=='10P':
            result[box+'_supported']=all(any(impulse(r,box,n)>.005 for n in ('SideBySide','Collider13','Collider15')) for r in final)
        tare_index=next((j for j,r in enumerate(rows) if r.get('tare_g') is not None),0)
        if tare_index<10:
            result[box+'_tare']=False
            continue
        tare=np.mean([impulse(r,box,SCALES[i])/G for r in rows[tare_index-10:tare_index]])
        result[box+'_tare']=abs(tare-1000.*room.TARE[i])<3 and abs(tare-rows[tare_index]['tare_g'][i])<.5
        readings=[j for j,r in enumerate(rows) if not loads(r) and all(inside(r,p) for p in stock_i)
                  and impulse(r,box,SCALES[i])>0. and not impulse(r,box,LIDS[i])]
        result[box+'_net']=len(readings)>=8 and readings[-1]-readings[-8]==7 and abs(
            np.mean([impulse(rows[j],box,SCALES[i])/G for j in readings[-8:]])-tare-target)<5.
        result[box+'_readout']=len(readings)>=8 and all(
            abs(rows[j]['metrics']['display_g'][i]-round(max(0.,min(999.,np.mean([
                impulse(k,box,SCALES[i])/G for k in rows[j-6:j+1]])-tare))))<=1
            for j in readings[-3:])
        if key in COVER:
            result[box+'_sealed']=all(impulse(r,box,LIDS[i])>0 and math.dist(
                r['xyz_m'][LIDS[i]],np.array(r['xyz_m'][box])+[0,0,room.lip(key)])<.007 for r in final)
    if key in rinse.WET:result.update(rinse.audit(key,rows,parts,tools))
    if key=='10P':
        result.update(chill.audit(rows))
    if key=='06P':
        result.update(carry.audit(rows,parts,base))
        result['different_ratios']=all(sum(p.dest==i and p.form==kind for p in parts)==q
            for i in range(2) for kind,q in [('floret',12-i*6),('round',6+i*6)])
    if key=='07P':
        result['measured_length_guide']=kits.guide_audit(rows)
        result['peel_recovery']=all(inside(r,p) for p in parts if p.form in ('root','peel') for r in final)
        result['matching_lengths']=max(abs(p.size[0]-.122) for p in parts if p.form in ('spear','baton'))<=.01
    if key=='08P':
        result['basket_change']=all(r['metrics']['dirty_basket_in_clean_s']==0 for r in rows)
        result['both_batches']=all(sum(p.dest==i and p.form==form for p in parts)==count
                                   for i in (0,1) for form,count in [('half',12),('round',8)])
    if key=='05E':
        result.update(drying.audit(parts,base,rows))
        result['no_stacks']=all(inside(r,p) and abs(r['rot'][p.name][2][0])>.96 for r in final for p in parts if p.dest>=0)
    if key=='02E':
        result['two_carrots']=len(set(p.lot for p in parts))==2 and abs(sum(p.g for p in parts)-300)<.01
        result['peel_before_cut']=max(release.get('Peeler'+str(i),len(rows)) for i in range(2))<min(
            first.get('Knife'+str(i),-1) for i in range(2))
        result['correct_steamer']=sum(p.form=='round' and p.dest==0 for p in parts)==12 and sum(
            p.form=='baton' and p.dest==1 for p in parts)==16
    if key=='03E':
        result['half_600g']=abs(sum(p.g for p in parts)-600.)<.01
        result['balanced']=all(sum(p.dest==i for p in parts)==6 for i in (0,1)) and abs(
            sum(p.g*(1 if p.dest==0 else -1) for p in parts if p.dest>=0))<27.
    if key=='05P':
        result['spares']=all(fruit.spared(r,i) for i in range(2) for r in final)
        result['fruit_split']=all((r['xyz_m'][p.name][0]-r['xyz_m'][ORDERS[p.dest]][0])*
                           (1 if p.kind=='pear' else -1)>.008 for p in parts if p.dest>=0 for r in final)
        result['spares_no_cut']=all(impulse(r,n,u.name)==0 for r in rows for n in fruit.SPARE for u in tools)
    if key=='04E':
        result['both_colours']=all(sum(p.dest==i and p.kind==c for p in parts)==4 for c in ('red','yellow') for i in (0,1))
        result['divided']=all((r['xyz_m'][p.name][0]-r['xyz_m'][ORDERS[p.dest]][0])*
                             (1 if p.kind=='yellow' else -1)>.008 for p in parts if p.dest>=0 for r in final)
    return result
