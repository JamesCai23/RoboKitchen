"""Ingredient-timed shared hot-stage experiments. A stage never signs off a recipe.

This initial implementation starts at the measured preparation-to-pan handoff.
Every input is a tracked physical component. Only cookware can be driven.
"""
from __future__ import annotations
from collections import deque
import math
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .bodies import Part,ring,vectors
from .material import debit
from . import portions,produce,cutting
from .surface import upload
from . import sauce
from .wet.geometry import cup,particle,spoon
from .wet.utensil import Guide

# The label describes the hot stage under study. Pending recipe clauses never
# turn into pass flags when the stage succeeds.
STAGE = {
    '01C2':'reduce coconut cream before paste, chicken, then stock',
    '01C4':'strawberry / sugar dissolution and reduction',
    '01C5':'four falafel portions, two independently measured faces',
    '02C1':'separate rice and tomato additions after the chicken and aromatics',
    '02C2':'aromatic mushroom broth and delayed greens',
    '02C3':'two-face cooking of the four formed cakes',
    '02C4':'three steam exposures for eighteen formed buns',
    '02C5':'indirect lemon and butter heating before whisking in eggs',
    '03C2':'two batches of filled French toast',
    '03C3':'aromatics, softened tomato base, eggs added last',
    '04C3':'reduction before dark chocolate and a late lime finish',
    '04C4':'mushroom, wine, cream and pasta additions',
    '05C2':'skin-on potato softening during wet heat',
    '05C3':'dry toast spices before oil, carrot, lentils and stock',
    '06C1':'onion base before chicken and paste, yoghurt last',
    '06C3':'beef, mushroom, onion and root stages before stock',
    '07C2':'covered cabbage braise and moisture retention',
    '07C3':'serial onion browning, wine deglazing and stock addition',
    '07C4':'passive absorption after removal from heat',
    '08C1':'rice hydration following spice bloom',
    '08C3':'both faces of the chicken breast batch',
    '08C4':'pork and vegetables before noodles and starch sauce',
    '09C1':'distinct stock additions and stirring between doses',
    '09C3':'seared beef, aromatics, and vinegar sauce',
    '09C4':'roux then stock, potatoes, fish and dairy finish',
    '10C1':'aromatics, tomato paste, fruit and stock reduction',
    '10C3':'sweet potato curry, coconut stock, delayed spinach and lime',
    '10C4':'pancetta then pasta, eggs only with power off',
}


def lots(spec):
    """Group sources survive subdivision. No extra mass for shared recipe lines."""
    phase = sorted(set(g['add_s'] for g in spec['groups']))
    data = []
    for i,g in enumerate(spec['groups']):
        count = max(1,math.ceil(g['mass_g']/48))
        if spec['id']=='10C3' and i==3:
            count = 18
        if spec['id']=='10C3' and i==5:
            count = 20
        if spec['id']=='06C1' and i==2:
            count = 24
        if spec['id']=='05C2' and i==0:
            count = 16
        if spec['id']=='03C3' and i==2:
            count = 4
        source_step = None
        if not g['source_lines']:
            if (spec['id'],g['name']) == ('05C2','salted water'):
                source_step = 1
            elif (spec['id'],g['name']) != ('08C1','rice cooking water'):
                raise ValueError(f"Ingredient without a source: {spec['id']} {g['name']}")
            else:
                source_step = 3
        grams = g['mass_g']/count
        for n in range(count):
            data.append(dict(group=i,lot=g['name'],add_s=g['add_s'],grams=grams,
                             rgb=g['rgb'],cup=phase.index(g['add_s']),sources=g['source_lines'],source_step=source_step))
    return phase,data


def disk(n,diam):
    # Hexagonal packing with 1 mm radial clearance per centre.
    return np.vstack([[0.,0.],ring(6,diam),ring(12,2*diam,np.pi/12)])[:n]


def pack(members,parts):
    result = []
    # A maximum of seven cells per layer, supporting arbitrary recipe group counts.
    z = .001
    for offset in range(0,len(members),7):
        layer = members[offset:offset+7]
        a = max(parts[i].radius for i in layer)
        xy = disk(len(layer),2*a+.0015)
        result.extend([[*uv,z+a] for uv in xy])
        z += 2*a+.001
    return np.array(result)


def thermal_step(p,source,wet,dt,grams=None,coverage=0.):
    # Two thermal nodes per cell. Evaporative loss limited by wet mass.
    grams = p.grams-p.vapor if grams is None else grams
    C = max(.2,grams*3.6)
    q = (0. if source is None else (source-p.C)*(.85 if wet else .54)*(p.radius/.015)**2)*dt
    d = dt*(p.C-p.core)*C/23
    env = dt*.014*(p.C-22)*(p.radius/.015)**2
    p.C += (q-d-env)/(.42*C)
    p.core += d/(.58*C)
    dm = min(max(0.,p.C-100.)*.42*C/2257.,max(0.,.58*p.grams-p.vapor))
    dm *= 1.-.84*coverage
    p.vapor += dm
    p.C -= dm*2257/(.42*C)
    p.brown += (1-p.brown)*(-math.expm1(-dt*max(0.,p.C-118.)*.00026))
    p.set_frac += (1-p.set_frac)*(-math.expm1(-dt*max(0.,p.core-59.)*.00045))
    p.received += q
    return q


class Course:
    def __init__(self,spec):
        self.key = spec['id']
        portions.configure(spec)
        self.spec = spec
        self.stage = STAGE[self.key]
        self.schedule,self.lots = lots(spec)
        self.observations = portions.Observations(spec,self.lots) if spec.get('ledger') else None
        self.cups = ['ENMix']+['ENAdd%d'%i for i in range(1,len(self.schedule))]
        self.parts = [Part('ENCell%02d'%i,g['grams'],min(.0151,.0047*g['grams']**(1/3)),
                           0.,g['rgb'],g['lot']) for i,g in enumerate(self.lots)]
        for p in self.parts:
            p.height = 2*p.radius
        self.members = [[i for i,g in enumerate(self.lots) if g['cup']==j] for j in range(len(self.cups))]
        self.plate = 'bowl' if self.key[:2]=='01' else 'ENDish'
        self.tools = [*self.cups,'ENPaddle',self.plate]
        self.limits = ['Hot-stage probe only. No full recipe signoff.',
            'Prepared groups stand in for upstream operations and side dishes.',
            'Finite-volume portions have rigid collision cores. No free jet or true cutting.',
            'Only endpoint and thermal measurements backed by this physical run are available.']
        from .curry import Coating,KEYS
        self.coating=Coating(self.observations,self.parts) if self.key in KEYS else None
        if self.coating:
            self.limits.append('Subgrid seasoning uses contact-driven surface tracers. Their exchange is conservative and empirical, not resolved fluid transport.')
        self.cuts=None
        self.aperture=None
        self.chilli=None
        if self.key=='04C3':
            from .chilli import Pot,TOOLS
            self.chilli=Pot(self)
            self.tools.extend(TOOLS)
            self.limits.append('Two-phase canned lot with estimated liquor. Reduced-order bulk convection and lid condensation. Aubergine arrives prepared, rice serving is absent.')
        self.rice=None
        if self.key=='09C1':
            from .risotto import Rice
            self.rice=Rice(self)
            self.limits.append('Uptake is a conservative stock tracer in a hot connected bed of coarse parcels. No individual grain fracture. Separate weighed cups supply the ladle doses.')
        if self.key in cutting.PREP:
            j=cutting.PREP[self.key][0]
            self.cuts=cutting.Cuts(self.key,self.members[j])
            for i in self.members[j]:
                self.parts[i].radius=cutting.PITCH/2.
            self.tools.extend([cutting.BLADE,cutting.RACK])
            if self.key=='10C3':
                self.limits.append('Spinach uses 20 clusters of folded leaves. Heat changes their appearance, rigid collision cores stay fixed.')
            self.limits[2]='Breakable seams approximate knife cuts on peeled lengths or boneless thighs. No arbitrary fracture.'
        self.limits += list(spec['requirements'].values())
        self.prev = None
        self.heat = np.zeros(len(self.parts))
        self.wet = spec['mode'] in ('simmer','steam')
        self.touched = np.zeros(len(self.parts))
        self.stir_distance = 0.
        self.first = {}
        self.pan = None

    def install(self,stage,k,usd_only=False):
        from ...scenes.kitchen.live import pose
        from pxr import Gf
        if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
            raise RuntimeError('recipe requires session layer')
        if k.independent:
            from .bodies import saucer
            if self.key[:2]=='02':
                # Author the lid at the documented clean landing site before
                # reset. The loaded bowl must never be poured through a lid.
                self.lid_start=np.array([.604,-.187,.89055])
                obj=stage.GetPrimAtPath('/World/Lid1')
                obj.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*self.lid_start))
                self.tools.append('Lid1')
            stations = k.live.fn['stations']
            if self.chilli:
                self.lid_start=np.array(pose(stage.GetPrimAtPath('/World/CasseroleLid'))[0])
            if self.key=='09C1':
                from . import pot_lid
                pot_lid.install(stage,stations['casserolelid'],usd_only)
                self.tools.extend([pot_lid.LID,pot_lid.REST,'Stockpot'])
            origin = np.array(stations['prep'])+[0,0,.006]
            if self.observations:
                from .worktops import find
                board=(self.cuts.cup,cutting.HALF) if self.cuts else None
                pts=find(stage,self.key,stations['prep'],stations['serve'],len(self.cups),board=board)
                if self.cuts:
                    self.knife_rack=pts[-1]
                    pts=pts[:-1]
                self.worktop=pts
                saucer(stage,'ENDish',pts[0],.125,.086,usd_only)
            else:
                saucer(stage,'ENDish',np.array(stations['serve'])+[0,0,.006],.12,.032,usd_only)
        else:
            stage.GetPrimAtPath('/World/knife').GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.089,.511,.9255))
            origin = pose(stage.GetPrimAtPath('/World/board'))[0]+[0.,0.,.038]
            if self.observations:
                stage.GetPrimAtPath('/World/bowl').GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.966,.187,.911))
                # Board spans y=.004..396. Keep all cup centres 55 mm
                # inside its boundary and avoid adjacent loads.
                offsets=[[-.107,-.091,0],[.107,-.091,0],[-.107,.091,0],[.107,.091,0]]
                self.worktop=np.vstack([[-.966,.187,.911],origin+np.array(offsets[:len(self.cups)]),origin+[0.,0.,-.004]])
        self.origins = []
        self.cup_heights = []
        loc = [[0.,0.],[-.151,0.],[.151,0.],[0.,.151],[0.,-.151],[-.151,.151],[.151,.151],[-.151,-.151],[.151,-.151]]
        for j,name in enumerate(self.cups):
            point = self.worktop[j+1] if self.observations else origin+[*loc[j],0.]
            self.origins.append(point)
            ids = self.members[j]
            if self.cuts and j==self.cuts.cup:
                self.cup_heights.append(.022)
                self.cuts.install(stage,point+[0,0,.007],self.knife_rack,self.parts,usd_only)
                continue
            offsets = pack(ids,self.parts)
            # Dimension by both parcel packing and the ingredient volume.
            # Leave freeboard for a small wave under acceleration.
            ml=sum(self.parts[i].grams for i in ids)
            scale_z = max(1.,(offsets[:,2].max()+.025)/.09,ml*1.e-6/(np.pi*.054**2*.079))
            self.cup_heights.append(scale_z*.093)
            cup(stage,name,point,usd_only,scale=1.06,scale_z=scale_z)
            for i,delta in zip(ids,offsets,strict=True):
                kind=produce.PROFILE.get((self.key,self.lots[i]['group']))
                if self.key=='10C3' and self.lots[i]['group']==5:
                    produce.leaf_patch(stage,self.parts[i],point+delta,i,usd_only)
                elif kind:
                    produce.install(stage,self.parts[i],point+delta,i,kind,usd_only)
                else:
                    particle(stage,self.parts[i],point+delta,usd_only,friction=.10)
        self.rest = self.worktop[-1] if self.observations else origin+[.081,-.079,-.004]
        spoon(stage,'ENPaddle',self.rest,usd_only)
        if self.cuts:
            from .aperture import describe,Aperture
            pan={'10C3':'Rondeau','06C1':'Casserole'}[self.key]
            self.tools.extend(n for n in k.live.fn['vessels'] if n not in self.tools)
            self.aperture=Aperture(describe(stage,pan,self.tools))
            self.limits.append('Uncovered simmer uses conservative utensil and vessel bounds sampled across the pan rim.')

    def respond(self,t,row):
        self.pan = t.pan
        if t.pan not in self.tools:
            self.tools.append(t.pan)
        xyz = np.array([x['xyz'] for x in row['pieces']])
        speed = np.linalg.norm(xyz-self.prev,axis=1)*20 if self.prev is not None else np.zeros(len(xyz))
        self.prev = xyz
        dt = .05 if row['time_s'] else 0.
        names = [p.name for p in self.parts]
        links = {name:set() for name in names}
        for pair,value in row['contacts_Ns'].items():
            if value<=1e-9:
                continue
            a,b = pair.split('/')
            if a in links:
                links[a].add(b)
            if b in links:
                links[b].add(a)
        def supported(root):
            s = {root}
            while True:
                orig = len(s)
                s.update(n for n in names if links[n]&s)
                if len(s)==orig:
                    return np.array([n in s for n in names])
        inside = np.linalg.norm(xyz[:,:2]-row['pan_xyz'][:2],axis=1)<t.metal['radius_m']+.005
        self.in_pan = supported(t.pan)&inside
        self.in_plate = supported(self.plate)&(np.linalg.norm(xyz[:,:2]-row['plate_xyz'][:2],axis=1)<.16)
        self.in_cup = [supported(c) for c in self.cups]
        if getattr(self,'pourer',None):
            j = self.cups.index(self.pourer.name)
            load=sum(self.parts[i].grams for i in self.members[j] if self.in_cup[j][i] and not self.in_pan[i])
            self.pourer.payload=load*.001
        self.touched += self.in_pan*dt
        impulse = sum(v for pair,v in row['contacts_Ns'].items() if 'ENPaddle' in pair and 'ENCell' in pair)
        if impulse>.0001:
            self.stir_distance += float(speed[self.in_pan].sum())*dt
        # Internal contact conduction follows the measured contiguous bed.
        temp = np.array([p.C for p in self.parts])
        i,j = cKDTree(xyz).query_pairs(.036,output_type='ndarray').T
        bed = self.in_pan[i]&self.in_pan[j]
        i,j = i[bed],j[bed]
        dq = np.zeros(len(temp))
        q = (temp[j]-temp[i])*dt*(.68 if self.wet else .19)
        np.add.at(dq,i,q)
        np.add.at(dq,j,-q)
        cover=0.
        if self.chilli:
            from .chilli import geometry,convection
            geo=geometry(row)
            cover=geo[2]
            dq+=convection(temp,self.in_pan,np.array([p.grams-p.vapor for p in self.parts]),dt)
        energy = 0.
        for i,(p,item) in enumerate(zip(self.parts,row['pieces'])):
            direct = t.pan in links[p.name] and self.in_pan[i]
            if self.in_pan[i]:
                self.first.setdefault(i,row['t'])
            src = row['pan_C'] if direct else None
            p.C += dq[i]/(.42*max(.2,(p.grams-p.vapor)*3.6))
            q = thermal_step(p,src,self.wet,dt,coverage=cover if self.in_pan[i] else 0.)
            self.heat[i] += q
            energy += q
            item.update(source_group=self.lots[i]['group'],mass_g=p.grams-p.vapor,
                        input_C=src,heat_J=q,internal_J=dq[i],in_pan=bool(self.in_pan[i]),
                        in_plate=bool(self.in_plate[i]),ingredient=p.group)
        if t.k.independent:
            debit(t.k,t.pan,energy)
        else:
            pan = t.k.live.pans[t.pan]
            pan.T[pan.inner] -= energy/pan.cap[pan.inner].sum()
        row['heat_J'] = energy
        grams = np.array([p.grams-p.vapor for p in self.parts])
        row['food_signals'] = dict(active_power_W=row['power_W'],pan_C=row['pan_C'],spoon_contact_N=impulse/.05,
            in_pan_g=float(grams[self.in_pan].sum()),plated_g=float(grams[self.in_plate].sum()),
            evaporated_g=float(sum(p.vapor for p in self.parts)),max_speed_m_s=float(speed.max()),
            unheld_fraction=float(np.mean([p['peak_N']==0 for p in row['pieces']])),
            support_fraction=float(np.mean(self.in_plate)),stir_path_m=self.stir_distance)
        surface=np.array([p.C for p in self.parts])
        row['bed_C'] = float(np.average(surface[self.in_pan],weights=grams[self.in_pan])) if self.in_pan.any() else None
        if self.key=='09C1' and 'CasseroleLid' in row['tools']:
            from .pot_lid import support
            row['food_signals']['lid_resting']=float(support(row))
        if self.key[:2]=='02':
            from robokitchen.english.cook.couscous.model import cover_area
            pos,r=t.k.read('Lid1')
            pan,basis=t.k.read(t.pan)
            rel=(pos-pan)@basis
            imp=sum(v for pair,v in row['contacts_Ns'].items() if set(pair.split('/'))=={'Lid1',t.pan})
            row['food_signals']['lid_cover_frac']=min(1.,float(cover_area(np.linalg.norm(rel[:2]),.120,.108)
                *max(0.,r[:,2]@basis[:,2]))) if imp>1.e-9 and abs(rel[2]-.122)<.007 else 0.
        if self.observations:
            self.observations.step(xyz,surface,np.array([p.core for p in self.parts]),self.in_pan,
                    self.in_plate,impulse/.05,row['pan_C'],dt,row['food_signals'])

        if self.chilli:
            row['food_signals'].update(self.chilli.read(row,self.parts,self.in_pan,self.in_plate,dt,geo))
        if self.rice:
            row['food_signals'].update(self.rice.read(t.pan,row,self.parts,self.in_pan,dt))
        if self.coating and t.pan in row['tools']:
            row['food_signals'].update(self.coating.step(row,t.pan,self.in_pan,surface,dt))
            row['film']=self.coating.record()
        if self.cuts:
            row['prep_cut']=self.cuts.observe(row,names)
            row['cut_xyz']=row['tools'][self.cuts.board]['xyz_m']
            row['food_signals'].update(self.cuts.signals(self.in_pan))
            if self.aperture:
                row['food_signals']['lid_cover_frac']=self.aperture.sample(row['tools'])

    def audio_sources(self,t,row):
        from robokitchen.english.cook.sound import measured
        wet=np.flatnonzero(self.in_pan) if self.wet else []
        return measured(t,row,tool='ENPaddle',vessel=t.pan,wet=wet)

    def measurements(self,t):
        basis=portions.manifest(self.spec,self.lots,self.parts,self.in_plate,self.in_pan|np.logical_or.reduce(self.in_cup))
        basis.setdefault('recipe_url',self.spec['source']['url'])
        if self.chilli:basis.update(lid_simmer=self.chilli.record())
        if self.rice:basis.update(stock_tracer=self.rice.record())
        if hasattr(self,'simmer'):
            basis.update(simmer_monitor=dict(longest_s=self.simmer.longest,final_span_s=self.simmer.observed,
                        final_tender=self.simmer.tender,filtered_vapor_g_s=self.simmer.rate))
        if self.aperture:
            basis.update(aperture=self.aperture.desc)
        if self.cuts:
            basis.update(preparation=dict(seams=self.cuts.pairs,fracture_s=self.cuts.first,
                         cut=self.cuts.valid,material=self.cuts.kind,initial_lengths=len(self.cuts.lines)))
        return dict(task_id=self.key,variant='component',floor_radius_m=t.metal['radius_m'],**basis,
                    scope=self.stage,components=self.lots,assisted_bodies=self.tools,
                    measured_group_mass_g=[sum(p.grams for p,g in zip(self.parts,self.lots) if g['group']==j)
                                           for j in range(len(self.spec['groups']))],
                    still_required=self.spec['gaps'])

    def paint(self,t):
        from pxr import UsdGeom
        if self.coating:
            self.coating.apply_color(self.parts)
        vis = np.ones(len(self.parts),bool)
        report = {}
        for i,p in enumerate(self.parts):
            if hasattr(p,'form'):
                if p.form=='spinach':
                    p.wilt=float(-np.expm1(-self.observations.wilt[i]/180.))
                produce.paint(p)
                vis[i]=False
            else:
                p.xyz = np.empty((0,3))
        if self.cuts:
            report['blade']=self.cuts.skin(t,self.parts)
        if self.wet:
            for body,selection in [*zip(self.cups,self.in_cup),(t.pan,self.in_pan),(self.plate,self.in_plate)]:
                idx = np.flatnonzero(selection&vis)
                if not len(idx):
                    continue
                center,rot = t.k.read(body)
                if rot[2,2]<.93:
                    continue
                radius = t.metal['radius_m']-.006 if body==t.pan else .112 if body==self.plate else .05
                pos = self.prev[idx]
                if (np.max(np.ptp(pos,axis=0))>.26 or
                        np.max(np.linalg.norm(pos[:,:2]-center[:2],axis=1))>radius+.008):
                    continue
                sample = [self.parts[i] for i in idx]
                lower = np.full(len(idx),center[2]+(t.floor if body==t.pan else .002))
                info=sauce.draw(t,sample,pos,lower,center[:2],radius,self.observations is not None)
                if info is not None:
                    report[body]=info
                    vis[idx]=False
        if self.wet and getattr(self,'pourer',None) is not None:
            from .streams import draw
            draw(t,self,vis,report)
        for i in np.flatnonzero(vis):
            p = self.parts[i]
            mesh = UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
            mesh.MakeVisible()
            v,f = p.original
            p.xyz,p.field = v,np.full(len(v),p.C)
            tint = np.array(getattr(p,'tint_rgb',p.rgb))*(1-p.brown)+np.array([.32,.104,.048])*p.brown
            upload(mesh,v,f,np.tile(tint**2.2,(len(v),1)))
        return report

    def route(self,t,g,dst,phase):
        dst = np.array(dst)
        if t.k.independent:
            from robokitchen.english.cook.bridge.batch import route
            via = route(self.key[:2],g.pos[None],dst[None],max(1.24,dst[2]+.12,g.pos[2]+.15))
        else:
            from robokitchen.english.cook.bridge.one import route
            via = route(g.pos[None],dst[None])
        for point in via[:-1]:
            g.go(t,phase,point[0],speed=.32)

    def pour(self,t,j):
        if self.cuts and j==self.cuts.cup:
            return self.cuts.transfer(t,self)
        name = self.cups[j]
        mass = sum(self.parts[i].grams for i in self.members[j])/1000
        # Compensate only gravity on the vessel. Once a portion leaves the
        # spout, no reference or load is ever supplied to that portion.
        g = Guide(t,name,.255,[0,0,.036],[.055,.055,.078],max(13.,(mass+.255)*23.),payload=mass)
        start = g.pos.copy()
        self.pourer=g
        lip = np.array([.065,0,self.cup_heights[j]])
        pivot = t.center()+[-.023,0,.163]
        overhead = max(.055,lip[2]-.012)
        self.route(t,g,pivot-lip+[0,0,overhead],'approach')
        g.tilt(t,'tip',pivot+[0,0,overhead],lip,1.04,1.9)
        g.go(t,'lower',pivot-g.rot@lip,duration=.6)
        from .streams import liquid_ids
        liquid=liquid_ids(self,j)
        observed=False
        def falling():
            nonlocal observed
            if observed or not len(liquid):return
            # Trigger the review camera on an unsupported portion below
            # the lip moving toward the pan, not on a fixed timer.
            free=liquid[~(self.in_cup[j][liquid]|self.in_pan[liquid]|self.in_plate[liquid])]
            if not len(free):return
            rel=self.prev[free]-t.center()
            if ((rel[:,2]>.012)&(rel[:,2]<.155)&(np.linalg.norm(rel[:,:2],axis=1)<.135)).any():
                t.capture('free_pour%02d'%j)
                observed=True
        g.tilt(t,'pour',pivot,lip,2.06,1.75,initial=1.04,after_step=falling)
        g.payload = 0.
        t.capture('addition%02d'%j)
        g.pause(t,'drain',1.1)
        g.tilt(t,'withdraw',pivot+[0,0,overhead],lip,0.,2.2,initial=2.06)
        self.route(t,g,start+[0.,0.,.0006],'return')
        self.pourer=None
        t.wait(.75,'settle')

    def stir(self,t,seconds):
        if seconds<.5:
            return
        g = Guide(t,'ENPaddle',.037,[-.013,0,.062],[.022,.019,.094],3.)
        g.stiff = True
        self.route(t,g,t.center()+[0.,0.,.155],'reach')
        g.go(t,'lower',t.center()+[0.,0.,.006],np.eye(3),duration=1.2)
        radius = max(.009,(t.metal['radius_m']-.038)*.83)
        for i in range(round(seconds*20)):
            if self.coating or self.rice or self.chilli:
                # Ease into nested sweeps. Alternate the centreline and rim,
                # so a single circular track cannot miss the central paste.
                elapsed=i*.05
                a=2.85*elapsed
                reach=radius*(.59+.4*np.cos(elapsed*1.25))*min(1.,elapsed/.65)
                g.pos=t.center()+[reach*np.sin(a),reach*np.cos(a),.008+.005*np.sin(a*1.63)]
            else:
                a = i*.175
                g.pos = t.center()+[radius*np.sin(a),radius*np.cos(a),.009+.006*np.sin(a*1.7)]
            t.tick('stir',g)
        g.go(t,'clear',t.center()+[0.,0.,.16],duration=.85)
        self.route(t,g,self.rest,'park')
        t.wait(.6,'release')

    def serve_pan(self,t):
        # A supported pan-to-dish transfer. No food body is directly loaded.
        from pxr import UsdPhysics
        root = t.k.stage.GetPrimAtPath('/World/'+t.pan)
        props = UsdPhysics.MassAPI(root)
        m = float(props.GetMassAttr().Get())
        cm = np.asarray(props.GetCenterOfMassAttr().Get(),dtype=float)
        if cm.shape!=(3,) or not np.isfinite(cm).all():
            cm = np.zeros(3)
        kg = sum(self.parts[i].grams for i in np.flatnonzero(self.in_pan))*.001
        g = Guide(t,t.pan,m,cm,[.138,.113,.073],max(35.,(kg+m)*27.),payload=kg)
        home,r = g.pos.copy(),g.rot.copy()
        target = t.pos(self.plate)
        lip = r.T@[-t.metal['radius_m'],0.,.086]
        pivot = target+[.015,0,.19]
        self.route(t,g,pivot-r@lip,'carry')
        g.tilt(t,'serve',pivot,lip,-1.96,3.4,r)
        g.pause(t,'drain',1.4)
        t.capture('decant','plate')
        g.payload = 0.
        g.tilt(t,'right',pivot,lip,0.,3.2,r,initial=-1.96)
        self.route(t,g,home+[0,0,.002],'remove')
        t.wait(2.0,'release')

    def cover(self,t,close):
        g=Guide(t,'Lid1',.23,[0,0,.023],[.099,.099,.042],7.)
        dest=t.pos(t.pan)+[0,0,.124] if close else self.lid_start
        phase='cover' if close else 'uncover'
        for point in ([*g.pos[:2],1.23],[*dest[:2],1.23],dest):
            g.go(t,phase,point,np.eye(3))
        t.wait(1.,'settle')
        t.capture('covered' if close else 'uncovered')

    def run(self,t):
        t.wait(1.,'settle')
        t.capture('ingredients','prep')
        from .stove_route import PREHEAT,PATHS,sequence
        from .serving_view import drive_to_view
        if self.key in PREHEAT:
            path=PREHEAT[self.key]
            drive_to_view(t,path[0],(('view_stove',q) for q in sequence(path)),tag='stove_mast',site='pan')
        if self.key=='09C1':
            from .pot_lid import lift
            if not lift(t):
                t.capture('lid_missed')
                return
        if self.cuts:
            t.capture('uncut','cut')
            self.cuts.perform(t,self)
            if self.spec.get("diagnostic") or not self.cuts.valid.all():
                return
        import os
        interrupted=os.getenv('EN_NEGATIVE')=='raw'
        # An underpowered burner and a rushed cook. Keep every dose, tool,
        # lid, ingredient and receiving vessel, even for early service.
        from .simmer import PREHEAT as CURRY_PREHEAT,finish_sim
        t.preheat(42. if interrupted else CURRY_PREHEAT.get(self.key,self.spec['setpoint_C']))
        origin = t.row['t']
        schedule = self.schedule+[self.spec['duration_s']]
        for j,begin in enumerate(self.schedule):
            if self.key=='10C4' and begin>=315:
                t.target = None
                t.until('off',lambda:t.row['power_W']<=.1,8.)
            self.pour(t,j)
            if not self.in_pan[self.members[j]].any():
                t.capture('missed_dose')
                return
            if self.key=='07C4':
                t.target = None
            period = schedule[j+1]-begin
            now = t.row['t']
            loaded = max(self.first.get(i,now) for i in self.members[j])
            mix_time=min(period*.55,self.spec['mix_s']*period/self.spec['duration_s'])
            if self.chilli and j in (4,5):
                mix_time=9. if j==4 else 14.
            if self.key=='10C3' and j in (2,3,5,6):
                mix_time={2:4.,3:22.,5:12.,6:4.}[j]
            if self.key=='06C1' and j in (2,3,5):
                mix_time={2:10.,3:9.,5:8.}[j]
            if self.rice and 4<=j<=7 and not interrupted:
                # Retain the real elapsed stirring interval, then observe
                # absorption before a subsequent pour. Limit recovery time
                # and leave the measured failure visible in the trace.
                t.target=132. if j==4 else 114.
                mix_time=max(0.,period-15.)
            self.stir(t,min(mix_time,4.) if interrupted or self.spec.get('diagnostic') else mix_time)
            if self.chilli and j==5:
                from .chilli import simmer
                simmer(t,self,interrupted or self.spec.get('diagnostic',False))
                continue
            if self.rice and 4<=j<=7 and not interrupted:
                for attempt in range(5):
                    if self.rice.ready(j,t.row['food_signals']):break
                    if attempt==0:t.capture('stock_check%d'%j)
                    self.stir(t,35.)
                if not self.rice.ready(j,t.row['food_signals']):
                    t.capture('insufficient_uptake%d'%j)
                    break
            use_lid=(self.key=='02C1' and j==len(self.schedule)-1) or (self.key=='02C2' and j==0)
            if use_lid:
                self.cover(t,True)
                loaded=t.row['t']
            remaining = max(0.,(loaded+period if self.observations else origin+schedule[j+1])-t.row['t'])
            if self.chilli and self.spec.get('diagnostic'):
                remaining=min(remaining,2.)
            if self.coating and j==4 and not interrupted:
                finish_sim(t,self,t.row['t']+remaining)
            else:
                t.wait(min(remaining,5.) if interrupted else remaining,'contact')
            t.capture('stage%02d'%j)
            if use_lid:self.cover(t,False)
        t.target = None
        t.until('off',lambda:t.row['power_W']<=.1,8.)
        self.serve_pan(t)
        if self.key in PATHS and self.in_plate.any():
            if t.row.get('fixture') or t.row['power_W']>.1:
                raise RuntimeError('cannot move to service until the cookware is released and power is off')
            path=PATHS[self.key]
            drive_to_view(t,path[0],(('view_plated',q) for q in sequence(path)))
            t.wait(.5,'settle_at_counter')
        t.capture('served','plate')


def judge(rows,spec):
    """Assess physical stage only, never issue success with omitted stages."""
    times,records = lots(spec)
    n = len(records)
    first = np.full(n,np.inf)
    heat = np.zeros(n)
    stop = deque(maxlen=21)
    plate_s = np.zeros(n)
    count = 0
    bad = set()
    peak = 0.
    for row in rows:
        if len(row['pieces'])!=n or abs(row['time_s']-.05*count)>.00001:
            bad.add('observation mismatch')
            break
        count += 1
        peak = max(peak,row['power_W'])
        stop.append(row)
        if abs(sum(p['heat_J'] for p in row['pieces'])-row['heat_J'])>1.e-6:
            bad.add('energy')
        for i,(p,g) in enumerate(zip(row['pieces'],records)):
            if p['peak_N'] or abs(p['mass_g']+p['vapor_g']-g['grams'])>1.e-5:
                bad.add('food force or mass')
            if p['in_pan']:
                first[i] = min(first[i],row['time_s'])
            heat[i] += p['heat_J']
    additions = [float(np.min(first[[g['cup']==j for g in records]])) for j in range(len(times))]
    final = len(stop)==21 and all(r['power_W']<1. and not r.get('fixture') for r in stop)
    if stop:
        plate_s = np.array([[p['in_plate'] for p in r['pieces']] for r in stop]).sum(0)*.05
    def stage(peak,arrivals,heat,plated,final):
        return bool(not bad and peak>0 and np.isfinite(arrivals).all() and
                    np.all(np.diff(arrivals)>0.) and min(heat)>0 and min(plated)>=.8 and final)
    check = stage(peak,additions,heat,plate_s,final)
    neg = dict(no_action=stage(0,additions,heat,plate_s,final),
               early_stop=stage(peak,additions,heat,plate_s,False),
               missing_portion=stage(peak,additions,heat,np.r_[0,plate_s[1:]],final),
               cold=stage(peak,additions,heat*0,plate_s,final))
    if len(additions)>1:
        neg['reverse'] = stage(peak,additions[::-1],heat,plate_s,final)
    return dict(success=False,physical_stage=check,observed_heat_J=heat.tolist(),errors=sorted(bad),
                recipe_unverified=spec['requirements'],source=spec['source']['url'],
                near_miss_pending=spec['negative'],first_additions_s=[x if np.isfinite(x) else None for x in additions]),neg
