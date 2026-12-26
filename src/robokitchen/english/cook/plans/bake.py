"""Native oven fixtures. Read-only source references and session-local geometry."""
from __future__ import annotations
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules

import json
import math
import os

import numpy as np

from ..bodies import Part, place, vectors
from .oven import Oven,TRAY,SALMON_DWELL
from . import oven_audio,tray_surface,crumble,pie,oven01,salmon,fillet_surface,fillet_finish,bread,oven_eval  # pin the streaming scorer before a long-running bake
from .oven_stage import LOADS,Exposure,inventory,landing_offset
from .brush import LOADS as BRUSH_LOADS,Brush


class Bake:
    def __new__(cls,spec):
        if (spec['id']=='04C5' and os.getenv('EN_TRAYBAKE')=='1'
                and not (spec.get('diagnostic') is True and os.getenv('EN_OVEN_TRANSFER_PROBE')=='1')):
            from .traybake import TrayBake
            return TrayBake(spec)
        if spec['id']=='04C1' and os.getenv('EN_YORKSHIRE','0')=='1':
            from .yorkshire import Yorkshire
            return Yorkshire(spec)
        return super().__new__(cls)

    def __init__(self,spec):
        self.spec = spec
        self.key = spec['id']
        self.visual_f = self.key=='03C4' and os.getenv('EN_SALMON_REV','C')=='F'
        self.visual_d = self.visual_f or (self.key=='03C4' and os.getenv('EN_SALMON_REV','C')=='D')
        if self.visual_f:
            from . import fillet_f
            self.flesh=fillet_f
        self.visual_c = self.key=='03C4' and os.getenv('EN_SALMON_REV','C') in ('C','D','F')
        self.oven = Oven(spec)
        self.tools = [TRAY]
        self.previous = None
        self.treatment = None
        self.cut = None
        self.exposure = Exposure(spec) if self.key in LOADS else None
        self.rules = _recipe_rules().get(self.key)
        self.limits = list(self.oven.limits)
        if oven_audio.enabled(self.key) and not self.oven.blocked:
            self.audio_sources=oven_audio.emit
            self.limits.append('Sound gains are empirical proxies from contact, relative motion, cavity losses and mass loss. No calibrated acoustic transfer function.')
        if self.oven.transfer_probe:
            self.limits.append('Transfer diagnostic. Preassembled load, full preheat, 45 seconds of closed-door heating. Not a recipe or full oven result.')
        if self.oven.extended:
            self.tools.extend(oven01.WATCH)
            self.limits.append('Kitchen 01 uses native door, dial, rack and sheet, with a separate measured-joint thermal extension.')
            if self.oven.smoke:
                self.limits.append('Short inlet and outlet mechanics check. The full recipe duration is intentionally absent.')
        self.probe_s = 0.
        self.baked_s = self.in_band_max_s = 0.
        if self.key=='03C4':
            self.tools.extend([salmon.BRUSH,salmon.FORK])
            self.treatment = salmon.Treatment()
            self.parts = [Part('ENFillet%d'%i,salmon.MASS,.037,salmon.THICKNESS,
                                (1.,.42,.20),'salmon') for i in range(4)]
            self.slots = np.c_[fillet_surface.X if self.visual_c else salmon.X,np.zeros(4),np.full(4,.0158)]
            if self.visual_f:
                self.limits.append('F preserves the C contact hull, with rounded dense surface, oblique muscle and cut planes. Visual heat and dry cracking remain material estimates.')
            elif self.visual_d:
                self.limits.append('D uses the same rigid C hull. Heat-responsive surface relief and white edges are visual approximations.')
            self.limits += [
                'The fillets start skinless and spaced on a clean baking dish.',
                'One brush carries seasoned oil. Deposition uses measured strokes and a finite film inventory.',
                'Fork-induced flaking is a compliant seam under measured load. The rigid core remains intact.',
                'Temperature and opacity use a two-node model. No microbiological or safety claims.',
                'Omit optional sides. Service uses the baking dish on a separate support.']
        elif self.key=='07C5':
            from . import potato
            self.tools.append(potato.KNIFE)
            self.cut = potato.Contact()
            self.parts,self.slots = potato.layout()
            self.limits += [
                'Eight nominal potatoes, using the English policy count and source mass.',
                'The knife loads the skin of each supported potato. The mesh responds to measured work.',
                'Underlying hulls are rigid. Deep cuts and a 2 mm depth stop cannot yet be certified.',
                'The surface brush cannot verify inter-slice oiling, crushed garlic, rosemary or a midpoint baste.']
        else:
            from .baked_shapes import allocate
            self.parts,self.slots,notes = allocate(spec)
            self.limits.extend(notes)
        self.rake=None
        if self.key=='03C5' and not self.oven.transfer_probe:
            from .fork_crumb import Rake
            self.rake=Rake()
            self.tools.append(salmon.FORK)
            self.limits.append('One pressure field responds to a loaded fork on the crumb bed. The aggregate load stays rigid. Oats start on the bed. Slicing, rubbing and cream are absent.')
        self.lids=pie.Lids() if self.key=='06C2' else None
        if self.lids:
            self.tools.append(pie.FORK)
            self.limits.append('Four fork presses per pie load its rim. Central venting follows a real brush stroke. The sixteen contact bodies stay intact.')
        self.shaping=bread.Pressure(self.key) if self.key in bread.CASES else None
        if self.shaping:
            self.tools.append(self.shaping.tool)
            self.limits.append('Dough deformation is a contact-driven surface field on one rigid loaf. The substrate hull stays intact.')
        self.brush = Brush(spec) if self.key in BRUSH_LOADS else None
        if self.brush is not None:
            self.tools.append(salmon.BRUSH)
            self.limits.append('Brush deposits are finite non-inertial surface tracers. Heat capacity and inertia track the original substrate.')
        self.herbs=None
        if self.key=='10C5' and os.getenv('EN_FOCACCIA')=='1' and not self.oven.transfer_probe:
            from . import focaccia
            self.herbs=focaccia.Herbs()
            self.tools.extend([focaccia.PLATE,*focaccia.HERBS])
            p=self.parts[0]
            p.crust_vapor=p.crumb_vapor=0.
            self.limits=[s for s in self.limits if 'rosemary insertion' not in s.lower()]
            self.limits.extend([
                'The dough is supplied proofed. Initial mixing, proofing and final oil and cuts are unverified.',
                'Six rigid sprigs start on a separate saucer. A breakaway contact seal on the tip releases each one over a previously formed well.',
                'A supported sprig must have been pressed into an existing brined impression. Geometry deforms on a rigid substrate. No free dough fracture.',
                'A dryable crust and wet crumb share 375 g water and exchange heat. Sprig mass has mechanical inertia but no separate temperature sensor.'])
        self.start = self.slots.copy()
        if self.key=='09C2':
            self.start[:,2] += .00065
        if self.exposure:
            self.limits.append(self.exposure.load.observed)
        self.part_meta = [dict(name=p.name) for p in self.parts]

    def install(self,stage,k,usd_only=False):
        if self.exposure is not None or self.treatment is not None:
            from .roasting import dish
            if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
                raise RuntimeError('fixtures require the session layer')
            stations=(dict(prep=oven01.PREP,serve=oven01.SERVE)
                      if self.key=='01C3' else k.live.fn['stations'])
            from types import SimpleNamespace
            shape = self.exposure.load if self.exposure else SimpleNamespace(
                dx=0.,dy=0.,width=.118 if self.visual_c else .103,depth=.097,lip=.018)
            prep=np.asarray(stations['prep'])+[shape.dx,shape.dy,.006]
            landing=np.asarray(stations['serve'])+landing_offset(self.key)
            self.plate='ENDish'
            dish(stage,TRAY,prep,shape.width,shape.depth,shape.lip,.39,usd_only,self.key)
            dish(stage,self.plate,landing,shape.width+.017,shape.depth+.017,.009,.5,usd_only)
            self.oven.install(stage,usd_only=usd_only)
            for i,p in enumerate(self.parts):
                self.spawn(stage,p,prep+self.start[i],i+77,usd_only)
        else:
            place(stage,k,self,usd_only=usd_only)
        if self.herbs:
            self.herbs.install(stage,usd_only)
        if self.rake:
            salmon.setup_tool(stage,salmon.FORK,usd_only)
        if self.lids:
            salmon.setup_tool(stage,pie.FORK,usd_only,pie.HOME)
        if self.shaping:
            bread.install(stage,self.key,usd_only)
        if self.brush is not None:
            salmon.setup_tool(stage,salmon.BRUSH,usd_only,self.brush.start)
        if self.treatment is not None:
            for name in salmon.TOOLS:
                salmon.setup_tool(stage,name,usd_only)

    def spawn(self,stage,p,origin,seed,usd_only=False):
        from robokitchen.english.cook.bridge.native import body
        from pxr import UsdGeom as G
        i = seed-77
        if self.treatment is not None:
            v,f,hull=(self.flesh.mesh(i) if self.visual_f else
                      fillet_surface.shape(i) if self.visual_c else salmon.fillet(i))
            p.opacity = p.seam = 0.
            p.film = self.treatment.films[i]
        elif self.cut is not None:
            from . import potato
            v,f,hull = potato.body(i)
            p.kerf = self.cut.depth[i]
        else:
            from .baked_shapes import mesh
            v,f,hull = mesh(self.spec,p,i)
        root = body(stage,p.name,origin,np.eye(3),p.grams*.001,[hull],(v,f))
        if not usd_only:
            from pxr import PhysxSchema as X
            X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
            rb = X.PhysxRigidBodyAPI.Apply(root)
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateSolverPositionIterationCountAttr(18)
            rb.CreateSolverVelocityIterationCountAttr(6)
            rb.CreateMaxDepenetrationVelocityAttr(.1)
            rb.CreateAngularDampingAttr(1.5)
            shape = X.PhysxCollisionAPI.Apply(root.GetChild('shape_0'))
            shape.CreateContactOffsetAttr(.00028)
            shape.CreateRestOffsetAttr(0.)
        p.color = G.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
        p.xyz,p.original = v,(v,f)
        if p.group=='tray_fillet':
            p.film = np.zeros(12,dtype=bool)
            p.opacity = p.seam = 0.
        if self.visual_f:
            self.flesh.prepare(stage,root,p,i)
        elif self.visual_c or p.group=='tray_fillet':
            fillet_surface.prepare(stage,root,p,i)
            if self.visual_d:
                fillet_finish.prepare(p,i)
        if p.group in tray_surface.STYLES or p.group in ('mince_pie','cookie'):
            tray_surface.matte(stage,root,.92 if p.group=='crumble' else .78)
        self._render(i)

    def _render(self,i):
        p = self.parts[i]
        if p.group=='tray_fillet':
            p.opacity=p.set_frac
        if self.herbs:
            from .focaccia import paint
            paint(p,self.shaping,self.brush)
        elif p.group=='crumble':
            deformed=self.rake and self.rake.deform(p)
            rgb=crumble.colour(p)
            if deformed:
                from pxr import UsdGeom
                from ..surface import upload
                upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),p.xyz,p.original[1],rgb)
            elif rgb is not None:
                p.color.Set(vectors(rgb))
        elif self.visual_f:
            self.flesh.paint(p)
        elif self.visual_d:
            fillet_finish.paint(p)
        elif self.visual_c or p.group=='tray_fillet':
            fillet_surface.paint(p)
        elif self.treatment is not None:
            salmon.update_surface(p,i)
        elif self.cut is not None:
            from . import potato
            potato.paint(p,i,self.brush)
        else:
            from .baked_shapes import colours
            colour = colours(self.spec,p,i)
            if self.brush:
                colour = self.brush.colour(p,i,colour)
            if self.lids:
                self.lids.paint(p,i,colour)
            elif self.shaping:
                self.shaping.paint(p,colour)
            else:
                p.color.Set(vectors(colour))

    def paint(self,t):
        for i in range(len(self.parts)):
            self._render(i)
        details=dict(food=[p.group for p in self.parts],oven_dish_C=self.oven.dish_C)
        if self.herbs:
            self.herbs.paint(self.parts[0])
            details.update(sprigs_on_loaf=len(self.herbs.witness.still),
                crust_vapor_g=self.parts[0].crust_vapor,crumb_vapor_g=self.parts[0].crumb_vapor)
        if self.visual_d:
            details.update(visual_revision='F' if self.visual_f else 'D',surface_set=[p.shell_set for p in self.parts],
                           core_opacity=[float(p.opacity) for p in self.parts],
                           coated=[int(p.film.sum()) for p in self.parts])
        return details

    def view(self,t,site,tag):
        at = np.asarray(t.row[site+'_xyz'])
        if site=='herbs' and self.herbs:
            eye=at+np.array([.044,-.134,.221])
            fov=53.
        elif site=='oven' and self.oven.site:
            direction = np.array(self.oven.site['outward'])
            eye = at+.54*direction+[0.,0.,.132]
            fov = 50. if self.exposure else 40.
        elif self.key in ('03C5','04C2','06C2','10C5'):
            zoom={'03C5':1.,'04C2':.90,'06C2':1.46,'10C5':1.50}[self.key]
            eye=at+np.array([.077,-.277,.403])*zoom
            fov=55.
        elif self.visual_d:
            # The sloped sightline shows the cooked sides and tapered belly.
            eye = at+np.array([.14,-.33,.24])
            fov = 54.
        elif self.visual_c:
            eye = at+np.array([.026,-.118,.459])
            fov = 49.
        else:
            zoom = max(1.,self.exposure.load.width/.128,self.exposure.load.depth/.119) if self.exposure else 1.
            eye = at+np.array([.13,-.165,.36])*zoom
            fov = 48.
        t.k.eye = eye
        d = at-eye
        t.k.yaw = math.atan2(d[0],d[1])
        t.k.pitch = math.atan2(d[2],np.linalg.norm(d[:2]))
        t.k.fov = fov

    def respond(self,t,row):
        self.oven.respond(t,row)
        if self.oven.blocked:
            row['signals'] = row['food_signals'] = dict(active_power_W=0.)
            return
        o = row['oven']
        power = max(0.,(o['oven_J']-self.previous['oven']['oven_J'])*20.) if self.previous else 0.
        speed = max((math.dist(p['xyz'],q['xyz'])*20.
                     for p,q in zip(row['pieces'],self.previous['pieces'])),default=0.) if self.previous else 0.
        signals = dict(active_power_W=power,oven_effective_C=o['air_C'],food_core_C=min(p.core for p in self.parts),
                       support_fraction=sum(p['support']=='oven_tray' for p in row['pieces'])/len(self.parts),
                       unheld_fraction=float(not row.get('fixture') and o['tray_peak_N']==0.),
                       max_speed_m_s=speed)
        if self.treatment is not None:
            for p,item in zip(self.parts,row['pieces']):
                item.update(core_C=p.core,brown=p.brown)
            signals.update(self.treatment.signals(row,self.part_meta))
            for i,p in enumerate(self.parts):
                p.opacity,p.seam = self.treatment.opaque[i],self.treatment.seam[i]
                if self.visual_d:
                    dt=row['t']-self.previous['t'] if self.previous else 0.
                    fillet_finish.advance(p,row,i,dt)
            row['fillets'] = dict(covered_cells=self.treatment.films.sum(1),opaque=self.treatment.opaque,
                                  seam_m=self.treatment.seam,probe_peak_N=self.treatment.peak)
            if 165.<=o['air_C']<=195. and signals['salmon_in_oven_count']==4 and o['door']<.04:
                self.baked_s += .05
                self.in_band_max_s=max(self.in_band_max_s,self.baked_s)
            else:
                self.baked_s = 0.
        if self.shaping:
            signals.update(self.shaping.sample(row,self.parts[0].name))
        if self.brush:
            signals.update(self.brush.sample(row,self.part_meta))
        if self.herbs:
            from .focaccia import PLATE
            row.update(herb_grip=self.herbs.seal,herbs_xyz=row['tools'][PLATE]['xyz_m'])
            f=self.parts[0]
            row['pieces'][0].update(brown=f.brown,set_frac=f.set_frac)
            signals.update(self.herbs.witness.sample(row,f.name,self.shaping,self.brush))
        if self.key=='03C5':
            p=self.parts[0]
            if self.rake:
                signals.update(self.rake.sample(row,p.name))
            signals.update(apple_soft_frac=p.set_frac,crumb_brown_frac=p.brown,
                           apple_C=p.core,crumb_C=p.C)
        if self.lids:
            signals.update(self.lids.sample(row,self.part_meta,self.brush.covered.mean(axis=1)))
        if self.cut is not None:
            signals.update(self.cut.sample(row,self.parts))
            row['cuts'] = dict(work_J=self.cut.energy,depth_m=self.cut.depth)
            signals['potato_oven_frac'] = signals['support_fraction'] if o['tray_seated'] else 0.
        if self.exposure is not None:
            landed = 'ENDish/ENMix' in o['tray_contacts'] and math.dist(row['oven_xyz'],row['plate_xyz'])<.025 and o['tray_nz']>.975
            supported = sum(p['support']=='oven_tray' for p in row['pieces'])
            signals.update(self.exposure.sample(row,o['tray_seated'],supported,landed))
        row['signals'] = row['food_signals'] = signals
        self.previous = row

    def measurements(self,t):
        info = dict(task_id=self.key,variant='oven-dish-1',recipe_url=self.spec['source']['url'],
                    inputs=[],outputs=[],tools=self.tools,assisted_bodies=self.tools,
                    native_oven=self.oven.site,oven_blocked=self.oven.blocked)
        if self.oven.negative:
            info.update(negative_control=self.oven.negative,
                        terminal_surface_C=[float(p.C) for p in self.parts],
                        terminal_core_C=[float(p.core) for p in self.parts],
                        terminal_brown=[float(p.brown) for p in self.parts],
                        terminal_vapor_g=[float(p.vapor) for p in self.parts])
        if hasattr(self,'audio_sources'):
            info.update(material_audio=oven_audio.VERSION,
                        capture_revision='F' if self.visual_f else 'E' if self.visual_d else oven_audio.VERSION)
        if self.oven.transfer_probe:
            info.update(transfer_probe=True,diagnostic=True,eligible_for_batch_success=False)
        if hasattr(self.oven,'observation'):
            info.update(serving_mast=self.oven.observation)
        if self.treatment is not None and self.rules:
            info.update(variant='brushed-salmon-3' if self.visual_c else 'brushed-salmon-2',
                        loaded_in_band_s=self.in_band_max_s,nominal_hold_s=SALMON_DWELL,
                        reference_frames_s=[6.8,10.1,13.5,20.3,23.6,27.,30.4],
                        film_source='seasoned oil, finite reservoir on a brush')
            if self.visual_d:
                info.update(visual_revision='F' if self.visual_f else 'D',surface_set=[p.shell_set for p in self.parts],
                            measured_seam_xyz_local_m=[None if p.fork_at is None else p.fork_at.tolist()
                                                       for p in self.parts])
            served = ('ENDish/ENMix' in t.row['oven']['tray_contacts'] and
                      all(p['support']=='oven_tray' for p in t.row['pieces']))
            film = float(self.treatment.films.mean())
            for lot in self.rules['lots']:
                if lot['optional'] or lot['derived']:
                    continue
                tag = lot['kind']
                grams = dict(salmon_fillet=600.,olive_oil=14.,salt=1.,black_pepper=.3)[tag]
                info['inputs'].append(dict(lot,mass_g=grams))
                vapor = sum(p.vapor for p in self.parts) if tag=='salmon_fillet' else 0.
                plated = (grams-vapor if tag=='salmon_fillet' else grams*film) if served else 0.
                info['outputs'].append(dict(id=lot['id'],served_g=plated,
                    retained_g=max(0.,grams-plated-vapor),waste_g=0.,evaporated_g=vapor))
        if self.exposure and self.rules and not self.oven.blocked:
            served = bool(t.row and 'ENDish/ENMix' in t.row['oven']['tray_contacts'] and
                      all(p['support']=='oven_tray' for p in t.row['pieces']))
            info.update(inventory(self.spec,self.rules,self.parts,served))
            if self.brush:
                self.brush.append_lots(info,self.rules,served)
            info.update(variant='preassembled-oven-load-2',
                        reference_frames_s=list(self.exposure.load.frames),
                        reference_observation=self.exposure.load.observed,
                        qualified_exposure_s=self.exposure.best,passive_rest_s=self.exposure.rest)
        if self.key=='03C5':
            p=self.parts[0]
            if self.rake:
                info.update(crumb_press=self.rake.report())
            info.update(crumble_revision='B',apple_wedges_geometry=64,grain_mesh_count=crumble.COUNT,
                        topping_grain_p90_mm=float(np.percentile(p.grain_diameter_mm,90)),
                        crumb_vapor_g=p.sand_vapor,apple_vapor_g=p.apple_vapor)
        if self.lids:
            info.update(pie_lids=self.lids.report())
        if self.shaping:
            info.update(variant='tool-formed-bread-1',shaping=self.shaping.report())
        if self.herbs:
            self.herbs.account(self.parts[0],info,self.rules,served)
        if self.oven.extended:
            info.update(thermal_extension=oven01.MODE,smoke_only=self.oven.smoke,
                        assisted_bodies=[TRAY,oven01.PANEL,oven01.KNOB])
        return info

    def run(self,t):
        if self.oven.transfer_probe:
            return self.oven.run(t)
        if self.treatment is not None:
            t.wait(.85,'settle_tools')
            salmon.tool_pass(t,salmon.BRUSH,range(4))
            t.capture('dressed','prep')
        if self.rake:
            t.wait(.85,'settle_crumb_tool')
            t.capture('loose-crumbs','prep')
            self.rake.run(t)
            t.capture('levelled','prep')
        if self.cut is not None:
            from . import potato
            t.wait(.85,'settle_tools')
            potato.cut(t)
            t.capture('knife-scored','prep')
        if self.shaping:
            t.wait(.85,'settle_shaping_tool')
            t.capture('plain-dough','prep')
            self.shaping.run(t)
            t.capture('formed-dough','prep')
        if self.lids:
            t.wait(.85,'settle_fork')
            self.lids.run(t)
            t.capture('crimped','prep')
        if self.brush:
            t.wait(.85,'rest_brush')
            self.brush.run(t)
            t.capture('brush-coat','prep')
        if self.lids:
            self.lids.run(t,vent=True)
            t.capture('vented','prep')
        if self.herbs:
            self.herbs.run(t)
        self.oven.run(t)
        if self.treatment is not None:
            salmon.tool_pass(t,salmon.FORK,range(4))
            t.wait(2.,'released')
            t.capture('probe-finish','plate')
