"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='08C3'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}

import json,subprocess,shutil
from collections import defaultdict
X,Y,Z,R,H,VX,VY,VZ,VR,VH,TX,TY,TZ,TR,TH,FX,FY,FZ,FR,FH,M,LO,HI,RX,RY,KIND,WELD,GRIP,SUPPORT,J,LOAD,SLIP,WORK,TOUCH,TOOLJ,RUB,INITIAL,PAN_T,DECK,DOSE,STIFF,LOWEST,FREE,COUNT=range(44)

def ledger(meta,issued_source,units,source,b,intact,animal_used,pressed):
    """A piece is committed only by a fracture, a physical dose, or plastic work.
    Liquid issued and remaining are measured masses converted by native density.
    """
    used_count={'ciabatta':int(not intact[0]),'romaine_head':int(not intact[3]),
                'chicken_breast':int(sum(animal_used)), 'garlic_clove':int('clove' in pressed),
                'anchovy':int('anchovy_0' in pressed)+int('anchovy_1' in pressed)}
    result={}
    for key,spec in meta['calibration']['lots'].items():
        unit,amt=spec['unit'],units[key]
        if key in used_count: used=used_count[key]
        elif key=='parmesan': used=(b[53,INITIAL]-b[53,M])*1000
        else:
            i=meta['source'].index(key)
            used=(issued_source[i]-source[i])*1000
            if unit=='tbsp':
                used/=dict(olive_oil=13.65,mayonnaise=14.10,white_wine_vinegar=15.12)[key]
        if used < -1e-9 or used>amt+1e-8:raise ValueError('source balance '+key)
        result[key.replace('_',' ')]=dict(unit=unit,issued=amt,used=float(used),remaining=float(amt-used))
    return result

def products(b,meta):
    ss=b[1:49,SUPPORT].astype(int)
    loads=b[1:49,LOAD]
    if np.any(loads<=0) or ss.min()>-7:return {}
    if np.any((ss>48)|(ss<-10)):raise ValueError('unknown food support')
    plate={}
    for piece in range(1,49):
        t=piece
        seen=set()
        while t>0:
            if t in seen:raise ValueError('support cycle')
            seen.add(t)
            t=int(ss[t-1])
        if -10<=t<=-7:
            plate.setdefault(meta['planes'][-t-1],[]).append(piece)
    def complete(ids):
        return all(any(lo<=i<lo+16 for i in ids) for lo in (1,17,33))
    return {key:ns for key,ns in plate.items() if complete(ns)}


def projector(meta):
    ids=meta['ids']
    groups=('bread','breastA','breastB','romaine')
    if (ids[1:49]!=sum((meta['groups'][k]for k in groups),[])
            or [len(meta['groups'][k])for k in groups]!=[16,8,8,16]
            or ids[49:54]!=['anchovy_0','anchovy_1','clove','husk','parmesan']
            or meta['planes'][5:]!=['mixing_bowl','plate0','plate1','plate2','plate3']):
        raise ValueError('unexpected body layout')
    # A repeated photo, scripted phase label, or original author verdict cannot supply a reading here.
    journal=defaultdict(list)
    pressed,broken,probe,pending={},{},{},{}
    baked_face,turns=np.zeros(16,dtype=int),np.zeros(16,dtype=int)
    was_hot=np.zeros(16,dtype=bool)
    preheat=0
    tossed=0.
    drizzle,first_mix=0.,None
    mix=np.array(meta['plane_geometry'][5])
    food_slices=[slice(1,17),slice(17,25),slice(25,33),slice(33,49)]
    oilindex=meta['doses'].index('olive_oil')
    dressingindex=meta['doses'].index('dressing')
    shavedindex=meta['doses'].index('shaved')
    # Indicators of actual face contact. Positive roll alone is not a turn.
    face0=np.zeros(16,dtype=bool);face1=face0.copy()
    tornsets=[set(meta['groups'][g][1:])for g in groups]
    while True:
        row,events=yield
        for e in events:journal[int(e['tick'])].append(e)
        if row is not None:
            i=int(row['tick'][0]);b=row['b'];h=row['h'];u=row['u'];d=row['doses']
            bread=h[1:17];meat=h[17:33]
            if not i:
                supplied=row['source'].copy()
                measured=dict(zip(meta['source'],supplied*1000))
                measured.update(ciabatta=b[1:17,M].sum()*1000,romaine_head=b[33:49,M].sum()*1000,
                    chicken_breast=b[17:33,M].sum()*1000,garlic_clove=b[51:53,M].sum()*1000,
                    anchovy=b[49:51,M].sum()*1000,parmesan=b[53,M]*1000)
                units={}
                for key,x in measured.items():
                    z=meta['calibration']['lots'][key]
                    if abs(x-z['issued_g'])>1e-6:raise ValueError('incorrect mass at reset '+key)
                    units[key]=float(z['quantity'])
                if np.any(b[:,M]!=b[:,INITIAL]) or np.any(d) or np.any(row['pool']) or np.any(h[:,10:16]):
                    raise ValueError('advanced reset')
                if any(len(set(b[s,WELD]))!=1 for s in food_slices) or (meat[:,:3]>10).any():
                    raise ValueError('preprocessed food')
                previous_work=b[:,WORK].copy()
                previous_dressing=d[dressingindex].sum()
                previous_bake=bread[:,15].copy()
                previous_face=meat[:,10:12].copy()

            for e in journal.pop(i,()):
                if e['event']=='fracture' and e['work_J']>0 and e['piece'] in ids:
                    idx=ids.index(e['piece'])
                    pending[idx]=(i,float(e['work_J']))
                elif e['event']=='contact' and e.get('plastic_J',0)>0 and e['Ns']>0 and e['ratio']<1:
                    if e['cell']=='clove' and e['tool']=='crusher' or e['cell'].startswith('anchovy_') and e['tool']=='fork' and e['wall_Ns']>0:
                        pressed[e['cell']]=float(e['plastic_J'])
                elif e['event']=='blade' and e['seam'] is None and e['tool']=='knife' and e['Ns']>0:
                    t=ids.index(e['cell'])
                    if t not in range(17,33):raise ValueError('unbound probe')
                    g=0 if t<25 else 1;s=food_slices[g+1]
                    thick=b[s,LO]+b[s,HI]
                    if t==s.start+int(thick.argmax()) and e['penetration_m']>=b[t,LO]:
                        probe[g]=max(probe.get(g,0),20*float(e['Ns']))
            # Finger pulls occur before the native observation. The blade and
            # peel callbacks commit just after it, visible at the next step.
            for n,(t,work) in list(pending.items()):
                if b[n,WELD]==n:
                    broken[ids[n]]=work
                    pending.pop(n)
                elif i>t:raise ValueError('fracture without separation '+ids[n])
            first_contact=meat[:,11]>previous_face[:,1]+.04
            second_contact=meat[:,10]>previous_face[:,0]+.04
            face1|=face0 & second_contact
            face0|=first_contact
            previous_face=meat[:,10:12].copy()
            # Energised and still empty on the measured gas/hob channel.
            if u[3]>0 and u[5]>0 and np.max(meat[:,15])==0:
                preheat+=1
            was_hot|=(meat[:,1]>=74)&(meat[:,13]>.90)
            effective=bread[:,15]>previous_bake+.01
            sign=np.sign(np.cos(b[1:17,R])).astype(int)
            turns+=(effective & (sign*baked_face<0)).astype(int)
            baked_face[effective]=sign[effective]
            previous_bake=bread[:,15].copy()
            # Signed positive grip work during actual mixed lift, within the rim of the dressed salad.
            near=np.sum((b[1:49,:2]-mix[:2])**2,axis=1)<mix[2]**2
            held=(b[1:49,GRIP]>0)&near
            # Only count work on the first scatter. The public steps require
            # half the torn croutons and chicken, then the rest with the drizzle.
            if (held[:16].any() and held[16:32].any() and held[32:].any()
                    and int(near[:16].sum())==8 and int(near[16:32].sum())==8
                    and near[32:].all() and d[dressingindex,33:49].sum()>0):
                if first_mix is None:first_mix=float(d[dressingindex].sum())
                tossed+=float(np.maximum(0.,b[1:49,WORK]-previous_work[1:49])[held].sum())
            previous_work=b[:,WORK].copy()
            # Total attached net increase excludes exchanges between already dressed pieces.
            if tossed>0 and near.all() and not held.any():
                gain=float(d[dressingindex].sum()-previous_dressing)
                if gain>1e-12:drizzle+=gain
            previous_dressing=d[dressingindex].sum()
            intact=[not bool(names & broken.keys())for names in tornsets]
            separated=[bool(ns.issubset(broken) and (b[s,WELD]==np.arange(s.start,s.stop)).all())for ns,s in zip(tornsets,food_slices)]
            animal_used=[d[oilindex,s].sum()>0 or h[s,15].sum()>0 or not intact[j]for j,s in enumerate(food_slices[1:3],1)]
            golden=(bread[:,3:5].min(1)>.10)&(bread[:,5:7].max(1)<.012)
            plate=products(b,meta)
            served=[n for ns in plate.values()for n in ns]
            baked=[n for n in served if n<=16 and golden[n-1]]
            # Require the presence of all individual portions and the original 48 unique solids at service.
            out_ids=sorted(key+':'+','.join(ids[n]for n in ns) for key,ns in plate.items())
            values=dict(raw_breasts=sum(int(intact[j+1] and not was_hot[8*j:8*j+8].any()) for j in range(2)),
                   cooked_chicken_g=float(b[17:33,M][was_hot].sum()*1000),
                   croutons=int(golden.sum()),torn_bread_g=float(b[1:17,INITIAL].sum()*1000*separated[0]),
                   bread_oil_g=float(d[oilindex,1:17].sum()*1000),crouton_bake_s=float(bread[:,15].min()),
                   bread_turns=int(turns.min()),golden_crouton_g=float(b[1:17,M][golden].sum()*1000),
                   oiled_breasts=sum(int(d[oilindex,s].sum()>0)for s in food_slices[1:3]),
                   pan_preheat_s=preheat/20,first_face_s=float(meat[:,11].min()),second_face_s=float(meat[:,10].min()),
                   turned_breasts=sum(int(y.all())for y in face1.reshape(2,8)),
                   core_probe_N=min(probe.values()) if len(probe)==2 else 0.,
                   raw_meat_g=float(b[17:33,M][~was_hot].sum()*1000),
                   crushed_garlic_g=float(b[51,INITIAL]*1000*('clove' in pressed and 'husk' in broken)),
                   mashed_anchovy_g=float(sum(b[n,INITIAL]for n in (49,50)if ids[n]in pressed)*1000),
                   torn_lettuce_g=float(b[33:49,INITIAL].sum()*1000*separated[3]),
                   chicken_strips_g=float(sum(b[s,M].sum()for j,s in enumerate(food_slices[1:3]) if separated[j+1])*1000),
                   toss_J=tossed,croutons_on_salad_g=float(b[baked,M].sum()*1000),
                   dressing_drizzle_g=drizzle*1000 if first_mix and first_mix>drizzle else 0.,shaved_parmesan_g=float(d[shavedindex,served].sum()*1000),
                   servings=len(plate) if len(served)==48 else sum(len(ns)==12 for ns in plate.values()),
                   breasts_used=sum(set(range(n,n+8)).issubset(served)for n in (17,25)))
            # Raw Fx/y/z and joint holds are separate. A held piece may never be credited as a release.
            support=float(b[1:49,LOAD].min())
            if b[:,GRIP].any() or np.any(b[:,FR:FH+1]) or row['transferring']: support=0.
            yield dict(tick=i,values=values,lots=ledger(meta,supplied,units,row['source'],b,intact,animal_used,pressed),served_ids=out_ids,
                      assist_N=float(np.linalg.norm(b[:,FX:FZ+1],axis=1).max()),
                      min_support_N=support,max_speed_m_s=float(np.linalg.norm(b[1:49,VX:VZ+1],axis=1).max()))

class Adapter(Station):
    steps_per_tick=3
    def install(self):
        # Build only the native CPU kernels in the private episode. No writes
        # to the selected task directory, no external heat or drive command.
        tmp=Path(self.host.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        subprocess.run(['bash',str(tmp/'build.sh')],check=True)
        sys.modules[self.pkg].__path__=[str(tmp)]
        k=self.k=self.module('recipe').Recipe()
        S=self.module('scene')
        self.scene=S.Scene(self.host.stage,self.refs,k)
        # The reference driver servos every actuator to zero at startup.
        # Keep the original angular limits and passive spindle resistance.
        for name in ('RightGas','BakeDial'):
            d=self.scene.drives[name]
            d.GetStiffnessAttr().Set(0.)
            d.GetDampingAttr().Set(.0003)
        self.cal=json.loads((self.folder.parent/'amounts.json').read_bytes())
        self.proj=projector(dict(ids=k.names,groups=k.groups,planes=k.snames,
                plane_geometry=k.support_planes,source=list(k.reserve),doses=list(k.dose),calibration=self.cal))
        self.scene.sync()
        self.sound=None
        self.cursor=0
    def attach(self):
        self.scene.attach()
        assert self.scene.sid==self.host.sid
    def start(self):
        self.sound=self.module('acoustics').Audio(self.k,self.ears().mean(0),.85)
        self.snapshot()
    def advance(self):
        h=self.host
        k=self.k
        for j in range(3):
            h.sim.simulate(1/60,self.tick*.05+j/60)
            h.sim.fetch_results()
        # Original knob range 95 deg. Heat is driven by measured angle.
        from scipy.spatial.transform import Rotation
        for i,n in enumerate(('RightGas','BakeDial'),3):
            joint=P.RevoluteJoint.Get(h.stage,'/World/'+n+'/actuator')
            axis='XYZ'.index(str(joint.GetAxisAttr().Get()))
            angle=math.degrees(Rotation.from_matrix(h.read(n)[1]).as_rotvec()[axis])
            # Avoid preheat credit from sub-millidegree neutral drive chatter.
            k.u[i]=min(1.,angle/95.) if angle>.001 else 0.
        if k.b[:,GRIP].any() or k.link[0] or k.flight or k.spoon:raise RuntimeError('actuator engaged')
        k.step()
        self.sound.eye=self.ears().mean(0)
        self.pcm,_=self.sound.sample(k)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.k.tick==self.tick
        self.snapshot()
    def snapshot(self):
        k=self.k
        row=dict(tick=[k.tick],b=k.b,h=k.h[:33],u=k.u,doses=np.stack(list(k.dose.values())),
                 source=np.array(list(k.reserve.values())),pool=np.array(list(k.pool.values())),
                 transferring=bool(k.flight or k.spoon))
        next(self.proj)
        out=self.proj.send((row,k.events[self.cursor:]))
        self.cursor=len(k.events)
        arm=self.contacts()
        out.update(gas=k.u[3],power=k.u[4],pan_C=k.u[1],oven_C=k.u[0],input_J=k.u[5],robot_contacts=arm)
        out['assist_N']=max(out['assist_N'],sum(arm.values()))
        self.packet=plain(out)
    def target_pose(self):return self.host.read('RightGas')[0]
    def sync_display(self):
        if self.display!=self.tick:
            self.host.stage.GetPrimAtPath('/World/Burn1').GetAttribute('visibility').Set('inherited' if self.k.u[3]>0 else 'invisible')
            self.scene.sync()
            self.display=self.tick
    def surface(self):
        k=self.k
        return {'/World':294.15,'/World/Saute':273.15+k.u[1],
             **{k.records[n][0]:273.15+float(k.h[i,0] if i else k.u[2]) for i,n in enumerate(k.names[:33])}}
    def close(self):self.scene.layers.shutdown(wait=True)
