"""Room 02 shared indirect heating. Only loaded utensils are actuated.

Records a steamer or bain-marie subtask. A subtask cannot pass the whole recipe.
"""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .bodies import Part,ring,saucer,vectors,spawn
from .wet.geometry import cup,particle,spoon,configure
from .wet.utensil import Guide
from .courses import pack
from .surface import liquid_skin,upload
from .material import debit

PAN='Steamer1'
PREP=np.array([.598,-.470,.896])
REST=np.array([-.598,-.470,.896])
TOOL='ENStir'
SPAT=np.array([-.502,-.471,.891])
EGG='ENEggs'
DZ=.068
D=[525.,19.,3.,50.,14.,15.,4.,3.,5.,200.,3.,5.,.5,800.]
MASS={'02C4':D,'02C5':[72.,100.,50.,110.,500.]}


def basket(stage,name,origin,usd):
    """Slatted bamboo support with gaps, annular rim and open steam path."""
    from .couscous.shape import box,solid
    clouds=[]
    for y in np.arange(-.109,.110,.011):
        half=(.118**2-y**2)**.5
        clouds.append(box([0,y,-.0025],[2*half,.008,.005]))
    for a in np.arange(32)*(math.pi/16):
        local=box([.118,0,.029],[.006,.024,.068])
        clouds.append(local@Rotation.from_rotvec([0.,0.,a]).as_matrix().T)
    solid(stage,name,origin,.39,clouds,[np.array([.63,.382,.126])*(1+.07*np.cos(i*2.)) for i in range(len(clouds))],
          (0.,0.,.021),(.00186,.00186,.0036),usd)

def schema(key):
    kg=np.array(MASS[key])
    n=19
    water=np.zeros((n,len(kg)))
    water[:,-1]=kg[-1]/n
    if key=='02C4':
        solid=np.zeros((18,len(kg)))
        solid[:,:-1]=kg[:-1]/18
        groups=['dough']*18
    else:
        solid=np.repeat(np.diag(kg)[:-1],(5,7,4,7),axis=0)
        solid/=np.repeat([5.,7.,4.,7.],(5,7,4,7))[:,None]
        groups=['lemon']*5+['sugar']*7+['butter']*4+['egg']*7
    return np.vstack([water,solid]),['bath']*n+groups


class Bath:
    def __init__(self,spec):
        self.key=spec['id']
        self.spec=spec
        self.steam=self.key=='02C4'
        self.rules=_recipe_rules()[self.key]
        self.w,groups=schema(self.key)
        self.plate='ENMix'
        self.dishes=['ENMix']+(['ENStack1','ENStack2'] if self.steam else [])
        self.tools=[PAN,'Lid1',*self.dishes]+([] if self.steam else [EGG,TOOL])
        self.parts=[]
        self.limits=['Indirect heating subtask. Prepared dough or pre-zested lemon and beaten egg.',
            'Thermal conduction through observed pot contact and vapor-gap coupling. No pressure or resolved vapor jet.',
            'No proofing, filling or dough folding credit.' if self.steam else
            'No credit for straining zest, sterilising jars or dispensing a final portion.']
        for i,(g,m) in enumerate(zip(groups,self.w.sum(1))):
            col=dict(bath=(.619,.813,.871),dough=(.972,.91,.752),lemon=(.996,.85,.122),
                     sugar=(.99,.96,.9),butter=(.995,.89,.437),egg=(.967,.675,.172))[g]
            r=.0255 if g=='dough' else .015 if g=='bath' else .0124
            self.parts.append(Part('ENBath%02d'%i,float(m),r,.031 if g=='dough' else r*2,col,g))
        self.mask={k:np.array([g==k for g in groups]) for k in set(groups)}
        self.tiers=[np.arange(19+6*i,25+6*i) for i in range(3)] if self.steam else [np.arange(19,len(groups))]
        self.labels=[p.name for p in self.parts]
        self.temp=np.full(len(self.parts),22.)
        self.vapor=np.zeros_like(self.temp)
        self.tray=np.full(len(self.dishes),22.)
        self.heat=np.zeros_like(self.temp)
        self.dwell=np.zeros_like(self.temp)
        self.last=None
        self.elapsed=0.
        self.melt=np.zeros_like(self.temp)
        self.loaded=np.zeros_like(self.temp,dtype=bool)
        self.heated=np.zeros(len(self.dishes),bool)
        self.spec['mass_g']=float(self.w.sum())
        self.energy=0.
        self.loss=0.
        self.air=0.
        self.lumped=0.

    def install(self,stage,k,usd_only):
        from pxr import Gf
        from ...scenes.kitchen.live import pose
        stage.GetPrimAtPath('/World/Lid1').GetAttribute('xformOp:translate').Set(Gf.Vec3d(.604,-.187,.8906))
        pan=pose(stage.GetPrimAtPath('/World/'+PAN))[0]
        for i,delta in enumerate(pack(np.arange(19),self.parts)):
            particle(stage,self.parts[i],pan+[0,0,.008]+delta,usd_only,.12)
        if self.steam:
            for j,ids in enumerate(self.tiers):
                org=PREP+[0.,0.,j*(DZ+.0007)]
                basket(stage,self.dishes[j],org,usd_only)
                for i,offset in zip(ids,ring(6,.071)):
                    spawn(stage,self.parts[i],org+[*offset,.0166],int(i),usd_only)
        else:
            saucer(stage,'ENMix',PREP,.129,.078,usd_only)
            cup(stage,EGG,REST,usd_only)
            spoon(stage,TOOL,SPAT,usd_only)
            for anchor,ids in ((PREP,np.arange(19,35)),(REST,np.arange(35,42))):
                for i,offset in zip(ids,pack(ids,self.parts)):
                    particle(stage,self.parts[i],anchor+offset,usd_only,.15)

    def reduce(self,row):
        x=np.array([p['xyz'] for p in row['pieces']])
        dt=.05 if self.last is not None else 0.
        speed=np.linalg.norm(x-self.last,axis=1)*20 if dt else np.zeros(len(x))
        self.last=x
        poses=row['tools']
        def pos(k):return np.array(poses[k]['xyz_m'])
        def axis(k):return Rotation.from_quat(poses[k]['quat']).as_matrix()[:,2]
        edges={n:set() for n in self.labels}
        vals={}
        for pair,v in row['contacts_Ns'].items():
            if v<=1.e-9:continue
            a,b=pair.split('/')
            vals[a,b]=vals[b,a]=v
            if a in edges:edges[a].add(b)
            if b in edges:edges[b].add(a)
        def on(name,radius):
            seen={name}
            while True:
                count=len(seen)
                seen.update(k for k in self.labels if edges[k]&seen)
                if len(seen)==count:break
            return np.array([k in seen for k in self.labels])&(np.linalg.norm((x-pos(name))[:,:2],axis=1)<radius)
        m=self.w.sum(1)
        wet=self.mask['bath']
        direct=np.array([PAN in edges[n] for n in self.labels])
        bath=on(PAN,.113)&wet
        self.loaded=bath.copy()
        self.heated[:]=False
        self.receivers=[]
        # Water temperature is a well-mixed node for the supported bath.
        water=np.maximum(0.,m-self.vapor)*bath
        water_g=float(water.sum())
        bath_C=float(water@self.temp/water_g) if water_g else 22.
        ingress=dt*1.75*float((bath&direct).sum())*(row['pan_C']-bath_C)
        e=ingress-dt*.68*(bath_C-22.)
        self.air+=dt*.68*(bath_C-22.)
        self.energy+=ingress
        for i,(name,ids) in enumerate(zip(self.dishes,self.tiers)):
            d=pos(name)-pos(PAN)
            seated=(name,PAN) in vals and np.linalg.norm(d[:2])<.017 and .117<d[2]<.137 and axis(name)[2]>.98
            self.heated[i]=seated
            supported=on(name,.131)[ids]
            self.receivers.append(supported)
            self.loaded[ids]=supported
            incoming=(bath_C-self.tray[i])*dt*9.5 if seated and water_g>50 else 0.
            e-=incoming
            room=dt*.53*(self.tray[i]-22.)
            self.air+=room
            # A slotted steam basket passes convective heat through its base.
            flux=(self.tray[i]-self.temp[ids])*dt*(.32 if self.steam else .87)*supported
            if self.steam and seated and bath_C>=85:
                steam=np.maximum(0,bath_C-self.temp[ids])*dt*.92*supported
                e-=steam.sum()
                self.dwell[ids]+=supported*dt
            else:steam=np.zeros(len(ids))
            self.tray[i]+=(incoming-room-flux.sum())/(.39*(1310. if self.steam else 840.))
            cool=(self.temp[ids]-22.)*.027*dt
            self.air+=cool.sum()
            self.temp[ids]+=(flux+steam-cool)/(m[ids]*3.5)
            self.heat[ids]+=flux+steam
        if water_g>0:
            bath_C+=e/(water_g*4.18)
            loss=min(water_g,max(0.,bath_C-100.)*water_g*4.18/2257.)
            self.vapor+=water*(loss/water_g)
            self.loss+=loss*2257.
            self.temp[bath]=bath_C=min(100.,bath_C)
        self.signals=dict(active_power_W=row['power_W'],bath_C=bath_C,
            direct_heat_W=float(sum(max(0.,row['pan_C']-self.temp[i])*.82 for i in np.flatnonzero(direct&~wet))),
            water_evaporated_g=float(self.vapor.sum()),max_speed_m_s=float(speed.max()),
            support_fraction=float(self.loaded.mean()),unheld_fraction=float(np.mean([p['peak_N']==0 for p in row['pieces']])))
        if self.steam:
            counts=sum(int(min(self.dwell[ids])>=465.) for ids in self.tiers)
            self.signals.update(steam_batch_count=counts,min_steam_contact_s=float(min(self.dwell[~wet])),
                crumb_set_frac=float(np.mean(self.temp[~wet]>=75)))
            if self.heated.any() and bath_C>85:self.signals['steam_C']=bath_C
        else:
            butter=self.mask['butter']
            absorbed=np.minimum(np.maximum(self.temp-33.,0.)*3.5/46.,1-self.melt)*butter
            self.temp-=absorbed*46./3.5
            self.melt+=absorbed
            egg=self.mask['egg']
            force=sum(vals.get((TOOL,n),0.) for n in self.labels)*20
            if force>.04 and self.heated[0] and self.loaded[egg].mean()>=.9 and speed[~wet].max()>.008:
                self.elapsed+=dt
            self.signals.update(butter_liquid_frac=float(self.melt[butter].mean()),egg_in_bowl_frac=float(self.loaded[egg].mean()),
                curd_C=float(np.average(self.temp[~wet],weights=m[~wet])),whisk_loaded_s=self.elapsed,spoon_contact_N=force)
        return ingress

    def respond(self,t,row):
        q=self.reduce(row)
        debit(t.k,PAN,q)
        for i,p in enumerate(self.parts):
            p.C=p.core=float(self.temp[i])
            p.vapor=float(self.vapor[i])
            p.received=float(self.heat[i])
            p.set_frac=float(self.melt[i])
        row.update(food_signals=self.signals,heat_J=q,tray_C=self.tray,water_seat=self.heated,
                   upper_xyz=t.pos(self.dishes[-1])+[0.,0.,.025])

    def audio_sources(self,t,row):
        from robokitchen.english.cook.sound import measured
        if self.steam:
            return measured(t,row)
        return measured(t,row,tool=TOOL,vessel='ENMix',wet=np.flatnonzero(~self.mask['bath']))

    def measurements(self,t):
        rules=self.rules['lots'][:len(MASS[self.key])]
        ins=[dict(rule,mass_g=g) for rule,g in zip(rules,MASS[self.key],strict=True)]
        outputs=[]
        for i,rule in enumerate(rules):
            evap=float(self.vapor.sum()) if i==len(rules)-1 else 0.
            retained=max(0.,float(self.w[self.loaded,i].sum())-evap)
            outputs.append(dict(id=rule['id'],retained_g=retained,evaporated_g=evap,served_g=0.,
                                waste_g=max(0.,float(self.w[:,i].sum())-retained-evap)))
        return dict(variant='steam_stage',task_id=self.key,recipe_url=self.rules['source']['recipe_url'],
                    inputs=ins,outputs=outputs,lot_ids=[q['id'] for q in ins],
                    ingredient_piece_g=dict(zip(self.labels,self.w)),bath_input_J=self.energy,
                    latent_loss_J=self.loss,ambient_loss_J=self.air,contact_s=self.dwell)

    def paint(self,t):
        from pxr import UsdGeom
        from .bodies import paint
        report={}
        for p in self.parts:
            if p.group=='dough':
                paint(p)
                continue
            p.xyz=np.empty((0,3))
        free=~self.mask.get('dough',np.zeros(len(self.parts),bool))
        for name,mask,base,r in [(PAN,self.mask['bath']&self.loaded,.0084,.105),('ENMix',(~self.mask['bath'])&self.loaded,.001,.117)]:
            ids=np.flatnonzero(free&mask)
            center,frame=t.k.read(name)
            if len(ids)<3 or frame[2,2]<.93:continue
            vol=(self.w.sum(1)-self.vapor)[ids]*1.e-6
            a=np.zeros(len(ids))
            v,f,_,_,T,volume=liquid_skin(self.last[ids],np.full(len(ids),center[2]+base),vol,self.temp[ids],
                    a,a,a,grain=.0022,boundary=(center[:2],r),width_m=.066,level=True)
            if not len(f):continue
            ii,rev=np.unique(f,return_inverse=True)
            p=self.parts[ids[0]]
            c,rot=t.k.read(p.name)
            p.xyz,p.field=(v[ii]-c)@rot,T[ii]
            color=[.202,.376,.467] if name==PAN else [.988,.682,.175]
            mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
            mesh.MakeVisible()
            upload(mesh,p.xyz,rev.reshape(-1,3),np.tile(color,(len(ii),1)))
            for i in ids[1:]:UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+self.parts[i].name+'/surface')).MakeInvisible()
            free[ids]=False
            report[name]=dict(ml=volume*1.e6)
        for i in np.flatnonzero(free):
            p=self.parts[i]
            v,f=p.original
            p.xyz,p.field=v,np.full(len(v),p.C)
            mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
            mesh.MakeVisible()
            upload(mesh,v,f,np.tile(np.asarray(p.rgb)**2.2,(len(v),1)))
        return report

    def move(self,t,g,end,label):
        for pt in ([*g.pos[:2],1.286],[*end[:2],1.286],end):
            g.go(t,label,pt,np.eye(3),speed=.38)

    def loaded_tray(self,t,j,dest):
        name=self.dishes[j]
        payload=float(self.w[self.tiers[j]].sum())*.001
        if not self.steam and name=='ENMix' and dest[0]>.4 and not self.loaded[-1]:
            payload-=.11
        g=Guide(t,name,.39,[0,0,.021],[.107,.107,.044],20.,payload=payload)
        self.move(t,g,dest,'upper_vessel')
        t.wait(1.,'settle')
        t.capture('tier%d_%d'%(j,t.tick_count),'prep' if not self.steam or j==0 else 'upper')

    def run(self,t):
        t.wait(1.,'settle')
        import os
        interrupted=os.getenv('EN_NEGATIVE')=='raw'
        t.target=111.
        target=91. if self.steam else 85.
        t.until('water_bath',lambda:self.signals['bath_C']>=target,430.)
        t.capture('bath','pan')
        if self.steam:
            for j in reversed(range(3)):
                self.loaded_tray(t,j,t.pos(PAN)+[0,0,.129])
                if not self.heated[j]:return
                t.wait(15. if interrupted else 480.,'steaming')
                self.loaded_tray(t,j,REST+[0,0,(2-j)*(DZ+.0005)])
                if not self.loaded.all():return
        else:
            t.target=96.
            self.loaded_tray(t,0,t.pos(PAN)+[0,0,.129])
            if not self.heated[0]:return
            t.until('melt',lambda:self.signals['butter_liquid_frac']>.92,180.)
            t.capture('melted','prep')
            g=Guide(t,EGG,.255,[0,0,.036],[.052,.052,.069],10.,payload=.11)
            initial=g.pos.copy()
            lip=np.array([.063,0,.092])
            pivot=t.pos('ENMix')+[-.032,0,.132]
            self.move(t,g,pivot-lip+[0,0,.066],'egg_approach')
            g.tilt(t,'tip',pivot+[0,0,.066],lip,1.25,1.9)
            g.go(t,'lower',pivot-g.rot@lip,duration=.8)
            g.tilt(t,'pour',pivot,lip,2.12,1.5,initial=1.25)
            g.pause(t,'drip',.68)
            t.capture('beaten_egg','prep')
            g.payload=0.
            g.tilt(t,'right',pivot+[0,0,.071],lip,0.,2.2,initial=2.12)
            self.move(t,g,initial,'park')
            if self.signals['egg_in_bowl_frac']<.9:return
            tool=Guide(t,TOOL,.037,[-.013,0,.062],[.022,.019,.094],2.9)
            tool.stiff=True
            self.move(t,tool,t.pos('ENMix')+[0,0,.126],'reach')
            tool.go(t,'lower',t.pos('ENMix')+[0,0,.011],duration=1.)
            for i in range(300 if interrupted else 12000):
                phase=i*.17
                radius=.069+.02*math.cos(.09*phase)
                tool.pos=t.pos('ENMix')+[radius*math.cos(phase),radius*math.sin(phase),.01+.008*math.sin(.68*phase)]
                t.tick('stir',tool)
                if i in (86,5931,11999):t.capture('stir%d'%i,'prep')
                if not self.heated[0]:break
            if interrupted:t.capture('short_whisk','prep')
            tool.go(t,'withdraw',t.pos('ENMix')+[0,0,.146])
            self.move(t,tool,SPAT,'park')
            self.loaded_tray(t,0,PREP)
        t.target=None
        t.wait(3.,'released')
        t.capture('finished_stage','prep')

def judge(meta,spec,replay):
    obj=Bath(spec)
    n=0
    ok=True
    actual=True
    inactive=0
    for row in replay():
        ok &= (len(row['pieces'])==len(obj.parts) and abs(row['time_s']-.05*n)<1.e-5 and
               row['contacts_Ns']=={k:h[0] for k,h in row['contacts'].items()})
        n+=1
        fx=row.get('fixture')
        actual &= all(p['peak_N']==0 and not any(p['force_N']) for p in row['pieces'])
        actual &= not fx or (fx['body'] in obj.tools and fx['body'] not in (PAN,'Lid1') and
                             math.hypot(*fx['force_N'])<=fx['peak_N']+.0001 and fx['peak_N']<=20.)
        q=obj.reduce(row)
        ok &= abs(q-row['heat_J'])<1.e-5 and np.allclose(obj.temp,[p['C'] for p in row['pieces']])
        ok &= all(abs(v-row['food_signals'][k])<1.e-5 for k,v in obj.signals.items())
        resting=not fx and row['power_W']<.1 and obj.signals['max_speed_m_s']<.02 and obj.loaded.all()
        inactive=inactive+1 if resting else 0
    ok &= meta['samples']+1==n and obj.measurements(None)['outputs']==meta['outputs']
    wet=obj.mask['bath']
    if obj.steam:
        exposure=float(obj.dwell[~wet].min())
        target=465.
    else:
        exposure=obj.elapsed
        target=300.
    def stage(power,exposed,stable):
        return bool(ok and actual and power>0 and exposed>=target and stable>=21)
    return dict(success=False,thermal_subtask=stage(obj.energy,exposure,inactive),replay_ok=bool(ok),
                tools_only=bool(actual),exposure_s=exposure,stable_samples=inactive,limitations=obj.limits),dict(
        no_action=stage(0.,exposure,inactive),early_stop=stage(obj.energy,exposure,0),
        insufficient_transfer=stage(obj.energy,0.,inactive),short_dwell=stage(obj.energy,target-.05,inactive))
