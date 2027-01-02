"""Service. Coordinates are relative to the actual inner floors, in metres.
The closing bottom of the dosing scoop moves inwards from the rim. Source
selection and ingestion are separate. Only the latter can change ownership.
"""
import math
import numpy as np
from .lots import sites, bowls, weights, solid, trim, mass

A=np.array
Z=A([0.,0.,1.])
def site(k):return A(sites[k][:3])
def norm(p):return float(np.linalg.norm(p))
def clip(x):return max(0.,min(1.,x))
def transfer(src,dst,lot,g):
    if g<=0:return
    assert src[lot]>=g-1.e-7,(lot,src[lot],g)
    src[lot]-=g
    dst[lot]=dst.get(lot,0)+g

def rice_sites():
    return [A([x,y]) for x in (-.043,.043) for y in (-.043,.043)]

def surface(b,k):
    if k=='pan':
        m=max(0.,b.sauce())
        r=.133*(.16+.84*clip((m/128)**.45)) if not b.dilute else .133
        return r,(m+.56*(b.g(k)-m)*clip(m/180))*1.e-6/(math.pi*r*r)
    if k in bowls:
        # Solids protrude from the coconut bath. Account for submerged rice.
        dry=sum(b.box[k].get(l,0) for l in solid)
        fluid=sum(v for l,v in b.box[k].items() if l not in solid+trim+['cooked_rice'])
        rice=b.box[k].get('cooked_rice',0)
        return fill(fluid+.81*rice+.49*dry)
    if k=='rice':return .039,.028 if b.rice else 0.
    r=sites[k][3]*(.96 if k=='mill' else 1. if k.startswith('can') else .83)
    return r,b.g(k)*1.e-6/(math.pi*r*r)

from .interfaces import Interfaces
from .basin import fill
from .discharge import Discharge
from .ladle import Rim,INNER,wall_shift
class Service(Discharge,Interfaces,Rim):
 def init_service(self):
    self.init_discharge()
    self.box["air"]={};self.T["air"]=21.;self.ids["air"]=[];self.trim_started=False;self.clip=False
    self.rice={i:q for i,q in enumerate(rice_sites())}
    self.gate=0.;self.gap=.024;self.hand=A([.024,.019]);self.squeeze=0.
    self.active_pick=None;self.last_contact=None;self.held_rice=None
    self.oil={k:0. for k in self.box}
    self.oil_air={}
    self.trims={}
    self.scoop_force=0.
    rng=np.random.default_rng(802)
    for lot in trim:
        for i in range(4 if lot=='lime_wedge' else 24):
            k='onion' if lot=='spring_onion' else 'garnish'
            if lot=='lime_wedge':
                p=[(i-1.5)*.030,.027+rng.uniform(-.002,.002),.0015]
                a=math.pi/2+rng.uniform(-.035,.035)
                wt=weights[lot][i];radius=.012
            else:
                group=i//6
                # Loose wet ribbons, small heaps on the front half of the dish.
                x,y=([-.022,.022][group%2],[-.021,.021][group//2]) if k=='onion' else ((group-1.5)*.030,-.029)
                z=surface(self,k)[1]-.003 if k=='onion' else .001
                x+=rng.uniform(-.007,.007);y+=rng.uniform(-.007,.007)
                p=[x,y,z+.00135*(i%6)+(.004 if lot=='red_chilli' else 0)]
                a=rng.uniform(1.1,2.1) if k=='garnish' else rng.uniform(-3,3)
                wt=mass[lot]/24;radius=.005
            name=lot+'_%02d'%i
            self.trims[name]=dict(lot=lot,i=i,owner=k,q=A(p),v=np.zeros(3),a=a,
                spin=0.,g=wt,r=radius,T=self.T[k],support=k)
 def fat_at(self,k):
    return self.fat if k=='pan' else self.oil[k]
 def intake_height(self,k):
    return surface(self,k)[1]
 def aperture(self,h):
    """Integrate the opening over measured head. Gate closes after metering."""
    a=self.active_pick
    if a is None:return
    k=a['src'];p=self.p-site(k)
    r,top=surface(self,k)
    rho=a['rho'];base=a['base']
    reach=top-max(base,p[2]-.0006)
    rim=r-norm(p[:2])-self.scoopR
    if k=='rice':
        rim=max((.039-norm(q-p[:2]) for q in self.rice.values()),default=-1.)
    if k=='mill':rim=min(rim,norm(p[:2])-.010-self.scoopR)
    immersed=max(0.,min(self.scoopH,reach)) if rim>=-.0005 and p[2]>=-.0002 and self.lids.get(k,0)<.09 else 0.
    self.drag=0. if not immersed else 1.6*min(1.,immersed/.007)
    self.scoop_force=self.drag*norm(self.v)
    if not a['closing']:
        self.record('entry',source=k,point=p,opening_m=self.scoopR,surface_m=top,immersion_m=immersed,radial_m=rim)
        return
    last=self.gate
    self.gate=min(1.,self.gate+h/(.82 if k=='mill' else .20))
    area=math.pi*(self.scoopR-.001)**2
    # Thin bottom sectors squeeze inwards under the bed. Displaced column plus
    # head-driven refill of the local opening. Ground paste flows more slowly.
    progress=(1-last)**2-(1-self.gate)**2
    vol=area*(immersed*progress+.50*math.sqrt(2*9.81*immersed)*h*(1-last)**2)
    if k=='rice':vol=area*immersed*progress
    a['admit']+=vol*1e6*rho
    a['head']=immersed
    obs=dict(source=k,tool=self.tool,xyz=self.p.copy(),offset=p,fill_z=top,interface_z=base,
        clearance_m=rim,immersion_m=immersed,gate=self.gate,admit_g=a['admit'],
        drag_N=self.scoop_force,grip_N=self.F.copy(),angle=self.angle,speed=self.v.copy())
    if k=='pan' and immersed>0:
        for contact in self.eligible(k,p):
            j=contact['id']
            radius=contact['distances'][1]
            if self.gate>last and (1-self.gate)*(self.scoopR-.001)-1.e-7<=radius<=(1-last)*(self.scoopR-.001)+1.e-7:
                # The aperture has closed under this column. Suspended pieces
                # load the floor through the liquid or an underlying food layer.
                at=contact['pan_xyz']
                weight=contact['grams']*.00981
                wet=clip((top-at[2])/(.020 if j<20 else .009))
                bearing=weight*(1-.88*wet)
                event=dict(id=j,site=at,gate_z=p[2]+.00028,immersion_m=immersed,
                    bearing_N=bearing,buoyancy_N=weight-bearing,offset=p.copy(),
                    aperture_m=[(1-last)*(self.scoopR-.001),(1-self.gate)*(self.scoopR-.001)],
                    contact_r_m=radius,axis=self.rot[j],tick_contact=self.tick)
                a['crossed'][j]=event
                self.record('gate_crossing',**event)
            if j in a['crossed']:
                # The thin closing leaf supports the underside at this radius.
                self.Y[j]=max(self.Y[j],p[2]+.00045-self.shells[j][0][:,2].min())
    self.last_contact=obs
    # Bearing resistance of gate in the displaced material. Travel and work
    # follow the actuator, zero after the closing stroke.
    dx=(self.gate-last)*(self.scoopR-.001)
    force=min(6.,(9810*immersed+(320 if k in ('rice','mill') else 75))*area*(1-last))
    self.record('immersion',**obs,bearing_N=force,travel_m=dx,gate_work_J=force*dx)
 def scoop_transfer(self,k,keys,g):
    total=sum(self.box[k].get(l,0.) for l in keys)
    if g>total+1e-6:raise ValueError(('short dose',k,g,total))
    ratio=min(1.,g/max(total,1.e-12))
    if k=='pan':
        sep=self.fat*ratio
        self.fat-=sep;self.oil['cup']+=sep
    for l in keys:
        transfer(self.box[k],self.box['cup'],l,self.box[k].get(l,0)*ratio)
 def collect(self,keys,want):
    a=self.active_pick;k=a['src'];p=self.p-site(k)
    cap=math.pi*(self.scoopR-.001)**2*self.scoopH*1.e6
    if a['head']<=0 or self.gate<.99 or self.lids.get(k,0)>.09:
        raise ValueError(('no capture',k,self.last_contact))
    hits=[]
    if k=='pan':
        hits=[o for o in self.eligible(k,p) if o['id'] in a['crossed']]
        if not hits and a['solids']:raise ValueError(('empty ladle',p))
        for obj in hits:
            j=obj['id']
            self.ids[k].remove(j);self.ids['cup'].append(j)
            self.X[j]-=p[:2];self.Y[j]-=p[2]
            self.V[j]-=self.v[:2]
            transfer(self.pan,self.box['cup'],obj['lot'],obj['grams'])
        # Set a fill limit from the mass actually lifted and remaining bowl capacity.
        if hits:want=min(want,1.32*self.g('cup'))
    if k=='rice':
        hit=[i for i,q in self.rice.items() if norm(q-p[:2])+.039<=self.scoopR]
        if len(hit)!=1 or a['head']<.026:raise ValueError(('missed rice',p,hit))
        self.held_rice=hit[0]
        self.rice.pop(self.held_rice)
    allowed=min(a['admit'],max(0.,cap-self.g('cup')/1.03)*a['rho'],sum(self.box[k].get(key,0.) for key in keys))
    if k!='pan' and allowed<want-1.e-6:raise ValueError(('immersion capacity',k,want,allowed,a))
    self.scoop_transfer(k,keys,min(want,allowed))
    self.T['cup']=self.T[k]
    self.load=.001*self.g('cup')+.085
    self.jolt+=.001*self.g('cup')*.035
    self.record('scoop',source=k,tool=self.tool,grams=self.box['cup'].copy(),T=self.T[k],
        xyz=self.p.copy(),p_local=p,r=self.scoopR,h=self.scoopH,immersion_m=a['head'],
        free_fat_g=self.oil['cup'],admitted_g=allowed,volume_ml=cap,contacts=hits,
        load_N=self.load*9.81,rice_id=self.held_rice)
    self.active_pick=None
    self.wall_force=np.zeros(3)
 def support(self,k,xy,lot):
    # Reduced-order flotation and the top envelopes of the settled food.
    # A substep moves trims, not the supporting solids. Only the latter
    # and the bath level enter the upper envelope (trim mass is excluded).
    if k not in self.support_data:
        cuts=[]
        for j in self.ids[k]:
            a=self.rot[j]
            l,w,d=(.029,.012,.021) if j<20 else (.022,.004,.009) if j<40 else (.013,.010,.019) if j<56 else (.019,.009,.004)
            cuts.append((j,float(self.X[j,0]),float(self.X[j,1]),float(self.Y[j]),math.cos(a),math.sin(a),l,w,d))
        self.support_data[k]=surface(self,k)[1],cuts
    h,cuts=self.support_data[k]
    z=h-(.006 if lot=='lime_wedge' else .0007)
    body='emulsion'
    px,py=map(float,xy)
    for j,x0,y0,height,c,s,l,w,d in cuts:
        u=px-x0;v=py-y0
        x=c*u+s*v;y=c*v-s*u
        t=1-(x/l)**4-(y/w)**2
        if t>0:
            top=height+d*(.53+.47*math.sqrt(t))
            if top>z:z,body=top,j
    return z,body
 def motion(self,h):
    if self.tool=='ladle' and (self.ids['cup'] or self.airroll):
        if self.clock=='lift':
            self.V[self.ids['cup']]*=math.exp(-h*25)
        else:
            self.discharge(h)
    if not self.trim_started:return
    self.support_data={}
    for name,o in self.trims.items():
        k=o['owner']
        if k=='pads':
            o['v'][0]=-.6*o['q'][0]*20
            o['q']+=h*o['v']
            continue
        if k=='air':
            for sub in range(5):
                dt=h/5
                o['v'][2]-=9.81*dt;o['q']+=o['v']*dt;o['a']+=o['spin']*dt
                k=min(bowls,key=lambda key:norm(o['q'][:2]-site(key)[:2]))
                local=o['q']-site(k)
                z,s=self.support(k,local[:2],o['lot'])
                if local[2]>z:continue
                if norm(local[:2])+o['r']>.09:raise ValueError(('rim miss',name,k,local))
                J=-o['v'][2]*.001*o['g'];self.jolt+=J;self.impacts+=1
                old=self.g(k);self.T[k]=(old*self.T[k]+o['g']*o['T'])/(old+o['g'])
                transfer(self.box['air'],self.box[k],o['lot'],o['g'])
                local[2]=z;o['v'][2]=0.;o['v'][:2]*=.52
                o.update(q=local,owner=k,support=s)
                self.record('garnish_impact',name=name,bowl=k,point=local.copy(),impulse_Ns=J,
                            support=s,g=o['g'],T=o['T'],velocity=o['v'].copy())
                break
        elif k in bowls:
            o['q']+=h*o['v'];o['v']*=math.exp(-h*16)
            o['a']+=o['spin']*h;o['spin']*=math.exp(-h*14)
            o['T']+=(self.T[k]-o['T'])*h*(.005 if o['lot']=='lime_wedge' else .023)
            o['q'][2],o['support']=self.support(k,o['q'][:2],o['lot'])
