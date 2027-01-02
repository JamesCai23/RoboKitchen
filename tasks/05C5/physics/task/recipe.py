"""Bounded feedback-driven recipe. Yields after a physical control interval."""
import math,time
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from .material import *
from .service import SHAPES,depth,mousse
from .drag import coating

def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)

def microwave_input(bowl,gate,command):
    bowl_error=float(np.linalg.norm(bowl-MW))
    gate_error=float(np.linalg.norm(gate-GATE_CLOSED))
    closed=bowl_error<.014 and gate_error<.013
    return dict(bowl_error_m=bowl_error,gate_error_m=gate_error,
                microwave_closed=closed,heater_command_W=command,
                delivered_W=command if closed else 0.)

class Cook:
    def __init__(self,scene,bodies,variant='served'):
        self.s,self.p=scene,bodies
        self.b=Batch()
        self.b.grater_phase=0.
        self.drop_id=None
        self.variant=variant
        self.phase='reset';self.local=0;self.window=None;self.camera='overview'
        self.chill_ticks=0
        self.chill_scale=1
        self.follow_bar=True
        self.release_history=[]
        self.parallel=None
        self.observed={}
        self.source=None;self.destination=None
        self.tilt=self.spin=self.heater=0.
        self.release=False
        self.door_ix=[bodies.allpaths.index('/World/'+n) for n in ('leftDoor','rightDoor')]
        self.cabinet={}
        self.last_tray_v=np.zeros(3)
        self.release_xyz=None
        self.drift_m=0.
        self.load_index=0



    def center(self,n):
        if n=='mix':return self.p.pos['Bowl']
        if n.startswith(('glass','cap')):
            return self.p.pos['Tray']+self.p.rot[self.p.idx['Tray']].apply(OFF[int(n[-1])])
        return {'white':WPOS,'sugar':SUG,'cream':CRM}[n]

    def top(self,n):
        return self.center(n)+A([0,0,.004+depth(self.b.v[n].ml,SHAPES[n])])

    def dip(self,tool,n,r=.065):
        tip=self.p.pos[tool];d=tip-self.center(n)
        if np.linalg.norm(d[:2])>r or d[2]<-.004:return 0.
        return float(np.clip((self.top(n)[2]-tip[2]+.004)/.012,0,1))

    def interact(self):
        b,p=self.b,self.p
        tray=p.pos['Tray']
        # Cold loading is geometric. The two hinges are read from the full native view.
        inside=(abs(tray[0]-COLD[0])<.12 and abs(tray[1]-COLD[1])<.12 and abs(tray[2]-COLD[2])<.025)
        doors=p.transforms[self.door_ix,3:7]
        yaw=Rotation.from_quat(doors).as_rotvec()[:,2]
        closed=bool(np.max(np.abs(yaw))<.035)
        cold=inside and closed
        self.cabinet=dict(hinge_rad=yaw,inside=inside,closed=closed,cold=cold)
        if self.phase=='chill' and not cold:
            raise RuntimeError(f'chill interlock lost at {self.chill_ticks}: tray={tray}, door={doors}')
        if self.phase=='chill': self.chill_ticks+=1
        p.reaction[:]=0.
        p.moment[:]=0.
        self.cabinet.update(microwave_input(p.pos['Bowl'],p.pos['Gate'],self.heater))
        watt=self.cabinet['delivered_W']
        b.heat(watt,DT)
        if watt:
            if not b.stir_intervals or b.clock-b.stir_intervals[-1][1]>.051:b.stir_intervals.append([b.clock,b.clock])
            b.stir_intervals[-1][1]=b.clock
        w=p.pos['Whisk']-WPOS
        if np.linalg.norm(w[:2])<.070:
            coating(b,'wire',self.top('white')[2]-p.pos['Whisk'][2],p.v['Whisk'][:3])
        b.shafts.stretch*=math.exp(-DT/(1.+600.*b.v['white'].peak))
        mix=b.v['mix']
        tool=p.v['Blade'][:3]-p.v['Bowl'][:3]
        speed=float(np.linalg.norm(tool))
        dip=self.dip('Blade','mix',.09)
        edge=p.pos['Blade']
        local=edge-self.center('mix')
        b.chips.roll*=math.exp(-DT/(.9+3.*mix.phi))
        if b.solid.sum()>.001 and b.heated_J:
            reaction=b.chips.advance(b,local,tool,dip)
            if dip:
                p.pair('Blade','Bowl',edge,reaction)
                b.load+=float(np.linalg.norm(reaction))
        if dip:
            coating(b,'smear',self.top('mix')[2]-edge[2],tool)
            if speed>.025:
                b.chips.wake=local[:2].copy()
                b.chips.forward=tool[:2]/max(.001,speed)
                b.chips.roll=min(1.,b.chips.roll+speed*dip*.91)
            drag=b.stir(mix,speed,dip,DT,(edge-self.center('mix'))[:2],tool)
            p.pair('Blade','Bowl',edge,-tool/max(.001,speed)*drag)
        # Material contact is evaluated at the moving edge of the actual spoon.
        spoon=p.idx['Spoon']
        tilt=float(p.rot[spoon].as_rotvec()[0])
        tip=p.pos['Spoon']+p.rot[spoon].apply(LIP)
        b.spoon_tip=tip
        if self.source:
            src=self.source
            d=tip-self.center(src)
            head=float(self.top(src)[2]-tip[2])
            # A compliant wiped film extends 0.9 mm below the rounded lip.
            contact=bool(np.linalg.norm(d[:2])<.030 and d[2]>=.002 and head>-.0009 and tilt>1.15)
            speed=float(np.linalg.norm(p.v['Spoon'][:3]))
            immersion=np.clip((head+.0009)/.005,0.,1.) if contact else 0.
            v=b.v[src]
            ml=DT*immersion*min(160.,50.+1750.*speed)
            dm=b.transfer(src,'spoon',min(self.remaining,ml*v.g.sum()/max(v.ml,1.e-9)))
            self.remaining-=dm
            drag=min(.025,speed*.2)*immersion
            force=-drag*p.v['Spoon'][:3]/max(.0001,speed)
            if src=='mix':p.pair('Spoon','Bowl',tip,force)
            else:
                p.reaction[spoon]+=force
                p.moment[spoon]+=np.cross(tip-p.pos['Spoon'],force)
            b.load+=drag
            b.contact=dict(source=src,tip_m=tip,immersion_m=head,engaged=contact,uptake_g=dm,tilt_rad=tilt)
        if self.destination:
            dest=self.destination
            d=tip-self.center(dest)
            if np.linalg.norm(d[:2])<.024 and .086<d[2]<.19 and tilt>.79:
                v=b.v['spoon']
                rate=185.*max(0.,math.sin(tilt)-.68)/(1+.22*v.eta)
                dm=b.pour(dest,tip,min(rate*DT,DT*158.*v.g.sum()/max(1.e-9,v.ml)))
                b.contact=dict(dest=dest,tip_m=tip,out_g=dm,tilt_rad=tilt)
        self.land_spoonfuls()
        if self.phase=='probe':
            v=b.v['glass0']
            x,y,z=tip-self.center('glass0')
            push=max(0.,float(mousse(v,0,x,y)-z)) if np.hypot(x,y)<.032 else 0.
            force=min(.24,push*(12.+34.*v.set))
            v.indent=max(v.indent,min(.009,push))
            b.load+=force
            p.pair('Spoon','Tray',tip,A([0.,0.,force]))
            b.contact=dict(probe_m=tip,indent_m=v.indent,reaction_N=force)
        acc=(p.v['Tray'][:3]-self.last_tray_v)/DT
        self.last_tray_v=p.v['Tray'][:3].copy()
        if self.release:
            self.release_history.append(dict(speed_m_s=np.linalg.norm(p.vel[:,:3],axis=1),
                                  angular_rad_s=np.linalg.norm(p.vel[:,3:],axis=1),
                                  support_N=p.support[:,2].copy(),impacts=len(p.impacts)))
            self.drift_m=max(self.drift_m,float(np.linalg.norm(tray-self.release_xyz)))
        for i in range(4):
            v=b.v['glass'+str(i)]
            if self.phase=='chill':
                # 2 h material exposure in the assigned 300 control seconds.
                for _ in range(self.chill_scale):
                    v.cool(cold,DT,24.)
                    b.dense[i].cool(False,DT,24.)
            elif v.g.sum()>.1:v.cool(False,DT)
            top=b.tops[i]
            cap,curls=b.v['cap'+str(i)],b.v['curls'+str(i)]
            if top.falling:top.fall(b,v,curls)
            if cap.ml:top.support(v,cap,curls,acc)
            if b.chip_load[i]:self.impact('Tray',self.center('glass'+str(i)),b.chip_load[i])
        b.clock+=DT
        error=float(np.max(np.abs(b.balance())))
        b.max_error=max(b.max_error,error)
        if error>1.e-6:raise ArithmeticError('unbalanced lot transfer')
        self.inside,self.closed=inside,closed

    def impact(self,name,pos,normal):
        j=self.p.idx[name]
        F=A([0.,0.,-normal])
        self.p.reaction[j]+=F
        self.p.moment[j]+=np.cross(pos-self.p.xyz[j],F)

    def land_spoonfuls(self):
        b=self.b
        flying=[]
        for packet in b.parcels:
            dest=packet['dest']
            pos=packet['xyz']
            pos[2]+=packet['vz']*DT-4.905*DT**2
            packet['vz']-=9.81*DT
            local=pos-self.center(dest)
            rec=b.v[dest]
            if dest.startswith(('glass','cap')):
                i=int(dest[-1])
                h=b.tops[i].surface(b.v['glass'+str(i)],*local[:2])
            else:h=.004+depth(rec.ml,SHAPES[dest])
            if local[2]>h:
                flying.append(packet)
                continue
            if np.linalg.norm(local[:2])>.031:raise RuntimeError('missed spoon deposit')
            old=float(rec.g.sum())
            piece=packet['vol']
            if dest.startswith('glass'):
                if not rec.drops or self.drop_id!=self.phase:
                    rec.drops.append([*map(float,local[:2]),0.,piece.peak,piece.phi])
                    self.drop_id=self.phase
                d=rec.drops[-1]
                d[:2]=((A(d[:2])*d[2]+local[:2]*piece.ml)/(d[2]+piece.ml)).tolist()
                d[2]+=piece.ml
            if dest=='mix':dm=rec.films.deposit(rec,piece,local[:2])
            else:dm=piece.give(rec,piece.g.sum())
            if dest!='white':
                self.impact('Bowl' if dest=='mix' else 'Tray',pos,dm*.001*abs(packet['vz'])/DT)
            if dest.startswith('cap'):b.tops[i].land(local[:2],old,dm)
            if dest=='mix':
                if self.phase.startswith('first'):b.first_g+=dm
                else:b.fold_g+=dm
            b.impact+=dm*.001*abs(packet['vz'])/DT
            rec.ripple=min(1.,rec.ripple+dm*.07)
        b.parcels=flying
