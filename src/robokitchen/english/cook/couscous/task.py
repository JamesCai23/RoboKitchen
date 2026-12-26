"""Video-matched two-portion couscous salad with a native Saucier and cover."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

from robokitchen.english.cook.material import debit
from robokitchen.english.cook.wet.utensil import Guide
from robokitchen.english.cook.surface import liquid_skin,upload
from robokitchen.english.cook.sauce import attach
from .model import (SaladState,NAME,TOOLS,COVER,CHOP,BOARD,POT,FORK,BOWL,
                    VIALS,MASK,GR,ST,W,I,J,PITCH,new_batch)
from .shape import install,PREP,KNIFE,LID,REST

class Salad:
    plate=BOWL
    tools=TOOLS
    limits=[
        'Pre-scored vegetable sections held by finite break-force joints. A cored pepper and two cucumber lengths start on the tray.',
        'Feta is cubed as in the ingredient list. Pine nut particles each represent a small cluster.',
        'Stock and grain are coarse moving material parcels. Uptake is a contact and temperature driven reduced-order estimate.',
        'The saucier supplies heat to stock rather than a kettle. No free-surface hydrodynamic pressure or aerosol model.',
        'Ingredient weights for counted vegetables are explicit preparation assumptions.'
    ]
    def __init__(self,spec):
        self.spec=spec
        self.parts=new_batch()
        self.state=SaladState()
        spec['mass_g']=float(W.sum())
        spec['setpoint_C']=105.
        spec['preparation']='Full recipe, two portions including spring onion, cucumber, pepper, feta, pesto and nuts.'
        spec['duration_s']=600.
    def install(self,stage,k,usd_only):
        install(stage,self.parts,usd_only)

    def respond(self,t,row):
        q=self.state.reduce(row)
        debit(t.k,t.pan,q)
        for p,C in zip(self.parts,self.state.temp):
            p.core=p.C=float(C)
        row.update(food_signals=self.state.signals,heat_J=q,absorbed_g=self.state.absorbed,
                   blade_seams=self.state.sliced.astype(int),broken_seams=self.state.broken.astype(int),
                   tray_xyz=t.pos(BOARD),mix_xyz=t.pos(BOWL)+[0,0,.032])

    def audio_sources(self,t,row):
        from robokitchen.english.cook.sound import measured
        return measured(t,row,tool=FORK,vessel=BOWL,wet=np.flatnonzero(self.state.bowl&(ST|GR)))

    def measurements(self,t):
        return self.state.manifest()

    def paint(self,t):
        from pxr import UsdGeom
        st=self.state
        live=GR|ST|MASK['pesto']
        for i in np.flatnonzero(live):
            self.parts[i].xyz=np.empty((0,3))
        from .skin import draw
        summary={'produce':draw(t,st)}
        for name,mask,radius,bottom in [(POT,ST&st.pot,.080,.0065),
                    (BOWL,(ST|GR)&st.bowl,.110,.0005)]:
            chosen=np.flatnonzero(mask)
            c,R=t.k.read(name)
            if R[2,2]<.92 or len(chosen)<3:continue
            p=self.parts[chosen[0]]
            pos=st.xyz[chosen]
            basis=np.full(len(chosen),c[2]+bottom)
            wet=W[chosen]*1.e-6
            texture=np.clip(GR[chosen]+st.absorbed[chosen]/W[chosen],0.,1.)
            v,f,_,_,temp,integral=liquid_skin(pos,basis,wet,st.temp[chosen],texture,texture,texture,
                     grain=.00175,boundary=(c[:2],radius),width_m=.058,level=True)
            if not len(f):continue
            idx,remap=np.unique(f,return_inverse=True)
            vertices=v[idx]
            factor=float(np.average(texture,weights=wet))
            x,y,_=vertices.T
            grits=(np.cos(x*1974)*np.sin(y*1687)+np.sin(x*2463-y*1586))*.5
            vertices[:,2]+=.00061*factor*grits
            colors=(1+(.22*factor*grits))[:,None]*np.array([.94,.485,.062])
            colors+=factor*np.array([.018,.191,.171])
            faces=attach(t,[self.parts[i] for i in chosen],pos,vertices,remap.reshape(-1,3),
                         temp[idx],np.clip(colors,0,1))
            live[chosen]=False
            summary[name]=dict(parcels=chosen,volume_ml=integral*1.e6,source_faces=faces)
        for i in np.flatnonzero(live):
            p=self.parts[i]
            mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
            mesh.MakeVisible()
            v,f=p.original
            p.xyz,p.field=v,np.full(len(v),p.C)
            upload(mesh,v,f,np.tile(np.asarray(p.rgb)**2.2,(len(v),1)))
        return summary

    @staticmethod
    def move(t,g,dest,phase):
        for endpoint in ([*g.pos[:2],1.28],[*dest[:2],1.28],dest):
            g.go(t,phase,endpoint,speed=.36)

    def dose(self,t,label):
        stock=label=='stock'
        board=label=='vegetables'
        load=float(W[MASK[label]].sum() if not board else W[26:66].sum())*.001
        if stock:
            from pxr import UsdPhysics
            mass=UsdPhysics.MassAPI(t.k.stage.GetPrimAtPath('/World/'+POT))
            cm=np.array(mass.GetCenterOfMassAttr().Get())
            if cm.shape!=(3,) or not np.isfinite(cm).all():cm=np.zeros(3)
            g=Guide(t,POT,1.16,cm,[.135,.106,.086],38.,payload=load)
            lip = [.109,0,.105]
        elif board:
            g=Guide(t,BOARD,.33,[0,0,-.003],[.09,.08,.055],14.,payload=load)
            lip = [.084,0,.006]
        else:
            g=Guide(t,VIALS[label],.255,[0,0,.036],[.052,.052,.069],12.,payload=load)
            lip = [.062,0,.093]
        start,basis=g.pos.copy(),g.rot.copy()
        pivot = t.pos(BOWL)+[-.043,0,.117 if board else .127]
        self.move(t,g,pivot-basis@lip+[0,0,.119 if stock else .070],'approach')
        raised=pivot+[0,0,.119 if stock else .070]
        g.tilt(t,label,raised,lip,.91,2.,basis)
        g.go(t,label,pivot-g.rot@lip,duration=1.)
        stop=1.48 if board else 2.08
        g.tilt(t,label,pivot,lip,stop,2.25,basis,initial=.91)
        g.pause(t,label,.82)
        g.payload=0.
        t.capture(label,'mix')
        g.tilt(t,'right',raised,lip,0.,2.6,basis,initial=stop)
        self.move(t,g,start+[0,0,.001],'park')
        t.wait(.5,'release')

    def cover(self,t,close):
        g=Guide(t,COVER,.19,[0,0,.006],[.105,.105,.018],6.)
        dest=t.pos(BOWL)+[0,0,.079] if close else LID
        self.move(t,g,dest,'cover' if close else 'uncover')
        t.wait(1.,'lid_settle')
        t.capture('covered' if close else 'fluffed','mix')

    def cut(self,t):
        g=Guide(t,CHOP,.143,[0,0,.054],[.022,.067,.058],16.)
        g.stiff=True
        for j in (3,1,5,0,2,4,6):
            indices=np.arange(j,len(I),7)
            xyz=self.state.xyz
            seam=(xyz[I[indices]]+xyz[J[indices]])*.5
            origin,basis=t.k.read(BOARD)
            local=(seam-origin)@basis
            # Centre across rows and follow the board as the blade opens it.
            x=.5*(np.min(local[:,0])+np.max(local[:,0]))
            p=origin+basis@[x,0,-.002]
            if j==3:
                self.move(t,g,p+[0,0,.052],'knife')
            g.go(t,'knife',p+[0,0,.049],basis,duration=.55)
            g.go(t,'cut',p,duration=.9)
            # 0.143 kg * 1905 /s² * 0.018 m = 4.90 N nominal pressure.
            # This is a force target below the contact plane. Only PhysX
            # moves the blade. Never force-open a joint in the controller.
            g.go(t,'cut',p-basis[:,2]*.016,duration=.32)
            g.pause(t,'cut',.21)
            if not self.state.broken[indices].all():
                for angle in (.058,-.058,0.):
                    g.go(t,'rock',p-basis[:,2]*.014,
                         basis@Rotation.from_rotvec([angle,0,0]).as_matrix(),duration=.25)
            if j in (3,0,6):t.capture(f'cut{j}','tray')
            g.go(t,'lift',p+[0,0,.048],duration=.65)
        self.move(t,g,KNIFE,'park')
        t.wait(.6,'settle')

    def toss(self,t):
        g=Guide(t,FORK,.045,[0,0,.081],[.022,.021,.099],3.1)
        g.stiff=True
        at=t.pos(BOWL)
        self.move(t,g,at+[0,0,.122],'fork')
        g.go(t,'dip',at+[0,0,.008],np.eye(3),duration=1.35)
        for i in range(220):
            a=2*math.pi*i/36.
            g.pos=t.pos(BOWL)+[.062*math.cos(a),.051*math.sin(a),.012+.009*math.sin(a*2)]
            t.tick('toss',g)
            if i==117:t.capture('toss','mix')
        g.go(t,'lift',at+[0,0,.142],duration=1.)
        self.move(t,g,REST,'park')

    def run(self,t):
        t.wait(.8,'settle')
        t.capture('whole','tray')
        import os
        cold=os.getenv('EN_NEGATIVE')=='raw'
        t.target=60. if cold else 105.
        self.dose(t,'grain')
        t.until('stock_heat',lambda:self.state.temp[ST].mean()>=(46. if cold else 87.),350.)
        t.capture('cold_stock' if cold else 'hot_stock','pan')
        t.target=None
        self.dose(t,'stock')
        if cold:t.capture('cold_dose','mix')
        self.cover(t,True)
        self.cut(t)
        # Opening after the knife has left cannot repair a missed cut.
        # Retain the failed attempt instead of burning the long passive wait.
        if not self.state.sliced.all():
            t.capture('missed_cut','tray')
            return
        # An incomplete transfer, spill or lid misalignment blocks long holding.
        if self.state.signals['lid_cover_frac']<.85 or self.state.signals['stock_in_grain_ml']<180:
            t.capture('hold_blocked','mix')
            return
        t.until('covered_rest',lambda:self.state.covered_s>=600.,615.)
        self.cover(t,False)
        self.dose(t,'vegetables')
        self.dose(t,'pesto')
        self.toss(t)
        self.dose(t,'feta')
        self.dose(t,'nuts')
        t.wait(3.,'release')
        t.capture('served','mix')
