"""Breakable lengths of meat or peeled root on a movable cutting board.

Only the knife and the board receive loads. No body is spawned at cutting
time. The opening and blade witness are recoverable from the native trace.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .wet.utensil import Guide

# cup, longitudinal sections per length, lengths per row, material, bulk mass
PREP={'10C3':(3,6,1,'yam',500.),'06C1':(2,4,2,'chicken',720.)}
BLADE='ENChopper'
RACK='ENKnifeRest'
PITCH=.0305
HALF=np.array([.155,.086])


class Cuts:
    def __init__(self,key,ids):
        self.cup,n,columns,self.kind,self.total=PREP[key]
        self.ids=np.asarray(ids).reshape(3,columns,n)
        self.lines=self.ids.reshape(-1,n)
        self.left=self.lines[:,:-1].ravel()
        self.right=self.lines[:,1:].ravel()
        self.columns=columns
        self.n=n
        self.board='ENAdd%d'%self.cup
        self.broken=np.zeros(len(self.left),bool)
        self.valid=self.broken.copy()
        self.last=np.full(len(self.left),-np.inf)
        self.first=np.full(len(self.left),-1.)
        self.lengths=None
        self.pairs=np.stack([self.left,self.right],axis=1)

    def layout(self):
        for row,blocks in enumerate(self.ids):
            for block,line in enumerate(blocks):
                shift=(block-.5*(self.columns-1))*(self.n*PITCH+.013)
                for index,member in enumerate(line):
                    yield member,np.array([shift+(index-.5*(self.n-1))*PITCH,(row-1)*.040,
                                          .0176 if self.kind=='chicken' else .0159])

    def observe(self,row,names):
        tools=row['tools']
        ref=np.array(tools[self.board]['xyz_m'])
        axes=Rotation.from_quat(tools[self.board]['quat']).as_matrix()
        blade=np.array(tools[BLADE]['xyz_m'])
        rotation=Rotation.from_quat(tools[BLADE]['quat']).as_matrix()
        pairs=self.pairs
        q=np.array([p['xyz'] for p in row['pieces']])
        u=Rotation.from_quat([p['quat'] for p in row['pieces']]).as_matrix()[:,:,0]
        if self.lengths is None:
            pitch=np.linalg.norm(q[self.right]-q[self.left],axis=1).reshape(len(self.lines),-1)
            self.lengths=np.zeros(len(names))
            self.lengths[self.lines]=.5*(np.c_[pitch[:,0],pitch]+np.c_[pitch,pitch[:,-1]])
        gap=q[self.right]-q[self.left]-.5*PITCH*(u[self.left]+u[self.right])
        opening=np.linalg.norm(gap,axis=1)
        mid=q[pairs].mean(axis=1)
        local=(mid-blade)@rotation
        on_board=(mid-ref)@axes
        edge=np.abs(local[:,0])<.010
        edge &= (np.abs(local[:,1])<.067)&(local[:,2]>-.005)&(local[:,2]<.041)
        edge &= (np.abs(on_board[:,:2])<HALF).all(1)&(abs(on_board[:,2])<.041)
        edge &= (axes[:,2]@rotation[:,2]>.85) and (axes[2,2]>.95)
        impulse={s:v for k,v in row['contacts_Ns'].items() if v>1.e-9 and BLADE in k.split('/')
                  for s in k.split('/') if s!=BLADE}
        touched=np.array([name in impulse for name in names])
        self.last[(~self.broken)&edge&touched[pairs].any(1)]=row['t']
        fracture=(~self.broken)&(opening>.003)
        self.first[fracture]=row['t']
        self.valid |= fracture&edge&(row['t']-self.last<=.100001)
        self.broken |= fracture
        return dict(broken=self.broken.astype(int),cut=self.valid.astype(int),
                    opening_mm=opening*1000,knife_contact_N=sum(impulse.get(n,0.) for n in names)*20)

    def freed(self):
        denied=np.unique(self.pairs[~self.valid])
        return np.setdiff1d(self.lines.ravel(),denied)

    def signals(self,in_pan):
        free=self.freed()
        sig=dict(cut_seams=int(self.valid.sum()),separated_pieces=len(free))
        sig['sweet_potato_chunk_count' if self.kind=='yam' else 'chicken_chunk_count']=int(in_pan[free].sum())
        if self.kind=='chicken':
            batch=free[in_pan[free]]
            sig['chicken_chunk_median_mm']=float(np.median(self.lengths[batch])*1000) if len(batch) and self.lengths is not None else 0.
        return sig

    def install(self,stage,origin,rack,parts,usd):
        from pxr import UsdPhysics as P,Gf,Sdf
        from .couscous.shape import solid,box
        wood=(.39,.224,.117)
        board=[box([0.,0.,-.006],[.31,.172,.012])]
        for sign in (-1,1):
            board.append(box([0,sign*.083,.009],[.31,.006,.018]))
            board.append(box([sign*.152,0,.002],[.006,.16,.004]))
        solid(stage,self.board,origin,.5,board,[wood]*5,(0,0,-.004),(.00132,.0041,.0054),usd)
        # Freestanding slot prevents the narrow wedge falling onto the board.
        holder=[box([0,0,-.003],[.08,.156,.006])]
        for sign in (-1,1):
            holder.append(box([sign*.018,0,.023],[.025,.15,.046]))
        solid(stage,RACK,rack,.48,holder,[wood]*3,(0,0,.016),(.0011,.00034,.00135),usd)
        wedge=np.array([[a*w,b*.067,h] for a in (-1.,1.) for b in (-1.,1.)
                     for w,h in ((.00023,0.),(.00255,.008),(.00305,.038),(.0031,.056))])
        steel=(.476,.508,.517)
        solid(stage,BLADE,rack+[0,0,.001],.195,
              [wedge,box([0,0,.066],[.011,.048,.024]),box([0,0,.09],[.024,.125,.026])],
              [steel,steel,(.139,.057,.029)],(0,0,.054),(.00049,.000245,.00034),usd)
        for i,pos in self.layout():
            cut_body(stage,parts[i],origin+pos,i,self.kind,usd)
        for a,b in self.pairs:
            joint=P.FixedJoint.Define(stage,'/World/ENFoodSeam%03d'%a)
            joint.CreateBody0Rel().SetTargets([Sdf.Path('/World/'+parts[a].name)])
            joint.CreateBody1Rel().SetTargets([Sdf.Path('/World/'+parts[b].name)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(.5*PITCH,0.,0.))
            joint.CreateLocalPos1Attr(Gf.Vec3f(-.5*PITCH,0.,0.))
            joint.CreateBreakForceAttr(.65 if self.kind=='yam' else .49)
            joint.CreateBreakTorqueAttr(.009 if self.kind=='yam' else .007)
            joint.CreateCollisionEnabledAttr(True)

    def skin(self,t,parts):
        from pxr import UsdGeom
        from .surface import upload
        ids=self.lines.ravel()
        poses={i:t.k.read(parts[i].name) for i in ids}
        vertices={i:parts[i].original[0].copy() for i in ids}
        colors={i:np.array(parts[i].color.Get()) for i in ids}
        for (a,b),split in zip(self.pairs,self.broken):
            if split:
                continue
            x,r=poses[a]
            y,s=poses[b]
            shared=((vertices[a][-40:]@r.T+x)+(vertices[b][:40]@s.T+y))*.5
            vertices[a][-40:]=(shared-x)@r
            vertices[b][:40]=(shared-y)@s
            edge=(colors[a][-40:]+colors[b][:40])*.5
            colors[a][-40:]=colors[b][:40]=edge
        for i in ids:
            p=parts[i]
            p.xyz=vertices[i]
            p.field=np.full(len(p.xyz),p.C)
            mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
            upload(mesh,p.xyz,p.original[1],colors[i])
        return dict(material=self.kind,initial_lengths=len(self.lines),opened=int(self.broken.sum()),
                    verified=int(self.valid.sum()),separated=len(self.freed()))

    def perform(self,t,course):
        g=Guide(t,BLADE,.195,[0,0,.054],[.027,.063,.060],19.)
        g.stiff=True
        home=t.pos(RACK)+[0.,0.,.001]
        g.go(t,'withdraw_knife',home+[0,0,.114],np.eye(3))
        for block in range(self.columns):
            # Alternate around the centre to leave room for the wedge.
            for slot in sorted(range(self.n-1),key=lambda i:abs(i-(self.n-2)/2)):
                lanes=self.ids[:,block,slot:slot+2]
                centre,frame=t.k.read(self.board)
                seam=(course.prev[lanes].mean(1)-centre)@frame
                target=centre+frame@[np.median(seam[:,0]),0,0]
                if block==0 and slot==(self.n-2)//2:
                    course.route(t,g,target+[0,0,.12],'carry_knife')
                g.go(t,'align',target+[0,0,.065],frame,speed=.17)
                g.go(t,'slice',target-frame[:,2]*.019,duration=1.)
                g.pause(t,'slice',.25)
                g.go(t,'rock',target-frame[:,2]*.011,frame@Rotation.from_rotvec([.052,0,0]).as_matrix(),duration=.26)
                g.go(t,'rock',target-frame[:,2]*.011,frame@Rotation.from_rotvec([-.052,0,0]).as_matrix(),duration=.32)
                if slot==(self.n-2)//2:t.capture('knife%d'%block,'cut')
                g.go(t,'lift_knife',target+[0,0,.072],frame,duration=.72)
        course.route(t,g,home+[0,0,.109],'stow_knife')
        g.go(t,'stow_knife',home+[0,0,.093],np.eye(3))
        g.go(t,'stow_knife',home,duration=1.)
        t.wait(.6,'release_knife')
        t.capture('after_cut','cut')

    def transfer(self,t,course):
        g=Guide(t,self.board,.5,[0,0,-.004],[.152,.083,.048],34.,payload=self.total/1000)
        g.stiff=True
        course.pourer=g
        home=g.pos.copy()
        lip=np.array([.153,0,.003])
        pivot=t.center()+[-.023,0,.135]
        course.route(t,g,pivot-lip+[0,0,.1],'board_lift')
        g.go(t,'board_lift',pivot-lip+[0,0,.076],np.eye(3))
        g.go(t,'board_edge',pivot-lip)
        g.tilt(t,'tip_board',pivot,lip,1.42,2.5)
        g.pause(t,'slide',.65)
        t.capture('board_transfer')
        g.tilt(t,'untilt',pivot,lip,0.,1.8,initial=1.42)
        course.route(t,g,home,'return_board')
        g.go(t,'return_board',home+[0,0,.001])
        course.pourer=None
        t.wait(.65,'release_board')


def cut_body(stage,p,origin,index,kind,usd):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    from .wet.geometry import configure
    from .produce import paint
    a=np.linspace(0,2*np.pi,40,endpoint=False)
    theta=np.c_[np.cos(a),np.sin(a)]
    meat=kind=='chicken'
    cross=np.sign(theta)*np.abs(theta)**(.59 if meat else .37)
    cross*=1.+(.04 if meat else .012)*np.cos(3*a[:,None]+index)
    rings=[]
    for s in np.linspace(-1,1,19):
        t=s*PITCH*.491
        radius=1.-(.055 if meat else .022)*abs(s)**12
        wave=1.+(.038 if meat else .006)*np.cos(1.53*s+index+3*a)
        rings.append(np.c_[np.full(len(a),t),cross*radius*wave[:,None]])
    v,f=_surface(np.array(rings))
    # From volume and working densities, so geometry follows the recipe mass.
    x,y,z=v[f].transpose(1,0,2)
    vol=abs(np.sum(x*np.cross(y,z)))/6.
    v[:,1:]*=np.sqrt((p.grams*1.e-6/(1.04 if meat else 1.08))/vol)
    # Every seam anchor is exactly coincident on reset. Unequal half-heights
    # must not pre-stress or split the joints before the first blade contact.
    aspect=(.0171 if meat else .0154)/(-v[:,2].min())
    v[:,2]*=aspect
    v[:,1]/=aspect
    kg=p.grams*.001
    dim=np.ptp(v,axis=0)
    root=body(stage,p.name,origin,np.eye(3),kg,[v],(v,f))
    configure(root,kg,(0,0,0),tuple(kg*(dim@dim-dim*dim)/12),usd)
    p.xyz,p.original,p.form=v,(v,f),kind
    p.radius=PITCH/2.
    p.height=dim[2]
    x,y,z=v.T
    p.tint=.979+.038*np.sin(y*1220+z*191+np.sin(x*335+index))+.022*np.cos(z*2300+x*125)
    if meat:p.tint+=.13*np.maximum(0,np.cos(318*y-170*z+5*np.sin(x*39+index)))**12
    p.color=UsdGeom.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
    paint(p)
