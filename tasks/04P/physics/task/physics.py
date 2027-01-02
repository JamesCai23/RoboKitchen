"""Native bodies, site forces, material damage and contact instruments."""
from collections import defaultdict
from functools import lru_cache
from math import hypot
from time import monotonic_ns
import numpy as np
from scipy.spatial.transform import Rotation
from . import station as st,scene as sc
SUB=3
H=1/(20*SUB)
GRAVITY=9.81
def bound(v,n):
    mag=np.linalg.norm(v)
    return v if mag<=n else v*(n/mag)
@lru_cache(maxsize=8192)
def actor(collider):
    parts=collider.split('/')
    if len(parts)>2:
        if parts[1]=='World':return parts[2]
        if parts[2]=='ColdWall' and parts[-1] in ('Panel_1152','Panel_1153'):return 'ColdShelf'
    return 'Kitchen'

@lru_cache(maxsize=8192)
def collider_pair(left,right):
    # Cache static paths only. Reaction, contact point and impulse remain
    # the ordered native callback observations at each physical substep.
    a,b=actor(left),actor(right)
    edge=None
    if a.startswith(('Pack','Box')) and b.startswith(('Cover','Lid')):
        edge=b,left.rsplit('/',1)[-1]
    elif b.startswith(('Pack','Box')) and a.startswith(('Cover','Lid')):
        edge=a,right.rsplit('/',1)[-1]
    return a,b,tuple(sorted((a,b))),edge

# The translational Kronecker block, contact coordinates, and material
# coefficients are independent of the measured poses. No force is cached.
TRANSLATION=np.tile(np.eye(3),(4,4))
IDENTITY=np.eye(12)

@lru_cache(maxsize=16)
def rim_material(child):
    label=child.startswith('Label')
    if label:w,d=.057,.023
    elif child.startswith('Cover'):w,d=.1688,.1088
    else:
        i=int(child[-1]=='B');w,d=.1088+.011*i,.0808+.006*i
    sites=np.array([[w/2,0,0],[-w/2,0,0],[0,d/2,0],[0,-d/2,0]])
    stiffness=np.tile([98.,98.,30.] if label else [240.,240.,65.],4)
    damping=np.tile([.23,.23,.11] if label else [.70,.70,.36],4)
    gain=damping+H*stiffness
    return sites,stiffness,gain

def rotation_jacobian(arms):
    # Columns are e_x cross r, e_y cross r and e_z cross r at each pad.
    jac=np.empty((12,3))
    x,y,z=arms.T
    jac[0::3,0]=0.;jac[0::3,1]=z;jac[0::3,2]=-y
    jac[1::3,0]=-z;jac[1::3,1]=0.;jac[1::3,2]=x
    jac[2::3,0]=y;jac[2::3,1]=-x;jac[2::3,2]=0.
    return jac

def spinning(w,arms):
    x,y,z=arms.T
    result=np.empty_like(arms)
    result[:,0]=w[1]*z-w[2]*y
    result[:,1]=w[2]*x-w[0]*z
    result[:,2]=w[0]*y-w[1]*x
    return result

class Plant:
    def __init__(self,stage,sid,sim,eng,meter):
        self.stage=stage;self.tissue_contacts={};self.edge_span={};self.attitude={}
        from pxr import PhysicsSchemaTools
        import carb
        self.sim,self.eng,self.sid,self.meter=sim,eng,sid,meter
        self.keys=list(st.LOADS);self.index={k:i for i,k in enumerate(self.keys)}
        self.mass=st.LOADS.copy()
        self.mass_attrs={k:(stage.GetPrimAtPath(sc.path(k)).GetAttribute('physics:mass'),
                            stage.GetPrimAtPath(sc.path(k)).GetAttribute('physics:diagonalInertia')) for k in self.keys}
        self.handle={k:PhysicsSchemaTools.sdfPathToInt(sc.path(k)) for k in self.keys}
        self.vec=carb.Float3
        self.body_view=None;self.tensor_parent=None;self.inside_cache={}
        self.bulk_checks=0
        self.configure_pose_view()
        self.pose=self.read();self.vel=np.zeros((len(self.keys),3));self.omega=self.vel.copy()
        self.R=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        self.com_local=np.array([st.CENTRE[k] for k in self.keys])
        self.body_inertia=np.array([st.BODY_INERTIA[k] for k in self.keys])
        self.nominal_mass=np.array([st.LOADS[k] for k in self.keys])
        self.com_z_speed=np.zeros(len(self.keys))
        self.step=0;self.forces=[];self.pairs={};self.cwork=defaultdict(float)
        self.damage={L:np.zeros(len(st.CONFIG[L]['planes'])) for L in 'AB'}
        self.depth={L:np.zeros(len(st.CONFIG[L]['planes'])) for L in 'AB'}
        self.seals={};self.peel={}
        for i,L in enumerate('AB'):
            self.seals['Cover'+L]=('Pack'+L,np.array([0.,0.,st.PACK_H]))
            self.seals['Label'+L]=('Cover'+L,np.array([.038,0.,.002]))
        self.tare={};self.weight=np.zeros(2);self.mass_read={}
        self.scale_reference=np.zeros(2);self.scale_error=np.zeros(2);self.control_weights=np.zeros(2)
        self.T={k:(3.4 if k.startswith(('Meat','Pack','Cover','Label')) else 18.2 if k=='Cloth' else sc.ROOM) for k in self.keys}
        self.T.update(ColdShelf=3.,ColdCabinet=3.8,Mat=sc.ROOM,WashBasin=18.2,KnifeRest=sc.ROOM,Balance=sc.ROOM,PanA=sc.ROOM,PanB=sc.ROOM,Kitchen=sc.ROOM,PrepCart=sc.ROOM)
        pan_capacity=.140*.105*.003*7900*500
        self.fixture_capacity={'Mat':.318*.137*.009*950*1900,'PanA':pan_capacity,'PanB':pan_capacity,
            'WashBasin':.19*500,'KnifeRest':.022*1450,'Balance':.76*1100,'ColdShelf':.91*500,'PrepCart':3.4*500}
        # Effective couplings in W/K to the fixed support or refrigerated wall.
        self.support_heat={'Mat':('PrepCart',1.7),'PanA':('Balance',.68),'PanB':('Balance',.68),
            'WashBasin':('PrepCart',.72),'KnifeRest':('PrepCart',.28),'Balance':('PrepCart',1.1),
            'ColdShelf':('ColdCabinet',3.9),'PrepCart':('Kitchen',4.2)}
        self.T['WashBasin/Water']=18.2
        self.wash_capacity=.117*.173*.018*998*4184
        self.core={k:self.T[k] for k in self.keys if k.startswith('Meat')}
        self.origin_g={k:np.eye(2)['AB'.index(k[4])]*(1000*self.mass[k]) for k in self.core}
        self.initial_origin_g=np.sum(list(self.origin_g.values()),axis=0)
        self.cut_surfaces={}
        for k in self.core:
            for side in ('Left','Right'):
                reg=k+'/Section'+side
                self.T[reg]=self.core[k]
                self.cut_surfaces[reg]=(k,int(k[5:])-(side=='Left'))
        self.soil=np.zeros((2,15,33));self.cloth=np.zeros(2);self.knife=np.zeros(2);self.drain=np.zeros(2)
        board_y,board_x=np.mgrid[:15,:33]
        self.board_points=np.stack((st.CUT[0]-.159+board_x*.318/32,st.CUT[1]-.0685+board_y*.137/14,
                                    np.full(board_x.shape,st.MAT_TOP)),axis=-1)
        self.film_C=np.full_like(self.soil,sc.ROOM)
        for L in 'AB':self.T['Mat/Juice'+L]=sc.ROOM
        self.shed=np.zeros(2);self.cross=0.;self.wet=0.;self.work=0.;self.events=[]
        self.audio_previous={};self.peak_load={};self.contacts=[];self.diff=[]
        self.initial={k:self.pos(k).copy() for k in self.keys}
        self.initial_meat_g=1000*sum(st.LOADS[k] for k in self.core)
        from .geometry import Hulls
        self.hulls=Hulls(self)
    def read_individual(self):
        arr=[]
        for k in self.keys:
            d=self.eng.get_rigidbody_transformation(sc.path(k))
            if not d.get('ret_val'):raise ValueError('No native handle for '+k)
            arr.append([*d['position'],*d['rotation']])
        return np.asarray(arr)
    @staticmethod
    def same_transforms(a,b):
        # Unit quaternions of either sign represent the same orientation.
        angle=np.minimum(np.linalg.norm(a[:,3:]-b[:,3:],axis=1),np.linalg.norm(a[:,3:]+b[:,3:],axis=1))
        return np.all(np.abs(a[:,:3]-b[:,:3])<2e-6) and np.all(angle<2e-6)
    def configure_pose_view(self):
        try:
            import omni.physics.tensors as tensors
            paths=[sc.path(k) for k in self.keys]
            parent=tensors.create_simulation_view('numpy',stage_id=self.sid)
            view=parent.create_rigid_body_view(paths)
            order=list(view.prim_paths)
            if len(order)!=len(paths) or set(order)!=set(paths):raise ValueError('Rigid-body view order mismatch')
            indices=np.array([order.index(p) for p in paths])
            if not self.same_transforms(view.get_transforms()[indices],self.read_individual()):raise ValueError('Native reset transform mismatch')
            self.tensor_parent=parent;self.body_view=view;self.tensor_order=indices
            print('Native batch pose readback verified for',len(order),'bodies',flush=True)
        except Exception as exc:
            print('Using individual native rigid-body reads:',str(exc),flush=True)
    def read(self):
        if self.body_view is None:return self.read_individual()
        return np.asarray(self.body_view.get_transforms()[self.tensor_order],dtype=np.float64)
    def pos(self,k):return self.pose[self.index[k],:3]
    def site(self,k,local):return self.pos(k)+self.R[self.index[k]]@local
    def velocity(self,k):return self.vel[self.index[k]]
    def force(self,k,f,point,source,cap):
        f=bound(f,cap);self.sim.apply_force_at_pos(self.sid,self.handle[k],self.vec(*f),self.vec(*point),'Force')
        self.forces.append([k,source,point.tolist(),f.tolist(),cap])
    def torque(self,k,m,source,center):
        i=self.index[k];m=bound(m,.28)
        # Two opposite force couples realise the world moment, with no net translation.
        a=self.R[i,:,0];b=self.R[i,:,1];rx,ry=st.GRIP_ARMS[k]
        f=np.cross(m,a)/(2*rx)
        g=np.cross(a*(a@m),b)/(2*ry)
        for axis,r,F in [(a,rx,f),(b,ry,g)]:
            if F@F>1e-10:
                self.force(k,F,center+r*axis,source,9.)
                self.force(k,-F,center-r*axis,source,9.)
    def supported_bodies(self,k):
        members=[k]
        if k.startswith('Pack'):
            self.fill_contents(k)
            for meat in self.core:
                if self.inside(meat,k) or self.contact_force(meat,k)>.02:members.append(meat)
            for c,(base,_) in self.seals.items():
                if base==k or (base in self.seals and self.seals[base][0]==k):members.append(c)
        if k.startswith('Cover'):
            members.extend(c for c,(base,_) in self.seals.items() if base==k)
        return members
    def inside(self,k,container):
        pair=(k,container)
        if pair not in self.inside_cache:self.inside_cache[pair]=self.contained_geometry(k,container)
        return self.inside_cache[pair]
    def contained_geometry(self,k,container):
        j=self.index[container];d=self.R[j].T@(self.pos(k)-self.pos(container))
        w,h,z=(.086,.056,st.PACK_H) if container.startswith('Pack') else (.056+.0055*(container[-1]=='B'),.042+.003*(container[-1]=='B'),sc.BOX_HEIGHT[int(container[-1]=='B')])
        if abs(d[0])>=w or abs(d[1])>=h or not -.0007<d[2]<z+.001:return False
        points=st.ENVELOPES[k]@self.R[self.index[k]].T@self.R[j]+d
        if points[:,2].min()<.0010 or points[:,2].max()>z+.0003:return False
        xy=np.abs(points[:,:2])
        if np.any(xy.max(0)>[w-.00235,h-.00235]):return False
        frac=np.clip((points[:,2]-.002)/(z-.002),0,1)
        rad=.008+.003*frac
        # Interior wall tapers from 3.5 mm at the floor to 1.5 mm at
        # the rim. The signed rounded-rectangle bound follows that mesh.
        q=xy-[w,h]+(.0035-.002*frac+rad)[:,None]
        return bool(np.all(np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-rad<.00025))
    def support_cover(self,pack,com):
        cover='Cover'+pack[-1]
        total=np.zeros(3);moment=np.zeros(3)
        if self.seals.get(cover,(None,))[0]!=pack:return total,moment
        a,b=self.index[pack],self.index[cover];frame=self.R[a];normal=frame[:,2]
        for y in (-.0542,.0542):
            # Both pads land on solid 4.5 mm moulded rails, clear of the
            # inspection membrane and source labels. The opposing rim grip
            # carries the reaction. A pad that misses its rail exerts no load.
            face=self.site(cover,[0.,y,.002])
            rest=self.site(pack,[0.,y,st.PACK_H+.002-.00065])
            delta=face-rest;local=frame.T@delta
            if abs(local[0])>.006 or abs(local[1])>.0022 or local[2]<=0.:continue
            v=self.vel[b]+np.cross(self.omega[b],face-self.pos(cover))
            v-=self.vel[a]+np.cross(self.omega[a],rest-self.pos(pack))
            vn=v@normal
            pressure=float(np.clip(650*local[2]+.065*vn,0.,.50))
            shear=bound(-55*(delta-local[2]*normal)-.12*(v-vn*normal),.60*pressure)
            force=shear-normal*pressure
            self.force(cover,force,face,'upper rim pad',.60)
            total+=force;moment+=np.cross(face-com,force)
        return total,moment
    def grip(self,k,goal,press=0.,cluster=None):
        i=self.index[k]
        members=cluster[0] if cluster else self.supported_bodies(k)
        indices=[self.index[q] for q in members];mass=np.array([self.mass[q] for q in members]);effective=mass.sum()
        R=self.R[indices];xyz=self.pose[indices,:3]
        coms=xyz+np.einsum('nij,nj->ni',R,self.com_local[indices]);com=mass@coms/effective
        offsets=coms-com
        tensors=R@self.body_inertia[indices]@R.transpose(0,2,1)
        inertia=np.einsum('n,nij->ij',mass/self.nominal_mass[indices],tensors)
        inertia+=np.eye(3)*np.sum(mass*np.sum(offsets**2,axis=1))-np.einsum('n,ni,nj->ij',mass,offsets,offsets)
        velocity=self.vel[i];error=goal-self.pos(k)
        if cluster:
            velocity=mass@self.vel[indices]/effective
            error=mass@(cluster[1]-xyz)/effective
        package=k.startswith('Pack')
        target=bound(error*(8. if package else 12.),.17 if package else .28)
        acc=bound((17. if package else 26.)*(target-velocity),1.15 if package else 3.5)
        force=effective*(acc+np.array([0.,0.,GRAVITY]))+[0,0,-press]
        force-=self.water_forces.get(k,0.)
        if k in self.seals and error[2]>.003:
            force[2]+=min(.64 if k.startswith('Cover') else .11,45*error[2])
        sites=st.GRASPS[k]@self.R[i].T+self.pos(k)
        grip=sites.mean(0)
        axis=sites[1]-sites[0];axis/=np.linalg.norm(axis)
        desired=self.attitude.get(k)
        rotation=self.R[i] if desired is None else self.R[i]@desired.T
        r=Rotation.from_matrix(rotation).as_rotvec()
        top_moment=np.zeros(3)
        if package:
            top_force,top_moment=self.support_cover(k,com)
            force-=top_force
        moment=inertia@(-540*r-39*self.omega[i])-np.cross(grip-com,force)-top_moment
        if k.startswith(('Pack','Box','Cover','Lid')):
            # Two pairs of opposing pads bear directly on the sidewalls or
            # moulded rim, including the pitch moment of an off-centre load.
            step=st.GRIP_ARMS[k][1]*self.R[i,:,1]
            pads=np.vstack((sites-step,sites+step));arms=pads-grip
            system=np.eye(3)*np.sum(arms**2)-arms.T@arms
            twist=np.linalg.solve(system,bound(moment,.28))
            loads=force/4+np.cross(twist,arms)
            for j in (0,2):
                pair=loads[j:j+2];inward=np.stack((axis,-axis))
                signed=np.einsum('ij,ij->i',pair,inward)
                tangent=pair-signed[:,None]*inward
                clamp=.03+max(0.,np.max(np.linalg.norm(tangent,axis=1)/.65-signed))
                for n,f in enumerate(pair+clamp*inward):
                    self.force(k,f,pads[j+n],'grip rim pad',9.)
            return
        normal_component=force@axis
        friction=.48 if k.startswith('Meat') else .65
        tangential=force-normal_component*axis
        clamp=.06+.5*abs(normal_component)+.5*np.linalg.norm(tangential)/friction
        self.force(k,.5*force+clamp*axis,sites[0],'grip',9.)
        self.force(k,.5*force-clamp*axis,sites[1],'grip',9.)
        self.torque(k,moment,'grip rotation',grip)
    def cohesive(self):
        for child,(base,offset) in list(self.seals.items()):
            is_label=child.startswith('Label')
            sites,stiffness,gain=rim_material(child)
            ia,ib=self.index[base],self.index[child]
            ra=(sites+offset)@self.R[ia].T;rb=sites@self.R[ib].T
            pa=self.pos(base)+ra;pb=self.pos(child)+rb
            gap=np.linalg.norm(pa-pb,axis=1).max()
            if gap>(.0028 if is_label else .0042):
                del self.seals[child]
                self.events.append(['peel',base,child,gap]);continue
            dv=self.vel[ia]+spinning(self.omega[ia],ra)-self.vel[ib]-spinning(self.omega[ib],rb)
            # Solve all four sites together. A force at one station moves
            # the other three through the translation and rotation of both bodies.
            frame=self.R[ia]
            arms_a=(pa-self.site(base,st.CENTRE[base]))@frame
            arms_b=(pb-self.site(child,st.CENTRE[child]))@frame
            rel=frame.T@self.R[ib]
            response=TRANSLATION*(1/self.mass[base]+1/self.mass[child])
            for arms,inv_inertia in [(arms_a,np.diag(1/st.INERTIA[base])),
                                     (arms_b,rel@np.diag(1/st.INERTIA[child])@rel.T)]:
                # J maps angular velocity to omega cross r, in the base frame.
                jac=rotation_jacobian(arms)
                response+=jac@inv_inertia@jac.T
            rhs=stiffness*((pa-pb)@frame).ravel()+gain*(dv@frame).ravel()
            local=np.linalg.solve(IDENTITY+H*gain[:,None]*response,rhs).reshape(4,3)
            normal_cap,shear_cap=(.019,.040) if is_label else (.085,.18)
            local[:,2]=np.clip(local[:,2],-normal_cap,normal_cap)
            shear=np.linalg.norm(local[:,:2],axis=1)
            local[:,:2]*=np.minimum(1.,shear_cap/np.maximum(shear,1e-15))[:,None]
            forces=local@frame.T
            cap=np.hypot(normal_cap,shear_cap)
            for a,b,f in zip(pa,pb,forces):
                self.force(base,-f,a,'rim adhesion',cap);self.force(child,f,b,'rim adhesion',cap)
    def dorsal_site(self,k):
        r=st.ENVELOPES[k]@self.R[self.index[k]].T
        return self.pos(k)+r[np.argmax(r[:,2])]
    def steady_on_mat(self,k,target,normal):
        point=self.dorsal_site(k)
        v=self.velocity(k)+np.cross(self.omega[self.index[k]],point-self.pos(k))
        friction=bound(37*(target[:2]-point[:2])-2.7*v[:2],.48*normal)
        self.force(k,np.array([friction[0],friction[1],-normal]),point,'dorsal support pad',.90)
    def pre(self,goals,press):
        self.force_start_ns=monotonic_ns()
        self.events=[];self.forces=[];self.water_forces={};self.wetted={};self.cohesive()
        for k,area in [('Knife',.00039),('Cloth',.010)]:
            pos=self.pos(k);rel=(pos[:2]-st.SINK)/[.061,.087]
            depth=max(0.,sc.TOP+.018-pos[2]+(.008 if k=='Cloth' else 0))
            if max(abs(rel))<1 and depth:
                volume=area*min(.016,depth);v=self.velocity(k)
                self.wetted[k]=min(1.,depth/.016)*2*area
                force=np.array([0,0,volume*998*GRAVITY])-1.6*area*998*v*np.linalg.norm(v)
                self.water_forces[k]=bound(force,2.8)
                self.force(k,force,pos,'water buoyancy and drag',2.8)
        tissue=[]
        for k,goal in goals.items():
            if not k.startswith('Meat'):continue
            if press.get(k,0.)>0:self.steady_on_mat(k,goal,press[k])
            else:tissue.append(k)
        if tissue:
            components=self.components(tissue)
            for component in components:
                if len(components)>1:
                    # Separate offcuts have no bridge across the removed sample.
                    # Support the live contour on both sides of every remaining
                    # section so that a light tapered end cannot rotate about a
                    # single midpoint clamp. Each pair bears its own measured mass.
                    for k in component:self.grip(k,goals[k])
                    continue
                # Two opposed jaws support the actual piece at intervals
                # of at most four 12 mm cells. Each pad pair bears its
                # local share of mass and inertia, including at the tips.
                pads=(len(component)+3)//4
                for pad in range(pads):
                    keys=component[pad*len(component)//pads:(pad+1)*len(component)//pads]
                    k=keys[len(keys)//2];targets=np.array([goals[q] for q in keys])
                    self.grip(k,goals[k],cluster=(keys,targets))
        for k,g in goals.items():
            if not k.startswith('Meat'):self.grip(k,g,press.get(k,0.))
        self.blade_contact()

    def components(self,keys):
        parts=[]
        for k in sorted(keys,key=lambda q:(q[4],int(q[5:]))):
            j=int(k[5:])
            if parts and j and parts[-1][-1]==k[:5]+str(j-1) and self.damage[k[4]][j-1]<1:parts[-1].append(k)
            else:parts.append([k])
        return parts

    def blade_flanks(self,L,j):
        # The real tapered steel displaces the two material faces behind its
        # cutting edge. Native bonds carry this load until fibre fracture.
        cfg=st.CONFIG[L];idx=self.index['Knife'];frame=self.R[idx];knife=self.pos('Knife')
        slope=(.002-.00013)/.0378
        for side,q in [(-1,j),(1,j+1)]:
            key='Meat'+L+str(q);b=self.index[key]
            sites=cfg['flank_sites'][j]@self.R[b].T+self.origin(L,q)
            blade=(sites-knife)@frame
            normal=(side*frame[:,0]-slope*frame[:,2])/np.sqrt(1+slope*slope)
            for site,(x,y,z) in enumerate(blade):
                if not (0.<z<.0378 and abs(y)<.049):continue
                half=.00013+slope*z;depth=half-side*x
                if depth<=0. or abs(x)>half+.0002:continue
                pt=knife+frame@np.array([side*half,y,z])
                rel=self.vel[b]+np.cross(self.omega[b],pt-self.pos(key))
                rel-=self.vel[idx]+np.cross(self.omega[idx],pt-knife)
                load=float(np.clip(120*depth-.060*(rel@normal),0.,.22))
                if self.damage[L][j]>=1 and q==0 and self.mass[key]<.01:
                    # The severed tip has very little inertia. Integrate its
                    # three flank springs implicitly in the shared normal
                    # translation so one step cannot kick it off the board.
                    inverse=1/self.mass[key]+1/self.mass['Knife']
                    load/=1+len(sites)*H*(.060+120*H)*inverse
                if load==0.:continue
                self.force(key,normal*load,pt,'cut surface wedge contact',.22)
                self.force('Knife',-normal*load,pt,'steel flank reaction',.22)
                self.flank_loads.append([key,j,site,float(depth),load])
    def blade_contact(self):
        # The thin deformable corridor between the convex portions carries
        # blade traction. Intact tissue outside it is held by native welds.
        self.tissue_contacts={};self.edge_span={};self.flank_loads=[]
        knife=self.pos('Knife')
        if abs(knife[0]-st.CUT[0])>.14 or abs(knife[1]-st.CUT[1])>.065:return
        for L in 'AB':
            cfg=st.CONFIG[L]
            support=sum(self.contact_force('Mat','Meat'+L+str(q)) for q in range(len(cfg['centers'])))
            if support<.22:continue
            for j,x in enumerate(cfg['planes']):
                R=self.R[self.index['Meat'+L+str(j)]];local=R.T@(knife-self.origin(L,j))
                if abs(local[0]-x)>.005 or abs(local[1])>.029:continue
                if self.depth[L][j]>0:self.blade_flanks(L,j)
                if self.damage[L][j]>=1 or abs(local[0]-x)>.0036:continue
                half=.049*(R.T@self.R[self.index['Knife'],:,1])
                yl,yh=cfg['span_y'][j]
                lo=max(yl,local[1]-abs(half[1]));hi=min(yh,local[1]+abs(half[1]))
                coverage=max(0.,hi-lo)/(yh-yl)
                if coverage<=0 or abs(half[1])<.001:continue
                ends=local[0]+(np.array([lo,hi])-local[1])*half[0]/half[1]
                if np.max(np.abs(ends-x))>.0045:continue
                depth=cfg['top'][j]-local[2]
                thickness=cfg['top'][j]-cfg['bottom'][j]
                slice_key='Meat'+L+str(j)
                normal=R[:,2]
                relative=self.velocity('Knife')-self.velocity(slice_key)-np.cross(self.omega[self.index[slice_key]],knife-self.pos(slice_key))
                speed=-float(relative@normal)
                predicted=depth+max(0.,speed)*H
                if predicted<=0 or depth>=thickness+.0005:continue
                penetration=min(max(depth/thickness,0.),1.)
                # Fascia has a higher piercing stress at the entrance. The
                # opened slit unloads on withdrawal; opposing loads conserve momentum.
                leading=predicted>=self.depth[L][j]-.00015 and speed>=-.001
                load=(.90+.85*np.exp(-penetration*15)+max(0.,speed)*1.8) if leading else (.05 if speed>=0 else -.05)
                if depth<0:load*=min(1.,predicted/max(predicted-depth,1.e-9))
                load=min(2.3,load)*coverage
                force=normal*load
                self.force('Knife',force,knife,'blade tissue traction',2.3)
                for q in (j,j+1):
                    self.force('Meat'+L+str(q),-.5*force,knife,'blade tissue reaction',1.15)
                self.tissue_contacts[L,j]=[float(load),float(depth),0.]
                self.edge_span[L,j]=float(coverage)

    def contact_force(self,k,l):return self.pairs.get(tuple(sorted((k,l))),0.)
    def physics(self):
        submitted=monotonic_ns()
        self.sim.simulate(H,self.step*H);self.sim.fetch_results();self.step+=1
        fetched=monotonic_ns()
        old=self.pose;oldR=self.R;self.pose=self.read();self.inside_cache.clear()
        if self.body_view is not None and (self.step<=5 or self.step%300==0):
            direct=self.read_individual();self.bulk_checks+=1
            if not self.same_transforms(self.pose,direct):raise RuntimeError('Native batched body observations diverged')
        self.R=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        self.vel=(self.pose[:,:3]-old[:,:3])/H
        old_vz=self.com_z_speed
        self.com_z_speed=self.vel[:,2]+np.einsum('ij,ij->i',self.R[:,2]-oldR[:,2],self.com_local)/H
        self.omega=Rotation.from_matrix(self.R@oldR.transpose(0,2,1)).as_rotvec()/H
        work=0.
        if self.forces:
            ix=np.fromiter((self.index[r[0]] for r in self.forces),int,count=len(self.forces))
            points=np.array([r[2] for r in self.forces]);forces=np.array([r[3] for r in self.forces])
            local=np.einsum('nji,nj->ni',oldR[ix],points-old[ix,:3])
            delta=self.pose[ix,:3]+np.einsum('nij,nj->ni',self.R[ix],local)-points
            site_work=np.einsum('ij,ij->i',forces,delta).tolist()
            for record,reaction,energy in zip(self.forces,(-forces).tolist(),site_work):
                record.extend([reaction,energy])
                if record[1].startswith('grip') or record[1] in ('dorsal support pad','upper rim pad'):work+=energy
        self.work+=work
        self.contacts=self.meter.read();pairs=defaultdict(float);spots={}
        cells={'PanA':defaultdict(float),'PanB':defaultdict(float)}
        boundary={'BoxA':0.,'BoxB':0.}
        self.rim_faces=defaultdict(set)
        for e in self.contacts:
            a,b,pair,edge=collider_pair(e[2],e[3])
            if a==b:continue
            pairs[pair]+=hypot(*e[6])/H
            spots[pair]=e[4]
            if edge and e[6][2]!=0.:self.rim_faces[edge[0]].add(edge[1])
            vertical=e[6][2]/H
            if a in cells:cells[a][b]-=vertical
            if b in cells:cells[b][a]+=vertical
            if a in boundary and b!='Pan'+a[-1]:boundary[a]+=vertical
            if b in boundary and a!='Pan'+b[-1]:boundary[b]-=vertical
        self.pairs=pairs
        # An actual pan responds to every object on its upper support. Keep
        # the separate box-only reference so bare-pan material cannot count
        # as a valid, tared sample inside the intended box.
        self.weight=np.array([sum(cells['Pan'+L].values())*1000/GRAVITY for L in 'AB'])
        # Independent box momentum balance. Sum every measured boundary
        # impulse except the cell being tested, including external grips.
        for i,L in enumerate('AB'):
            k='Box'+L;idx=self.index[k]
            measured=st.LOADS[k]*(self.com_z_speed[idx]-old_vz[idx])/H
            reference=measured+st.LOADS[k]*GRAVITY
            reference-=sum(f[3][2] for f in self.forces if f[0]==k)
            reference-=boundary[k]
            self.scale_reference[i]=1000*reference/GRAVITY
        self.transfer(spots)
        self.thermal()
        self.latches()
        impulses=[]
        for pair,load in pairs.items():
            increase=load-self.audio_previous.get(pair,0.)
            if increase>.014:impulses.append([pair,spots[pair],increase*H])
        self.audio_previous=dict(pairs)
        cuts=[[L,j,*observed] for (L,j),observed in self.tissue_contacts.items()]
        return dict(step=self.step,force_start_ns=self.force_start_ns,solve_submit_ns=submitted,fetch_ns=fetched,pan_actor_loads_N=cells,scale_reference_g=self.scale_reference.tolist(),p=self.pose.tolist(),v=self.vel.tolist(),f=self.forces,contact=self.contacts,blade_contact=cuts,blade_flank_contact=self.flank_loads,
                    blade_span_fraction=[[L,j,v] for (L,j),v in self.edge_span.items()],
                    events=self.events,work_J=work,loads_N=dict(('/'.join(k),v) for k,v in pairs.items()),audio=impulses)
    def origin(self,L,j=0):
        a='Meat'+L+str(j);return self.pos(a)-self.R[self.index[a]]@st.CONFIG[L]['centers'][j]
    def set_mass(self,k,kg):
        if abs(kg-self.mass[k])<1.e-11:return
        from pxr import Gf
        if kg<=0:raise RuntimeError('Exhausted native body mass '+k)
        mass,inertia=self.mass_attrs[k]
        if not mass.Set(float(kg)) or not inertia.Set(Gf.Vec3f(*(st.INERTIA[k]*(kg/st.LOADS[k])))):
            raise RuntimeError('Cannot transfer mass in the attached stage for '+k)
        self.mass[k]=kg;self.events.append(['native_mass_kg',k,float(kg)])
    def express_juice(self,i,a,b,loss,advance,y,x):
        self.shed[i]+=loss
        expressed=np.zeros(2)
        for part in (a,b):
            stock=self.origin_g[part]
            juice_g=.5*loss*stock/stock.sum()
            stock-=juice_g;expressed+=juice_g
        self.knife+=.28*expressed
        for origin,deposit in enumerate(.72*expressed):
            if deposit:
                prior=self.soil[origin,y,x];juice_C=.5*(self.T[a]+self.T[b])
                self.film_C[origin,y,x]=(prior*self.film_C[origin,y,x]+deposit*juice_C)/(prior+deposit)
                self.soil[origin,y,x]+=deposit
        foreign=self.knife[1-i]*min(.35,advance*5)
        self.knife[1-i]-=foreign;self.cross+=foreign
        for part in (a,b):
            self.origin_g[part][1-i]+=.5*foreign
            self.set_mass(part,.001*self.origin_g[part].sum())
        self.events.append(['edge_transfer_g',a,b,y,x,expressed.tolist(),foreign])
    def transfer(self,spots):
        knife=self.pos('Knife');v=self.velocity('Knife')
        basin=np.array(st.SINK)
        if np.linalg.norm((knife[:2]-basin)/[.060,.090])<1 and knife[2]<sc.TOP+.018:
            washed=self.knife*(1-np.exp(-6*H));self.knife-=washed;self.drain+=washed
        if np.linalg.norm((self.pos('Cloth')[:2]-basin)/[.060,.090])<1 and self.pos('Cloth')[2]<sc.TOP+.024:
            self.wet+=H*(1-self.wet)*4
            washed=self.cloth*(1-np.exp(-5*H));self.cloth-=washed;self.drain+=washed
        for i,L in enumerate('AB'):
            cfg=st.CONFIG[L];o=self.origin(L)
            for j,plane in enumerate(cfg['planes']):
                contact=self.tissue_contacts.get((L,j))
                if contact is None:continue
                a='Meat'+L+str(j);b='Meat'+L+str(j+1)
                load,start_depth,_=contact
                thickness=cfg['top'][j]-cfg['bottom'][j]
                local=self.R[self.index[a]].T@(knife-self.origin(L,j))
                if abs(local[0]-plane)>.0039 or abs(local[1])>.031:continue
                depth=float(np.clip(cfg['top'][j]-local[2],0.,thickness))
                # Integrate the traction actually applied across the material
                # displacement measured after native fetch. Revisiting an
                # open slit does not buy another increment of fracture work.
                advance=max(0.,depth-max(start_depth,self.depth[L][j],0.))
                contact[1:]=[depth,advance]
                self.depth[L][j]=max(depth,self.depth[L][j])
                self.cwork[L+str(j)]+=max(0.,load)*advance
                self.damage[L][j]=min(.999,self.cwork[L+str(j)]/(.72*thickness))
                if self.edge_span[L,j]>=.985 and depth>.89*thickness and self.cwork[L+str(j)]>.70*thickness:
                    joint=self.stage.GetPrimAtPath('/World/Bonds/'+L+str(j))
                    if not joint.GetAttribute('physics:jointEnabled').Set(False):raise RuntimeError('Native joint fracture failed')
                    self.damage[L][j]=1.;self.events.append(['cut',L,j,load,depth,self.cwork[L+str(j)]])
                if advance:
                    loss=max(0.,min(.14-self.shed[i],advance*2.))
                    self.express_juice(i,a,b,loss,advance,*self.cell(knife))
        if self.soil.any():
            for pair,point in spots.items():
                if 'Mat' not in pair:continue
                item=pair[0] if pair[1]=='Mat' else pair[1]
                if item not in self.core and item!='Knife':continue
                y,x=self.cell(point);stock=self.soil[:,y,x]
                if not stock.any():continue
                # Local rewetting only at a measured contact. Material can
                # return to its source or move from the board to the other lot.
                speed=np.linalg.norm(self.velocity(item)[:2])
                fraction=-np.expm1(-H*(.32+4.8*speed)*min(1.,self.pairs[pair]/.22))
                pickup=stock*fraction
                if pickup.sum()<1e-7:continue
                self.soil[:,y,x]-=pickup
                if item=='Knife':self.knife+=pickup
                else:
                    self.cross+=pickup['BA'.index(item[4])]
                    self.origin_g[item]+=pickup
                    self.set_mass(item,.001*self.origin_g[item].sum())
                self.events.append(['film_pickup_g',item,y,x,pickup.tolist()])
        pair=tuple(sorted(('Mat','Cloth')))
        if pair in spots and self.wet>0:
            # The supplied fibre collider is 75 x 172 x 16 mm. A pitched
            # cloth can only wet the cells where its underside reaches the mat.
            i=self.index['Cloth'];arms=self.board_points-self.pos('Cloth')
            local=arms@self.R[i]
            mask=(abs(local[:,:,0])<=.0375)&(abs(local[:,:,1])<=.086)&(abs(local[:,:,2]+.008)<.00065)
            slip=self.velocity('Cloth')+np.cross(self.omega[i],arms)
            speed=np.linalg.norm(slip[:,:,:2],axis=2)
            rate=self.wet*np.minimum(16.,speed*230)*min(1.,self.pairs[pair]/.15)
            removed=self.soil*mask*(-np.expm1(-rate*H))
            lifted=removed.sum(axis=(1,2))
            if np.any(lifted):
                self.soil-=removed;self.cloth+=lifted
                self.events.append(['wet_wipe_g',lifted.tolist(),int(mask.sum()),float(self.pairs[pair])])
            self.wet*=np.exp(-H*.013)
        self.set_mass('Knife',st.LOADS['Knife']+.001*self.knife.sum())
        self.set_mass('Cloth',st.LOADS['Cloth']+.001*self.cloth.sum())
    def cell(self,p):
        return int(np.clip(round((p[1]-st.CUT[1]+.0685)/.137*14),0,14)),int(np.clip(round((p[0]-st.CUT[0]+.159)/.318*32),0,32))
    def thermal(self):
        diff=defaultdict(float)
        water='WashBasin/Water'
        for k,area in self.wetted.items():
            heat=H*128*area*(self.T[water]-self.T[k])
            diff[k]+=heat;diff[water]-=heat
        basin_heat=H*1.55*(self.T['WashBasin']-self.T[water])
        diff[water]+=basin_heat;diff['WashBasin']-=basin_heat
        self.T[water]+=diff[water]/self.wash_capacity
        for (a,b),load in self.pairs.items():
            if a not in self.T or b not in self.T:continue
            energy=H*(self.T[b]-self.T[a])*.45*min(1.,load)
            diff[a]+=energy;diff[b]-=energy
        for k,(support,coupling) in self.support_heat.items():
            heat=H*coupling*(self.T[support]-self.T[k])
            diff[k]+=heat;diff[support]-=heat
        for k,capacity in self.fixture_capacity.items():
            self.T[k]+=diff[k]/capacity
        for k in self.keys:
            p=self.pos(k);air=3.8 if abs(p[0])<.35 and p[1]>.39 and p[2]>.78 else sc.ROOM
            food=k in self.core;cap=self.mass[k]*(3300 if food else 1400)
            d=diff[k]+(air-self.T[k])*.085*H
            if food:
                e=(self.core[k]-self.T[k])*.8*H
                self.core[k]-=e/(cap*.65);d+=e;cap*=.27
            self.T[k]+=d/cap
        for reg,(k,j) in self.cut_surfaces.items():
            L=k[4];exposed=j<0 or j>=len(self.damage[L]) or self.damage[L][j]>=1
            conduction=(self.core[k]-self.T[reg])*.62
            heat=conduction
            if exposed:
                air=3.8 if self.pos(k)[1]>.39 else sc.ROOM
                heat+=(air-self.T[reg])*.045
            e=heat*H
            self.T[reg]+=e/(self.mass[k]*3300*.04)
            self.core[k]-=conduction*H/(self.mass[k]*3300*.65)
        for i,L in enumerate('AB'):
            occupied=self.soil[i]>0
            if not occupied.any():continue
            mass=self.soil[i,occupied]
            # A shallow sessile film exchanges heat at its mat footprint.
            # A 0.058 height-to-radius ratio also sets the rendered droplets.
            area=np.pi*np.cbrt(3e-6*mass/(np.pi*.058))**2
            initial=self.film_C[i,occupied]
            updated=self.T['Mat']+(initial-self.T['Mat'])*np.exp(-95*area*H/(.001*mass*3900))
            self.film_C[i,occupied]=updated
            self.T['Mat']-=float((.001*mass*3900)@(updated-initial))/self.fixture_capacity['Mat']
            self.T['Mat/Juice'+L]=float(mass@updated/mass.sum())
    def latches(self):
        for i,L in enumerate('AB'):
            for child,base,z,xy in [('Cover'+L,'Pack'+L,st.PACK_H,(0,0)),('Lid'+L,'Box'+L,sc.BOX_HEIGHT[i],(0,0))]:
                if child in self.seals:continue
                off=np.array([*xy,z])
                faces=self.rim_faces[child]
                opposed={'Left','Right'}<=faces or {'Front','Back'}<=faces
                w,d=(.172,.112) if base.startswith('Pack') else (.112+i*.011,.084+i*.006)
                if opposed and self.contact_force(child,base)>.14 and self.seam(child,base,w,d,z)<1.4:
                    self.seals[child]=(base,off);self.events.append(['seal',base,child])
            child='Label'+L
            if child not in self.seals:
                for B in 'AB':
                    base='Lid'+B;off=np.array([0.,0.,.003])
                    if self.contact_force(child,base)>.012 and np.linalg.norm(self.site(base,off)-self.pos(child))<.002:
                        self.seals[child]=(base,off);self.events.append(['label',base,child])
    def seam(self,k,base,w,d,h):
        return max(np.linalg.norm(self.site(k,[x,y,0])-self.site(base,[x,y,h])) for x in [-w/2,w/2] for y in [-d/2,d/2])*1000
    def fill_contents(self,base):
        # A single pose read invalidates self.inside_cache. Reuse its results
        # only within that pose, including support queries from grip().
        w,h,z=(.086,.056,st.PACK_H) if base.startswith('Pack') else (
            .056+.0055*(base[-1]=='B'),.042+.003*(base[-1]=='B'),sc.BOX_HEIGHT[int(base[-1]=='B')])
        if not all((key,base) in self.inside_cache for key in self.core):
            self.hulls.measure(self,base,w,h,z)
    def contents(self):
        for base in ('PackA','PackB','BoxA','BoxB'):self.fill_contents(base)
        return {base:[k for k in self.core if self.inside(k,base)] for base in ('PackA','PackB','BoxA','BoxB')}
    def values(self,contents=None):
        if contents is None:contents=self.contents()
        total_by_origin=np.sum(list(self.origin_g.values()),axis=0)+self.soil.sum(axis=(1,2))+self.knife+self.cloth+self.drain
        vals=dict(scale_error_g=float(np.max(np.abs(self.scale_error))),soil_g=self.soil.sum(),cross_lot_g=self.cross,balance_error_g=abs(1000*sum(self.mass[k] for k in self.core)+self.soil.sum()+self.knife.sum()+self.cloth.sum()+self.drain.sum()-self.initial_meat_g),
            lot_balance_error_g=float(np.max(np.abs(total_by_origin-self.initial_origin_g))),
            wipe_N=self.contact_force('Cloth','Mat'),mat_load_N=sum(self.contact_force('Mat',k) for k in self.core))
        for i,L in enumerate('AB'):
            l=L.lower();pack='Pack'+L;box='Box'+L
            vals['tare_'+l+'_g']=self.tare.get(L)
            lid='Lid'+L
            closures=0.
            lid_supported=self.contact_force(lid,box)>.006 or self.seals.get(lid,(None,))[0]==box
            if lid_supported:
                closures=st.LOADS[lid]+sum(st.LOADS[k] for k in ('LabelA','LabelB') if
                    self.contact_force(k,lid)>.006 or self.seals.get(k,(None,))[0]==lid)
            vals['net_'+l+'_g']=(self.control_weights[i]-self.tare[L]-1000*closures) if L in self.tare else None
            vals['unsealed_net_'+l+'_g']=self.mass_read.get(L)
            vals['sample_seam_'+l+'_mm']=self.seam('Lid'+L,box,.112+i*.011,.084+i*.006,sc.BOX_HEIGHT[i])
            vals['pack_seam_'+l+'_mm']=self.seam('Cover'+L,pack,.172,.112,st.PACK_H)
            vals['label_error_'+l+'_mm']=np.linalg.norm(self.pos('Label'+L)-self.site('Lid'+L,[0,0,.003]))*1000
            vals['shelf_offset_'+l+'_mm']=np.linalg.norm(self.pos(pack)-self.initial[pack])*1000
            vals['remainder_'+l+'_g']=1000*sum(self.mass[k] for k in contents[pack] if k[4]==L)
            vals['pack_'+l+'_g']=vals['remainder_'+l+'_g']
        vals['pack_count']=sum(vals['pack_'+L+'_g']>0 for L in 'ab')
        vals['cross_lot_g']+=1000*sum(self.mass[k] for L in 'AB' for k in contents['Box'+L] if k[4]!=L)
        return vals
