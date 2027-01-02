"""Live hydrostatic, rigid-body and calorimetric coupling. SI except mL and Celsius."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, UsdPhysics
from .scene import *
from .contacts import Contacts
from .liquid import publish_vessel

DYNAMIC=['ladle','pot','pad',*NAMES[8:],'a','b','c']
FOOD=slice(3,27)
RECEIVERS=[1,0,27,28,29]
RHO=1030.
AREA=np.pi*.182**2
# Quadrature of the actual rounded rectangular cavity in metres.
x,y=np.meshgrid(np.linspace(-CUP_R,CUP_R,21),np.linspace(-CUP_Y,CUP_Y,43))
inside=(x/CUP_R)**2+(np.maximum(abs(y)-(CUP_Y-CUP_R),0)/CUP_R)**2<=1
FLOOR=np.column_stack((x[inside],y[inside],np.full(inside.sum(),.0015*.78)))
CELL=4*CUP_R*CUP_Y/21/43*1e6
RIM=FLOOR.copy();RIM[:,2]=CUP_Z
# Supplied ceramic interior is a revolved sequence of conical frusta.
BOWL_H=np.linspace(.012,.068,113)
BOWL_R=np.interp(BOWL_H,[.012,.014,.019,.027,.068],[.066,.070,.074,.075,.076])
BOWL_V=np.r_[0.,np.cumsum(np.pi/3*np.diff(BOWL_H)*(BOWL_R[:-1]**2+BOWL_R[:-1]*BOWL_R[1:]+BOWL_R[1:]**2))*1e6]
pot_xy=np.linspace(-.182,.182,37)
pot_x,pot_y=np.meshgrid(pot_xy,pot_xy)
pot_disk=pot_x**2+pot_y**2<=.182**2
POT_FLOOR=np.column_stack((pot_x[pot_disk],pot_y[pot_disk],np.full(pot_disk.sum(),.010)))
POT_EDGE=np.column_stack((.182*np.cos(np.arange(96)*np.pi/48),.182*np.sin(np.arange(96)*np.pi/48),np.full(96,.105)))
CAP=float(np.sum((RIM[:,2]-FLOOR[:,2])*CELL))
# For a Y-axis decant, the lowest lip is on the positive-X edge. Each
# quadrature column contributes only the stock lying below that free plane.
TRIM_ANGLE=np.linspace(0.,math.pi/2,513)
lever=FLOOR[:,0].max()-FLOOR[:,0]
TRIM_VOLUME=(np.maximum(0.,CUP_Z-FLOOR[0,2]-np.tan(TRIM_ANGLE[:,None])*lever)*CELL).sum(1)
TRIM_VOLUME[-1]=0.
def trim_angle(volume):
    return float(np.interp(volume,TRIM_VOLUME[::-1],TRIM_ANGLE[::-1]))

def bound(v,limit):
    return v*min(1.,limit/max(float(np.linalg.norm(v)),1e-12))
def supports(contacts):
    # One ordered scan without slicing each contact record three times.
    # Keep sum() and all input values unmodified for the two force sums.
    cloth,base,ladle,rest=PATHS['pad'],PATHS['basin']+'/base',PATHS['ladle'],PATHS['rest']
    pads=[];insert=[];hits=[]
    for c in contacts:
        a,b=c[0],c[1]
        if a==cloth or b==cloth:
            if '/Servery/' in c[2] or '/Servery/' in c[3]:pads.append(abs(c[6][2]))
            if base==c[2] or base==c[3]:insert.append(abs(c[6][2]))
        if ((a==ladle and b==rest) or (b==ladle and a==rest)) and abs(c[5][2])>.55:hits.append(c)
    return sum(pads)/H,sum(insert)/H,hits

def setup(s):
    from pxr import PhysxSchema
    for n in DYNAMIC:
        p=s.GetPrimAtPath(PATHS[n]);PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
        b=PhysxSchema.PhysxRigidBodyAPI.Apply(p);b.CreateSleepThresholdAttr(0);b.CreateEnableCCDAttr(True);b.CreateEnableSpeculativeCCDAttr(True);b.CreateSolverPositionIterationCountAttr(12);b.CreateSolverVelocityIterationCountAttr(4)
    for p in s.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI) and str(p.GetPath()).startswith('/Service/'):
            a=PhysxSchema.PhysxCollisionAPI.Apply(p);offset=.0014 if any(str(p.GetPath()).startswith(PATHS[n]+'/') for n in ('a','b','c',*NAMES[8:])) else .00036
            a.CreateContactOffsetAttr(offset);a.CreateRestOffsetAttr(0.)
        if p.IsA(UsdPhysics.Scene):
            a=PhysxSchema.PhysxSceneAPI.Apply(p);a.CreateEnableGPUDynamicsAttr(False);a.CreateEnableCCDAttr(True);a.CreateBroadphaseTypeAttr('MBP');a.CreateTimeStepsPerSecondAttr(20*SUB)
class Plant:
    def __init__(self,stage,sid,sim,eng,meter,props):
        import carb
        from pxr import PhysicsSchemaTools
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.f3=carb.Float3;self.valve_key=PhysicsSchemaTools.sdfPathToInt('/World/Mix');self.valve_target=None;self.valve_angle,self.valve_pose=self.valve_read();self.valve_speed=0.;self.valve_load=None;self.keys=[PhysicsSchemaTools.sdfPathToInt(PATHS[n]) for n in DYNAMIC]
        from .steam import Vapour
        self.steam=Vapour(stage)
        self.initialize_materials(stage,props)

    def initialize_materials(self,stage,props):
        from .hull import ladle_material
        self.tool_cells,self.tool_cell_ml,self.tool_cell_width=ladle_material(stage)
        self.mass,self.vol,self.heights,self.quadrature,self.areas=props
        self.cut_film=np.zeros(24);self.cut_bead=np.zeros(24);self.coat_C=np.full(24,73.)
        self.cut_roughness=np.r_[np.full(12,.245),np.full(12,.32)]
        self.published_roughness=self.cut_roughness.copy()
        self.roughness_attrs=[UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(PATHS[n]+'/Cut')).GetPrimvar('cutRoughness') for n in NAMES[8:]]
        self.cut_vertices=np.stack([np.array(UsdGeom.Mesh(stage.GetPrimAtPath(PATHS[n]+'/Cut')).GetPointsAttr().Get())
                                    for n in NAMES[8:]])
        self.food_radius=np.linalg.norm(self.quadrature,axis=2).max(1)+.0025
        self.pose=self.read();self.vel=np.zeros((len(DYNAMIC),3));self.omega=np.zeros_like(self.vel)
        self.rot=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        self.ml=np.array([8000.,0.,0.,0.,0.]);self.T=np.array([74.,ROOM,ROOM,ROOM,ROOM])
        self.wall=np.array([72.,ROOM,ROOM,ROOM,ROOM]);self.foodT=np.full(24,73.);self.coreT=np.full(24,72.);self.handleT=ROOM
        self.stir=0.;self.wash=0.;self.soil=0.;self.drain=0.;self.absorbed=0.;self.padT=ROOM;self.pad_support=0.;self.pad_basin_support=0.;self.expressed=0.;self.parcels=[];self.floor_drops=[]
        floor_mesh=stage.GetPrimAtPath('/World/Architecture/Slab')
        self.floor_height=UsdGeom.BBoxCache(0.,['default','guide','proxy','render']).ComputeWorldBound(floor_mesh).ComputeAlignedRange().GetMax()[2]
        from .liquid import FlowGeometry
        self.geometry=FlowGeometry(stage);self.counter=self.geometry.counter;self.bath=self.geometry.bath;self.jet=[];self.jet_hits=[];self.film=0.;self.bead=0.;self.filmT=ROOM;self.supply=0.;self.evaporated=0.;self.moisture=0.
        self.drain_stock_ml=0.;self.drain_J=0.
        self.rinsed_stock_ml=0.;self.exterior_transfers=[]
        self.tick=0;self.levels=np.zeros(5);self.immersed=np.zeros(24);self.zone=np.full(24,-1)
        self.circulation=0.;self.force_work=0.;self.last_contacts=[];self.released=False;self.hand=0.;self.wet=0.;self.rest_gap=None;self.rest_impulse=0.
        self.meshes=[UsdGeom.Mesh(stage.GetPrimAtPath(PATHS[n]+'/Broth')) for n in ['pot','ladle','a','b','c']]
        from .surface import Waves
        self.waves=Waves()
        self.bowl_waves=[Waves(.076,23) for _ in range(3)]
        self.land_forces=[]
        theta=np.arange(128)*2*np.pi/128;radii=np.linspace(.0002,.182,32)
        self.surface_xy=(radii[:,None,None]*np.stack((np.cos(theta),np.sin(theta)),-1)[None,:,:]).reshape(-1,2)
        self.surface_weights=self.waves.weights(self.surface_xy)
        self.surface_edge=.0015*np.exp(-(self.waves.r-np.linalg.norm(self.surface_xy,axis=1))/.0026)
        self.support_names={PATHS[n]:n for n in ('pot','a','b','c')}
        self.food_ids={PATHS[n]:j for j,n in enumerate(NAMES[8:])}
        self.wall_ids={PATHS[n]:i for i,n in enumerate(('pot','ladle','a','b','c'))}
        self.wall_capacity=np.array([1150.,128.,320.,320.,320.])
        theta=np.linspace(0,2*np.pi,72,endpoint=False)
        self.circle=np.stack((np.cos(theta),np.sin(theta)),axis=1)
        self.fractions=np.array([.003,.25,.58,.88,.98,1.0])
        self.edge_rise=.001*(np.maximum(self.fractions-.9,0.)/.1)**2
        self.scaled_rings=self.fractions[:,None,None]*self.circle[None,:,:]
        self.bowl_rings=BOWL_RADII[:,None,None]*self.circle[None,:,:]
        dx,dy=abs(self.circle).T
        straight=CUP_Y-CUP_R
        wall=CUP_R/np.maximum(dx,1e-9)
        cap=straight*dy+np.sqrt(np.maximum(0,CUP_R**2-(straight*dx)**2))
        self.cup_ring=self.scaled_rings*(.985*np.where(wall*dy<=straight,wall,cap))[None,:,None]
        self.measure()
        start_xy=self.pose[FOOD,:2]-self.pose[1,:2]
        self.waves.step(start_xy,self.vol*self.immersed,self.levels[0]-self.pose[1,2]-.010,0.)
    def read(self):
        a=[]
        for n in DYNAMIC:
            d=self.eng.get_rigidbody_transformation(PATHS[n])
            if not d.get('ret_val'):raise RuntimeError('Missing live body '+n)
            a.append([*d['position'],*d['rotation']])
        return np.array(a)
    def valve_read(self):
        d=self.eng.get_rigidbody_transformation('/World/Mix')
        if not d.get('ret_val'):raise RuntimeError('Missing faucet lever')
        q=d['rotation']
        return 2*math.atan2(q[0],q[3]),np.array([*d['position'],*q])
    def valve_drive(self):
        self.valve_load=None
        if self.valve_target is None:return
        r=Rotation.from_quat(self.valve_pose[3:]).as_matrix()
        arm=r@np.array([-.018,.006,.080])
        moment=np.clip(.16*(self.valve_target-self.valve_angle)-.011*self.valve_speed,-.074,.074)
        tangent=np.cross([1,0,0],arm);force=moment*tangent/max(1e-8,tangent@tangent)
        point=self.valve_pose[:3]+arm
        self.sim.apply_force_at_pos(self.sid,self.valve_key,self.f3(*force),self.f3(*point),'Force')
        self.valve_load=[point.tolist(),force.tolist(),float(moment)]
    def measure(self):
        p=self.pose[:,0:3];food=p[FOOD];self.rot=Rotation.from_quat(self.pose[:,3:]).as_matrix()
        cup=(food-p[0])@self.rot[0];self.zone[:]=-1
        pot=(food-p[1])@self.rot[1]
        self.zone[(np.linalg.norm(pot[:,:2],axis=1)<.183)&(pot[:,2]>0)&(pot[:,2]<.107)]=0
        self.bowls=p[27:30]
        for j,b in enumerate(self.bowls):
            d=(food-b)@self.rot[27+j]
            radius=np.interp(d[:,2],BOWL_H,BOWL_R)
            self.zone[(np.linalg.norm(d[:,:2],axis=1)<radius)&(d[:,2]>.012)&(d[:,2]<.079)]=2+j
        cup_distance=cup[:,0]**2+np.maximum(0.,abs(cup[:,1])-(CUP_Y-CUP_R))**2
        self.zone[(cup_distance<(CUP_R+.0008)**2)&(cup[:,2]>0)&(cup[:,2]<CUP_Z+.006)]=1
        self.floor=FLOOR@self.rot[0].T+p[0]
        self.rim=RIM@self.rot[0].T+p[0]
        self.low=int(np.argmin(self.rim[:,2]));self.lip=self.rim[self.low]
        self.cos=max(.001,self.rot[0,2,2])
        self.retain=float(np.clip((self.lip[2]-self.floor[:,2])/self.cos,0,CUP_Z-FLOOR[0,2]).sum()*CELL) if self.rot[0,2,2]>.001 else 0.
        tilted=self.rot[1,2,2]<.9998
        self.pot_lip=None;self.pot_excess=0.
        is_pot=self.zone==0
        crest=np.zeros(len(self.vol))
        if is_pot.any():crest[is_pot]=self.waves.sample(food[is_pot,:2]-p[1,:2])
        if not tilted:
            from .hydro import horizontal
            if horizontal(self,crest,CELL,CUP_Z-FLOOR[0,2],AREA,BOWL_H,BOWL_V):return
        if tilted:
            floor_pot=POT_FLOOR@self.rot[1,2]+p[1,2]
            edge=POT_EDGE@self.rot[1].T+p[1]
            self.pot_lip=edge[np.argmin(edge[:,2])]
            pot_cell=AREA*1e6/len(floor_pot)
            pot_cos=max(.001,self.rot[1,2,2])
            retained=pot_cell*np.clip((self.pot_lip[2]-floor_pot)/pot_cos,0,.095).sum()
            pot_fill=self.hydro_columns(floor_pot,pot_cell,pot_cos)
        cup_fill=self.hydro_columns(self.floor[:,2],CELL,self.cos)
        local_z=np.einsum('nij,nj->ni',self.quadrature,self.rot[FOOD,2])
        sample_z=food[:,2,None]+local_z
        immersed=(self.zone>=0)&(self.ml[np.maximum(self.zone,0)]>.0001)
        bins=self.zone+1
        near=np.linalg.norm(p[0,:2]-p[1,:2])<.235
        column_height=CUP_Z-FLOOR[0,2]
        if near:
            solid_points=self.tool_cells@self.rot[0].T+p[0]
            solid_pot=(solid_points-p[1])@self.rot[1]
            in_bath=(np.einsum('ij,ij->i',solid_pot[:,:2],solid_pot[:,:2])<.182**2)&(solid_pot[:,2]>.010)
            bottom_z=np.minimum(self.floor[:,2],self.rim[:,2])
            upper_z=np.maximum(self.floor[:,2],self.rim[:,2])
            span=np.maximum(upper_z-bottom_z,1e-6)
            midpoint=(self.floor+self.rim)*.5
            pot_local=(midpoint-p[1])@self.rot[1]
            covered=(pot_local[:,0]**2+pot_local[:,1]**2<.182**2)&(pot_local[:,2]>0.)
        self.cup_displaced_ml=0.;self.cup_wet_fraction=0.
        self.cup_buoyancy_point=p[0].copy()
        # Every waterline is solved from liquid plus the actually submerged
        # part of each rotated piece. Dry solids contribute no displacement.
        for iteration in range(3):
            self.load_vol=np.bincount(bins,weights=self.vol*1e6*self.immersed,minlength=6)[1:]
            subvolume=self.ml+self.load_vol
            subvolume[0]+=self.cup_displaced_ml
            self.levels[0]=pot_fill(subvolume[0]) if tilted else p[1,2]+.010+subvolume[0]*1e-6/AREA
            if near:
                fraction=covered*np.clip((self.levels[0]-bottom_z)/span,0,1)
                solid=self.tool_cell_ml*in_bath*np.clip(.5+(self.levels[0]-solid_points[:,2])/self.tool_cell_width,0.,1.)
                cavity=fraction*column_height*CELL
                self.cup_displaced_ml=float(solid.sum()+cavity.sum())
                self.cup_wet_fraction=float(fraction.mean())
                if iteration==2 and self.cup_displaced_ml>1e-7:
                    centroid=midpoint.copy()
                    centroid[:,2]=bottom_z+fraction*span*.5
                    self.cup_buoyancy_point=(cavity@centroid+solid@solid_points)/self.cup_displaced_ml
            self.levels[1]=min(self.lip[2],cup_fill(subvolume[1]))
            self.levels[2:]=self.bowls[:,2]+np.interp(subvolume[2:],BOWL_V,BOWL_H)
            wet=np.clip(.5+((self.levels[self.zone]+crest)[:,None]-sample_z)/.0028,0,1)
            wet[~immersed]=0.
            self.immersed=wet.mean(1)
        if tilted:self.pot_excess=max(0.,subvolume[0]-retained)
        local_centre=np.einsum('ni,nij->nj',wet,self.quadrature)/np.maximum(wet.sum(1,keepdims=True),1e-10)
        self.buoyancy_centre=food+np.einsum('nij,nj->ni',self.rot[FOOD],local_centre)
    @staticmethod
    def hydro_columns(bottom,area,cosine):
        floor=np.sort(bottom)
        cumulative=np.cumsum(floor)
        n=np.arange(1,len(floor)+1)
        knot=(floor*n-cumulative)*(area/cosine)
        def level(ml):
            i=min(len(floor)-1,max(0,int(np.searchsorted(knot,ml,side='right'))-1))
            return (ml*cosine/area+cumulative[i])/n[i]
        return level
    def load(self,i,f,point,kind):
        if f[0]*f[0]+f[1]*f[1]+f[2]*f[2]<1e-18:return
        # The audit stream already needs these two binary64 lists. Reuse
        # them for carb.Float3, as the subcycle reapplication below does.
        xyz=point.tolist();force=f.tolist()
        self.sim.apply_force_at_pos(self.sid,self.keys[i],self.f3(*force),self.f3(*xyz),'Force')
        self.loads.append([int(i),kind,xyz,force])
    def couple(self,i,torque,where):
        # Decompose the wrench into two force couples near the physical grip.
        r=self.rot[i];t=r.T@torque
        for arm,f in [([0,.015,0],np.array([t[2]*-1,0,t[0]])/.030),([.009,0,0],np.array([0,0,-t[1]])/.018)]:
            off=r@arm;w=r@f
            self.load(i,w,where+off,'grip couple');self.load(i,-w,where-off,'grip couple')
    def pre(self,cmd):
        self.valve_drive()
        self.loads=[];p=self.pose[:,:3];r=self.rot[0];self.flow=0.;self.outflow=0.;self.impact=0.;self.impacts=[];self.hand=0.
        self.rinse_impacts=[];self.exterior_transfers=[]
        # An open vessel bears the weight of the liquid. Buoyancy reactions act back on the relevant vessel.
        self.load(1,np.array([0,0,-self.ml[0]*RHO*1e-6*9.81]),p[1],'broth weight')
        for j,b in enumerate(self.bowls):
            self.load(27+j,np.array([0,0,-self.ml[2+j]*RHO*1e-6*9.81]),b,'broth weight')
        self.load(2,np.array([0,0,-self.absorbed*RHO*1e-6*9.81]),p[2],'wet cloth weight')
        for where,impulse in self.jet_hits:
            self.load(0,impulse/H,where,'rinse impact')
        self.jet_hits=[]
        for vessel,point,impulse in self.land_forces:
            self.load(vessel,impulse/H,point,'liquid landing')
        self.land_forces=[]
        coat=self.cut_film+self.cut_bead
        for j in np.flatnonzero(coat>1e-7):
            self.load(int(j)+3,np.array([0.,0.,-coat[j]*RHO*1e-6*9.81]),p[j+3],'adhering stock')
        carried=self.ml[1]*RHO*1e-6
        self.load(0,np.array([0,0,-carried*9.81]),p[0]+r@[0,0,.014],'broth weight')
        submerged=self.cup_displaced_ml>1e-6
        wetcup=self.cup_wet_fraction
        self.wet=wetcup
        bath=np.zeros(3)
        # Flow induced by a moving immersed utensil attenuates over a few cup widths.
        rel=p[FOOD]-p[0]
        current=np.zeros_like(rel)
        in_pot=self.zone==0;in_cup=self.zone==1
        radius=p[FOOD,:2]-p[1,:2]
        ambient=self.circulation*np.column_stack((-radius[:,1],radius[:,0]))
        if in_pot.any():current[in_pot,:2]=ambient[in_pot]+self.waves.velocity(radius[in_pot])
        fluid_torque=0.
        if submerged:
            strength=np.exp(-np.sum(rel[in_pot]**2,axis=1)/.0020)*.6
            current[in_pot]+=strength[:,None]*(self.vel[0]-current[in_pot])
        for j,wave in enumerate(self.bowl_waves):
            contained=self.zone==j+2
            if np.any(contained):
                current[contained,:2]=wave.velocity(p[FOOD][contained,:2]-self.bowls[j,:2])
        if in_cup.any():current[in_cup]=self.vel[0]+np.cross(self.omega[0],rel[in_cup])
        slip=current-self.vel[FOOD];speed=np.linalg.norm(slip,axis=1)
        drag=slip*(.028+.08*speed)[:,None]
        drag*=np.minimum(1.,.07/np.maximum(np.linalg.norm(drag,axis=1),1e-12))[:,None]
        drag[:,2]+=RHO*self.vol*9.81
        traction=drag*self.immersed[:,None]
        for j in np.flatnonzero(self.immersed>0):
            i=int(j)+3;f=traction[j];z=self.zone[j]
            point=self.buoyancy_centre[j]
            self.load(i,f,point,'fluid traction')
            self.load(RECEIVERS[z],-f,point,'food reaction')
        fluid_torque-=float(np.sum((radius[:,0]*traction[:,1]-radius[:,1]*traction[:,0])[in_pot]))
        if submerged:
            arm=self.cup_buoyancy_point-p[1]
            background=self.circulation*np.array([-arm[1],arm[0],0.])
            background[:2]+=self.waves.velocity(arm[None,:2])[0]
            slip=background-self.vel[0]
            drag=wetcup*(.10+.5*RHO*.0030*np.linalg.norm(slip))*slip
            bath=np.array([0,0,self.cup_displaced_ml*1e-6*RHO*9.81])+drag
            fluid_torque-=arm[0]*drag[1]-arm[1]*drag[0]
            self.load(0,bath,self.cup_buoyancy_point,'cup immersion')
            self.load(1,-bath,self.cup_buoyancy_point,'cup reaction')
        # Angular momentum in the lowest tangential bath mode survives the
        # stir. The two rim stresses deduct stored momentum from direct vessel
        # reactions and return it to the pot as the circulation decays.
        inertia=max(.001,.5*self.ml[0]*RHO*1e-6*.182**2)
        rate=fluid_torque/inertia-self.circulation/3.4
        self.circulation+=rate*H
        wall_force=np.array([0.,-rate*inertia/(2*.175),0.])
        self.load(1,wall_force,p[1]+[.175,0,.049],'fluid wall shear')
        self.load(1,-wall_force,p[1]+[-.175,0,.049],'fluid wall shear')
        if cmd is None:return
        obj,goal,angle=cmd[:3]
        if obj=='hand':
            i=angle+3;f=bound(self.mass[angle]*(100*(goal-p[i])-18*self.vel[i]+[0,0,9.81]),.8)
            self.load(i,f,p[i],'direct hand');self.hand=float(np.linalg.norm(f));return
        if obj=='pot':
            arm=self.rot[1]@np.array([.183,0.,.073]);opposite=self.rot[1]@np.array([-.183,0.,.073])
            self.load(1,np.array([0.,0.,-75.]),p[1]+arm,'rim pressure');self.load(1,np.array([0.,0.,75.]),p[1]+opposite,'rim lift');return
        i=0 if obj=='ladle' else 2
        yaw=cmd[3] if len(cmd)>3 else 0.
        roll=cmd[4] if len(cmd)>4 else 0.
        target=(Rotation.from_euler('Z',yaw)*Rotation.from_euler('Y',angle)*Rotation.from_euler('X',roll)).as_matrix();r=self.rot[i]
        local_com=COM if i==0 else np.zeros(3);arm=GRIP if i==0 else np.zeros(3)
        err=Rotation.from_matrix(target@r.T).as_rotvec()
        acc=bound(38*(bound((goal-p[i])*8,.52)-self.vel[i]),4.)
        kg=.255 if i==0 else .14
        load_compensation=np.array([0.,0.,carried*9.81])-bath if i==0 else np.zeros(3)
        f=bound(kg*(acc+[0,0,9.81])+load_compensation,12.)
        if obj=='pad' and goal[2]<TOP+.012 and np.linalg.norm(goal[:2]-p[2,:2])<.10:
            over_insert=abs(p[2,0]-BASIN[0])<.050 and abs(p[2,1]-BASIN[1])<.095
            f[2]-=4.6 if over_insert and goal[2]<BASIN[2]+.028 else .65
        where=p[i]+r@arm
        inertia=np.array([.00123,.00102,.00052]) if i==0 else np.array([.0002,.0002,.0004])
        tau=r@(inertia*(r.T@(460*err-39*self.omega[i])))
        if i==0 and len(cmd)>5:
            # Cancel known moments of immersion and liquid weight at the
            # gripper, leaving all unknown contact and payload moments live.
            com=p[i]+r@COM
            tau-=np.cross(self.cup_buoyancy_point-com,bath)
            tau-=np.cross(r@np.array([0.,0.,.014])-r@COM,[0.,0.,-carried*9.81])
        self.load(i,f,where,'grip');self.couple(i,bound(tau-np.cross(r@(arm-local_com),f),1.0),where)
    def advance(self):
        # Resolve an actual falling cut before it can cross the native 6 mm
        # ceramic well in a single fetch. Controls and fluid clocks stay fixed.
        p=self.pose[FOOD,:3]
        offsets=p[:,None,:]-self.bowls[None,:,:]
        approach=(np.sum(offsets[:,:,:2]**2,axis=2)<.106**2)&(offsets[:,:,2]>0)&(offsets[:,:,2]<.165)
        falling=approach.any(1)&(self.vel[FOOD,2]<-.12)
        speed=max(-self.vel[FOOD,2][falling],default=0.)
        self.subcycles=int(np.clip(np.ceil(H*(speed+9.81*H)/.0036),1,8)) if speed else 1
        # A thin lip moving next to the wall needs finer contact resolution
        # during closing and lift, even with no fast ballistic fall.
        if (self.pose[0,2]<self.pose[1,2]+.12 and
                np.linalg.norm(self.pose[0,:2]-self.pose[1,:2])<.190):
            self.subcycles=max(3,self.subcycles)
        dt=H/self.subcycles
        self.contact_ends=[]
        for subcycle in range(self.subcycles):
            if subcycle:
                # Native force accumulators clear on every simulate/fetch.
                for i,kind,point,force in self.loads:
                    self.sim.apply_force_at_pos(self.sid,self.keys[i],self.f3(*force),self.f3(*point),'Force')
                if self.valve_load is not None:
                    point,force,_=self.valve_load
                    self.sim.apply_force_at_pos(self.sid,self.valve_key,self.f3(*force),self.f3(*point),'Force')
            self.sim.simulate(dt,self.tick*H+subcycle*dt)
            self.sim.fetch_results()
            self.contact_ends.append(len(self.meter.events))
    def jet_contact(self,old,new):
        """First intersection of a falling parcel and the open rolled-steel cup."""
        origin=self.pose[0,:3];rot=self.rot[0]
        a=(old-origin)@rot;b=(new-origin)@rot;d=b-a
        floor=.0015*.78;straight=CUP_Y-CUP_R
        hits=[]
        if abs(d[2])>1e-10:
            u=(floor-a[2])/d[2]
            if 0<=u<=1:
                c=a+u*d
                if c[0]*c[0]+max(0.,abs(c[1])-straight)**2<=CUP_R**2:
                    hits.append((u,np.array([0.,0.,1.])))
        if abs(d[0])>1e-10:
            for sign in (-1.,1.):
                u=(sign*CUP_R-a[0])/d[0]
                if 0<=u<=1:
                    c=a+u*d
                    if abs(c[1])<=straight and floor<=c[2]<=CUP_Z:
                        hits.append((u,np.array([sign,0.,0.])))
        qa=d[:2]@d[:2]
        if qa>1e-10:
            for sign in (-1.,1.):
                centre=np.array([0.,sign*straight]);v=a[:2]-centre
                qb=v@d[:2];disc=qb**2-qa*(v@v-CUP_R**2)
                if disc<0:continue
                for u in ((-qb-math.sqrt(disc))/qa,(-qb+math.sqrt(disc))/qa):
                    if 0<=u<=1:
                        c=a+u*d
                        if sign*c[1]>=straight and floor<=c[2]<=CUP_Z:
                            hits.append((u,np.r_[(c[:2]-centre)/CUP_R,0.]))
        if not hits:return None
        u,normal=min(hits,key=lambda item:item[0])
        return old+u*(new-old),rot@normal

    def mix(self,dest,amount,temp):
        if amount<=0:return
        old=self.ml[dest];self.T[dest]=(old*self.T[dest]+amount*temp)/max(old+amount,1e-12);self.ml[dest]+=amount
    def drain_cuts(self,previous_zone,previous_wet):
        # Landau-Levich withdrawal thickness for warm stock. The emerged
        # area is measured on each native cut, including partial immersion.
        change=previous_wet-self.immersed
        for j in np.flatnonzero((abs(change)>1e-6)|(self.cut_film+self.cut_bead>1e-8)):
            src=previous_zone[j];dst=self.zone[j]
            m=self.cut_film[j]+self.cut_bead[j]
            if change[j]>0 and src>=0 and self.ml[src]>0:
                speed=max(.0005,np.linalg.norm(self.vel[j+3]))
                thickness=.94*math.sqrt(.055/(RHO*9.81))*(.0038*speed/.055)**(2./3.)
                take=min(self.ml[src],self.areas[j]*min(thickness,.00015)*change[j]*1e6)
                self.coat_C[j]=(m*self.coat_C[j]+take*self.T[src])/max(1e-12,m+take)
                self.cut_film[j]+=take;self.ml[src]-=take
            elif change[j]<0 and dst>=0 and m>0:
                share=min(1.,-change[j]/max(1e-8,1.-previous_wet[j]))
                self.mix(dst,m*share,self.coat_C[j]);self.cut_film[j]*=1.-share;self.cut_bead[j]*=1.-share
            film=self.cut_film[j]
            if film>1e-8:
                area=self.areas[j]*max(.08,1-self.immersed[j])
                h=film*1e-6/area
                rate=RHO*9.81*h*h/(3*.0038*self.heights[j])
                out=film*(1-math.exp(-H*rate))
                self.cut_film[j]-=out;self.cut_bead[j]+=out
            m=self.cut_film[j]+self.cut_bead[j]
            if m>1e-8:
                q=(self.foodT[j]-self.coat_C[j])*(4.05*m)*(1.-math.exp(-H/.24))
                self.foodT[j]-=q/(.37*self.mass[j]*3630.)
                self.coat_C[j]+=q/(4.05*m)
            bead=self.cut_bead[j]
            if bead>.018:
                if dst>=0 and self.immersed[j]>.15:
                    self.mix(dst,bead,self.coat_C[j])
                else:
                    material=self.quadrature[j]@self.rot[j+3].T
                    low=material[material[:,2].argmin()]
                    point=self.pose[j+3,:3]+low
                    velocity=self.vel[j+3]+np.cross(self.omega[j+3],low)
                    self.parcels.append([point,velocity,bead,self.coat_C[j],self.tick,'drop'])
                self.cut_bead[j]=0.
    def exterior(self,immersed):
        if immersed:
            # A thin film wets the outside of the steel. Gravity moves it to
            # the lowest edge, where surface tension holds a finite pendant drop.
            coat=min(self.ml[0],max(0.,.42-self.film)*(1-math.exp(-H*8)))
            if coat>0:self.filmT=(self.filmT*self.film+self.T[0]*coat)/(self.film+coat)
            self.film+=coat;self.ml[0]-=coat
        else:
            drained=self.film*(1-math.exp(-H*.82))
            self.film-=drained;self.bead+=drained
            if self.bead>.065:
                at=self.floor[int(np.argmin(self.floor[:,2]))].copy()
                self.parcels.append([at,self.vel[0].copy(),self.bead,self.filmT,self.tick,"drop"])
                self.bead=0.

    def rinse_contact(self,old,pos,v,amount):
        """Resolve one moving jet segment against the measured steel cup."""
        p=self.pose[:,:3]
        if amount<=0 or abs(pos[2]-p[0,2])>=.11 or np.linalg.norm(pos[:2]-p[0,:2])>=.065:
            return False
        contact=self.jet_contact(old,pos)
        if contact is None:
            return False
        point,normal=contact
        relative=v-self.vel[0]-np.cross(self.omega[0],point-p[0])
        tangent=relative-normal*np.dot(relative,normal)
        outgoing=self.vel[0]+.62*tangent
        self.wash+=amount;self.soil*=math.exp(-amount/5.)
        caught=amount*min(1.,max(0.,self.rot[0,2,2]))
        incoming_capacity=amount*4.18
        steel_capacity=self.wall_capacity[1]
        exchange=(self.wall[1]-17.)/(1./steel_capacity+1./incoming_capacity)
        exchange*=1.-math.exp(-.60/max(.10,np.linalg.norm(relative)))
        runoff_T=17.+exchange/incoming_capacity
        self.wall[1]-=exchange/steel_capacity
        if caught>0:self.mix(1,caught,runoff_T)
        escaping=amount-caught
        # A rivulet displaces at most its own volume from the wetted exterior.
        # Captured water stays in the cavity and cannot remove outside stock.
        before=self.film+self.bead
        stock=min(before,escaping)
        volume=escaping+stock
        if stock>0:
            fraction=stock/before
            coat=self.film*fraction
            bead=self.bead*fraction
            self.film-=coat
            self.bead-=bead
            self.rinsed_stock_ml+=stock
        # Preserve the distinct volumetric heat capacities used by the broth
        # and water solvers, including downstream in the sink (J/mL/K).
        if volume>0:
            capacity=4.18*escaping+4.05*stock
            mixed=(4.18*escaping*runoff_T+4.05*stock*self.filmT)/capacity
            self.parcels.append([point.copy(),outgoing.copy(),volume,mixed,self.tick,'wash',stock])
            self.exterior_transfers.append(dict(step=self.tick,hit_m=point.tolist(),jet_ml=amount,
                captured_ml=caught,water_out_ml=escaping,water_C=runoff_T,steel_J_to_water=exchange,
                coat_out_ml=coat if stock else 0.,bead_out_ml=bead if stock else 0.,
                stock_C=self.filmT if stock else None,stock_ml=stock,stock_g=stock*RHO*1.e-3,
                runoff_ml=volume,runoff_C=mixed,runoff_J=capacity*mixed,
                stock_left_ml=self.film+self.bead))
        impulse=(amount*v-escaping*outgoing-caught*self.vel[0])*1e-3
        # The entrained stock already moves with the wetted point.
        impulse+=stock*1e-6*RHO*(v-relative-outgoing)
        self.jet_hits.append((point,impulse))
        fraction=np.clip(np.linalg.norm(point-old)/max(1e-9,np.linalg.norm(pos-old)),0.,1.)
        self.rinse_impacts.append([point.tolist(),float(abs(impulse@normal)),float(fraction)])
        return True

    def drain_parcel(self,volume,temp,stock):
        # Count both components crossing the sink boundary exactly once.
        self.drain+=volume
        self.drain_stock_ml+=stock
        self.drain_J+=(4.18*volume-.13*stock)*temp

    def post(self):
        prev=self.pose;oldr=self.rot;previous_zone=self.zone.copy();previous_wet=self.immersed.copy()
        self.pose=self.read();p=self.pose[:,:3];self.vel=(p-prev[:,:3])/H;self.measure()
        self.omega=Rotation.from_matrix(self.rot@oldr.transpose(0,2,1)).as_rotvec()/H
        valve_old=self.valve_angle;self.valve_angle,self.valve_pose=self.valve_read();self.valve_speed=(self.valve_angle-valve_old)/H
        bodies_xy=np.vstack((p[FOOD,:2],p[0,:2]))-p[1,:2]
        trapped=self.cup_displaced_ml
        displacement=np.r_[self.vol*self.immersed*(self.zone==0),trapped*1e-6]
        if trapped>1e-8:
            # Project the moving displacement over the actual wetted metal
            # and enclosed columns. A single cell source for the whole ladle
            # creates a metre-high column before smoothing on the 9 mm grid.
            steel=self.tool_cells@self.rot[0].T+p[0]
            level=self.levels[0]
            fill=np.clip(.5+(level-steel[:,2])/self.tool_cell_width,0.,1.)
            fill*=np.sum((steel[:,:2]-p[1,:2])**2,axis=1)<.182**2
            low=np.minimum(self.rim[:,2],self.floor[:,2])
            depth=np.maximum(abs(self.rim[:,2]-self.floor[:,2]),1.e-6)
            ratio=np.clip((level-low)/depth,0.,1.)
            cavity=(self.floor+self.rim)*.5
            weights=np.r_[fill*self.tool_cell_ml,ratio*CELL*(CUP_Z-FLOOR[0,2])]
            wet=weights>0
            if wet.any():
                offset=np.vstack((steel[:,:2],cavity[:,:2]))[wet]-p[1,:2]
                bodies_xy=np.vstack((bodies_xy[:-1],offset))
                displacement=np.r_[displacement[:-1],weights[wet]*(1.e-6*trapped/weights.sum())]
        self.waves.step(bodies_xy,displacement,self.levels[0]-p[1,2]-.010,H)
        self.tick+=1;self.drain_cuts(previous_zone,previous_wet);contacts=self.meter.read();self.last_contacts=contacts
        for i,kind,point,f in self.loads:
            if 'grip' in kind or 'hand' in kind:
                dp=p[i]+self.rot[i]@(oldr[i].T@(np.array(point)-prev[i,:3]))-point
                self.force_work+=np.dot(f,dp)
        immersed=np.linalg.norm(self.lip[:2]-p[1,:2])<.179 and self.lip[2]<self.levels[0]
        self.exterior(immersed)
        if immersed:
            self.stir+=np.linalg.norm(p[0,:2]-prev[0,:2])*1000
            head=self.levels[0]-self.lip[2]
            take=min(self.ml[0],max(0,self.retain-self.load_vol[1]-self.ml[1]),H*.66*.0013*math.sqrt(19.62*head)*1e6)
            self.ml[0]-=take;self.mix(1,take,self.T[0])
            # Soup crosses the submerged lip in both directions. Equal volumes
            # exchange heat at the actual stock and cup temperatures.
            relative=self.vel[0,:2]-self.circulation*np.array([-(p[0,1]-p[1,1]),p[0,0]-p[1,0]])
            convection=math.sqrt(9.81*.00029*abs(self.T[0]-self.T[1])*max(0.,head))
            swap=min(self.ml[0],self.ml[1],H*.00048*(np.linalg.norm(relative)+convection)*1e6)
            if swap>0:
                heat=swap*(self.T[0]-self.T[1])
                self.T[0]-=heat/self.ml[0];self.T[1]+=heat/self.ml[1]
            self.soil+=max(0,.11-self.soil)*min(1,8*H)
        excess=max(0,self.ml[1]+self.load_vol[1]-self.retain)
        send=min(self.ml[1],excess,H*(15+2100*math.sqrt(excess/max(CAP,1)))*min(1.,excess/1.))
        if send>.00001:
            self.ml[1]-=send;self.outflow=send/H
            self.parcels.append([self.lip.copy(),self.vel[0]+np.cross(self.omega[0],self.lip-p[0]),send,self.T[1],self.tick,"ladle"])
        if self.pot_excess>.01 and self.ml[0]>0:
            head=max(0.,self.levels[0]-self.pot_lip[2])
            overflow=min(self.pot_excess,self.ml[0],H*.64*.09*math.sqrt(19.62)*head**1.5*1e6)
            radial=self.pot_lip[:2]-p[1,:2];radial/=max(.001,np.linalg.norm(radial))
            if overflow>0:
                self.ml[0]-=overflow
                self.parcels.append([self.pot_lip.copy(),np.r_[radial*math.sqrt(19.62*head),0.],overflow,self.T[0],self.tick,"pot"])
        landings=[[] for _ in range(5)]
        for parcel in self.parcels:
            pos,v,amount,temp=parcel[:4];v[2]-=9.81*H;pos+=v*H
            recipient=None
            if np.linalg.norm(pos[:2]-p[1,:2])<.181 and pos[2]<=self.levels[0]:recipient=0
            for j,b in enumerate(self.bowls):
                if np.linalg.norm(pos[:2]-b[:2])<.074 and pos[2]<=self.levels[2+j]:recipient=2+j
            caught=recipient is not None
            if caught:
                self.mix(recipient,amount,temp)
                body=RECEIVERS[recipient]
                point=np.r_[pos[:2],self.levels[recipient]]
                relative=v-self.vel[body]-np.cross(self.omega[body],point-p[body])
                momentum=amount*1e-6*RHO*relative
                self.land_forces.append((body,point,momentum))
                landings[recipient].append((pos[:2]-p[body,:2],amount*1e-6))
            elif pos[2]<=self.bath.rim and self.bath.catches(pos):
                self.bath.add(pos,amount,temp,parcel[6] if len(parcel)>6 else 0.);caught=True
            elif pos[2]<=TOP and not (-.127<pos[0]<.461 and -2.086<pos[1]<-1.669):
                feet=[(p[1,:2],.176),*((b[:2],.065) for b in self.bowls)]
                caught=self.counter.deposit(pos[:2],v,amount,temp,feet)
                if not caught and pos[2]<=self.floor_height:
                    self.floor_drops.append([pos[0],pos[1],amount,temp]);caught=True
            elif pos[2]<.733:
                self.drain_parcel(amount,temp,parcel[6] if len(parcel)>6 else 0.);caught=True
            if caught:
                stock=parcel[6] if len(parcel)>6 else 0.
                impulse=(amount+.03*stock)*1e-3*abs(v[2]);self.impact+=impulse
                self.impacts.append([pos.tolist(),impulse]);parcel[0]=None
        self.parcels=[q for q in self.parcels if q[0] is not None]
        for j,idx in enumerate((0,2,3,4)):
            wave=self.waves if idx==0 else self.bowl_waves[j-1]
            if landings[idx]:
                xy,volume=zip(*landings[idx])
                wave.pulse(np.asarray(xy),np.asarray(volume))
            if idx!=0 and self.ml[idx]>.03:
                body=RECEIVERS[idx];contained=self.zone==idx
                wave.step(p[FOOD][contained,:2]-p[body,:2],self.vol[contained]*self.immersed[contained],
                          self.levels[idx]-p[body,2]-.012,H)
        # Actual native mixer travel sets the orifice upstream of the free jet.
        opening=float(np.clip((self.valve_angle-.016)/.80,0,1))
        if opening>0:
            q=115.*H*opening;self.supply+=q;self.flow=q/H
            self.jet.append([TIP.copy(),np.array([0.,0.,-1.55]),q,self.tick])
        for parcel in self.jet:
            pos,v,amount=parcel[:3];old=pos.copy();v[2]-=9.81*H;pos+=v*H
            if self.rinse_contact(old,pos,v,amount):
                parcel[2]=0.
            elif pos[2]<=self.bath.rim and self.bath.catches(pos):
                self.bath.add(pos,amount,17.);parcel[2]=0.
                self.impacts.append([pos.tolist(),amount*1e-3*abs(v[2])])
            elif pos[2]<.733:
                self.drain_parcel(amount,17.,0.);parcel[2]=0.
        self.drain+=self.bath.step(H)
        self.jet=[q for q in self.jet if q[2]>0.]
        self.pad_support,self.pad_basin_support,rest_hits=supports(contacts)
        if self.pad_basin_support>.5 and self.absorbed>0:
            # Pressure above the fabric's capillary retention expels liquid
            # through the supported pad into the native sink insert.
            retained=26./(1.+self.pad_basin_support/.68)
            express=max(0.,self.absorbed-retained)*(1.-math.exp(-H*2.8))
            if express>1e-6:
                self.absorbed-=express;self.expressed+=express
                self.parcels.append([p[2]+[0.,0.,-.005],self.vel[2].copy(),express,self.padT,self.tick,'wash'])
        for drop in self.floor_drops:
            drop[3]+=(ROOM-drop[3])*(1.-math.exp(-H*.017))
        self.counter.step(H,p[1,:2],self.bowls[:,:2])
        if self.pad_support>.015 and self.counter.total>1e-9:
            rate=12.+min(35.,self.pad_support*12+np.linalg.norm(self.vel[2,:2])*58)
            a,t=self.counter.soak(p[2],self.rot[2],max(0.,26-self.absorbed),rate,H)
            cap=188.+4.18*self.absorbed
            self.padT=(self.padT*cap+4.18*a*t)/(cap+4.18*a)
            self.absorbed+=a
        # Conduction to the vessel wall, convection to air and individual food/water exchange.
        valid=self.zone>=0;inds=self.zone[valid];masscp=self.mass[valid]*3630
        heat=H*.31*self.immersed[valid]*(self.T[inds]-self.foodT[valid])
        self.foodT[valid]+=heat/(.37*masscp)
        conduction=H*.13*(self.coreT-self.foodT)
        self.coreT-=conduction/(.63*self.mass*3630)
        self.foodT+=conduction/(.37*self.mass*3630)
        self.foodT-=H*.023*(1-self.immersed)*(self.foodT-ROOM)/(.37*self.mass*3630)
        capacity=np.maximum(1.,self.ml*4.05)
        self.T-=np.bincount(inds,weights=heat,minlength=5)/capacity
        wall_q=H*np.minimum(self.ml/5,1)*np.array([11,2.4,3,3,3])*(self.T-self.wall)
        handle_q=H*.38*(self.wall[1]-self.handleT)
        self.handleT+=(handle_q-H*.13*(self.handleT-ROOM))/48
        self.wall[1]-=handle_q/128
        self.T-=wall_q/capacity;self.wall+=(wall_q-H*.24*(self.wall-ROOM))/self.wall_capacity
        # Surface evaporation consumes latent heat and transfers mass out of the liquid ledger.
        areas=np.array([AREA,len(FLOOR)*CELL*1e-6,*([np.pi*.074**2]*3)])
        vapour=610.8*np.exp(17.27*self.T/(237.3+self.T))
        evap=np.minimum(self.ml,H*areas*3.8e-5*np.maximum(0,vapour-1280)*np.minimum(self.ml/.5,1.))
        self.ml-=evap;self.T-=evap*2260/capacity;self.evaporated+=float(sum(evap))
        self.moisture=float(evap[0]/H)
        self.steam.step(evap[0],self.T[0],self.vel[0]*self.wet,H)
        self.T-=H*np.minimum(self.ml/5,1)*np.array([1.8,.12,.23,.23,.23])*(self.T-ROOM)/capacity
        self.support_N=dict.fromkeys(self.support_names.values(),0.)
        contact_forces={}
        for a,b,sa,sb,position,normal,impulse,gap in contacts:
            if a in self.food_ids and b in self.wall_ids:
                pair=(self.food_ids[a],self.wall_ids[b])
            elif b in self.food_ids and a in self.wall_ids:
                pair=(self.food_ids[b],self.wall_ids[a])
            else:pair=None
            if pair is not None:
                force=abs(normal[0]*impulse[0]+normal[1]*impulse[1]+normal[2]*impulse[2])/H
                contact_forces[pair]=contact_forces.get(pair,0.)+force
            if '/Servery/' in sa and b in self.support_names:
                self.support_N[self.support_names[b]]+=abs(impulse[2])/H
            elif '/Servery/' in sb and a in self.support_names:
                self.support_N[self.support_names[a]]+=abs(impulse[2])/H
        contact_heat=[]
        for (j,wall),normal_force in contact_forces.items():
            # Hertz contact area for a compliant cooked cut against a hard vessel.
            radius=min(.010,self.food_radius[j])
            modulus=80000. if j<12 else 48000.
            contact_radius=min(radius,(.75*normal_force*radius/modulus)**(1./3.))
            conductance=820.*math.pi*contact_radius**2
            heat_J=H*conductance*(self.wall[wall]-self.foodT[j])
            self.foodT[j]+=heat_J/(.37*self.mass[j]*3630.)
            self.wall[wall]-=heat_J/self.wall_capacity[wall]
            contact_heat.append([j,wall,normal_force,contact_radius,heat_J])
        self.rest_impulse=sum(abs(c[6][2]) for c in rest_hits)
        if rest_hits:
            self.rest_gap=max(0.,min(c[7] for c in rest_hits))
        elif np.linalg.norm(p[0,:2]-REST[:2])<.04:
            base=FLOOR.copy();base[:,2]=-.0015*LADLE_SCALE[2]
            bottom=p[0,2]+(base@self.rot[0,2]).min()
            self.rest_gap=float(max(0,bottom-(REST[2]+.0084)))
        else:self.rest_gap=None
        return dict(step=self.tick,exterior_transfers=self.exterior_transfers,rinse_impacts=self.rinse_impacts,native_contact_substeps=self.subcycles,contact_ends=self.contact_ends,food_wall_contact_heat=contact_heat,bath_rotation_rad_s=self.circulation,hand_food_N=self.hand,pot_tilt_deg=math.degrees(math.acos(min(1.,max(-1.,self.rot[1,2,2])))),pad_support_N=self.pad_support,pad_basin_support_N=self.pad_basin_support,expressed_ml=self.expressed,cloth_C=self.padT,rest_normal_Ns=self.rest_impulse,support_N=self.support_N,valve_rad=self.valve_angle,valve_pose=self.valve_pose.tolist(),valve_load=self.valve_load,pose=self.pose.tolist(),loads=self.loads,contacts=contacts,zone=self.zone.tolist(),immersed=self.immersed.tolist(),work_J=self.force_work,lip_position=self.lip.tolist(),flow_ml_s=self.flow,outflow_ml_s=self.outflow,landing_Ns=self.impact,landings=self.impacts,cloth_speed_m_s=float(np.linalg.norm(self.vel[2,:2])))
    @property
    def drops(self):return self.counter.targets()
    def planar_cut_radii(self,selected):
        xy=np.einsum('nvj,nij->nvi',self.cut_vertices[selected],self.rot[FOOD][selected,:2,:])
        return np.sqrt(np.einsum('nvi,nvi->nv',xy,xy).max(1))+.00065

    def supported_ids(self):
        # Supplement cavity containment with the connected contact load: a
        # second cut can ride a supported neighbour or the external metal seat.
        supported=set(np.flatnonzero(self.zone==1).tolist())
        links=[]
        for a,b,_,__,position,normal,impulse,gap in self.last_contacts:
            if gap>.0016:continue
            if a==PATHS['ladle'] and b in self.food_ids:supported.add(self.food_ids[b])
            elif b==PATHS['ladle'] and a in self.food_ids:supported.add(self.food_ids[a])
            elif a in self.food_ids and b in self.food_ids:links.append((self.food_ids[a],self.food_ids[b]))
        while links:
            count=len(supported)
            for a,b in links:
                if a in supported or b in supported:supported.update((a,b))
            if len(supported)==count:break
        return np.array(sorted(supported),dtype=int)
    def counts(self):
        carrots=np.bincount(self.zone[:12]+1,minlength=6)[1:]
        potatoes=np.bincount(self.zone[12:]+1,minlength=6)[1:]
        return np.column_stack((carrots,potatoes))

    def values(self):
        airborne=sum(p[2] for p in self.parcels)
        jet=sum(p[2] for p in self.jet)
        floor=sum(p[2] for p in self.floor_drops)
        film=self.film+self.bead
        coatings=float(self.cut_film.sum()+self.cut_bead.sum())
        measured=(self.ml.sum()+airborne+jet+floor+film+self.evaporated+
                  self.drain+self.absorbed+self.counter.total+self.bath.volume+coatings)
        return dict(
            pot_ml=self.ml[0],ladle_ml=self.ml[1],a_ml=self.ml[2],b_ml=self.ml[3],c_ml=self.ml[4],
            counter_ml=self.counter.total,floor_ml=floor,spill_ml=self.counter.total+self.absorbed+floor,
            ladle_soil_g=self.soil,stir_path_mm=self.stir,wash_ml=self.wash,
            rest_gap_mm=None if self.rest_gap is None else self.rest_gap*1000.,
            pot_tilt_deg=math.degrees(math.acos(min(1.,max(-1.,self.rot[1,2,2])))),
            hand_food_N=self.hand,counts=self.counts().tolist(),
            cut_film_ml=coatings,basin_ml=self.bath.volume,basin_wall_C=self.bath.wall_C,drain_ml=self.drain,in_flight_ml=airborne,absorbed_ml=self.absorbed,exterior_film_ml=film,
            rinsed_stock_in_flight_ml=sum(p[6] for p in self.parcels if len(p)>6),
            rinsed_stock_in_basin_ml=float(self.bath.stock.sum()),
            rinsed_stock_drained_ml=self.drain_stock_ml+self.bath.overflow_stock_ml,
            drain_J=self.drain_J+self.bath.overflow_J,
            exterior_coat_ml=self.film,exterior_bead_ml=self.bead,
            exterior_C=self.filmT if film>0 else None,rinsed_stock_ml=self.rinsed_stock_ml,
            rinse_supply_ml=self.supply,evaporated_ml=self.evaporated,jet_ml=jet,
            mass_residual_ml=8000.+self.supply-measured)

    def cup_polygon(self):
        polygon=self.cup_ring[-1]
        rotation=self.rot[0,2]
        h=self.levels[1]-self.pose[0,2]
        if rotation[2]<=.001:return None
        # A free surface occupies only the part above the metal floor and
        # below the rim. Its boundary moves as the cup tips and drains.
        for z,sign in ((FLOOR[0,2],1.),(CUP_Z,-1.)):
            gap=sign*(h-z*rotation[2]-polygon@rotation[:2])
            keep=gap>=0
            if keep.all():continue
            if not keep.any():return None
            prev=np.roll(polygon,1,axis=0)
            old=np.roll(gap,1)
            cross=keep!=np.roll(keep,1)
            t=np.divide(old,old-gap,out=np.zeros_like(old),where=cross)
            inter=prev+t[:,None]*(polygon-prev)
            polygon=np.stack((inter,polygon),axis=1)[np.column_stack((cross,keep))]
        if len(polygon)<3:return None
        closed=np.vstack((polygon,polygon[0]))
        cumulative=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
        if cumulative[-1]<1e-6:return None
        t=np.arange(72)*cumulative[-1]/72
        edge=np.stack([np.interp(t,cumulative,closed[:,axis]) for axis in (0,1)],axis=1)
        centre=edge.mean(0)
        return centre+self.fractions[:,None,None]*(edge-centre)
    def publish(self):
        coverage=np.clip((self.cut_film+self.cut_bead)*1e-6/(self.areas*.000050),0.,1.)
        rough=self.cut_roughness-.11*np.maximum(coverage,self.immersed)
        for j in np.flatnonzero(abs(rough-self.published_roughness)>.008):
            self.roughness_attrs[j].Set(float(rough[j]));self.published_roughness[j]=rough[j]
        batch=getattr(self,'surface_batch',None)
        self.geometry.update(self,flight_only=batch is not None)
        self.steam.publish(np.r_[self.pose[1,:2],self.levels[0]])
        if batch is None:self.publish_vessels(self.meshes)
        else:batch.commit(self)
    def publish_vessels(self,meshes):
        for j,m in enumerate(meshes):
            if self.ml[j]<.03:
                m.MakeInvisible();continue
            m.MakeVisible()
            if j==0:
                xy=self.surface_xy
                z=(self.levels[0]-self.pose[1,2]-xy@self.rot[1,2,:2])/max(.01,self.rot[1,2,2])
                z=np.clip(z+self.waves.interpolate(self.surface_weights,contact=True)+self.surface_edge,.010,.105)
                publish_vessel(m,np.column_stack((xy,z)).reshape(32,128,3),.010)
                continue
            i=RECEIVERS[j]
            if j==1:
                xy=self.cup_polygon()
                if xy is None:
                    m.MakeInvisible()
                    continue
            else:
                radius=np.interp(self.levels[j]-self.bowls[j-2,2],BOWL_H,BOWL_R)
                xy=self.bowl_rings*radius
            zz=(self.levels[j]-self.pose[i,2]-xy@self.rot[i,2,:2])/max(.001,self.rot[i,2,2])
            if j==1:zz=np.clip(zz,.001,CUP_Z)
            else:
                wave=self.bowl_waves[j-2]
                zz+=wave.sample(xy.reshape(-1,2),contact=True).reshape(zz.shape)
                zz=np.maximum(.012,zz)
            # The edge wets the ceramic over the broth's capillary length.
            rise=self.edge_rise if j==1 else .001*np.exp(-radius*(1.-BOWL_RADII)/.0026)
            xyz=np.empty((*zz.shape,3));xyz[:,:,:2]=xy;xyz[:,:,2]=zz+rise[:,None]
            if j==1:
                publish_vessel(m,xyz/LADLE_SCALE,.0015)
            else:
                publish_vessel(m,xyz,.012,ceramic=True)
