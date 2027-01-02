def unit_angle(q,axis):
    return math.degrees(math.atan2(2*(q[3]*q[axis]),1-2*q[axis]**2))
class Machine:
    def reset_measurements(self,stage):
        self.pose=self.read();self.rot={k:Rotation.from_quat(p[3:]).as_matrix() for k,p in self.pose.items()}
        self.vel={k:np.zeros(3) for k in NAMES};self.omega={k:np.zeros(3) for k in NAMES}
        self.hand_speed=np.zeros((2,3));self.heat=Heat();self.work=0.;self.n=0;self.time_s=0.;self.display={};self.ev=[];self.loads=[]
        self.segments={(ch,j,k):stage.GetPrimAtPath(W+f'Meter{ch}{j}{k}').GetRelationship('material:binding')
                       for ch in (0,1) for j in range(3) for k in 'abcdefg'}
        self.segment_targets={False:[Sdf.Path(W+'Finish/carbon')],True:[Sdf.Path(W+'Finish/ActiveSegment')]}
        self.pilot=stage.GetPrimAtPath(W+'Pilot').GetRelationship('material:binding')
        self.shelf_levels={}
        for prim in stage.GetPrimAtPath(W+'Cassette').GetChildren():
            name=prim.GetName()
            for prefix in ('BearerContact','Wire','Cross','Rim'):
                if name.startswith(prefix) and name[len(prefix):len(prefix)+1] in ('0','1'):
                    self.shelf_levels[str(prim.GetPath())]=int(name[len(prefix)])
                    break
        self.support=[set(),set()];self.gripped=[set(),set()];self.gripforce=[0.,0.]
        self.door_tray_J=0.;self.door_on_tray_N=0.
        self.support_J=np.zeros((2,2));self.grip_J=np.zeros((2,2));self.bearing=[set(),set()];self.mean_hand=np.zeros((2,2));self.mean_grip=np.zeros(2)
        self.shelf_load_N=np.zeros((2,2))
        self.impacts={};self.occupied=[0.,0.];self.cover=[0.,0.]
        self.crest=[None,None];self.pocket=[-100,-100]
        self.initial={k:p.copy() for k,p in self.pose.items()}
        self.sense()
    def point(self,k,local):return self.pose[k][:3]+self.rot[k]@local
    def sense(self):
        self.door=unit_angle(self.pose['Door'][3:],0);self.dial=unit_angle(self.pose['Bake'][3:],1)
        self.travel=[1000*(self.point('Cassette',[i*.339,.075,.015])[1]-.075) for i in SIGNS]
        self.tilt=[];self.extents=[]
        corners=np.array([[x,y,z] for x in (-.215,.215) for y in (-.177,.177) for z in (0,.024)])
        for j,k in enumerate(TRAYS):
            pts=self.pose[k][:3]+corners@self.rot[k].T
            lo,hi=pts.min(axis=0),pts.max(axis=0)
            self.extents.append((lo,hi))
            self.cover[j]=max(0.,min(.59,hi[1])-max(.0,lo[1]))/max(.0001,hi[1]-lo[1])*max(0.,min(.353,hi[0])-max(-.353,lo[0]))/max(.0001,hi[0]-lo[0])
            self.occupied[j]=int(lo[1]>=.014 and hi[1]<=.592 and lo[0]>=-.352 and hi[0]<=.352 and lo[2]>.22 and hi[2]<.755)
            self.tilt.append(math.degrees(math.acos(np.clip(self.rot[k][2,2],-1.,1.))))
    def after(self,dt,end_time,end_control,thermal_steps=1):
        old=self.pose;r0=self.rot.copy()
        # Velocity at a reported world point is (v - w x centre) + w x point.
        # The incoming twist gives each physical impact its approach velocity.
        omega0=np.array([self.omega[k] for k in NAMES])
        linear0=np.array([self.vel[k] for k in NAMES])-np.cross(omega0,np.array([old[k][:3] for k in NAMES]))
        twists={k:tuple(lin)+tuple(ang) for k,lin,ang in zip(NAMES,linear0.tolist(),omega0.tolist())}
        rest=(0.,)*6
        self.pose=self.read()
        rotations=Rotation.from_quat(np.asarray([self.pose[k][3:] for k in NAMES])).as_matrix()
        oldrot=np.asarray([r0[k] for k in NAMES])
        omega=Rotation.from_matrix(rotations@oldrot.transpose(0,2,1)).as_rotvec()/dt
        for j,k in enumerate(NAMES):
            self.rot[k]=rotations[j];self.omega[k]=omega[j]
            self.vel[k]=(self.pose[k][:3]-old[k][:3])/dt
        self.sense();self.ev=self.contacts.read()
        self.support=[set(),set()];self.gripped=[set(),set()];self.gripforce=[0.,0.]
        self.impacts={};impact_pairs={}
        for a,b,c,d,pt,normal,J,sep in self.ev:
            actors=[a[7:],b[7:]];paths=(c,d);jmag=math.sqrt(sum(v*v for v in J))
            if 'Door' in actors and 'Tray2' in actors:self.door_tray_J+=jmag
            for hand,catch in enumerate(('CatchL','CatchR')):
                if catch not in actors or 'Cassette' not in actors or jmag<1e-6:continue
                height=float(self.pose[catch][2])
                peak=self.crest[hand]
                self.crest[hand]=height if peak is None else max(peak,height)
                if (any('/Cam'+str(hand)+'2Face' in path for path in paths) and self.crest[hand]-height>.001
                        and abs(J[2])/dt>.08 and sep>=-.0015):
                    self.pocket[hand]=end_time
            for j,k in enumerate(TRAYS):
                if k not in actors:continue
                if 'Cassette' in actors and jmag>1e-7:
                    rack_index=actors.index('Cassette')
                    level=self.shelf_levels.get(paths[rack_index])
                    if level is not None:
                        self.support[j].add(level)
                        toward_pan=1 if rack_index==1 else -1
                        if toward_pan*normal[2]>.6 and toward_pan*J[2]>0:
                            self.support_J[j,level]+=toward_pan*J[2]
                for i,g in enumerate(GRIPS):
                    if g in actors and jmag>1e-7:
                        self.gripped[j].add(i);self.gripforce[j]+=jmag/dt;self.grip_J[j,i]+=jmag
            if jmag>1e-5:
                ua=twists.get(actors[0],rest);ub=twists.get(actors[1],rest)
                wx,wy,wz=ua[3]-ub[3],ua[4]-ub[4],ua[5]-ub[5]
                x,y,z=pt;nx,ny,nz=normal
                incoming=-((ua[0]-ub[0]+wy*z-wz*y)*nx+(ua[1]-ub[1]+wz*x-wx*z)*ny+(ua[2]-ub[2]+wx*y-wy*x)*nz)
                if incoming>.003:
                    energy=.5*jmag*incoming
                    pair='/'.join(sorted(actors))
                    impact_pairs[pair]=impact_pairs.get(pair,0.)+energy
                    for actor in actors:
                        if actor in ('Door','Cassette','Tray1','Tray2','CatchL','CatchR'):
                            self.impacts[actor]=self.impacts.get(actor,0.)+energy
        exposure=[float(np.clip((self.pose[k][1]+.04)/.08,0,1)) if abs(self.pose[k][0])<.35 and .20<self.pose[k][2]<.75 else 0. for k in GRIPS]
        for _ in range(thermal_steps):
            self.heat.update(dt,self.dial,self.door,self.omega['Rotor'][1],self.cover,self.support,self.gripped,exposure)
        for load in self.loads:
            k,src,local,pt,f=load
            work=np.dot(f,self.point(k,local)-pt);self.work+=work;load.append(float(work))
        self.n+=1;self.time_s=end_time
        if end_control:
            self.door_on_tray_N=self.door_tray_J*20.;self.door_tray_J=0.
            self.shelf_load_N=self.support_J*20.
            self.bearing=[set(np.flatnonzero(row>.006).tolist()) for row in self.support_J]
            self.mean_hand=self.grip_J*20.;self.mean_grip=self.mean_hand.sum(axis=1);self.grip_J.fill(0);self.support_J.fill(0)
        return dict(substep=self.n,dt_s=dt,thermal_steps=thermal_steps,sim_s=end_time,pose={k:v.tolist() for k,v in self.pose.items()},applied=self.loads,contacts=self.ev,
                    support=[sorted(v) for v in self.support],gripped=[sorted(v) for v in self.gripped],
                    grip_N=self.gripforce,impact_energy_J=self.impacts,impact_pair_J=impact_pairs,
                    energy_in_J=self.heat.input,ambient_loss_J=self.heat.loss,work_J=self.work)
    def values(self):
        # Aperture of the inner face relative to its compressed closed position.
        seal_points=([x,.021,z] for x in (-.382,0.,.382) for z in (.017,.540))
        gap=max(0.,max(-.006-self.point('Door',local)[1] for local in seal_points))
        # Bare external assist contacts are distinct from force delivered through insulated jaws.
        bare=0.
        contact_surface={'cold crossbar push':2,'handle':12,'control knob':13}
        for k,source,_,point,f,*_ in self.loads:
            node=contact_surface.get(source)
            if source.startswith(('grip wrist','insulated grip')):node=9+GRIPS.index(k)
            if node is not None and self.heat.t[node]>40:bare+=np.linalg.norm(f)
        return dict(air_C=self.heat.t[7],rack_C=self.heat.t[8],lower_rack_C=self.heat.t[2],
            upper_rack_C=self.heat.t[3],detent_L=self.time_s-self.pocket[0]<.075,detent_R=self.time_s-self.pocket[1]<.075,left_rail_mm=self.travel[0],right_rail_mm=self.travel[1],
            levels=[('level_a' if 0 in self.bearing[i] else 'level_b') if self.occupied[i] and len(self.bearing[i])==1 else '-' for i in range(2)],shelf_load_N=self.shelf_load_N.tolist(),hand_load_N=self.mean_hand.tolist(),door_on_upper_tray_N=self.door_on_tray_N,trays_inside=sum(self.occupied),grip_N=float(sum(self.mean_grip)),door_deg=max(0.,self.door),heater_W=self.heat.watts,
            tray_spacing_mm=1000*(self.extents[1][0][2]-self.extents[0][1][2]),max_tilt_deg=max(self.tilt),
            gasket_gap_mm=1000*gap,unprotected_hot_N=bare,dial_deg=self.dial,fan_rad_s=self.omega['Rotor'][1])
    def publish(self):
        # Freeze the sensor field and power once for this exposure. Both
        # instruments and the pilot share one USD notification boundary.
        field=self.heat.t.copy()
        field.setflags(write=False)
        on=bool(self.heat.watts>1.)
        with Sdf.ChangeBlock():
            for ch,node in enumerate((7,8)):
                number=f'{round(float(field[node])):3d}'
                for j,char in enumerate(number):
                    old=self.display.get((ch,j),' ')
                    if old==char:continue
                    before=set(SEGS[int(old)]) if old!=' ' else set()
                    after=set(SEGS[int(char)]) if char!=' ' else set()
                    for seg in before^after:
                        self.segments[ch,j,seg].SetTargets(self.segment_targets[seg in after])
                    self.display[ch,j]=char
            if on!=self.display.get('pilot'):
                self.pilot.SetTargets([Sdf.Path(W+'Finish/'+('OnLamp' if on else 'carbon'))])
                self.display['pilot']=on
        return field,on
