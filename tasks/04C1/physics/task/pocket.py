"""Reduced contacts for the fold, wet seam and two lips of one slit (m, N, s).
A constrained node is integrated in the carrier frame. The solver publishes
its world coordinates for the renderer after each native rigid-body step.
"""
from material import *

FILLET = .00325                # two 3.25 mm cheese plies around the crease
HALF_SPAN = .038
# Maximum projection of the outer fillet during initial bending.
SWEEP = math.hypot(.0185,FILLET/2)
# Width of the cut slice is 37 mm. Its neutral axis follows a 180 degree bend.
DEPTH = .0185 + FILLET*(1.-math.pi/4)
END = .006
FILM_SKIN = .00007
WRAP_W = SY/2 + .00026
WRAP_H = SZ + .00034
UNDER = np.array([0., 0., -SZ/2-FILM_SKIN])
TAIL = .092-WRAP_H-WRAP_W


def flap_contact(q):
    # Half-strips measured from the bottom centre. Excess past the opposite
    # shoulder bends down the side and contributes no extra lap on top.
    projection=min(2*WRAP_W, max(0., -TAIL*math.cos(q)))
    return projection, TAIL*math.sin(q) if q>math.pi/2 else TAIL


def node_world(h,origin,R,vel,x,v):
    arm=R.apply(x)
    h.p=origin+arm
    h.v=vel[:3]+np.cross(vel[3:],arm)+R.apply(v)


class Inserts:
    def __init__(self):
        self.crease=np.zeros((4,3))
        self.slip=np.zeros((4,3))
        self.tuck=np.zeros((4,3))
        self.slide=np.zeros((4,3))
        self.depth=np.zeros(4)
        self.preload=np.zeros(4)
        self.support=np.zeros((4,3))
        self.crease_contact=np.zeros(4)
        self.pulling=np.zeros(4)
        self.lap_force=np.zeros(4)
        self.far=[Bend() for i in range(4)]
        self.seal_load=np.zeros(4)
        self.bearing=np.zeros(4,dtype=bool)
        self.error=np.zeros(4)
        self.sliding_work=np.zeros(4)
        self.approach=np.zeros(4)
        self.ceiling=np.full(4,DEPTH)
        self.end_width=np.full(4,FILLET)
        self.lobe_z=np.full(4,.008)
        self.sag=np.zeros(4)
        self.pinched=np.zeros(4)
        self.floor_load=np.zeros(4)
        self.floor_work=np.zeros(4)
        self.draw=np.zeros(4)
        self.draw_force=np.zeros(4)
        self.bond=np.zeros(4,bool)
        self.adhesion_work=np.zeros(4)
        self.bottom_gap=np.full(4,.1)
        self.stock_support=np.zeros(4)
        self.pad_impulse=np.zeros((4,3))
        self.rim_gap=PLATE[1]-RIM_R-CHEESE[:,1]-SWEEP
        self.board_gap=CHEESE[:,1]-SWEEP-BOARD[1]-.1095
        self.pick_travel=np.zeros(4)
        self.pick_force=np.zeros(4)
        self.capacity=np.zeros(4)
        self.lip_load=np.zeros(4)
        self.crease_work=np.zeros(4)

    def flow_step(self,m):
        # Gravity and compression on the overhanging 6 mm of each original
        # ply drive the meniscus. The bight stays held by the wet lips.
        up=m.rot.as_matrix()[:,2,2]
        wet=m.food.melt
        self.floor_load[:]=0.
        for i in np.flatnonzero(m.seated):
            # Resolve the near pan plane in the local cheese frame, including
            # tilted ends. The lid of the slot strains with the same solution.
            frame=m.rot[i].as_matrix()
            old=self.ceiling[i]
            q=max(0.,-math.cos(m.wrap[i].q))*self.bearing[i]
            natural=DEPTH*(1.-.069*wet[i])
            height=natural-q*max(0.,natural-(self.depth[i]-.00018))
            self.ceiling[i]=height
            self.bottom_gap[i]=.1
            if up[i]<-.96 and np.linalg.norm(m.pos[i,:2]-PAN[:2])<.090:
                room=(m.cheese[i].p[2]-PAN[2]-.040*abs(frame[2,0])-.0095*abs(frame[2,1]))/(-up[i])
                self.bottom_gap[i]=room
                # Displaced paste spreads into the open ends. Load is
                # unilateral and bounded by the softened yield stress.
                free_end=natural+.001
                self.floor_load[i]=min(.096,max(0.,free_end-room)*19.)
                self.ceiling[i]=min(height,max(.001,room-.00012))
                self.floor_work[i]+=self.floor_load[i]*max(0.,old-self.ceiling[i])
            drive=0. if m.probe!=i else m.exposed_force
            self.pinched[i]+=DT*(drive/(92.-69.*wet[i])-self.pinched[i])/(.073+.105*wet[i])
            self.end_width[i]=FILLET*(1.+.72*wet[i])
            # Gravity stress on a hot hanging film balanced by surface
            # tension, with a viscosity increasing as cheese cools.
            sag_eq=(.0167+.00042*math.sin(2.4*i))*wet[i]**3*max(0.,up[i])
            sag_eq+=self.pinched[i]*wet[i]*1.1
            self.sag[i]+=DT*(sag_eq-self.sag[i])/(.32+1.55*(1.-wet[i]))
            self.lobe_z[i]=height*.50-self.sag[i]*.215

    def draw_step(self,m):
        # A wet cheese/ceramic bridge can form only upon actual arrival of
        # the end below the plate plane. Extension is limited by cohesion.
        for i in range(4):
            old=self.draw[i]
            self.draw_force[i]=0.
            if (not m.seated[i] or np.linalg.norm(m.pos[i,:2]-PLATE[:2])>.098 or
                    m.rot[i].as_matrix()[2,2]<.998):
                self.bond[i]=False
                self.draw[i]=0.
                continue
            distance=m.cheese[i].p[2]-PLATE[2]-.00008
            if distance<self.sag[i] and m.food.melt[i]>.52:
                self.bond[i]=True
            stretch=max(0.,distance-self.sag[i])
            speed=max(0.,(stretch-old)/DT)
            tensile=stretch*.53+min(.007,speed*.065)
            if tensile>.036 or stretch>.034:self.bond[i]=False
            self.draw[i]=stretch if self.bond[i] else 0.
            self.draw_force[i]=tensile if self.bond[i] else 0.
            self.adhesion_work[i]+=max(0.,self.draw[i]-old)*self.draw_force[i]

    def cheese_step(self,m,i,accel):
        h=m.cheese[i]
        R=m.rot[i]
        ori=m.pos[i]
        vel=m.vel[i]
        fold=m.fold[i]
        if abs(fold.q-m.fold_q[i])>1e-6 or abs(fold.v)>1e-6:
            fold.advance(m.fold_q[i])
        target=m.cheese_goal[i]
        top=SZ/2
        deep=m.slit[i]
        bottom=top-deep
        x=R.inv().apply(h.p-ori)
        can_fit=(deep>0. and not m.hinge_broken[i] and
                 ('cheese',i//2) in m.cuts and fold.q>3.115)
        aligned=abs(x[0])<.003 and abs(x[1])<.0013
        wedge=(can_fit and (target is not None or x[2]<top) and aligned and
               bottom-.00045<x[2]<top+.025 and R.as_matrix()[2,2]>.995)
        # The blade opens the mouth. As the folded bight enters, the curd
        # yields to the two plies. Compression of their sides supplies friction.
        blade=(m.mode==('slit',i) and m.load>0.)
        # Transverse dilation of the lips accommodates the compressed plies.
        film=2*FILLET*DEPTH/max(.013,self.ceiling[i])
        desired=(film+.00048 if wedge else 0.)
        if m.seated[i]:desired=film
        if blade:desired=max(desired,min(.0026,m.load*.00175))
        m.gap[i]+=(desired-m.gap[i])*.68
        self.support[i]=0.
        self.stock_support[i]=self.capacity[i]=self.lip_load[i]=0.
        self.pad_impulse[i]=0.
        self.crease_contact[i]=self.pulling[i]=self.approach[i]=0.
        m.press[i]=0.
        if not m.seated[i]:
            stop=COUNTER
            over_curd=abs(x[0])<.037 and abs(x[1])<SY/2 and x[2]>=bottom-.0005
            if over_curd:
                level=bottom if (can_fit and aligned and m.gap[i]>.9*film) else top
                stop=ori[2]+level
            # Opposing wet pads bound traction at the bight. Until closed,
            # gravity loads the worktop, never the remote tofu carrier.
            h.limit=min(.19,2.*.58*m.pad_load[i])
            prev=h.p.copy()
            h.advance(target,stop,stiffness=470.)
            self.pad_impulse[i]=h.impulse
            if over_curd:
                self.crease_contact[i]=h.reaction
                self.crease_work[i]+=h.reaction*max(0.,prev[2]-h.p[2])
            else:
                self.stock_support[i]=h.reaction
            # Swept separating planes include the entire 37 mm flat width,
            # both fillets and all intermediate points of the eight substeps.
            if abs(prev[1]-CHEESE[i,1])<1e-6 and abs(h.p[1]-CHEESE[i,1])<1e-6:
                self.rim_gap[i]=min(self.rim_gap[i],PLATE[1]-RIM_R-h.y_max-SWEEP)
                self.board_gap[i]=min(self.board_gap[i],h.y_min-SWEEP-BOARD[1]-.1095)
                self.pick_travel[i]=max(self.pick_travel[i],h.travel)
                self.pick_force[i]=max(self.pick_force[i],h.peak)
            x=R.inv().apply(h.p-ori)
            self.approach[i]=max(0., -h.v[2]) if x[2]<top and aligned else 0.
            # Both the strained contact length and the available opposed
            # lip area fall with engagement. A short slit can touch bottom
            # yet have insufficient friction to retain a 9 g half on a turn.
            engagement=np.clip((top-x[2])/(SZ*.5),0.,1.) if can_fit and aligned else 0.
            self.lip_load[i]=44.*min(film,m.gap[i])*engagement**2
            self.capacity[i]=2.*.61*self.lip_load[i]
            # Capture only on the actual lower stop with both lips engaged.
            if (can_fit and abs(x[0])<.002 and abs(x[1])<.00075 and
                abs(x[2]-bottom)<.00035 and m.gap[i]>.9*film and target is not None
                and h.reaction>.001 and self.capacity[i]>h.mass*9.81):
                self.crease[i]=x
                self.slip[i]=R.inv().apply(h.v-vel[:3]-np.cross(vel[3:],h.p-ori))
                m.seated[i]=True
        if m.seated[i]:
            x=self.crease[i]
            v=self.slip[i]
            engagement=np.clip((top-x[2])/(SZ*.5),0.,1.)
            normal=44.*min(film,m.gap[i])*engagement**2
            self.lip_load[i]=normal
            self.capacity[i]=2.*.61*normal
            pull=.47 if m.variant=='lost_filling' and m.probe==i else 0.
            self.pulling[i]=pull
            external=h.mass*R.inv().apply([0.,0.,-9.81]-accel)+[0.,0.,pull]
            # Coulomb stick/slip, with rigid lower floor and yielding moist lips.
            reaction=cap(-external-h.mass*v/DT,2*.61*normal)
            v+=(external+reaction)*(DT/h.mass)
            x+=v*DT
            if x[2]<bottom:
                reaction[2]-=min(0.,v[2])*h.mass/DT
                x[2]=bottom
                v[2]=max(0.,v[2])
            node_world(h,ori,R,vel,x,v)
            self.sliding_work[i]+=DT*abs(v@reaction)
            m.seated[i]=bool(can_fit and top>x[2] and abs(x[0])<.006 and
                             abs(x[1])<.00145 and x[2]>=bottom-.0002)
            if m.seated[i]:
                m.press[i]=normal
                self.support[i]=R.apply(reaction)
            elif pull:m.cheese_goal[i]=ori+[0.,-.076,.053]
        self.depth[i]=max(0.,min(deep,top-x[2])) if can_fit and abs(x[0])<.006 and abs(x[1])<.00145 else 0.

    def band_step(self,m,i,accel):
        h=m.nori[i]
        R=m.rot[i]
        ori=m.pos[i]
        vel=m.vel[i]
        goal=m.nori_goal[i]
        anchor=ori+R.apply(UNDER)
        wet=m.food.water[i]/63.75
        leading=m.wrap[i]
        trailing=self.far[i]
        self.seal_load[i]=0.
        # The two edge grips push the middle of the sheet against the measured
        # underside. Release the clamp once the wet seam carries the strip.
        if not m.seam[i]:
            if m.under[i] and goal is not None:
                goal=anchor+R.apply([0.,0.,.001])
            board=np.all(np.abs(h.p[:2]-BOARD[:2])<[.177,.109])
            h.advance(goal,BOARD[2]+FILM_SKIN if board else .92665,stiffness=550.)
            d=R.inv().apply(h.p-anchor)
            load=min(.025,max(0.,d[2])*21.) if m.under[i] else 0.
            self.bearing[i]=bool(load>.001 and np.linalg.norm(d[:2])<.0015 and
                                 abs(d[2])<.0025 and R.as_matrix()[2,2]>.99)
            if self.bearing[i]:
                # Non-penetration at the bottom, retain the tangential offset.
                self.preload[i]=load
                d[2]=0.
                self.tuck[i]=d
                self.slide[i]=0.
                node_world(h,ori,R,vel,UNDER+d,self.slide[i])
            else:self.preload[i]=0.
        else:
            # Friction of the wet band and seam shear must resist acceleration.
            v=self.slide[i]
            force=h.mass*R.inv().apply([0.,0.,-9.81]-accel)
            self.seal_load[i]=np.linalg.norm(force)
            hold=wet*m.overlap[i]*1.85
            v+=(force+cap(-force-h.mass*v/DT,hold))*(DT/h.mass)
            self.tuck[i]+=v*DT
            node_world(h,ori,R,vel,UNDER+self.tuck[i],v)
            self.bearing[i]=np.linalg.norm(self.tuck[i])<.0015
            self.preload[i]=0.
        freed=all(('nori',j) in m.cuts for j in range(3))
        q=m.wrap_q[i] if self.bearing[i] and freed else 0.
        # Park the second edge short of the shoulder until the first flap lies down.
        for bend,command in ((leading,q),(trailing,q if leading.q>3.107 else min(q,1.38))):
            if abs(bend.q-command)>1.e-7 or abs(bend.v)>1.e-7:
                bend.advance(command)
        a,h1=flap_contact(leading.q)
        b,h2=flap_contact(trailing.q)
        self.error[i]=np.linalg.norm(h.p-anchor)
        m.overlap[i]=max(0.,a+b-2*WRAP_W) if self.bearing[i] and max(h1,h2)<.00085 else 0.
        self.lap_force[i]=(max(0.,.00085-max(h1,h2))*39. if m.overlap[i]>0 and m.under[i] else 0.)
        m.seam[i]=bool(self.bearing[i] and m.overlap[i]>.008 and self.error[i]<.0016 and
                       wet>.35 and (m.seam[i] or self.lap_force[i]>.003))

    def observe(self):
        return dict(stock_reaction_N=self.stock_support,pad_impulse_Ns=self.pad_impulse,
                    pickup_rim_lower_bound_m=self.rim_gap,pickup_board_lower_bound_m=self.board_gap,
                    pickup_max_tick_m=self.pick_travel,pickup_peak_N=self.pick_force,
                    opposed_lip_N=self.lip_load,friction_capacity_N=self.capacity,
                    insertion_work_J=self.crease_work,
                    flow_ceiling_m=self.ceiling,meniscus_sag_m=self.sag,meniscus_halfwidth_m=self.end_width,
                    filling_indent_m=self.pinched,pan_limit_m=self.bottom_gap,pan_cheese_N=self.floor_load,
                    pan_compression_J=self.floor_work,plate_bridge=self.bond,cheese_extension_m=self.draw,
                    plate_tension_N=self.draw_force,extension_work_J=self.adhesion_work,
                    cheese_engagement_m=self.depth,crease_floor_N=self.crease_contact,
                    extraction_N=self.pulling,lip_reaction_N=self.support,
                    cheese_slip_work_J=self.sliding_work,strip_error_m=self.error,
                    underside_contact=self.bearing,strip_contact_N=self.preload,
                    second_angle_rad=[w.q for w in self.far],lap_normal_N=self.lap_force,
                    seam_shear_N=self.seal_load)
