"""Contact and release on the hinged bread. Axes parallel to the dining frame."""
import numpy as np
import math
from . import pocket as pocket

class Assembly:
    def setup_pockets(self):
        self.bearings=[None]*4
        self.entry=np.zeros(4,bool)
        self.clamp=np.zeros(4)
        self.cap_layer=np.full(4,-1,int)
        self.cap_gap=np.zeros(4)
        self.cap_hand=np.zeros(4)
        self.side_held=np.zeros((6,4),bool)
        self.bed_load=np.zeros(4)
        self.margin=np.zeros(4)
        self.penetration=np.zeros(4)
        self.pinch=np.zeros(4)
        self.half_width=np.zeros(4)
        self.side_support=np.zeros((6,4))
        self.side_gap=np.full((6,4),0.)
        self.parent=[['free']*4 for _ in range(6)]
        self.first_touch=np.full((6,4),-1,int)
        self.bread_load=np.zeros(4)
        self.lid_hit=np.zeros(4)
        self.lid_stopped=np.zeros(4,bool)
        self.entry_load=np.zeros(4)
        self.release=np.full(4,-1,int)
        self.entered=np.full(4,-1,int)

    def mouth(self,g):
        x,y,z=self.pats[g]-pocket.origins[g]
        # Roll changes the thickness that can pass through the mouth.
        r=self.half_width[g]
        a=self.turn[g]
        h=self.height_pat*abs(math.cos(a))+r*abs(math.sin(a))
        floor=pocket.floor+pocket.bed*int(self.served[0,g])
        self.margin[g]=pocket.clearance(g,x,y,r)
        self.penetration[g]=y+r-pocket.front(g,x,self.lip[g],True)
        return x,y,z,h,floor

    def guide(self,g,old_y,m,h):
        p=self.pats[g]
        v=self.velocity[g]
        x,y,z,half,bottom=self.mouth(g)
        self.entry_load[g]=0.
        lip=pocket.front(g,x,self.lip[g],False)
        r=self.half_width[g]
        stop=lip-r
        headroom=pocket.floor+self.lip[g]-half
        if y<=stop:
            self.entry[g]=False
        if old_y<=stop<y:
            # A closed, narrow or misaligned entry produces a blocking impulse.
            self.entry[g]=(self.margin[g]>=0 and bottom+half<=z<=headroom)
            if self.entry[g]:self.entered[g]=self.tick
        if old_y<=stop<y and not self.entry[g] and z-half<pocket.floor+self.lip[g]:
            self.entry_load[g]=m*max(0.,v[1])/h
            v[1]=min(0.,v[1])
            p[1]=pocket.origins[g,1]+stop
        elif self.entry[g]:
            if z<bottom+half:
                self.bed_load[g]=m*max(0.,-v[2])/h
                p[2]=pocket.origins[g,2]+bottom+half
                v[2]=max(0.,v[2])
            if z>headroom and self.penetration[g]>0:
                self.entry_load[g]=m*max(0.,v[2])/h
                p[2]=pocket.origins[g,2]+headroom
                v[2]=min(0.,v[2])

    def in_bread(self,g):
        x,y,z,h,bottom=self.mouth(g)
        on_bread=(self.entry[g] and self.margin[g]>=0 and
                  y>pocket.front(g,x,0,False) and self.penetration[g]>self.half_width[g]*.5)
        return on_bread,bottom,h

    def supported(self,g,inside,bottom,h):
        # in_bread was just evaluated for this contact. If the impulse
        # displaced the centre, refresh the lip measurements as before.
        z=self.pats[g,2]-pocket.origins[g,2]
        self.fill[g]=(inside and self.served[0,g] and self.support[g]=='pocket'
            and self.normal[g]>0 and not self.grip_on[g] and self.bond[g]>.46
            and abs(z-h-bottom)<.00015 and z+h<=pocket.floor+self.lip[g]+.0002
            and np.linalg.norm(self.velocity[g])<.002)
        if self.fill[g] and self.release[g]<0:self.release[g]=self.tick
        self.bed_load[g]=self.normal[g] if self.fill[g] else 0.

    def prop(self,g):
        # The spring reacts against material already in the mouth, never a success flag.
        height=.001
        if self.entry[g] and self.penetration[g]>0:
            x,y,z,h,bottom=self.mouth(g)
            height=max(height,z+h-pocket.floor)
        self.cap_layer[g]=-1
        for k in range(5):
            if not pocket.crossing(g,k,self.spos[k,g],self.lip[g]):continue
            top=self.spos[k,g,2]+pocket.up[k]-pocket.origins[g,2]-pocket.floor
            if top>height:
                height=top
                self.cap_layer[g]=k
        return height

    def close_lid(self,g,h,F):
        # Implicit unilateral stop at the newly advanced food position.
        # While a slice is constrained by the fingers they take the reaction.
        # As soon as it lands the lower layers bear it instead.
        stack=self.prop(g)
        old=self.lip[g]
        v=self.lv[g]
        speed=v+h*(F-48*(old-.001)-2.1*v)/.036
        gap=old+h*speed
        self.clamp[g]=self.cap_hand[g]=0.
        if gap<=stack:
            k=self.cap_layer[g]
            stop=self.sv[k,g,2] if k>=0 and not self.served[k,g] else 0.
            dv=max(0.,stop-speed)
            if k>=0 and not self.side_held[k,g] and self.side_support[k,g]<=0 and dv>0:
                # Between finger release and landing the lid and slice
                # share the impact. Limit displacement at the next layer.
                mass=self.side_mass[k,g]*.001
                share=.036/(mass+.036)
                fall=min(max(0.,self.side_gap[k,g]),share*(stack-gap))
                self.spos[k,g,2]-=fall
                self.side_gap[k,g]-=fall
                stack-=fall
                stop-=share*dv
                self.sv[k,g,2]=stop
                dv=stop-speed
            self.clamp[g]=.036*dv/h
            if k>=0 and self.side_held[k,g] and dv>0:
                self.cap_hand[g]=self.clamp[g]
                self.force('lid_backing'+str(g),self.spos[k,g],
                           np.array([0.,0.,self.cap_hand[g]]),self.sv[k,g],h)
            if not self.lid_stopped[g] and dv>.018:
                hit=.036*(dv-.018)
                self.lid_hit[g]+=hit
                self.impact+=hit
            gap=stack
            speed=max(speed,stop)
        self.lip[g]=gap
        self.lv[g]=speed
        self.cap_gap[g]=gap-stack
        self.lid_stopped[g]=self.clamp[g]>0.
        self.flex_J+=2.1*(gap-old)**2/h
        if F:self.force('pitta'+str(g),pocket.origins[g],np.array([0,0,F]),np.array([0,0,speed]),h)

    def bearing(self,g,k,xy,dish):
        # Test each load path at the current footprint. Olive pair and
        # pressed leaves bear directly on the lower leaflet. Use the
        # interior of the actual mouth, not a radius around a waypoint.
        if k==5:
            if np.linalg.norm(xy-dish[:2])<.019:return dish[2],'dish'
            return 0.,'table'
        b=pocket.origins[g]
        x,y=xy-b[:2]
        if not (abs(x)<.79*pocket.width[g] and
                pocket.front(g,x,0.,False)+.002<y<pocket.heel[g]-.032):
            return 0.,'table'
        bottom=b[2]+pocket.floor
        if k==0 or k==3:return bottom,'bread'
        if k==1:
            if (self.fill[g] and self.bed_load[g]>0 and
                np.linalg.norm(xy-self.pats[g,:2])<self.half_width[g]-.010):
                return self.pats[g,2]+self.height_pat,'patty'
        elif k in (2,4):
            parent=1 if k==2 else 2
            # Lowest cucumber disk bears on the salsa, folded onion
            # against the highest disk of the shingled slices.
            d=xy-self.spos[parent,g,:2]
            d[0]-=.019
            if self.side_support[parent,g]>0 and np.linalg.norm(d)<(.031 if k==2 else .016):
                return self.spos[parent,g,2]+pocket.up[parent],('salsa' if k==2 else 'cucumber')
        return bottom,'bread'

    def settle(self,g,k,p,v,m,h,dish):
        from .mill import contact
        plane,parent=self.bearing(g,k,p[:2],dish)
        level=plane+pocket.down[k]
        before=v[2]
        j=contact(p,v,level,h)
        if j>0 and self.side_support[k,g]==0 and before<-.022:
            self.impact+=(-before-.022)*m
        self.side_support[k,g]=j*m/h
        self.side_gap[k,g]=p[2]-level
        self.parent[k][g]=parent if j else 'free'
        good=parent==('bread','patty','salsa','bread','cucumber','dish')[k]
        self.served[k,g]=bool(good and j and np.linalg.norm(v)<.003)
        if self.served[k,g] and self.first_touch[k,g]<0:
            self.first_touch[k,g]=self.tick

    def rest_contacts(self,g,h,dish):
        # Valid only after all grips have ended, for a fully supported
        # stationary stack. Cache the support *geometry*, never a reaction.
        # The unilateral solve for each point with z == plane and v == 0
        # is exactly J/m = g*h. Recompute impulses at each substep; the
        # spring, moving patty weight and load propagation still run next.
        if (not self.fill[g] or self.bed_load[g]<=0 or not self.served[:,g].all()
                or self.sv[:,g].any() or not (self.side_support[:,g]>0).all()):
            return False
        pos=self.spos[:,g]
        key=(pos.tobytes(),self.pats[g].tobytes(),self.half_width[g],self.height_pat,
             dish.tobytes())
        if key!=self.bearings[g]:
            for k,parent in enumerate(('bread','patty','salsa','bread','cucumber','dish')):
                z,base=self.bearing(g,k,pos[k,:2],dish)
                if base!=parent or pos[k,2]!=z+pocket.down[k]:return False
            self.bearings[g]=key
        self.side_support[:,g]=(9.81*h)*(self.side_mass[:,g]*.001)/h
        self.side_gap[:,g]=0.
        return True

    def propagate(self,g):
        # Static and transient reactions move through the supported layers.
        # Preserve the source impulses separately from the accumulated loads.
        closed=np.flatnonzero(self.served[:5,g])
        if len(closed) and self.clamp[g]>0:
            top=self.spos[closed,g,2]+pocket.up[closed]
            if abs(top.max()-(pocket.origins[g,2]+pocket.floor+self.lip[g]))<.0002:
                self.side_support[closed[np.argmax(top)],g]+=self.clamp[g]
        for k,parent in ((4,2),(2,1)):
            if self.served[k,g]:self.side_support[parent,g]+=self.side_support[k,g]
        if self.fill[g]:
            self.bed_load[g]=self.normal[g]+(self.side_support[1,g] if self.served[1,g] else 0.)
            self.side_support[0,g]+=self.bed_load[g]
        self.bread_load[g]=sum(self.side_support[k,g] for k in (0,3) if self.served[k,g])

    def observations(self):
        from .mill import dip
        return dict(hummus_plate_world_m=self.world_origin+dip,smear_J=self.smear_work,drag_m=self.smear_path,bread_world_m=pocket.origins+self.world_origin,entered_tick=self.entered,
             release_tick=self.release,through_lip=self.entry,fold_margin_m=self.margin,
             depth_past_upper_lip_m=self.penetration,blocking_N=self.entry_load,
             bread_normal_N=self.bed_load,lid_reaction_N=self.clamp,lid_opening_N=self.pinch,
             sides_local_m=self.spos-pocket.origins[None],side_support_N=self.side_support,
             patty_local_m=None if self.pats is None else self.pats-pocket.origins,
             gripped=self.grip_on,side_held=self.side_held,first_contact_tick=self.first_touch,side_parent=self.parent,
             side_gap_m=self.side_gap,leaflet_N=self.bread_load,lid_hit_Ns=self.lid_hit,
             lid_layer=self.cap_layer,lid_free_m=self.cap_gap,hand_reaction_N=self.cap_hand)
