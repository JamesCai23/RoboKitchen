"""Spoon, cup, and oil exchange at their shared metric boundaries."""
from vessels import *

class Oil:
    def __init__(self):
        self.plane=self.ratio=self.displaced=self.force=0.
        self.cup_angle=self.cup_speed=0.
        self.log=[]
        self.contact=[]
    def immerse(self,b,dt):
        from workflow import POT,SPOON,pool
        h=b.h
        p=b.p[SPOON]-b.p[POT]-pool
        v=b.v[SPOON]-b.v[POT]
        seated=(abs(p[0])+OX<WX and abs(p[1])+OY<WY and abs(b.tip)<.001)
        level,r,dv=contact_plane(h.pool,p[2],seated)
        buoy=dv*RHO*.00981
        drag=-.5*920*pi*OX*OY*r*r*v[2]*abs(v[2])
        self.force=buoy+drag
        z=level-p[2]-LIP
        self.plane,self.ratio,self.displaced=level,r,dv
        return p,z,v
    def uptake(self,b,dt):
        from workflow import POT,SPOON,pool
        h=b.h
        p,head,v=self.immerse(b,dt)
        flow=0.
        if self.ratio>0.:
            # Both conduction and entrainment require immersed metal.
            qj=.54*self.ratio*(h.poolT-h.steelT)*dt
            h.steelT+=qj/32.
            h.poolT-=qj/(2*h.pool)
            if head>0:
                # Weir inflow over the perimeter. Amount additionally bounded
                # by the liquid that can leave before uncovering the lip.
                gdot=.46*pi*(SX+SY)*RHO*sqrt(2*9.81)*head**1.5
                flow=max(0.,min(CAP-h.spoon,h.pool,gdot*dt,head*AREA*RHO))
                if flow>0:
                    h.spoonT=(h.spoon*h.spoonT+flow*h.poolT)/(h.spoon+flow)
                    b.v[SPOON]-=v*(flow*.001/(b.mass(SPOON)+flow*.001))
                    h.pool-=flow
                    h.spoon+=flow
                    b.scoop+=flow
                    b.audio[4]+=.012*flow
            datum=(b.p[POT]+pool)[2]
            self.contact.append(dict(t_s=b.time,tick=b.clock+1,dt_s=dt,lip_z_m=b.p[SPOON,2]+LIP,
                plane_z_m=datum+self.plane,head_m=head,displaced_m3=self.displaced,
                reaction_N=self.force,tray_reaction_N=-self.force,uptake_g=flow,pool_g=h.pool,
                spoon_g=h.spoon,spoon_weight_N=b.mass(SPOON)*9.81,pool_C=h.poolT,oil_C=h.spoonT,
                momentum_Ns=v*flow*.001))
            self.immerse(b,dt)
    def pour(self,b,kind,dt):
        from workflow import CUP,SPOON
        h=b.h
        is_cup=b.act==CUP
        if b.act not in [CUP,SPOON]:return
        a,v=(self.cup_angle,self.cup_speed) if is_cup else (b.tip,b.spinTip)
        g=h.reserve if is_cup else h.spoon
        if kind in ('drizzle','baste'):
            # Meter by commanding a tilt. Only displaced excess can spill.
            desired=(cup_tilt if is_cup else bowl_tilt)(max(0,b.initial_g-b.allow))
        else:desired=0.
        inertia=b.mass(b.act)*(.001 if is_cup else .0008)
        torque=np.clip(inertia*(1650*(desired-a)-78*v),-.054,.054)
        b.torque=max(b.torque,abs(torque))
        if b.holding==b.act:
            torque=b.grip_force(b.act,b.hand_force,torque,b.v[b.act],v)
        v+=torque*dt/inertia
        a=max(0.,min(1.57,a+dt*v))
        if is_cup:self.cup_angle,self.cup_speed=a,v
        else:b.tip,b.spinTip=a,v
        if g<1e-8 or a<=0:return
        retention=(cup_capacity if is_cup else bowl_capacity)(a)
        loss=max(0.,g-retention)
        if loss<1e-7:return
        if is_cup:
            h.reserve-=loss
            lip=lip_xyz(a,CX,CZ+CH)
        else:
            h.spoon-=loss
            lip=lip_xyz(a,SX,LIP)
        pos=b.p[b.act]+lip
        vel=b.v[b.act]+np.array([.041,0.,-.061])
        b.v[b.act]-=(vel-b.v[b.act])*(loss*.001/b.mass(b.act))
        b.drops.append([pos.copy(),vel.copy(),loss,21. if is_cup else h.spoonT,'drizzle' if is_cup else 'baste'])
        self.log.append(dict(tick=b.clock+1,t_s=b.time,source=b.act,angle_rad=a,lip_m=pos,g=loss,
                             remaining_g=g-loss,v_m_s=vel,torque_Nm=torque))
