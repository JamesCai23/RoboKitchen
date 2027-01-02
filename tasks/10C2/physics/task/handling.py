"""Bending a finite-thickness sheet with a tack-limited edge grip. mm, N, s."""
from .mechanics import *

def bend(x,z,r,h,phi):
    # x runs from the outer edge into the stationary portion.  Inextensible
    # centreline, circular neutral axis, local thickness rotates with the sheet.
    hinge=.31*r
    length=1.61*h
    s=np.maximum(0.,hinge-x)
    arc=np.minimum(s,length)
    a=phi*arc/length
    straight=s-arc
    dx=arc*np.sinc(a/pi)
    dz=arc*(.5*a)*np.sinc(.5*a/pi)**2
    return (np.maximum(x,hinge)-dx-straight*np.cos(a)+(z-h*.5)*np.sin(a),
            h*.5+dz+straight*np.sin(a)+(z-h*.5)*np.cos(a))

class Handling:
    def flour_hands(self):
        # Retain a separate pinch from the same dust pot on the four fingertips.
        self.on('flour hands')
        hand=self.b['palm']
        fingers=self.b['fingers']
        pot=self.b[D]
        station=board+V(-121,28,92)
        yield from self.route(hand,station+40*Z)
        yield from self.drive(hand,station,19,a=pi)
        yield from self.route(fingers,pot.p+Z*54)
        def pinch(x,prev,dt):
            depth=pot.p[2]+pot.level()-x.p[2]
            if depth>0 and dist(x.p[:2],pot.p[:2])<7:
                x.lot+=take(pot.lot,min(dt*9*depth,max(0,1.1-mass(x.lot))))
                self.contact=max(self.contact,min(1.,depth*.6))
        yield from self.drive(fingers,pot.p+Z*3,12,stop=918,fn=pinch)
        yield from self.drive(fingers,pot.p+Z*3,6,stop=918,fn=pinch)
        pickup=mass(fingers.lot)
        assert pickup>1.09,pickup
        yield from self.route(fingers,station+V(0,-14,40))
        def rub(x,prev,dt):
            penetration=hand.p[2]+1.4-x.p[2]
            if penetration<=0 or dist(x.p[:2],hand.p[:2])>23:return
            pressure=min(2.,.88*penetration)
            slide=dist(prev[:2],x.p[:2])
            hand.lot+=take(x.lot,min(max(0,mass(x.lot)-.16),.034*pressure*slide))
            self.contact=max(self.contact,pressure)
            self.sound(1,pressure*slide*.0007,x.p)
        yield from self.drive(fingers,station+V(0,-14,-.5),8,fn=rub)
        self.mark('hands',6,station+Z*4,172,(.45,-1,.43))
        yield from self.drive(fingers,station+V(0,14,-.5),7,fn=rub)
        assert mass(hand.lot)>.88
        self.hand_issue=mass(hand.lot)
        self.event('hand dredge',pinch_g=pickup,pads_g=mass(hand.lot),fingers_g=mass(fingers.lot),pot_g=mass(pot.lot))
        yield from self.park(fingers)
        yield from self.drive(hand,station+Z*67,18)
    def fold_over(self):
        self.on('fold')
        hand=self.b['palm']
        ball=self.ball
        origin=ball.p
        volume=mass(ball.lot)*1000/.81
        yield from self.route(hand,origin+Z*112)
        # Open the rough heap before turning its edges. Preserve volume.
        def press(x,prev,dt):
            overlap=self.height+origin[2]-x.p[2]
            if overlap<=0:return
            force=min(17.,1.45*overlap)
            self.height-=min(overlap,max(0,force-.45)*dt*17)
            self.radius=sqrt(volume/(pi*self.height))
            self.contact=max(self.contact,force)
            self.sound(1,force*abs(prev[2]-x.p[2])*.00045,x.p)
        yield from self.drive(hand,origin+Z*41.5,15,fn=press)
        yield from self.drive(hand,origin+Z*112,9,fn=press)
        for turn,sign in enumerate((1,-1)):
            h,r=self.height,self.radius
            s=self.bend_state=Obj(phi=0.,omega=0.,dir=sign,press=0.,work=0.,peak=0.,grip=False)
            def point(a):
                x,z=bend(-.965*r,.27*h,r,h,a)
                return origin+V(sign*x,0,z)
            def pull(q,prev,dt):
                where=point(s.phi)
                gap=q.p-where
                if dist(q.p,where)<4:s.grip=True
                if not s.grip:return
                tangent=(point(s.phi+.001)-point(s.phi-.001))/.002
                arm=np.linalg.norm(tangent)
                # Compliant grip with bounded traction. Gravity acts on the
                # lifted fraction, dough resists bending and viscous strain.
                slip=gap@tangent/arm
                vel=q.v@tangent/arm-s.omega*arm
                tang=clamp(.85*slip+.008*vel,-9.,9.)
                normal=3.1+abs(tang)*.35
                torque=tang*arm-1.06*tangent[2]-.055*s.phi*arm
                s.omega+=dt*(torque-21*s.omega)/1.45
                s.phi=clamp(s.phi+dt*s.omega,0,pi)
                if s.phi in (0,pi):s.omega=0.
                force=hypot(normal,tang)
                self.contact=max(self.contact,force)
                s.peak=max(s.peak,force)
                s.work+=tang*(q.p-prev)@tangent/arm*.001
                q.v-=dt*tang*tangent/arm*1e6/q.weight()
                self.sound(1,abs(tang)*dist(prev,q.p)*.0003,where)
                if mass(hand.lot)>.04:
                    d=take(hand.lot,(mass(hand.lot)-.04)*normal*dt*.3)
                    ball.lot+=d
                    self.block.load+=mass(d)
                    self.hand_transfer+=mass(d)
            target=point(0)
            outside=V(-sign*37,0,0)
            yield from self.drive(hand,target+outside+Z*92,11,a=-sign*pi/2)
            yield from self.drive(hand,target+outside,11,a=-sign*pi/2)
            yield from self.drive(hand,target,8,a=-sign*pi/2,fn=pull)
            self.mark('turn'+str(turn+1),18,origin+Z*57,281,(.06,-1,.32))
            for j in range(1,9):
                a=j*pi/8
                yield from self.drive(hand,point(a),2,a=sign*(a-pi)*.5,fn=pull)
            yield from self.drive(hand,point(pi),4,fn=pull)
            assert s.grip and s.phi>2.96 and s.work>.025,(turn,s)
            # Compress the doubled stack. Plastic remeshing occurs only
            # after supported contact has closed the interlayer gap.
            def seal(q,prev,dt):
                gap=(2.025-s.press)*h+origin[2]-q.p[2]
                if gap<=0:return
                f=min(16.,1.4*gap)
                s.press=clamp(s.press+f*dt*19/h)
                self.sound(1,f*abs(prev[2]-q.p[2])*.00031,q.p)
                self.contact=max(self.contact,f)
            yield from self.drive(hand,origin+V(sign*.38*r,0,h-3),11,fn=seal)
            yield from self.drive(hand,origin+V(sign*.38*r,0,h-3),4,fn=seal)
            assert s.press>.985,(turn,s)
            self.fold+=1
            self.event('fold closed',turn=turn+1,angle_rad=s.phi,peak_N=s.peak,work_J=s.work,
                       direction=sign,seal=s.press,flour_to_dough_g=self.hand_transfer,
                       pad_residue_g=mass(hand.lot),edge=point(s.phi))
            self.bend_state=None
            yield from self.drive(hand,origin+Z*129,10)
        yield from self.park(hand)
        self.event('fold',height=self.height,radius=self.radius,folds=self.fold,center=origin.copy(),g=mass(ball.lot))
