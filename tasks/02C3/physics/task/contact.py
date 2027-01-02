"""Local fork, cutter and coating contacts on the native guide. SI except for food grams."""
from .model import *
from .fold import Muscle

class Contacts:
    def flake_loins(self):
        # Eleven weak interfaces per fillet. Break only seams reached by loaded tines.
        self.tool='fork'
        for i,b in enumerate(self.fish):
            self.mark('fork_loin%d'%i)
            start=b.p+A(0,-.080,.014)
            self.approach(start)
            sites=seams(i)
            def scrape(u,dt):
                dx,dy,dz=self.d.p-b.p
                overlap=(.0115-dz)
                n=min(5.,max(0.,540*overlap)) if abs(dx)<.022 and abs(dy)<.080 else 0.
                work=.38*n*abs(self.d.v[1])
                weights=np.maximum(0,1-np.abs(dy-sites)/.010)
                self.joints[i]+=work*dt*weights/max(1.,weights.sum())
                self.drive_N=n
                self.scrape=work
                self.support_reaction={'cool':n}
                self.tool_contact=dict(fillet=i,position_m=self.d.p,engaged=np.flatnonzero(weights*n))
                return A(0,-.38*n*np.sign(self.d.v[1]),n)
            self.run(2.,lambda u:start+A(0,.16*u,-.009*clip(min(u,1-u)*18)),scrape,
                     (18,2,'flake','cool') if i==1 else None)
            self.support_reaction={}
            self.tool_contact={}
            self.transit(self.d.p+Z*.060)
        self.flaked=float(np.min(self.separation()))
        if self.flaked<.99:raise RuntimeError('unbroken cod membranes')
    def separation(self):
        strength=.0048+.038*(1-np.asarray(self.cod)[:,2])
        return np.minimum(1.,self.joints/strength[:,None])
    def incorporate(self):
        if any(not b.landed or m.dist(b.p[:2],POT[:2])>.085 for b in self.fish):
            raise RuntimeError('missing loin on mash')
        self.move('cod','food',source='mash')
        self.move('potato','food',source='root')
        self.move('salt','food',source='root')
        self.in_binder=True
        extras=sum(self.qty(k,'food') for k in self.lots if k not in ('cod','potato'))
        dressing=sum(self.bound.values())+sum(self.free.values())
        if abs(extras-dressing.sum())>1e-6:raise RuntimeError('missing dressing')
        self.move('black_pepper','food',source='fish')
        self.muscle=Muscle(self)
        for p in self.parts:
            p.flake=self.flaked
            p.T=[p.skin,p.skin]
            p.b.g+=dressing[p.i]
            p.b.normal=p.b.g*.00981
        for b in self.fish:
            b.g=b.normal=0.
            b.landed=False
    def portion(self):
        # Two full-width bench knife passes. The cutting edge spans both
        # seams on each axis. Sample depth and fracture work at 16 stations
        # per seam, including the outer corners, down to the pot floor.
        for axis in range(2):
            self.mark('portion_'+'xy'[axis])
            self.knife_axis=axis
            self.tool='cutter'
            start=POT+.059*Z
            self.approach(start)
            depth=self.kerf[axis]
            cost=self.cut_J[axis]
            tangent=1-axis
            def cut(u,dt):
                edge=self.d.p-POT
                below=self.seam_height[axis]-max(0.,edge[2])
                speed=max(0.,-self.d.v[2])
                sites=np.stack([self.parts[j].b.p[tangent]-POT[tangent]+np.linspace(-.0348,.0348,16)
                                for j in (0,1<<tangent)])
                aligned=(np.abs(sites-edge[tangent])<.078)&(abs(edge[axis])<.0012)
                ds=np.maximum(0.,below-depth)*aligned
                force=min(8.,4.9+8*speed) if np.any(ds) else 0.
                # Fracture energy density ~29 J/m2. Unused work compresses
                # the wet binder. Do not open unvisited or underloaded cells.
                cost[:]+=force*ds/32
                depth[:]=np.minimum(depth+ds,cost/(29*.070/16))
                load=min(11.,force+max(0.,-edge[2])*6000)
                self.drive_N=load
                self.scrape=force*speed
                self.support_reaction={'pot':load}
                self.split=float(np.min(self.kerf/self.seam_height))
                self.tool_contact=dict(axis=axis,edge=self.d.p,cut_N=force,fracture_J=cost.sum(),
                                       min_depth_m=depth.min(),total_depth_m=self.seam_height[axis])
                for p in self.parts:
                    j=(p.i>>tangent)&1
                    p.opening[axis]=2*HALF*np.min(depth[j]/self.seam_height[axis,j])
                return load*Z
            self.run(1.1,lambda u:start-Z*.0596*(.5-.5*m.cos(m.pi*u)),cut,
                     (10,2,'blade','divide') if axis==1 else None)
            self.run(.15,lambda u:start-Z*.0596,cut)
            if np.min(depth-self.seam_height[axis])< -1e-6:
                raise RuntimeError('blade failed to reach base of mixture')
            self.muscle.blade[axis]=self.d.p[axis]-POT[axis]
            if axis==1:self.muscle.divide(self)
            # Effective inertia while the other seam is still bonded.
            loose=np.bincount(self.muscle.zones(),self.muscle.g,minlength=4) if axis==0 else np.zeros(4)
            # The spring cheeks bear on newly exposed walls only. Their
            # opposed horizontal reactions cancel on the common guide.
            def wedge(u,dt):
                forces=[]
                for p in self.parts:
                    b=p.b
                    sign=2*((p.i>>axis)&1)-1
                    gap=sign*(b.p[axis]-POT[axis])-.035
                    distance=abs(self.d.p[axis]-POT[axis])
                    f=0.
                    if self.d.p[2]<POT[2]+.004 and distance<.0012:
                        f=min(2.2,max(0.,630*(.0053-gap)-10*sign*b.v[axis]))
                    mass=(b.g+loose[p.i])*.001
                    v=sign*b.v[axis]+dt*f/mass
                    b.v[axis]=sign*max(0.,v-.32*9.81*dt)
                    b.p[axis]+=b.v[axis]*dt
                    b.work+=dt*f*sign*b.v[axis]
                    b.shear=min(v*mass,.32*mass*9.81*dt)
                    forces.append(sign*f)
                self.tool_contact=dict(axis=axis,cheek_N=forces,limit_N=2.2,work_J=[p.b.work for p in self.parts])
                self.drive_N=sum(map(abs,forces))
                return -np.eye(3)[axis]*sum(forces)
            self.support_reaction={}
            self.run(.25,lambda u:POT+Z*.0002,wedge)
            self.transit(start)
            self.knife_axis=None
            self.tool_contact={}
        self.tool='park'
        gaps=self.gaps()
        if self.split<.999 or min(gaps)<.003:
            raise RuntimeError('portion still bonded or trapped '+str(gaps))
        self.run(.10,idle=True,shot=(0,2,'separated','divide'))
    def gaps(self):
        return [self.parts[i+2**a].b.p[a]-self.parts[i].b.p[a]-.070
                for a in (0,1) for i in range(4) if not i&(1<<a)]
    def charge(self,p,k,pos):
        # The broad pad is charged on the exposed bed before seating the cake.
        key=BREAD[k]
        self.mark('load_'+key+str(p.i))
        self.tool='face_pad'
        self.pad=(k,pos+ A(0,-.155,.14))
        self.approach(pos+Z*(bed_height(k,self.qty(key,'dish'))+.008))
        def load(u,dt):
            z=pos[2]+bed_height(k,self.qty(key,'dish'))
            n=min(5.,max(0.,(z-self.d.p[2])*1600)) if m.dist(self.d.p[:2],pos[:2])<.007 else 0.
            rate=(0. if k==1 and self.case=='dry' else [2.4,7.8,13.][k])*n
            take=self.move(key,'pad',min(rate*dt,CAP[k,1]*NS-self.qty(key,'pad')),'dish')
            self.drive_N=n
            self.support_reaction={['board','egg','sheet'][k]:n}
            self.tool_contact=dict(bed_z=z,uptake_g=take,face_pad_g=self.qty(key,'pad'))
            return Z*(n-self.qty(key,'pad')*.00981)
        self.run(.58,lambda u:pos+Z*(bed_height(k,self.qty(key,'dish'))+.008-.011*clip(5*u)),load)
        self.support_reaction={}
        self.tool_contact={}
        self.transit(pos+Z*.14)
        self.transit(self.pad[1])
        self.tool='park'
    def deposit(self,p,k,region,request,source):
        key=BREAD[k]
        available=self.qty(key,source)
        amount=np.minimum(np.maximum(0,CAP[k,region]-p.patch[k,region]),request)
        amount*=min(1.,available/max(1.e-12,amount.sum()))
        n=self.move(key,'food',amount.sum(),source)
        p.patch[k,region]+=amount
        p.coat[k]+=n
        p.b.g+=n
        for j in (0,1):
            portion=.5 if region==2 else int(j==region)
            if k:
                p.moisture[j,k-1]+=n*(.58 if k==1 else .174)*portion
                p.water[j]=float(p.moisture[j].sum())
            p.T[j]+=n*portion*(19.+2*(k!=1)-p.T[j])*[1.5,3.2,1.8][k]/(38+n*3.2)
        return n
    def seat(self,p,k,pos,dt,load=0.):
        # Compress the porous bed against the supported face. Its surface
        # descends with the mass left on the dish.
        b=p.b
        key=BREAD[k]
        z=pos[2]+bed_height(k,self.qty(key,'dish'))
        b.integrate(self.d,pos+Z*(z-pos[2]),b.angle,dt,p.strength(),0.)
        normal=b.normal+load if b.landed else 0.
        if normal and m.dist(b.p[:2],pos[:2])<.005 and b.p[2]-b.h<=z+.0001:
            wet=self.egg if k==1 and self.case!='dry' else float(k!=1)
            rate=wet*normal*dt*[1.7,5.2,8.][k]/NS
            self.deposit(p,k,0,rate,'dish')
        return normal
    def faces(self,p,k,pos):
        self.mark(BREAD[k]+'_face'+str(p.i))
        self.approach(self.pad[1])
        self.tool='face_pad'
        self.transit(pos+Z*.14)
        self.transit(pos+Z*.057)
        b=p.b
        def press(u,dt):
            penetration=b.p[2]+b.h-self.d.p[2]
            n=min(8.,1100*max(0.,penetration)) if m.dist(b.p[:2],self.d.p[:2])<.005 else 0.
            if k==0:
                p.press=clip(p.press+dt*max(0,n-1)*p.gel*.24)
                b.h=HALF-(HALF-.0125)*p.press
                b.halfwidth=.035+.014*p.press
            reaction=self.seat(p,k,pos,dt,n)
            uptake=self.deposit(p,k,1,n*dt*[1.1,4.,6.][k]/NS,'pad') if reaction>0 else 0.
            self.support_reaction={['board','egg','sheet'][k]:n}
            self.tool_contact=dict(face_N=n,bed_N=reaction,transfer_g=uptake,pad_g=self.qty(BREAD[k],'pad'))
            self.drive_N=n
            self.scrape=n*.18*abs(self.d.v[2])
            return Z*(n-.00981*self.qty(BREAD[k],'pad'))
        self.run(1.6 if not k else .95,
                 lambda u:pos+Z*(bed_height(k,self.qty(BREAD[k],'dish'))+2*b.h+.017-.023*clip(5*u)),press)
        self.tool_contact={}
        self.support_reaction={}
        self.transit(pos+.11*Z)
        self.tool='park'
        self.pad=None
        if k==0 and p.press<.985:raise RuntimeError('insufficient shaping pressure')
    def roll(self,p,k,pos):
        key=BREAD[k]
        self.mark(key+'_edge'+str(p.i))
        self.tool='roller'
        self.roller=(k,p.i,pos)
        self.roller_w=self.roller_a=0.
        # A vertical nap roller follows the side. Its foot replenishes by
        # contact with the actual layer. Friction drives spin, not the clock.
        def path(u):
            a=(u*1.105-.0525)*2*m.pi
            return pos+A(.0552*m.cos(a),.0552*m.sin(a),.000012)
        self.approach(path(0))
        patches=NORMALS*rim_radius(p.i,PHI)[:,None]
        def roll_contact(u,dt):
            b=p.b
            self.seat(p,k,pos,dt)
            xy=self.d.p[:2]-b.p[:2]
            d=float(xy@xy)**.5
            radial=xy/max(1e-9,d)
            tangent=A(-radial[1],radial[0],0)
            a=m.atan2(xy[1],xy[0])
            depth=pos[2]+bed_height(k,self.qty(key,'dish'))-self.d.p[2]
            immersed=clip(depth/[.000045,.0007,.002][k])
            if d+ROLL>[.13,.067,.070][k]:immersed=0.
            wet=(self.egg if self.case!='dry' else 0.) if k==1 else 1.
            pickup=self.move(key,'roller',min(.36-self.qty(key,'roller'),dt*4.8*immersed*wet),'dish')
            overlap=max(0.,min(self.d.p[2]+.044,b.p[2]+b.h)-max(self.d.p[2],b.p[2]-b.h))
            pen=ROLL+rim_radius(p.i,a)-d
            normal=min(.82*b.normal,1.55,max(0.,pen*295))*clip(overlap/(2*b.h))
            speed=float(tangent@self.d.v)
            slip=speed-ROLL*self.roller_w
            # Implicit rolling friction, Coulomb-limited impulse, 16 g core.
            inertia=.016*.5*ROLL**2
            friction=float(np.clip(slip/(1/9.+dt*ROLL**2/inertia),-.55*normal,.55*normal))
            self.roller_w+=dt*(ROLL*friction-1.8e-6*self.roller_w)/inertia
            self.roller_a+=dt*self.roller_w
            local=np.maximum(0.,ROLL-np.linalg.norm(patches-xy,axis=1))
            local/=max(1e-9,local.sum())
            travel=local*abs(ROLL*self.roller_w)*dt
            p.edge_impulse[k]+=local*normal*dt
            p.edge_travel[k]+=travel
            delivered=self.deposit(p,k,2,travel*clip(normal/.25)*[12.,29.,48.][k],'roller')
            self.drive_N=normal
            self.scrape=abs(friction*slip)+.04*normal*abs(speed)
            self.tool_contact=dict(cake=p.i,key=key,roller_m=self.d.p,depth_m=depth,
                normal_N=normal,traction_N=friction,slip_m_s=slip,contact=np.flatnonzero(local),
                pickup_g=pickup,transfer_g=delivered,remaining_g=self.qty(key,'roller'),
                lateral_support_N=-normal*radial,available_friction_N=.88*b.normal)
            return A(*radial,0)*normal-tangent*friction-Z*self.qty(key,'roller')*.00981
        self.run(4.,path,roll_contact,(53,2,key+'_roll','rim'+str(k)) if p.i==0 else None)
        self.transit(self.d.p+Z*.088)
        self.tool='park'
        self.roller=None
        self.tool_contact={}
        self.check(p.edge_impulse[k].min()>0 and p.edge_travel[k].min()>0,key+' missed edge')
        if p.i==0 and k==2:self.run(.1,idle=True,shot=(0,2,'bound','rim2'))
