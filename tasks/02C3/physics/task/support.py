"""Lift-out kitchen inserts. The food has unilateral underside contact only."""
from .model import *

def smooth(u):
    s=clip(u)
    return s*s*s*(10+s*(6*s-15))
def lift_tab(i,fish):
    return A(0,-.086,.017) if fish else A(.044*(2*(i%2)-1),0,.019)

class Support:
    def supported(self,i,end,fish=False):
        p=None if fish else self.parts[i]
        b=self.fish[i] if fish else p.b
        if fish and np.min(self.separation()[i])<.99:raise RuntimeError('unseparated muscle')
        if p and (self.split<.999 or p.press>0):raise RuntimeError('not a free quarter')
        deck=self.tongues if fish else self.leaves
        a=deck[i].copy()
        tab=lift_tab(i,fish)
        self.mark(('flake_into_pan' if fish else 'quarter')+str(i))
        self.tool='insert'
        self.lifter=(fish,i)
        self.approach(a+tab)
        self.run(.2,lambda u:a+tab)
        if m.dist(self.d.p,a+tab)>.0002:raise RuntimeError('tab out of reach')
        self.active=b
        self.pick_angle=0.
        mass=(b.g+(self.pepper_fish[i*12:i*12+12].sum() if fish else 0.))*.001
        offset_xy=b.p[:2]-a[:2]
        dest=end+Z*(.068 if fish else .00115)
        dest[:2]-=offset_xy
        radius=np.array([.0285,.084] if fish else [.0385,.0385])
        # Discretize the footprint in material coordinates. Compression is
        # benign. Shear and any weight not backed by the insert load the binder.
        grid=np.linspace(-.0345,.0345,9)
        footprint=np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2)
        footprint=footprint[np.linalg.norm(footprint,axis=1)<.044]
        if fish:footprint=np.column_stack((np.zeros(12),seams(i,centers=True)))
        def couple(dt):
            xyz=self.d.p-tab
            xyz[2]=max(xyz[2],dest[2] if m.dist(xyz[:2],dest[:2])<.02 else a[2])
            deck[i]=xyz
            return xyz
        def push(u,dt):
            xyz=couple(dt)
            rel=b.p[:2]-xyz[:2]
            backed=np.all(np.abs(footprint+rel+b.v[:2]*dt)<=radius,axis=1)
            fraction=float(backed.mean())
            # Impulse to close the normal gap. Negative impulses are impossible.
            vz=(xyz[2]+b.h-b.p[2])/dt
            n=min(6.*fraction,max(0.,mass*((vz-b.v[2])/dt+9.81)))
            want=mass*((offset_xy-rel)/dt-b.v[:2])/dt
            traction=unitcap(want,.41*n)
            reaction=A(*traction,n)
            shear=float(np.linalg.norm(traction))+mass*9.81*(1-fraction)
            if p:
                p.peak_shear_N=max(p.peak_shear_N,shear)
                p.peak_lift_N=max(p.peak_lift_N,n)
                b.damage+=max(0.,shear-p.strength())*dt*.8
            if fraction<.98 or (p and shear>p.strength()):raise RuntimeError('insufficient underside support '+str((fraction,shear,rel,xyz,b.v,self.d.v,n,want)))
            b.f=reaction
            b.v+=dt*(reaction/mass-9.81*Z)
            b.p+=dt*b.v
            b.work+=float(reaction@b.v)*dt
            b.normal=b.hit=0.
            b.landed=False
            b.shear=float(np.linalg.norm(traction))*dt
            self.drive_N=n
            self.tool_contact=dict(insert=i,top_m=xyz,tab_m=self.d.p,normal_N=n,traction_N=traction,
                        normal_limit_N=6.,backed=fraction,point_N=backed*n/backed.sum(),slip_m=b.p[:2]-xyz[:2]-offset_xy,
                        strength_N=p.strength() if p else None,shear_N=shear,jaws_N=b.jaw_N)
            return -reaction
        # Vertical extraction clears the 86 mm pan wall before translation.
        high=1.123
        self.run(.81,lambda u:a+tab+Z*(high-a[2])*smooth(u),push)
        def across(u):
            f=smooth(u)
            return tab+a+(dest-a)*f+Z*(high-a[2]-(dest[2]-a[2])*f)
        self.run(2.05 if fish else 1.55,across,push,
                 (14,2,'supported','lifted') if i==0 and not fish else
                 ((19,2,'loose','fishlift') if fish and i==1 else None))
        self.run(1.,lambda u:dest+tab+Z*(high-dest[2])*(1-smooth(u)),push)
        self.run(.2,lambda u:dest+tab,push)
        if fish:
            self.unload_loin(i,b,deck,tab,dest,end)
        else:
            self.unload_quarter(p,deck,tab,dest,end)
        if not b.landed or m.dist(b.p,end+Z*(b.h+(b.floor-end[2] if fish else 0)))>.002:
            raise RuntimeError('failed to release insert '+str(b.obs()))
        self.active=None
        self.support_reaction={}
        self.tool_contact={}
        last=self.d.p.copy()
        def clear(u,dt):
            deck[i]=self.d.p-tab
            return 0*Z
        self.run(.52,lambda u:last+.134*Z*smooth(u),clear)
        deck[i]=None
        self.tool='park'
        self.lifter=None

    def unload_quarter(self,p,deck,tab,dest,end):
        # A stationary sprung wiper retains the trailing food edge as the
        # thin insert withdraws. Its load is bounded by sliding friction.
        b=p.b
        mass=b.g*.001
        i=p.i
        direction=A(np.sign(tab[0]),0,0)
        def withdraw(u,dt):
            xyz=self.d.p-tab
            xyz[2]=max(end[2]+.001,xyz[2])
            deck[i]=xyz
            # Area-weighted compression between sheet and floured board.
            width=.070
            coverage=clip((.0385+width*.5-abs(xyz[0]-b.p[0]))/width)
            z=end[2]+(xyz[2]-end[2])*coverage
            n=min(6.,max(0.,mass*(9.81+((z+b.h-b.p[2])/dt-b.v[2])/dt)))
            up=n*coverage
            board=n-up
            slip=float((self.d.v-b.v)@direction)
            drag=min(.12*up,max(0.,slip*22))
            stop=min(.44,drag)
            b.f=Z*up+direction*drag
            b.v+=dt*((b.f+Z*board-direction*stop)/mass-9.81*Z)
            b.p+=dt*b.v
            b.normal=board
            b.landed=board>0
            b.hit=board*dt
            b.work+=float(b.f@b.v)*dt
            b.damage+=max(0.,drag-p.strength())*dt*.8
            p.peak_shear_N=max(p.peak_shear_N,drag)
            b.floor=end[2]
            self.drive_N=up
            self.scrape=drag*abs(slip)
            self.tool_contact=dict(insert=i,top_m=xyz,normal_N=up,board_N=board,backed=coverage,
                  wiper_m=end+.035*direction,wiper_N=-stop*direction,wiper_limit_N=.44,
                  shear_N=drag,strength_N=p.strength(),jaws_N=b.jaw_N)
            return -b.f
        finish=dest+tab+direction*.091
        self.run(.82,lambda u:dest+tab+direction*.091*smooth(u),withdraw,
                 (7,2,'withdraw','inside') if not i else None)
        self.run(.2,lambda u:finish,withdraw)
        if b.damage or abs(b.normal-b.g*.00981)>.003:raise RuntimeError('quarter still loaded')

    def unload_loin(self,i,b,deck,tab,dest,end):
        # Individual flakes drop off the slotted slide into the soft mash.
        # The stripping comb is held at the pan lip, above the free surface.
        ys=seams(i,centers=True)
        z=np.full(12,b.p[2])
        vz=np.full(12,b.v[2])
        y=b.p[1]+ys
        floor=POT[2]+self.bed.patch(b.p[0]-POT[0],y-POT[1])+b.h
        if min(floor)<POT[2]+b.h+.01:raise RuntimeError('no mash under slide')
        unit=(b.g*np.diff(np.r_[-.077,seams(i),.077])/.154+self.pepper_fish[12*i:12*i+12])*.001
        def draw(u,dt):
            xyz=self.d.p-tab
            deck[i]=xyz
            supported=y<xyz[1]+.084
            bottom=np.where(supported,xyz[2]+b.h,floor)
            impulse=np.maximum(0.,unit*((bottom-z)/dt-vz+dt*9.81))
            self.impact+=np.maximum(0,impulse[~supported]-unit[~supported]*dt*9.81).sum()
            vz[:]+=impulse/unit-9.81*dt
            z[:]+=dt*vz
            b.v[2]=np.average(vz,weights=unit)
            b.p[2]=np.average(z,weights=unit)
            self.drops[i]=z-b.p[2]
            b.normal=impulse[~supported].sum()/dt
            b.landed=b.normal>0
            up=impulse[supported].sum()/dt
            drag=min(.13*up,abs(self.d.v[1])*7)
            b.f=A(0,-drag,up)
            b.work+=float(b.f@self.d.v)*dt
            self.drive_N=up
            self.scrape=drag*abs(self.d.v[1])
            self.tool_contact=dict(insert=i,top_m=xyz,centers_z=z,normal_N=up,comb_N=drag,
                                   supported=supported,impact_Ns=impulse,bed_N=b.normal)
            return -b.f
        self.run(1.,lambda u:dest+tab-A(0,.178*smooth(u),0),draw,
                 (9,2,'drop','pot') if i==1 else None)
        self.run(.32,lambda u:dest+tab-A(0,.178,0),draw)
        if max(abs(z-floor))>1e-5:raise RuntimeError('flake on slide')
        b.floor=np.average(floor,weights=unit)-b.h

    def scoop(self):
        self.mark('sauce_spoon')
        self.tool='tablespoon'
        self.approach(SAUCE+A(0,-.025,.04))
        self.spoonful=dict(g=0.,C=self.temp['tartare'])
        def lift(u,dt):
            d=self.d
            x,y,z=d.p-SAUCE
            immersion=max(0.,cream_height(self.cream.g)-z)
            contact=abs(x)<.012 and abs(y)<.044 and z>.0008
            depth=min(.012,immersion) if contact else 0.
            # Swept cross-section of a rounded tablespoon of tartare.
            take=min(max(0.,18.-self.spoonful['g']),depth*.037*max(0.,d.v[1])*965000*dt)
            share=take/self.cream.g
            got=sum(self.move(k,'spoon',share*self.qty(k,'sauce'),'sauce') for k in SALS)
            self.spoonful['g']+=got
            self.cream.g-=got
            self.cream.normal=self.cream.g*.00981
            self.flow=got/dt
            fluid=depth*(A(0,-26*d.v[1],19-20*d.v[2]))
            self.support_reaction={'sauce':fluid[2]}
            self.scrape=abs(fluid[1]*d.v[1])
            self.drive_N=float(np.linalg.norm(fluid))
            self.tool_contact=dict(surface_m=SAUCE[2]+cream_height(self.cream.g),immersion_m=depth,
                transfer_g=got,spoon_g=self.spoonful['g'],reserve_g=self.cream.g)
            return fluid-Z*self.spoonful['g']*.00981
        self.run(1.25,lambda u:SAUCE+A(0,-.025+.050*smooth((u-.22)/.68),
                    .040-.036*smooth(u/.21)),lift,(12,2,'scoop','sauce'))
        if self.spoonful['g']<17.999:raise RuntimeError('short tablespoon')
        self.support_reaction={}
        z=POT+Z*.032
        def held(u,dt):
            self.tool_contact=dict(spoon_g=self.spoonful['g'],reserve_g=self.cream.g)
            return -Z*self.spoonful['g']*.00981
        for goal,duration in [(SAUCE+.215*Z,.75),(POT+.17*Z,1.45),(z+.018*Z,.65)]:
            start=self.d.p.copy()
            self.run(duration,lambda u:start+(goal-start)*smooth(u),held)
        def wipe(u,dt):
            overlap=max(0.,z[2]-self.d.p[2])
            n=min(3.,overlap*650) if m.dist(self.d.p[:2],z[:2])<.04 else 0.
            speed=abs(self.d.v[1])
            amt=min(self.spoonful['g'],n*dt*(11+300*speed))
            ratio=amt/max(1.e-12,self.spoonful['g'])
            g=0.
            for k in SALS:
                amount=self.move(k,'food',self.qty(k,'spoon')*ratio,'spoon')
                self.season_at(k,amount,(self.d.p-POT)[:2],self.spoonful['C'])
                g+=amount
            self.spoonful['g']-=g
            self.flow=g/dt
            self.drive_N=n
            self.scrape=.26*n*speed
            self.support_reaction={'pot':n}
            self.tool_contact=dict(spoon_g=self.spoonful['g'],reserve_g=self.cream.g,normal_N=n,transfer_g=g)
            return Z*(n-.00981*self.spoonful['g'])-A(0,.26*n*np.sign(self.d.v[1]),0)
        self.run(1.25,lambda u:z+A(0,.03*m.sin(6*u),.018-.022*smooth(4*u)),wipe)
        if self.spoonful['g']>.001:raise RuntimeError('sauce on spoon')
        self.transit(z+.13*Z,.42)
        self.tool_contact={}
        self.support_reaction={}
        self.spoonful=None
        self.tool='park'
