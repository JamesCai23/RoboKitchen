"""Swept serrations on the four live rind interfaces, SI, 240 Hz."""
import numpy as np
from spec import BOARD, BOARD_STOP, BLADE_HALF, TIPS, SPINE, K, SIZE, H, G


def gaps(p, R):
    # Include both sides of the rolled sheet, even during yaw changes.
    z = p[2] - BOARD[2] - BLADE_HALF*abs(R[2,2])
    return z + min(TIPS @ R[2]), z + min(SPINE @ R[2])


class Trim:
    def __init__(self):
        self.cut = np.zeros((4,32,24),bool)
        self.bottom = np.zeros(4,bool)
        self.previous = None
        self.min_gap = np.full(4,np.inf)
        self.loads = np.zeros(4)
        self.k = K['serrated']
        self.reset_tick()

    def reset_tick(self):
        self.wood = self.work = self.samples = 0.
        self.force = np.zeros(3)
        self.fixt = np.zeros(3)
        self.contact = None
        self.gap = 1.

    def freed(self,j):
        return self.bottom[j] and self.cut[j].all()

    def substep(self,t,f,h,mass):
        k = self.k
        q,R,v = t.p[k],t.r[k],t.vel[k]
        # A unilateral velocity constraint on the actual closest point. The
        # bounded upward reaction removes only predicted travel into the board.
        if R[2,0]<.985 or np.any(abs(q[:2]-BOARD[:2])>[.10,.10]):
            self.previous=None
            return
        tips = q + TIPS @ R.T
        tips[:,2] -= BLADE_HALF*abs(R[2,2])
        low = tips[tips[:,2].argmin()]
        gap = low[2]-BOARD[2]
        self.gap = min(self.gap,gap)
        for j in range(4):
            i=8+j
            ax=j//2
            side=2*(j%2)-1
            # Local height and length measured at the moving strip's inner skin.
            if abs(R[1-ax,1])<.985:continue
            local=(tips-t.p[i]) @ t.r[i]
            off=local[:,ax]+side*SIZE[i,ax]/2
            if np.min(abs(off))>.0011:continue
            self.min_gap[j]=min(self.min_gap[j],gap)
            previous=local if self.previous is None or self.previous[0]!=j else self.previous[1]
            self.previous=(j,local)
            if self.freed(j):break
            length=SIZE[i,1-ax]
            line=((np.arange(24)+.5)/24-.5)*length
            dx=abs(line[:,None]-local[None,:,1-ax])
            a=dx.argmin(1)
            hit=(dx[np.arange(24),a]<=length/48)&(abs(off[a])<=.0011)
            z=local[a,2]+2*H
            z0=previous[a,2]+2*H
            floor=np.arange(32)[:,None]*H/8
            swept=hit & (floor<=np.maximum(z,z0)) & (floor+H/8>=np.minimum(z,z0))
            if not swept.any():break
            point=tips[a[swept.any(0)]].mean(0)
            rel=(v[:3]+np.cross(v[3:],point-q)
                 -t.vel[i,:3]-np.cross(t.vel[i,3:],point-t.p[i]))
            slide=rel @ R[:,1]
            # Yield load of the soft crumb and rind, with a sliding resistance.
            down=max(0.,-rel[2])
            load=.28*min(1.,down/.003)
            drag=-.125*np.tanh(slide/.021)
            force=drag*R[:,1]
            force[2]+=load
            work=max(0.,-float(force@rel)*h)
            if work<=1.e-8:break
            self.contact=j
            self.samples+=1
            self.force+=force/12
            self.work+=work
            self.loads[j]+=work
            f[k]+=force
            f[i]-=force
            # Side jaws hold the light offcut against drag, the board takes
            # normal load. The knife still sees the full opposing cutting force.
            clamp=np.clip(force[:2],-.14,.14)
            f[i,:2]+=clamp
            self.fixt[:2]+=clamp/12
            self.cut[j]|=swept
            if gap<=.00012 and swept[0].any():self.bottom[j]=True
            t.mat.cut[3+j]=self.cut[j].all(1)
            t.mat.cut_work[3+j]+=work
            t.mat.blade_work+=work
            t.mat.emit('scrape',work/.05)
            break
        vn=v[2]+np.cross(v[3:],low-q)[2]
        predicted=gap+h*(vn+h*(f[k,2]/mass-G))
        normal=min(6.,max(0.,(BOARD_STOP-predicted)*mass/(h*h)))
        f[k,2]+=normal
        self.wood+=normal/12
        t.mat.emit('steel_board',normal*abs(v[:3]@R[:,1])/12)

    def observe(self,t):
        tip,spine=gaps(t.p[self.k],t.r[self.k])
        return dict(tooth_board_m=tip,spine_board_m=spine,min_substep_m=min(tip,self.gap),
                    board_N=self.wood,edge=self.contact,loaded_steps=int(self.samples),
                    blade_force_N=self.force,jaw_force_N=self.fixt,work_J=self.work,
                    total_work_J=self.loads,cells=self.cut.sum((1,2)),bottom_cells=self.cut[:,0].sum(1),
                    at_board=self.bottom,detached=[self.freed(j) for j in range(4)])
