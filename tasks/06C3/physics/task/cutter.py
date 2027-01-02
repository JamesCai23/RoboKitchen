"""Spring-mounted cross blades. SI coordinates relative to measured board."""
import numpy as np

# axis normal to edge, centreline, half span, free protrusion below carrier
EDGES=tuple((axis,(i-(count-1)/2)*pitch,span,extension)
            for axis,pitch,count,span,extensions in
            [(0,.053,4,.081,(.0038,.0022,.0031,.0015)),(1,.054,3,.106,(.001,.0026,.0034))]
            for i,extension in enumerate(extensions))
def edge_z(s,extension):
    return max(s.b[10,2],s.b[28,2]-extension)

class Cutter:
    def __init__(self,s):
        self.children=np.flatnonzero(s.kind==1).reshape(-1,4)
        p=s.p[self.children]
        self.centre=p[:,:,1:3].mean(axis=1)
        self.radius=p[:,0,7]/.493
        # Sample two opposing radial seams in each axis through the attached
        # foot, junction and cap. Each site's longest chord ends at the board.
        radial=np.array([-.89,-.69,-.46,-.23,0.,.23,.46,.69,.89])
        top=np.interp(abs(radial),[0,.23,.39,.56,.71,.83,.94,1],[.815,.795,.76,.69,.595,.47,.28,-.04])
        low=np.interp(abs(radial),[0,.24,.32,.40,.59,.79,.91],[-.78,-.78,-.16,-.09,-.15,-.23,-.25])
        self.offset=self.radius[:,None]*radial
        self.high=self.radius[:,None]*(top+.78)
        self.low=self.radius[:,None]*(low+.78)
        self.length=self.high-self.low
        self.depth=np.zeros((12,2,len(radial)))
        self.work=np.zeros((12,2))
        self.release=np.full(12,-1)
        self.peak=0.
    def step(self,s,substep,dt):
        origin=s.b[28,:3]-s.b[10,:3]
        force=0.;energy=0.
        for axis,cross,span,extension in EDGES:
            normal=abs(self.centre[:,axis]-origin[axis]-cross)
            along=self.centre[:,1-axis,None]+self.offset-origin[1-axis]
            hit=(normal[:,None]<=.00013)&(abs(along)<=span)
            edge=edge_z(s,extension)-s.b[10,2]
            depth=self.depth[:,axis]
            delta=np.where(hit,np.maximum(0,np.minimum(self.length,self.high-edge)-depth),0.)
            # N per radial site. The fibrous stem resists more than the porous cap.
            resistance=np.where(edge<.57*self.radius[:,None],.16,.071)
            work=delta*resistance
            self.work[:,axis]+=work.sum(axis=1)
            depth+=delta
            energy+=work.sum()
            force+=np.sum((delta>0)*resistance)
            if edge<=1.e-8:
                force+=min(2.,max(0,extension-origin[2])*510)
        free=np.all(self.depth>=self.length[:,None,:]-1.e-8,axis=(1,2))&(self.release<0)
        for n in np.flatnonzero(free):
            ids=self.children[n]
            self.release[n]=12*s.tick+substep+1
            # Release only these four children. The passing bevel acts radially.
            s.p[ids,26]=0
            impulse=np.minimum(.00015,.07*self.work[n].sum())
            speed=impulse/(.001*s.p[ids,10])
            s.p[ids,4]=speed*np.cos(s.p[ids,9])
            s.p[ids,5]=speed*np.sin(s.p[ids,9])
        if force>0 or free.any():
            s.trace('blade',substep=substep,position=origin,load_N=force,work_J=energy,
                    progress=self.depth.sum(2)/self.length.sum(1)[:,None],separated=np.flatnonzero(free))
        self.peak=max(self.peak,force)
        s.sound[2]+=energy*27
        return force
