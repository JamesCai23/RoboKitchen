"""Geometry of the two independent load-cell readouts and soiled cutting surface."""
import numpy as np
from pxr import UsdGeom as U,UsdShade as S,Gf,Sdf,Vt
from . import station as st,scene as sc
DIGITS=['abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg']
class Display:
    def __init__(self,s):
        self.prim={};self.last={};self.hold={}
        bright=sc.material(s,'LCDInk',(.025,.052,.041),.42)
        lamp=sc.material(s,'HoldLamp',(.13,.65,.27),.26)
        for i,L in enumerate('AB'):
            r='/World/Scale'+L+'/Display'
            self.hold[L]=sc.box(s,r+'/HoldLamp',(-.024,.005,.0022),(.003,.002,.00025),lamp).GetVisibilityAttr()
            for mode,y in [('Net',.009),('Tare',-.009)]:
                for d in range(3):
                    x=.018+(d-1)*.015
                    specs={'a':(0,.006,1),'b':(.0044,.003,0),'c':(.0044,-.003,0),'d':(0,-.006,1),
                           'e':(-.0044,-.003,0),'f':(-.0044,.003,0),'g':(0,0,1)}
                    for letter,(dx,dy,horizontal) in specs.items():
                        size=(.008,.0014,.00018) if horizontal else (.0014,.005,.00018)
                        g=sc.box(s,r+'/%sDigit%d%s'%(mode,d,letter),(x+dx,y+dy,.00215),size,bright)
                        self.prim[L,mode,d,letter]=g.GetVisibilityAttr()
        # Quantitative exudate transported on the board is rendered on the same measured cells.
        self.spots={};self.previous_soil={}
        ys,xs=np.mgrid[:15,:33]
        self.xy=np.column_stack((xs.ravel()/32*.318-.159,ys.ravel()/14*.137-.0685))
        t=np.arange(9)*2*np.pi/9
        rng=np.random.default_rng(41673)
        angles=t[None,:]+rng.uniform(0,2*np.pi,(len(self.xy),1))
        radii=rng.uniform(.84,1.12,angles.shape)
        self.outline=np.stack((1.12*radii*np.cos(angles),.81*radii*np.sin(angles)),axis=2)
        x=self.outline[:,:,0];y=self.outline[:,:,1]
        self.area=.5*np.sum(x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1),axis=1)
        indices=np.arange(len(self.xy))[:,None]*10+np.arange(9)[None,:]+1
        triangles=np.stack((np.broadcast_to(indices[:,:1]-1,indices.shape),indices,np.roll(indices,-1,axis=1)),axis=2)
        for L in 'AB':
            m=sc.material(s,'Juice'+L,(.48,.17,.14),.16,.01,.72)
            g=U.Mesh.Define(s,'/World/Mat/Juice'+L);S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
            dry=np.zeros((len(self.xy),10,3),'f')
            dry[:,:,:2]=self.xy[:,None,:];dry[:,:,2]=.00901
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(dry.reshape(-1,3)))
            g.CreateFaceVertexCountsAttr([3]*(len(self.xy)*9))
            g.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
            g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
            self.spots[L]=g
    def publish(self,p,weight):
        for i,L in enumerate('AB'):
            held=L in p.mass_read
            if self.last.get((L,'held'))!=held:
                self.hold[L].Set('inherited' if held else 'invisible');self.last[L,'held']=held
            net=p.mass_read[L] if held else weight[i]-p.tare.get(L,0.)
            for mode,value in [('Net',net),('Tare',p.tare.get(L,0.))]:
                key=(L,mode);n=int(np.clip(round(value),0,999))
                if self.last.get(key)==n:continue
                previous=str(self.last[key]).rjust(3) if key in self.last else None
                for d,char in enumerate(str(n).rjust(3)):
                    on=DIGITS[int(char)] if char!=' ' else ''
                    old=DIGITS[int(previous[d])] if previous is not None and previous[d]!=' ' else ''
                    for letter in 'abcdefg':
                        if previous is None or (letter in old)!=(letter in on):
                            self.prim[L,mode,d,letter].Set('inherited' if letter in on else 'invisible')
                self.last[key]=n
            mass=p.soil[i].ravel()
            if L in self.previous_soil and np.array_equal(mass,self.previous_soil[L]):continue
            self.previous_soil[L]=mass.copy()
            # A shallow sessile film at each physical cell, volume in cubic metres.
            radius=np.cbrt(3*mass*1e-6/(self.area*.058))
            pts=np.zeros((len(mass),10,3),'f')
            pts[:,:,:2]=self.xy[:,None,:]
            pts[:,1:,:2]+=self.outline*radius[:,None,None]
            pts[:,:,2]=.00901
            pts[:,0,2]+=.058*radius
            self.spots[L].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.reshape(-1,3)))
