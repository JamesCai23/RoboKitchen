"""01C1 controller. Targets are load set points, never poses."""
import os, ctypes as C, subprocess, pathlib, math
import numpy as np
D=pathlib.Path(__file__).resolve().parent
cart=np.array([-1.421,-.623,.976])
names='pan jug dairy butter salt pepper egg_A egg_B cap_A cap_B whisk paddle toast'.split()
def bread_xy(x,y):
    return (.067*x*(1-.064*y**12-.045*np.exp(-((y-.43)/.13)**2)+.025*np.sin(5*y)),
            .073*y*(1-.085*x**12+.028*np.sin(4*x))+.0018*np.sin(x*3.5))

# Shared crumb boundary. The collision outline includes the waist and corners.
_a=np.linspace(-1,1,49)[:-1]
_one=np.ones_like(_a)
crust=np.column_stack(bread_xy(np.r_[_a,_one,-_a,-_one],np.r_[-_one,_a,_one,-_a]))

def over_slice(p,b):
    c,s=np.cos(b[6]),np.sin(b[6])
    xyz=p[:,:3]-b[:3]
    x,y,z=(xyz @ np.array([[c,0,s],[0,1,0],[-s,0,c]])).T
    inside=np.zeros(len(x),bool)
    for (x1,y1),(x2,y2) in zip(crust,np.roll(crust,-1,axis=0)):
        if y1!=y2:inside^=((y1>y)!=(y2>y)) & (x<x1+(x2-x1)*(y-y1)/(y2-y1))
    return inside & (z>.014) & (p[:,10]<0)
def compile_native():
    ext=D.parents[1]/'flow.so'
    if not ext.exists() or ext.stat().st_mtime<(D/'flow.cpp').stat().st_mtime:
        subprocess.run(['g++','-O3','-pthread','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(D/'flow.cpp'),'-o',str(ext)],check=True)
    return C.CDLL(str(ext))
initial=np.array([[0,0,0],[.503,.136,0],[.687,.159,0],[.61,-.025,0],[.622,.063,0],[.668,-.21,0],[.803,.214,.0228],[.87,.139,.0228],[.803,.214,.0228],[.87,.139,.0228],[.97,.052,0],[.273,.167,.003],[.9,-.155,0]],float)
masses=[.514,.147,.118,.032,.015,.015,.0032,.00335,.0032,.00335,.082,.062,.054]
class Run:
 def __init__(self,case='main'):
    self.lib=compile_native(); self.case=case
    self.b=np.zeros((13,22));self.b[:,:3]=initial
    self.b[:,8]=masses;self.b[:,9]=np.array(masses)*np.array([.072,.053,.032,.017,.014,.014,.017,.017,.017,.017,.12,.12,.039])**2
    self.b[:,10]=initial[:,2];self.s=np.zeros(72);self.s[1:4]=[22,22,27];self.tick=0
    p=[];rng=np.random.default_rng(26)
    for j,total,n,r,kind,T in [(6,57,153,.00384,0,14),(7,58.5,157,.00384,1,14),(2,90.9,240,.00387,2,8),(3,8,24,.00382,3,10),(4,.4,45,.001,4,22),(5,.2,84,.00083,5,22)]:
        a=np.indices((21,21,21)).reshape(3,-1).T.astype(float)-10
        a[:,0]+=.5*((a[:,1]+a[:,2])%2); a[:,1]+=.28*(a[:,2]%2)
        a*=2.02*r*np.array([1,.88,.83])
        a+=rng.uniform(-.09,.09,a.shape)*r
        if j>=6:
            rank=np.linalg.norm(a/[1.36,1,1],axis=1)
            x=a[np.argsort(rank)[:n]];yo=set(np.argsort(np.linalg.norm(x,axis=1))[:46])
        else:
            R=np.linalg.norm(a[:,:2],axis=1);inner=.031 if j==2 else .014
            rank=a[:,2]+R*.012+5*(R>inner-r)
            if j==3:rank=np.sum((a/[1.3,.9,1])**4,axis=1)
            if j in (4,5):rank=a[:,2]+R*.58+5*(R>inner-r)
            x=a[np.argsort(rank)[:n]];x[:,2]+=.003+r-x[:,2].min();yo=set()
        for k,pos in enumerate(x):
            p.append([*(initial[j]+pos),0.,0.,0.,T,total/n*.001,r,kind,j,0.,float(k in yo),float(j==2),float(j==3),0.,0.,0.,0.,0.])
    self.links=np.zeros((len(p),27));self.p=np.array(p);self.initial=self.p.copy()
    self.gel=np.zeros((len(p),7))  # soft, firm, nucleus ID, torn bonds, material xyz
    self.contact=np.zeros((12,len(p),8),np.float32)
    for i in np.flatnonzero((self.p[:,9]==3)|(self.p[:,12]>.99)):
        mask=(self.p[:i,9]==self.p[i,9])&((self.p[:i,12]>.99)|(self.p[i,9]==3))
        lengths=np.linalg.norm(self.p[:i,:3]-self.p[i,:3],axis=1)
        links=np.flatnonzero(mask&(lengths<.0104))[:13]
        self.links[i].view(np.int32)[0]=len(links)
        for k,j in enumerate(links):
            self.links[i].view(np.int32)[2+4*k]=j
            self.links[i,2+2*k]=lengths[j]
    self.cmd=np.zeros((2,13,7));self.cmd[:,:,:3]=initial
    self.cmd[:,:,5]=np.array(masses)*40;self.cmd[:,:,6]=self.b[:,9]*350
    self.cmd[:,6:10,5]=1.85;self.phase=[];self.segments=[]
    self.gas={0:0.}
 def step(self):
    self.tick+=1
    self.cmd[:]=self.controls[self.tick-1:self.tick+1]
    ptr=lambda x:C.c_void_p(x.ctypes.data)
    self.lib.advance(ptr(self.b),ptr(self.p),ptr(self.s),len(self.p),ptr(self.cmd),C.c_double(self.gas[self.tick]),ptr(self.links),ptr(self.gel),ptr(crust),len(crust),ptr(self.contact))
 def summary(self):
    p=self.p;f=p[:,9]<4
    mass=lambda mask:round(p[mask,7].sum()*1000,3)
    upper=over_slice(p,self.b[12]) if np.any((p[:,10]<0)&(np.abs(p[:,0]-self.b[12,0])<.08)) else np.zeros(len(p),bool)
    on_plate=(np.hypot(p[:,0]-.425,p[:,1]+.155)<.127)&(p[:,10]<0)
    served=np.array([mass(on_plate&(p[:,9]==j)) for j in range(6)])
    q=p[(p[:,9]<3)&(p[:,10]==0)]
    pan=[round(x,2) for x in self.s[1:3]]
    batch=p[p[:,9]<3]
    bread=self.b[12]
    dish_impulse=bread[20] if bread[2]==.009 and np.hypot(bread[0]-.425,bread[1]+.155)<.05 else 0.
    return dict(tick=self.tick,phase=self.phase[self.tick],shell=self.s[8:10].round(4).tolist(),salt_g=round(self.s[15]*1000,3),pepper_g=round(self.s[25]*1000,3),toast_absorbed_g=round(self.s[19]*1000,3),pan=pan,
        crumb_z_Ns=self.s[6],bread_plate_Ns=dish_impulse,direct_plate_Ns=self.s[7],
        wet_bread_g=bread[8]*1000,bread_inertia_kg_m2=bread[9],
        set_egg_cream=float(np.average(batch[:,11],weights=batch[:,7])),gel_links=int(self.s[12]-self.s[17]),broken=int(self.s[17]),nuclei=int(self.s[18]),first_gel_s=float(self.s[16]),
        over_toast_g=mass(upper&f),plate_by_origin_g=served.tolist(),max_v=np.linalg.norm(p[f,3:6],axis=1).max(),absorbed_butter_g=1000*self.s[28],explain_g=(p[:,7].sum()+p[:,16].sum()+self.s[19]-self.initial[:,7].sum())*1000,food={int(k):mass(f&(p[:,10]==k)) for k in np.unique(p[f,10])},
        mid=round(q[:,6].mean(),2) if len(q) else None, cooked=round(np.average(p[f,11],weights=p[f,7]),3),peak=round(p[:,6].max(),2), minT=round(p[f,6].min(),2), fold_m=round(p[:,19].sum(),4), brown=round(p[:,17].max(),4),vap_g=round(p[:,16].sum()*1000,4),mix_sd=round(p[p[:,9]<3,12].std(),4))
