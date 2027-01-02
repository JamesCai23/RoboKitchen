"""SI units. Mechanical rows have a floor origin. Particle coordinates are
relative to the containing support, or absolute during flight."""
import ctypes as ct, numpy as np, math, json, subprocess, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
ROOT=WORK.parent
keys='x y z angle vx vy vz omega gx gy gz ga held tare rx ry rim floor fx fy fz torque load reaction work T heat impact shear flow power type grip rest travel'.split()
pkeys='x y z vx vy vz on kind m m0 r h yaw roll b c t set brown vapour wet pressure joule roast grill slip flow turn spread tag side impact'.split()
S=0.7666
G=9.81
def vec(x):return np.array(x,float)
def save(path,q):Path(path).write_text(json.dumps(q,indent=1,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
def build():
    dst=WORK/'contact107.so'
    src=HERE/'contact.cpp'
    if not dst.exists() or dst.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-shared','-fPIC',str(src),'-o',str(dst)],check=True,timeout=45,env={**os.environ,'TMPDIR':str(HERE.parent)})
    lib=ct.CDLL(str(dst))
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    lib.tick.argtypes=[ptr,ct.c_int,ptr,ct.c_int,ptr,ct.c_int,ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr]
    lib.tick.restype=None
    return lib

class Model:
    def __init__(self):
        self.lib=build()
        self.rng=r=np.random.default_rng(405)
        self.names=[]; self.lots=[]; self.b=[]; self.p=[]
        def body(name,x,y,z,m,rx,ry,h,kind=0,T=21):
            a=np.zeros(len(keys)); a[:3]=a[8:11]=[x,y,z];a[13:18]=m,rx,ry,h,z
            a[25]=T;a[31]=kind;a[33]=z
            self.names.append(name);self.b.append(a)
        # 0=catch, 1=pot, 2=perforated insert, 3=frypan, 4=tray, 5,6=service
        body('catch',0,0,0,1,0,0,0)
        body('pot',1.784,-1.457,.990,.85,.102,.102,.091)
        body('colander',-.319,-1.917,S+.009,.266,.090,.090,.066)
        body('pan',1.784,-1.155,.990,.79,.119,.119,.041)
        body('tray',.437,-2.099,S+.005,.63,.113,.118,.033,1)
        for i in range(2):body('plate'+str(i),-.29+.323*i,-2.402,S+.008,.49,.148,.148,.016)
        body('board',.113,-1.966,S+.019,.46,.092,.117,0,1,6)
        body('greens',.308,-2.43,S+.008,.31,.115,.107,.038,1)
        body('leeks',-.119,-1.915,S+.008,.182,.087,.087,.060)
        body('jug',1.784,-.853,.990,.14,.034,.034,.085)
        for i,n in enumerate(['oil1','oil2','salt','pepper','garlic','cream','capers','chives','finishC','finishH']):
            body(n,-.36+i*.104,-2.202 if i<6 else -1.833,S+.005,.054,.033,.033,.045 if n=='cream' else .024)
        # nest two removable serving blades in the roasting tray
        for j in range(2):body('lift'+str(j),.437+(2*j-1)*.0565,-2.099,S+.0058,.076,.0563,.117,.0008,2)
        body('spatula',.643,-2.35,S+.002,.097,.025,.022,.004,3)
        body('spoon',.72,-2.35,S+.003,.063,.018,.027,.006,3)
        body('fingers',-.1,-2,S+.26,.018,.025,.025,0,4)
        body('finishC2',.643,-1.99,S+.005,.054,.033,.033,.024)
        body('finishH2',.722,-1.99,S+.005,.054,.033,.033,.024)
        def item(name,kind,on,m,x,y,z,radius,h,T=21):
            a=np.zeros(len(pkeys))
            a[:3]=x,y,z;a[6:13]=on,kind,m*.001,m*.001,radius,h,r.uniform(-math.pi,math.pi)
            a[14:17]=T; a[20]=1 if kind in (0,2,3,4,5,6) else .18
            a[29]=len(self.p)
            self.lots.append(name);self.p.append(a)
        # kind 0 water,1 tuber,2 allium,3 fish,4 salad,5 oil,6 cream,
        # 7 caper,8 chive,9 salt,10 pepper,11 garlic,12 hot water
        item('potato_water',0,1,750,0,0,0,.101,.023)
        masses=r.uniform(7.6,12.6,26);masses*=250/masses.sum()
        def spiral(i,n,R):
            a=i*2.39996; d=R*math.sqrt((i+.25)/n)
            return d*math.cos(a),d*math.sin(a)
        for i,m in enumerate(masses):
            rad=(m/1.08e6*1.5/math.pi)**(1/3)
            item('baby_potato',1,2,m,*spiral(i%18,18,.071),.016*(i//18),rad,rad*.95)
            self.p[-1][13]=math.pi*(i%3==0)
        for i in range(54):
            item('leek',2,9,2.4,*spiral(i%25,25,.068),.012*(i//25),r.uniform(.009,.014),r.uniform(.006,.010))
        for i,m in enumerate([149,153]):
            item('salmon_fillet',3,7,m,(2*i-1)*.039,(1-2*i)*.005,0,.026,.029+i*.001,5)
            self.p[-1][12]=.045*(1-2*i)
        for i in range(2):item('rocket',4,8,20,.052*(2*i-1),0,0,.045,.041,13)
        for name,k,on,m,N,rad,h in [('sauce_water',12,10,75,26,.006,.006),('olive_oil',5,11,13.65,23,.004,.004),('olive_oil',5,12,13.65,23,.004,.004),('salt',9,13,1,19,.0013,.001),('black_pepper',10,14,.2,17,.0009,.001),('garlic_clove',11,15,4.6,16,.003,.0035),('double_cream',6,16,69.3,34,.006,.006),('capers',7,17,10,17,.005,.007),('chives',8,18,3.1,26,.002,.003),('extra_capers',7,26,1.7,4,.0046,.006),('extra_chives',8,27,.575,9,.002,.003),('extra_capers',7,19,1.7,4,.0046,.006),('extra_chives',8,20,.575,9,.002,.003)]:
            for i in range(N):
                item(name,k,on,m/N,*spiral(i,N,.024),0,rad,h,9 if k==6 else 21)
        item('potato_water',13,2,0,0,0,0,.09,.001)
        self.b=np.array(self.b);self.p=np.array(self.p)
        self.home=self.b[:,:4].copy()
        self.u=np.zeros(36);self.u[0]=21;self.u[1]=21
        self.u[7:10]=-1
        self.u[30:32]=1. # minimum swept lip clearance in m, per blade
        self.k=0;self.elapsed=0.
        self.kinds=self.p[:,7].astype(int);self.fish=np.where(self.kinds==3)[0];self.rock=np.where(self.kinds==4)[0]
        # For stripping only. Source blade, -Y reach, underside and required
        # vertical separation from the fillet at the same projected contact.
        self.foot=np.zeros((len(self.p),4))
        self.strip=np.zeros((12,2,12))
        self.mode=np.zeros((len(self.p),11))
        self.pairs=np.zeros((0,6))
        self.loadpath=np.zeros((12,len(self.p),4))
        self.begin=self.p[:,8].copy()
        self.tick(1,0) # static contact equilibrium only
    def allocation(self):
        lots={}
        for name,s in json.loads((ROOT/'references/quantities.json').read_text())['lots'].items():
            m=self.begin[(np.array(self.lots)==name)&(self.begin>0)]*1000
            if name in ('garlic_clove','leek'):m=[sum(m)]
            lots[name]=dict(unit=s['unit'],issued=s['quantity'],asset='task/model.py#'+name,resolution='Film form, mass-normalized parcels. 15 ml tbsp, 5 ml tsp. Oil .91, cream .99, water 1 g/ml. Count and bulk masses inferred from geometry.',body_masses_g=list(m),total_g=sum(m))
        return dict(id='04C5',lots=lots)
    def tick(self,n,steps=12):
        self.lib.tick(self.b,len(self.b),self.p,len(self.p),self.u,n,steps,self.foot,self.strip,self.mode,self.pairs,len(self.pairs),self.loadpath)
        if steps:self.k+=1;self.elapsed+=n*.05
    def world(self,i):
        q=self.p[i];j=int(q[6]);return q[:3]+(self.b[j,:3] if j>0 else 0)
    def summary(self):
        p,b=self.p,self.b
        rim=dict(min_gap_m=[float(x) if n else None for x,n in zip(self.u[30:32],self.u[34:36])],
                 contact_Ns=self.u[32:34],overlap_substeps=self.u[34:36])
        def readings(k):
            a=p[self.kinds==k]
            return dict(bottom_core_top_C=a[:,14:17].mean(0),cold_core=a[:,15].min(),set=a[:,17].mean(),brown=a[:,18].mean(),g=1000*a[:,8].sum(),min_top=a[:,16].min(),supports={self.names[int(i)] if i>=0 else 'flight':int(sum(a[:,6]==i)) for i in np.unique(a[:,6])})
        return dict(rim=rim,tick=self.k,material_s=self.elapsed,oven_C=self.u[0],element_C=self.u[1],potato=readings(1),leek=readings(2),salmon=readings(3),fish_fields=p[self.fish],rocket=readings(4),tare_plus_N=b[:,23],food_N=b[:,22],pot_C=p[0,15],pan_C=b[3,25],tray_C=b[4,25],sauce_C=readings(6),grill_clearance_m=self.u[28],drained_kg=self.u[21],peak_N=self.u[22],tool_work_J=self.u[23],min_contact_z=self.u[29],mass_error_g=1000*abs(sum(p[:,8]+p[:,19]-self.begin)))
