"""Live fabric boundaries, native grocery reactions, and material-coordinate rendering."""
from pathlib import Path
import ctypes as ct
import subprocess
import numpy as np
from pxr import UsdGeom as G,UsdShade,Vt
from spec import *
ROWS,COLS=6,11
ACROSS=np.linspace(0.,1.,COLS)[None,:,None]
PRODUCE=EGGS+TOMATOES
BOUNDARIES=(*FOOD,'base','base_leaf','front0','front1','back0','back1')

def panel_data(side):
    sign=-1 if side=='left' else 1
    broad=side in ('front','back')
    points=[];anchors=[];links=[];st=[];faces=[]
    for j in range(ROWS):
        h=j/(ROWS-1)
        for i in range(COLS):
            u=i/(COLS-1)
            pleat=.006*math.sin(2*math.pi*u)**2*math.sin(math.pi*h)
            # A shallower forward dart leaves room for the broadest tomato
            # at reset. Both ends still meet the same floor and centre tape.
            if side=='right' and u<.5:pleat*=.72
            cross=(2*u-1)*DY-.009*(1.-abs(2*u-1))
            if broad:
                ysign=-1 if side=='front' else 1
                x=-ysign*(2*u-1)*DX
                tape=min(1.,abs(u-.20)/.085,abs(u-.80)/.085)
                gather=tape*(.0042*math.sin(3*math.pi*u+.8*h)+.0015*math.sin(7*math.pi*u))*math.sin(math.pi*u)*math.sin(math.pi*h)
                points.append(np.array(BASE)+[x,ysign*(DY+gather),.003+2*BAND*h])
            else:points.append(np.array(BASE)+[sign*(DX-pleat),cross,.003+2*BAND*h])
            # Sew straight to the native mass-bearing bones at each side and central gusset tape.
            if broad:
                if j==0:k='base_leaf' if side=='back' else 'base'
                elif j==ROWS-1 or i in (0,2,COLS-3,COLS-1):k=side+str(int(h>.5))
                else:k=None
            elif j==0:k='base_leaf' if u>.5 else 'base'
            elif i in (0,COLS-1):k=('front' if i==0 else 'back')+str(int(h>.5))
            elif i==COLS//2:k=side+str(int(h>.5))
            else:k=None
            if k and k not in links:links.append(k)
            anchors.append(links.index(k) if k else -1);st.append((.665+.285*u,.018+.535*h))
            if i and j:
                n=j*COLS+i;faces.extend([(n-COLS-1,n-COLS,n),(n-COLS-1,n,n-1)])
    return np.array(points),np.array(anchors,'i'),links,st,faces

def draw(s):
    from scene import mesh
    from appearance import uv
    for side in ('left','right'):
        p,_,_,st,faces=panel_data(side)
        g=mesh(s,path(side+'_gusset'),p,faces,UsdShade.Material.Get(s,'/World/looks/tote_cotton'))
        # Smooth the lighting, never shrink a collision face through its load.
        uv(g,st)
        g.CreateNormalsAttr().Set(normals(p,np.asarray(faces)))
        g.SetNormalsInterpolation('vertex')

def normals(points,faces):
    a,b,c=points[faces].transpose(1,0,2)
    area=np.cross(b-a,c-a)
    n=np.zeros_like(points)
    for j in range(3):np.add.at(n,faces[:,j],area)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-14)
    return Vt.Vec3fArray.FromNumpy(n.astype('f'))

def native():
    lib=Path(__file__).resolve().parents[1]/'gusset32.so'
    src=Path(__file__).with_name('gusset.cpp')
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
    dll=ct.CDLL(str(lib))
    ptr=ct.c_void_p
    dll.textile_create.argtypes=[ptr,ptr,ptr];dll.textile_create.restype=ptr
    dll.textile_step.argtypes=[ptr,ct.c_double]+[ptr]*8;dll.textile_step.restype=None
    dll.textile_fetch.argtypes=[ptr,ct.c_double]+[ptr]*4;dll.textile_fetch.restype=None
    dll.textile_destroy.argtypes=[ptr];dll.textile_destroy.restype=None
    return dll

class Gussets:
    def __init__(self,s,plant):
        self.dll=native();self.panels=[]
        self.floors=np.array([[*SLOT[:2],.1725,.1215,SLOT[2]+.012,SLOT[2]+.061,SLOT[2]+.014,.0045],[*BIN[:2],.1335,.0785,BIN[2]+.012,BIN[2]+.115,BIN[2]+.024,.0045]],'d')
        self.body=np.empty((len(BOUNDARIES),15),'d')
        # Enclose each asymmetric shell/cuticle in its own rotating frame.
        # A convex ellipsoid enclosing all vertices also encloses their faces.
        radii=[]
        for key in PRODUCE:
            rest=np.asarray(plant.skin_state[key][1],dtype='d')
            axes=np.abs(rest).max(0)
            radii.append(axes*np.linalg.norm(rest/axes,axis=1).max())
        self.radii=np.array(radii+[[.104,.039,.023],[.095,.036,.0165]]+[[DX,DY/2,.003]]*2+[[DX,.00175,.002]]*4)
        self.offsets=np.zeros((len(BOUNDARIES),3));self.offsets[10:12,2]=[.023,.0165]
        self.offsets[12:14,1]=[-DY/2,DY/2]
        self.offsets[14:,2]=BAND*.5-.002
        self.links=(*BOUNDARIES,'left0','left1','right0','right1')
        self.link_index={k:i for i,k in enumerate(self.links)}
        for side in ('left','right','front','back'):
            initial,anchor,links,_,faces=panel_data(side)
            triangles=np.asarray(faces);v=initial[triangles]
            face_mass=.120*np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
            nodal_mass=np.zeros(len(initial));np.add.at(nodal_mass,triangles.ravel(),np.repeat(face_mass/3,3))
            handle=self.dll.textile_create(initial.ctypes.data,anchor.ctypes.data,nodal_mass.ctypes.data)
            groups=[]
            from scipy.linalg import qr
            for i,key in enumerate(links):
                ids=np.flatnonzero(anchor==i);local=initial[ids]-plant.first[key]
                affine=np.c_[np.ones(len(ids)),local];rank=np.linalg.matrix_rank(affine,tol=1e-10)
                _,_,pivot=qr(affine.T,pivoting=True,mode='economic')
                sites=pivot[:rank];weights=np.linalg.lstsq(affine[sites].T,affine.T,rcond=1.e-11)[0]
                if np.max(abs(weights.T@affine[sites]-affine))>1e-8:raise ValueError('Unresolved sewn load sites '+key)
                groups.append((key,ids,local,sites,weights))
            cap=nodal_mass.reshape(ROWS,COLS)*1300.;conductance=[]
            for grid,step in ((cap,2*BAND/(ROWS-1)),(cap.T,2*(DX if side in ('front','back') else DY)/(COLS-1))):
                conductance.append(1.1e-7/step**2*2*grid[:-1]*grid[1:]/(grid[:-1]+grid[1:]))
            self.panels.append(dict(name=side,temperature=np.full(ROWS*COLS,21.),mass=nodal_mass,capacity=cap,conductance=conductance,handle=handle,mesh=G.Mesh.Get(s,path(side+'_gusset')) if side in ('left','right') else None,groups=groups,
                xyz=initial.copy(),bound=initial.copy(),forces=np.zeros_like(initial),reaction=np.zeros((len(BOUNDARIES),3)),
                moment=np.zeros((len(BOUNDARIES),3)),metrics=np.zeros(4+len(PRODUCE)),
                faces=triangles,gap=np.empty(len(PRODUCE))))
        self.fetch(plant,0.)
    def fetch(self,plant,dt):
        n=len(PRODUCE)
        self.body[:n,:3]=[plant.p[k] for k in PRODUCE]
        self.body[:n,3:12]=np.asarray([plant.axes[k] for k in PRODUCE]).reshape(n,9)
        self.body[:n,12:]=self.radii[:n]
        for panel in self.panels:
            self.dll.textile_fetch(panel['handle'],dt,self.body.ctypes.data,panel['xyz'].ctypes.data,
                                   panel['metrics'].ctypes.data,panel['gap'].ctypes.data)
    def measures(self):
        # Outward excursion relative to a chord between the two side seams
        # at each material height excludes motion of the bag as a whole.
        result={}
        for panel in self.panels:
            q=panel['xyz'].reshape(ROWS,COLS,3)
            bow=q-((1-ACROSS)*q[:,:1]+ACROSS*q[:,-1:])
            axis,sign={'left':(0,-1),'right':(0,1),'front':(1,-1),'back':(1,1)}[panel['name']]
            result[panel['name']]=dict(clearance_mm=(panel['gap']*1000).tolist(),
                normal_impulse_Ns=panel['metrics'][4:].tolist(),
                outward_mm=float(1000*(sign*bow[:,:,axis]).max()))
        return result
    def apply(self,plant):
        matrices=np.asarray([plant.axes[k] for k in self.links])
        rotations=matrices[:len(BOUNDARIES)]
        self.body[:,:3]=np.array([plant.p[k] for k in BOUNDARIES])+np.einsum('nij,nj->ni',rotations,self.offsets)
        self.body[:,3:12]=rotations.reshape(-1,9);self.body[:,12:]=self.radii
        for panel in self.panels:
            for k,ids,local,_,_ in panel['groups']:
                panel['bound'][ids]=local@matrices[self.link_index[k]].T+plant.p[k]
            arrays=[panel['bound'],self.body,self.floors,panel['xyz'],panel['forces'],panel['reaction'],panel['moment'],panel['metrics']]
            self.dll.textile_step(panel['handle'],plant.dt,*(a.ctypes.data for a in arrays))
            temperature=panel['temperature']
            grid=temperature.reshape(ROWS,COLS)
            # Through-thickness lumped canvas, in-plane diffusion with insulated cut edges.
            capacity=panel['capacity']
            heat=plant.dt*.045*(21.-grid)*capacity
            for axis,conductance in enumerate(panel['conductance']):
                a=grid if axis==0 else grid.T;h=heat if axis==0 else heat.T
                flux=np.diff(a,axis=0)*plant.dt*conductance
                h[:-1]+=flux;h[1:]-=flux
            grid+=heat/capacity
            for k,ids,_,sites,weights in panel['groups']:
                change=(plant.temperatures[k]-temperature[ids])*(1.-math.exp(-.14*plant.dt))
                temperature[ids]+=change
                plant.temperatures[k]-=float(change@panel['mass'][ids])/plant.mass_kg[k]
                fs=panel['forces'][ids];pts=panel['bound'][ids]
                # Affine material coordinates preserve force and moment at the
                # actual stitches, including the noncollinear reinforcement tape.
                for force,point in zip(weights@fs,pts[sites]):
                    plant.force(k,force,point,30.,'sewn gusset')
            # Skip exactly zero reactions without 18 separate dot calls.
            for i in np.flatnonzero(panel['reaction'].any(axis=1)):
                k=BOUNDARIES[i]
                force=panel['reaction'][i];f2=force@force
                if f2<1e-12:continue
                arm=np.cross(force,panel['moment'][i])/f2
                point=self.body[i,:3]+arm
                plant.force(k,force,point,20.,'gusset contact')
                if k in FOOD:
                    ix=np.argmin(np.linalg.norm(panel['xyz']-point,axis=1))
                    heat_J=.065*min(1.,np.sqrt(f2))*(plant.temperatures[k]-temperature[ix])*plant.dt
                    cell_capacity=panel['mass'][ix]*1300.
                    temperature[ix]+=heat_J/cell_capacity
                    plant.temperatures[k]-=heat_J/plant.skin_capacity[k]
            plant.temperatures[panel['name']+'_gusset']=float(temperature.mean())
    def display(self):
        for panel in self.panels:
            if panel['mesh'] is None:continue
            xyz=panel['xyz'].astype('f')
            if not np.array_equal(panel.get('published'),xyz):
                panel['mesh'].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
                panel['mesh'].GetNormalsAttr().Set(normals(xyz,panel['faces']))
                panel['published']=xyz
    def close(self):
        for p in self.panels:self.dll.textile_destroy(p['handle'])
        self.panels=[]
