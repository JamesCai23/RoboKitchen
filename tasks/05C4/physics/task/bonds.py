"""05C4 mushroom interfaces. SI units throughout.

Each knife ligament spans a measured paired face (one side counted once).
A live reaction supplies its work. The dense-end web instead stores the
relative work of equal and opposite spring forces at the first stem ring.
"""
import numpy as np
from lens import MODEL, ROOT, names, rotation

class Network:
    def __init__(self):
        self.cuts = {}
        self.pending = None
        self.couples = []
        self.ends = np.array([names.index(f'E0{j}') for j in range(8)])
        self.links = []
        self.total = 0.
        self.done = False
        self.events = {}
        ids = {(n,g):j for j,(n,k,g) in enumerate(MODEL['info']) if g and n[0] in 'KE'}
        with np.load(ROOT/'surface.npz') as source:
            def connect(key,a,b,face):
                j = ids[face,key]
                p = source[str(j)][:,:3].astype(float)
                x,y,z = p[source['f'+str(j)]].transpose(1,0,2)
                areas = .5*np.linalg.norm(np.cross(y-x,z-x),axis=1)
                area = areas.sum()
                anchor = np.average((x+y+z)/3.,weights=areas,axis=0)
                # Estimated work per cut area, J/m2, with greater resistance
                # across the grain than along it. No elapsed-time criterion.
                gc = 16. if key=='cross' else 12. if key in ('trim','half') else 8.
                edge = dict(pair=[a,b],key=key,anchor_m=anchor.tolist(),area_m2=area,
                            critical_J=area*gc,work_J=0.,failed=False,swept=0.)
                cell = (names.index(a),names.index(b),edge)
                self.couples.append(cell)
                self.cuts.setdefault(key,[]).append((names.index(face),p,np.zeros(len(p),bool),edge))
            for j in range(6):
                connect('cross',f'K0{j}',f'K1{j}',f'K0{j}')
            for h in range(2):
                for j in range(1,6):
                    connect(f'k{h}{j}',f'K{h}{j-1}',f'K{h}{j}',f'K{h}{j}')
            for j in range(8):
                connect('trim','root',f'E0{j}',f'E0{j}')
                connect('half',f'E0{j}',f'E1{j}',f'E0{j}')
        for j,link in enumerate(MODEL['proximal']):
            anchor = np.mean(link['anchors_m'],axis=0)
            # Estimated hydrated bundle stiffness and opening at rupture.
            k = (4.45+.62*np.sin(j*2.18))*len(link['anchors_m'])
            delta = .00185+.00092*(.5+.5*np.cos(1.63*j+.7))
            self.links.append(dict(pair=[link['left'],link['right']],key='web'+str(j),
                anchor_m=anchor.tolist(),anchors_m=link['anchors_m'],k_N_m=k,critical_J=.5*k*delta**2,work_J=0.,
                tensile_J=0.,opening_m=0.,traction_N=[0.,0.,0.],
                peak_N=0.,extension_m=0.,failed=False))
        self.stiffness = np.array([e['k_N_m'] for e in self.links])
        self.D = np.diff(np.eye(8),axis=0)
        self.impulse = np.zeros((7,3))
        self.rigid_impulse = np.zeros((len(names),6))
        self.active = np.ones(7,bool)

    def groups(self, rigid=False):
        if self.done:return
        parent = {}
        def root(i):
            while parent[i]!=i:i=parent[i]
            return i
        def union(i,j):
            parent.setdefault(i,i)
            parent.setdefault(j,j)
            parent[root(j)] = root(i)
        for i,j,edge in self.couples:
            if not edge['failed']:union(i,j)
        if not rigid:
            for k,(i,j) in enumerate(zip(self.ends,self.ends[1:])):
                if self.active[k]:union(int(i),int(j))
        groups = {}
        for i in parent:groups.setdefault(root(i),[]).append(i)
        yield from (sorted(group) for group in groups.values())

    def pay(self,w,external_work):
        # Called after integration, before scheduling the next reaction.
        if self.pending is None:return
        key,loaded,weights = self.pending
        self.pending = None
        dissipated = max(0.,-external_work)
        if not dissipated:return
        w.damage[key] += dissipated
        for edge,fraction in zip(loaded,weights):
            edge['work_J'] += fraction*dissipated
            if edge['swept']==1. and edge['work_J']>=edge['critical_J']:
                edge['failed'] = True
                w.event('ligament_break',key,*edge['pair'],edge['work_J'],edge['critical_J'])
        w.event('seam_work',key,dissipated)
        w.sound('cut',w.pos('knife')[0],dissipated)
        if all(edge['failed'] for _,_,_,edge in self.cuts[key]):
            w.broken.add(key)
            w.event('fracture',key,w.damage[key],w.closure)
            w.sound('tap',w.pos('knife')[0],.3*w.damage[key])

    def contact(self,w,key,axis,feedback,draw,fall,depth,error):
        if self.pending is not None:return
        blade = w.pos('knife')
        R = rotation(*blade[3:])
        loaded = []
        # Same heel, curved toe and compressed cutting zone as sensor.cpp.
        compression = .0019 if key in ('trim','half') else .0038
        for i,points,swept,edge in self.cuts[key]:
            if edge['failed']:continue
            pose = w.q[i]
            dx,y,z = ((points@rotation(*pose[3:]).T+pose[:3]-blade[:3])@R).T
            inside = (np.abs(y)<.110) & (np.abs(dx)<(.021 if key.startswith('k') else .005))
            reach = z-.017*np.clip((y-.0484)/.0616,0,1)**2.1
            if not np.any(inside & (reach>=0.)):continue
            swept |= inside & (reach>=-compression)
            edge['swept'] = float(swept.mean())
            loaded.append(edge)
        if not loaded:return
        area = np.array([edge['area_m2'] for edge in loaded])
        full = sum(edge['area_m2'] for _,_,_,edge in self.cuts[key])
        force = (1.14 if key not in ('trim','half') else .98)*np.sqrt(area.sum()/full)
        i = names.index(loaded[0]['pair'][0])
        w.bevel = (key,i)
        self.pending = key,loaded,area/area.sum()
        w.event('edge',key,depth,error,draw,force,0.)
        if feedback is not None:
            feedback(key,i,axis,force,draw,fall)
        else:
            # Standalone component path, same impulse limit as the live blade.
            j = names.index('knife')
            from dynamics import dt,mass
            v = w.v[j,1-axis]
            w.v[j,1-axis] -= np.sign(v)*min(abs(v),force*dt/mass[j])
            self.pay(w,-force*(draw+.32*fall))

    def begin(self,w,mass,I):
        self.rigid_impulse.fill(0.)
        self.impulse.fill(0.)
        self.rigid = []
        for group in self.groups(rigid=True):
            weights = np.column_stack([mass[group]]*3+[I[group]]*3)
            self.rigid.append((group,weights,weights.sum(0)))
        self.free_base = 'trim' in w.broken and 'half' in w.broken
        self.opening = np.zeros((7,3))
        self.inverse = 1./mass[self.ends,None]

    def constrain(self,w,h):
        # Shared body origins are material coordinates. Solve the intact
        # six-DOF velocity constraints before drift, conserving momentum.
        for group,weights,total in self.rigid:
            velocity = w.v[group]
            common = (velocity*weights).sum(0)/total
            self.rigid_impulse[group] += weights*(common-velocity)
            w.v[group] = common
        if not self.free_base or not self.active.any():return
        # Implicit midpoint traction. D maps tuft motion to local extension.
        # A common lift or translation cannot drive damage.
        D = self.D
        gap = D@w.q[self.ends,:3]
        k = self.stiffness*self.active
        speed = w.v[self.ends,:3]
        system = np.eye(7)+.5*h*h*k[:,None]*(D@(self.inverse*D.T))
        traction = np.linalg.solve(system,k[:,None]*(gap+.5*h*(D@speed)))
        impulse = h*traction
        speed -= self.inverse*(D.T@impulse)
        w.v[self.ends,:3] = speed
        self.impulse += impulse
        self.opening = gap+h*(D@speed)
        work = (traction*(self.opening-gap)).sum(1)
        for j in np.flatnonzero(self.active):
            edge = self.links[j]
            edge['work_J'] = max(0.,edge['work_J']+work[j])
            edge['extension_m'] = np.linalg.norm(self.opening[j])
            edge['peak_N'] = max(edge['peak_N'],np.linalg.norm(traction[j]))
            # Only tensile work opens the mat. Shear and common motion
            # of the support are not eligible fracture energy.
            edge['opening_m']=float(max(0.,self.opening[j,1]))
            edge['tensile_J']=.5*edge['k_N_m']*edge['opening_m']**2
            edge['traction_N']=traction[j].tolist()
            if min(edge['work_J'],edge['tensile_J'])>=edge['critical_J']:
                edge['failed'] = True
                self.active[j] = False
                edge['rupture_tick']=w.t
                edge['rupture_substep']=self.substep
                self.total += edge['work_J']
                x = w.q[self.ends[j],0]+edge['anchor_m'][0]
                w.event('web_break',*edge['pair'],edge['extension_m'],edge['peak_N'],edge['work_J'],self.substep)
                w.sound('tear',x,edge['work_J'])
                w.fracture_samples[len(w.sounds)-1] = int(self.substep*h*48000)
        if not self.active.any():
            w.peel = self.total
            w.broken.add('tear')
            w.event('tear',self.opening[:,1].sum(),self.total)

    def finish(self,w):
        for j in range(7):
            if np.any(self.impulse[j]):
                w.event('web_impulse_Ns',*self.links[j]['pair'],self.impulse[j].tolist())
        for i in np.flatnonzero(np.linalg.norm(self.rigid_impulse,axis=1)>1.e-12):
            w.event('rigid_impulse',names[i],self.rigid_impulse[i].tolist())
        self.done = not self.active.any() and all(e['failed'] for _,_,e in self.couples)

    def deform(self,w,s):
        s[self.ends,20:26] = 0
        if not self.active.any():return
        # Stretch both halves to one meeting point while the web is intact.
        gap = (self.D@w.q[self.ends,:3])*.5*self.active[:,None]
        s[self.ends[:-1],20:23] = gap
        s[self.ends[1:],23:26] = -gap

    def observe(self):
        return [edge for i,j,edge in self.couples]+self.links
