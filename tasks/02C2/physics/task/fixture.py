import numpy as np
from process import DT

def limit(v,b):
    return v*min(1.,b/max(1e-12,np.linalg.norm(v)))

class Fixture:
    def forces(self,p):
        count=len(self.names);force=np.zeros((count,3),'f');torque=np.zeros_like(force);self.loads={}
        # The liquid ledger loses absorbed water. Carry that same weight on
        # the nests, both at first lift and after the fixture is removed.
        payload={n:p.f[n].sum()*.001 for n in self.names if n in p.f}
        payload.update({n:(f['lots'].sum()-f['dry'])*.001 for n,f in p.food.items()
                        if f['water'] or f['coat'] or f['soft'] or n.startswith('firm_tofu_')})
        for n,f in p.food.items():
            if f.get('submerged_ml',0.)>0:
                payload[n]=payload.get(n,0.)-f['submerged_ml']*.001
        for n,(goal,q) in self.targets.items():
            kg=self.k.kg[n];v=self.vel[n];dims=self.k.sizes[n];i=self.idx[n]
            direction=goal-self.pos[n]
            desired=limit(5.5*direction,.60)
            a=limit(15*(desired-v[:3]),20.)
            f=kg*(a+[0,0,9.81])
            # The wet cargo is supported by the vessel. Its applied weight and lift
            # compensation use the same live mass, including dissolved seasonings.
            load=payload.get(n,0.)
            f[2]+=9.81*load
            # Carry liquid inertia as well as weight. The equal and opposite
            # reaction acts on the rigid shell under the fixture.
            if n=='ladle':
                immersed=p.displaced.get('clean',0.)*.00981
                f+=load*a-[0.,0.,immersed]
            torque_err=(q*self.rot[n].inv()).as_rotvec()
            inertia=kg*np.array([dims[1]**2+dims[2]**2,dims[0]**2+dims[2]**2,dims[0]**2+dims[1]**2])/3
            R=self.rot[n].as_matrix()
            t=R@(inertia*(R.T@(90*torque_err-15*v[3:])))
            fmax=32*(kg+load);tmax=max(.001,130*max(inertia))
            f=limit(f,fmax);t=limit(t,tmax)
            self.loads[n]=dict(cargo_kg=load,N=f.tolist(),Nm=t.tolist(),at_m=self.pos[n].tolist(),limit_N=fmax,limit_Nm=tmax,dt_s=DT,
                               reaction_N=(-f).tolist(),work_J=float(DT*(f@v[:3]+t@v[3:])))
            self.work[n]+=self.loads[n]['work_J'];force[i]=f
            if n=='ladle':
                self.loads[n]['buoyancy_N']=immersed
                force[i]-=load*a-[0.,0.,immersed];self.loads[n]['fluid_reaction_N']=(-load*(a+[0,0,9.81])).tolist()
            torque[i]=t
        for n,kg in payload.items():
            if n in self.idx:force[self.idx[n],2]-=float(kg*9.81)
        return force,torque
