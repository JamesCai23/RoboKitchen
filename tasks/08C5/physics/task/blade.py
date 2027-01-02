"""Knife/parent contact in the measured board frame, SI units."""
import numpy as np
from scipy.spatial.transform import Rotation
from tissue import CENTER, anatomy
from kitchen import PREP, FOOD

class Blade:
    def __init__(self,k):
        self.edge=k.edge
        self.vertices=k.blade_vertices
        self.bottom=[]
        self.top=[]
        # Sample the actual common border of the skin and the two muscle meshes.
        y,b,t=anatomy(0.,np.linspace(-1.,1.,23))
        for tissue in k.tissues:
            x=np.full_like(y,-tissue.side*CENTER)
            self.bottom.append(np.c_[x,y,b])
            self.top.append(np.c_[x,y,t])
        # The undeformed material lattice used by score/halve is fixed
        # in each actor's local frame. Reproject it on every force solve.
        self.raw=[(np.dstack([v.xy,v.top]),v.top-v.bot) for v in k.tissues]
        self.work=0.
        import ctypes as ct,os
        fn=ct.CDLL(os.environ['CHART_LIB']).contact_depth
        fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7
        fn.restype=ct.c_double
        self.kernel=fn
        self.depth=np.empty_like(k.tissues[0].top,order='C')
        for local,thickness in self.raw:
            assert local.dtype==thickness.dtype==np.float64 and thickness.flags.c_contiguous
        self.reaction=0.
        self.clearance=None
        self.max_offset=None
        self.contact=None
        self.through=None

    def plane(self,m):
        axis=m.R['Left'][:,1]+m.R['Right'][:,1]
        yaw=np.arctan2(-axis[0],axis[1])
        basis=Rotation.from_euler('z',yaw).as_matrix()
        center=sum(m.pos[n]-t.side*CENTER*m.R[n][:,0]
                   for n,t in zip(FOOD,m.k.tissues))*.5
        center[2]=PREP[2]
        return center,basis

    def goal(self,m,center,basis,pitch,clearance):
        rot=basis@Rotation.from_euler('x',pitch).as_matrix()
        offset=(self.vertices@rot[2]).min()
        m.goals['Knife']=(center+[0,0,clearance-offset],rot)

    def apply(self,m,forces,dt):
        j=m.ix['Knife']
        o,rot=m.pos['Knife'],m.R['Knife']
        edge=self.edge@rot.T+o
        # Range along the board projection of the cutting edge, from heel to tip.
        axis=rot[:2,1].copy()
        axis/=np.linalg.norm(axis)
        lateral=np.array([axis[1],-axis[0]])
        span=(edge[:,:2]-o[:2])@axis
        def sample(points):
            rel=points[...,:2]-o[:2]
            along=rel@axis
            z=np.interp(along,span,edge[:,2],left=np.inf,right=np.inf)
            return rel@lateral,z
        heights=self.vertices@rot[2,:]
        low=int(np.argmin(heights))
        self.contact=o+rot@self.vertices[low]
        self.clearance=self.contact[2]-PREP[2]
        vx,vy=m.vel['Knife'][3:5]
        delta=self.contact-o
        speed=m.vel['Knife'][2]+(vx*delta[1]-vy*delta[0])
        on_board=np.all(np.abs(self.contact[:2]-PREP[:2])<[.233,.1025])
        self.reaction=float(np.clip(-8500*self.clearance-18*speed,0,10)) if on_board and self.clearance<.0001 else 0.
        forces[j,2]+=self.reaction
        load_sum=0.
        base=[];surface=[]
        for idx,(n,t) in enumerate(zip(FOOD,m.k.tissues)):
            i=m.ix[n]
            local,thickness=self.raw[idx]
            xyz=local@m.R[n].T+m.pos[n]
            depth=self.depth
            assert xyz.flags.c_contiguous and edge.flags.c_contiguous and span.flags.c_contiguous
            load=self.kernel(depth.size,len(span),xyz.ctypes.data,o.ctypes.data,axis.ctypes.data,
                         span.ctypes.data,edge.ctypes.data,thickness.ctypes.data,depth.ctypes.data)
            if m.op=='score':
                t.damage=np.maximum(t.damage,np.minimum(.6*depth,.008))

            forces[j,2]+=load
            forces[i,2]-=load
            load_sum+=load
            if m.op=='halve' and not m.fractured:
                base.append(self.bottom[idx]@m.R[n].T+m.pos[n])
                surface.append(self.top[idx]@m.R[n].T+m.pos[n])
        m.tool_load=load_sum+self.reaction
        if load_sum:
            # Positive cutting work from vertical advance and angular motion.
            delta=edge-o
            cut_speed=m.vel['Knife'][2]+(vx*delta[:,1]-vy*delta[:,0])
            work=load_sum*float(np.mean(np.maximum(0,-cut_speed)))*dt
            m.contact_work+=work
            if m.op=='halve':self.work+=work
        if m.op!='halve' or m.fractured:return
        lower=(base[0]+base[1])*.5
        upper=(surface[0]+surface[1])*.5
        distance,z=sample((lower+upper)*.5)
        self.max_offset=float(np.max(np.abs(distance)))
        # No cut credit outside the edge, outside the tissue or from earlier scores.
        contact=(abs(distance)<.0025)&(load_sum>0)
        damage=np.clip((upper[:,2]-z)/np.maximum(.001,upper[:,2]-lower[:,2]),0,1)
        m.seam=np.maximum(m.seam,damage*contact)
        if m.seam.min()>.91 and self.work>.003:
            m.fractured=True
            self.through=dict(simulation_s=m.t,edge_m=edge.copy(),seam_base_m=lower,
                              seam_top_m=upper,work_J=self.work,damage=m.seam.copy(),
                              board_gap_m=self.clearance,max_lateral_error_m=self.max_offset)
            print('FRACTURE',m.t,m.seam.min(),self.work,self.max_offset,flush=True)

    def summary(self):
        return dict(board_clearance_m=self.clearance,board_reaction_N=self.reaction,
                    lowest_vertex_m=self.contact,halve_work_J=self.work,
                    max_seam_offset_m=self.max_offset)
