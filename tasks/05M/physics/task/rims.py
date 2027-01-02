"""PhysX breakable rim sections. Both the shell and colliders have a matching joint."""
import math
import numpy as np
from pxr import Gf,Vt,Sdf,UsdGeom as U,UsdPhysics as P
from .spec import *

def closed_section(mesh,points,normals,skin,fracture):
    faces=[*skin,*fracture]
    corners=np.concatenate(faces).astype('i')
    counts=np.array([len(face) for face in faces],dtype='i')
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(corners))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    corner_normals=[normals[face] for face in skin]
    for face in fracture:
        patch=points[face].astype(float)
        normal=np.cross(patch-patch[0],np.roll(patch,-1,axis=0)-patch[0]).sum(0)
        normal/=np.linalg.norm(normal)
        corner_normals.append(np.tile(normal,(len(face),1)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.vstack(corner_normals).astype('f')))
    mesh.SetNormalsInterpolation('faceVarying')

def install(s,glass_contact):
    from .scene import bind
    from pxr import UsdShade as Sh
    from .surfaces import wedge,solid_properties,set_mass_properties
    for i,k in enumerate(BODIES[:2]):
        original=U.Mesh.Get(s,PATHS[k]+'/Tumbler');pts=np.array(original.GetPointsAttr().Get());normals=np.array(original.GetNormalsAttr().Get())
        corners=np.array(original.GetFaceVertexIndicesAttr().Get())
        counts=np.array(original.GetFaceVertexCountsAttr().Get())
        n=int(counts[-1]);assert counts[-2]==n and np.all(counts[:-2]==4)
        faces=corners[:-2*n].reshape(-1,4)
        centroid=pts[faces].mean(1)
        a=np.rad2deg(np.arctan2(centroid[:,1],centroid[:,0]))
        chip=(pts[faces,2].min(1)>=.0999)&(a>=-112.5)&(a<=-67.5)
        if not chip.any():raise ValueError('No top lip facets')
        selected=faces[chip]
        first=int(selected[:,0].min()//n);last=int(selected[:,0].max()//n+1)
        arc=sorted(set((selected[:,0]%n).tolist()))
        assert arc==list(range(arc[0],arc[-1]+1)) and arc[-1]<n-1
        fracture=[np.array([first*n+j+1,first*n+j,last*n+j,last*n+j+1]) for j in arc]
        section=np.arange(first,last+1)*n
        fracture.extend((section+arc[0],(section+arc[-1]+1)[::-1]))
        area=0.
        for face in fracture:
            patch=pts[face].astype(float)
            area+=np.linalg.norm(np.cross(patch[1:-1]-patch[0],patch[2:]-patch[0]),axis=1).sum()/2
        closed_section(original,pts,normals,[*faces[~chip],corners[-2*n:-n],corners[-n:]], [f[::-1] for f in fracture])
        root=U.Xform.Define(s,PATHS[k+'Lip'])
        # Shaft and chip share the original glass coordinate system at reset.
        root.AddTranslateOp().Set(Gf.Vec3d(*RESET[i]))
        P.RigidBodyAPI.Apply(root.GetPrim())
        ids=np.unique(selected)
        m=U.Mesh.Define(s,PATHS[k+'Lip']+'/Glass');m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts[ids]))
        closed_section(m,pts[ids],normals[ids],np.searchsorted(ids,selected),[np.searchsorted(ids,f) for f in fracture])
        m.CreateSubdivisionSchemeAttr('none')
        bind(m,Sh.Material.Get(s,'/World/WashLooks/TumblerGlass'))
        shaft=solid_properties(original);lip=solid_properties(m)
        chip_mass=MASS[i]*lip[0]/(shaft[0]+lip[0])
        set_mass_properties(U.Xform.Get(s,PATHS[k]),shaft,MASS[i]-chip_mass)
        set_mass_properties(root,lip,chip_mass)
        for j in [13,14]:
            main=U.Mesh.Get(s,PATHS[k]+f'/rim{j:02}')
            a=np.array(main.GetPointsAttr().Get());a[:,2]=np.minimum(a[:,2],.100);main.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(a))
            wedge(s,PATHS[k+'Lip']+'/Contact'+str(j),j*2*pi/18,pi/18,[(.0344,.1),(.03585,.1),(.036,.10355),(.0355,.104),(.0347,.104),(.0344,.1033)],glass_contact)
        joint=P.FixedJoint.Define(s,PATHS[k+'Lip']+'/Bond');joint.CreateBody0Rel().SetTargets([PATHS[k]]);joint.CreateBody1Rel().SetTargets([root.GetPath()])
        anchor=Gf.Vec3f(0,-.034,.100)
        joint.CreateLocalPos0Attr(anchor);joint.CreateLocalPos1Attr(anchor)
        joint.CreateBreakForceAttr(8.5);joint.CreateBreakTorqueAttr(.031)
        joint.GetPrim().CreateAttribute('wash:fractureAreaM2',Sdf.ValueTypeNames.Double).Set(float(area))

class RimBonds:
    """Brittle bond work from contact impulses and pre-impact point velocities."""
    def __init__(self,stage):
        self.bonds=[P.FixedJoint.Get(stage,PATHS[k+'Lip']+'/Bond') for k in BODIES[:2]]
        self.energy=[12.*b.GetPrim().GetAttribute('wash:fractureAreaM2').Get() for b in self.bonds]
        self.broken=np.zeros(2,bool);self.separated=np.zeros(2,bool)
        self.events=[]

    def update(self,L,previous_pose,previous_v,previous_w,native,contacts):
        self.events=[]
        for path,wall_ns in native:
            for i,bond in enumerate(self.bonds):
                if path==str(bond.GetPath()):
                    self.broken[i]=True
                    self.events.append(dict(glass=i,native_joint_break_ns=wall_ns))
        tensile=np.zeros(2);points=[None,None]
        actors=[];other_actors=[];signs=[];positions=[];normals=[];impulses=[]
        for a,b,ca,cb,pt,n,j,_ in contacts:
            impulse=abs(n[0]*j[0]+n[1]*j[1]+n[2]*j[2])
            if impulse<1.e-6:continue
            for actor,other,sign in ((a,b,1.),(b,a,-1.)):
                index=L.actor_indices.get(actor)
                if index not in (0,1,12,13):continue
                i=index if index<2 else index-12
                if self.broken[i] or other in (PATHS[BODIES[i]],PATHS[BODIES[i]+'Lip']):continue
                actors.append(index);other_actors.append(L.actor_indices.get(other,-1));signs.append(sign)
                positions.append(pt);normals.append(n);impulses.append(impulse)
        if actors:
            actor=np.asarray(actors);glass=actor%12
            xyz=np.asarray(positions);offset=xyz-L.p[glass,:3]
            local=np.einsum('ni,nij->nj',offset,L.axes[glass])
            arc=.035*np.arctan2(local[:,0],-local[:,1])
            fraction=.06*np.maximum(0.,1.-(arc/.030)**2)
            near=(local[:,2]>=.096)&(abs(np.hypot(local[:,0],local[:,1])-.035)<=.0045)&(fraction>0)
            if np.any(near):
                actor=actor[near];glass=glass[near];pos=xyz[near]
                relative=previous_v[actor]+np.cross(previous_w[actor],pos-previous_pose[actor,:3])
                target=np.asarray(other_actors)[near];moving=target>=0;k=target[moving]
                relative[moving]-=previous_v[k]+np.cross(previous_w[k],pos[moving]-previous_pose[k,:3])
                speed=-np.asarray(signs)[near]*np.einsum('ij,ij->i',np.asarray(normals)[near],relative)
                work=.5*np.asarray(impulses)[near]*np.maximum(0.,speed)*fraction[near]
                np.add.at(tensile,glass,work)
                for i in range(2):
                    ids=np.flatnonzero((glass==i)&(work>0))
                    if len(ids):points[i]=pos[ids[np.argmax(work[ids])]].tolist()
        for i in np.flatnonzero((tensile>=self.energy)&~self.broken):
            with self.stage_lock:
                self.bonds[i].CreateJointEnabledAttr().Set(False)
                L.sim.flush_changes()
            self.broken[i]=True
            self.events.append(dict(glass=int(i),fracture_work_J=float(tensile[i]),critical_J=self.energy[i],point=points[i]))
        gaps=[]
        for i in range(2):
            a=12+i;point=np.array([0.,-.034,.100])
            gap=np.linalg.norm((L.p[i,:3]+L.axes[i]@point)-(L.p[a,:3]+L.axes[a]@point))
            angle=(L.R[i].inv()*L.R[a]).magnitude()
            gaps.append([gap,angle])
            if self.broken[i] and gap>.005:self.separated[i]=True
        return gaps
