"""Local compliance and two opposing sleeve contacts, in parent material coordinates."""
from .orchard import *

def origins(t,ids):
    return t.p[ids]-np.einsum('...ij,...j->...i',t.rot[ids],t.C[ids])

def sleeve(t,i):
    """Actual cutting tip in the undeformed tissue frame."""
    b=22+i//10
    return (origins(t,b)-t.p[i])@t.rot[i]+t.C[i]

def profile(t,i,points):
    # Cold fruit retains part of the blade displacement. Only traversed tissue
    # retains a kerf. A following sleeve holds the compliant wall further open.
    f=i//10
    z=points[:,2]
    tip=sleeve(t,i)
    plug=i%10>=8
    stroke=t.damage[f,0]
    cut=np.ones_like(z) if t.severed[f,0] else np.clip((z-H[f]+stroke)/BEVEL,0.,1.)
    inside=np.linalg.norm(tip[:2])<WALL
    load=np.clip((z-tip[2])/BEVEL,0.,1.) if inside else np.zeros_like(z)
    load*=z<tip[2]+LENGTH
    xy=points[:,:2]
    r=np.linalg.norm(xy,axis=1)
    out=points.copy()
    if plug:
        # Paired seed-pocket walls move away from the 0.32 mm splitter.
        d=np.maximum(PLUG_SET*cut,WALL*load)
        split=(1 if i%10==8 else -1)*SPLIT
        out[:,1]+=split*np.maximum(.25*cut,np.clip(load*20,0,1))*np.clip(1-abs(xy[:,1])/.003,0,1)
        scale=(r-d*np.clip((r-.007)/.006,0,1))/np.maximum(1.e-12,np.linalg.norm(out[:,:2],axis=1))
        out[:,:2]*=(1+(scale-1)*np.clip((r-.005)/.002,0,1))[:,None]
    else:
        d=np.maximum(BORE_SET*cut,(WALL+.000025)*load)
        out[:,:2]*=(1+d*np.clip(1-(r-R)/.006,0,1)/r)[:,None]
    return out

class CoreContact:
    def __init__(self,t):
        self.grip={}
        self.relaxed=set()
        self.log=[]
        # Tight axis-aligned swept bounds for the upright assembled fruit.
        self.roof=[]
        self.radius=[]
        for f in range(2):
            xyz=np.concatenate([t.cloud[i]+t.C[i] for i in range(f*10,f*10+8)])
            self.roof.append(xyz[:,2].max())
            self.radius.append(np.linalg.norm(xyz[:,:2],axis=1).max())

    def act(self,t,F,tau,dt):
        # The two sleeves see a single transform snapshot per native fetch.
        centers=origins(t,slice(None))
        for f in range(2):
            b=22+f
            ids=slice(10*f+8,10*f+10)
            tip=centers[b]
            root=centers[ids]
            offset=tip-root
            eccentric=np.linalg.norm(offset[:,:2],axis=1)
            overlap=np.maximum(0,np.minimum(H[f],offset[:,2]+LENGTH)-np.maximum(0,offset[:,2]+BEVEL))
            # Integrate pressure on the two webs of the slotted sleeve.
            normal=17500*np.maximum(0,WALL-PLUG_SET-eccentric)*overlap/H[f]
            contact=normal[0]>0 and normal[1]>0
            board=t.support[ids.start]>.001 and t.support[ids.start+1]>.001 and max(abs(root[:,2]))<.0001
            seated=board and abs(root[:,:2]-[X[f],.119]).max()<.001
            if f in self.grip and (not contact or seated):
                reason='seat' if seated else 'lost'
                t.events.append([t.tick,t.sub,'ungrip',f,reason])
                del self.grip[f]
            if (f not in self.grip and not t.extracted[f] and t.severed[f,0] and contact
                    and overlap.min()>.94*H[f] and F[b,2]>t.mass[b]*9.81):
                # Capture the measured local transforms once, only on load reversal.
                rel=(t.p[ids]-t.p[b])@t.rot[b]
                orient=t.rot[b].T@t.rot[ids]
                self.grip[f]=(rel,orient)
                t.events.append([t.tick,t.sub,'grip',f,rel.tolist(),orient.tolist()])
            # A full sleeve can traverse the true bore. Lateral transfer needs
            # either overhead clearance or a wholly disjoint footprint.
            fruit=centers[10*f:10*f+8].mean(0)
            roof=fruit[2]+self.roof[f]
            vertical=root[:,2]-roof
            lateral=np.linalg.norm(root[:,:2]-fruit[:2],axis=1)-self.radius[f]-R
            axis=np.linalg.norm(tip[:2]-fruit[:2])
            if t.extracted[f] and np.maximum(vertical,lateral).min()<.001:
                raise RuntimeError(('core re-entry',t.tick,f,vertical,lateral))
            if not t.extracted[f] and t.severed[f,0] and axis>.00002:
                raise RuntimeError(('off-axis lift',t.tick,f,axis))
            if f in self.grip and not t.extracted[f] and min(vertical.min(),tip[2]-roof)>.002:
                t.extracted[f]=True
                t.events.append([t.tick,t.sub,'both clear',f,vertical.tolist()])
            # Carry the same relaxed mesh into later support and containment tests.
            if t.extracted[f] and f not in self.relaxed and not contact and offset[:,2].min()>H[f]:
                for i in range(10*f,10*f+10):
                    t.cloud[i]=profile(t,i,t.cloud[i]+t.C[i])-t.C[i]
                    t.contact_points[i]=profile(t,i,t.contact_points[i]+t.C[i])-t.C[i]
                self.relaxed.add(f)
            pull=np.zeros((2,3))
            correction=np.zeros_like(pull)
            if f in self.grip:
                rel,orient=self.grip[f]
                arm=rel@t.rot[b].T
                correction=t.p[b]+arm-t.p[ids]
                dv=t.v[b]+np.cross(t.om[b],arm)-t.v[ids] if t.om[b].any() else t.v[b]-t.v[ids]
                c=155**2*correction+230*dv
                # Equal and opposite friction, bounded by measured engagement.
                common=(F[b]-(t.mass[ids,None]*c).sum(0))/(t.mass[b]+t.mass[ids].sum())
                pull=(common+c)*t.mass[ids,None]
                cap=np.minimum(2.4,.5*normal)
                pull*=np.minimum(1,cap/(np.linalg.norm(pull,axis=1)+1.e-12))[:,None]
                target=t.rot[b]@orient
                err=0. if np.array_equal(target,t.rot[ids]) else Rot.from_matrix(target@t.rot[ids].transpose(0,2,1)).as_rotvec()
                couple=t.I[ids,None]*(3100*err+96*(t.om[b]-t.om[ids]))
                couple*=np.minimum(1,R*cap/(np.linalg.norm(couple,axis=1)+1.e-12))[:,None]
                tau[ids]+=couple
                tau[b]-=couple.sum(0)
            elif t.extracted[f] and contact:
                # Unloaded chuck. Wet sliding resistance is below plug weight.
                slip=t.v[b,2]-t.v[ids,2]
                pull[:,2]=.015*normal*np.tanh(slip/.012)
                work=pull[:,2]*slip*dt
                t.sound('rub',tip[0],work.sum())
                t.temp[ids,1]+=work*.5/(t.mass[ids]*930)
                t.temp[b,3]+=work.sum()*.5/(t.mass[b]*150)
            if f in self.grip or (t.extracted[f] and contact):
                F[ids]+=pull
                F[b]-=pull.sum(0)
                t.cut_load[f]+=np.linalg.norm(pull,axis=1).sum()
            # Wet sliding against the outer channel wall during axial removal.
            immersed=max(0.,min(H[f],H[f]+fruit[2]-tip[2]-BEVEL))
            if t.severed[f,0] and axis<WALL and immersed>0 and t.v[b,2]>0:
                drag=.38*immersed/H[f]*np.tanh(t.v[b,2]/.015)
                F[b,2]-=drag
                w=np.arange(f*10,f*10+8)
                F[w,2]+=drag/8
                t.cut_load[f]+=drag
                work=drag*t.v[b,2]*dt
                t.sound('rub',tip[0],work)
                t.temp[w,1]+=work*.5/(8*t.mass[w]*930)
                t.temp[b,3]+=work*.5/(t.mass[b]*150)
            # Every substep is retained, with the original 31-column layout.
            row=np.empty(31)
            row[:2]=t.tick*12+t.sub,f
            row[2:5]=tip
            row[5:11]=root.ravel()
            row[11:13]=overlap
            row[13:15]=normal
            row[15]=f in self.grip
            row[16:22]=pull.ravel()
            row[22:24]=np.linalg.norm(correction,axis=1)
            row[24:26]=vertical
            row[26:28]=lateral
            row[28:30]=t.support[ids]
            row[30]=t.extracted[f]
            self.log.append(row)
