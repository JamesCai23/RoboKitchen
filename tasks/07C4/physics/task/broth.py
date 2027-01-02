"""Conservative moving stream. Packets carry kg, m, m/s and temperature."""
import numpy as np
from scipy.spatial.transform import Rotation
from plan import BASE

def flow(st,dt,j,b,grain_mass):
    rot=Rotation.from_quat(j[3:])
    lips=rot.apply(st.lip)+j[:3]
    lip=lips[lips[:,2].argmin()]
    start=lip if st.prev_lip is None else st.prev_lip
    st.prev_lip=lip.copy()
    rate=0.
    if st.jug>1.e-10 and rot.as_matrix()[2,2]<.90:
        head=max(0.,st.jug_level(j)-lip[2])
        speed=np.sqrt(2*9.81*head)
        rate=.63*1000*.023*head*speed
        direction=lip[:2]-j[:2]
        launch=np.r_[direction*(.41*speed/max(np.linalg.norm(direction),1.e-7)),-.055]
    h=dt/24
    surface=st.bed_level(grain_mass)
    for n in range(24):
        if st.jug>0 and rate>0:
            dm=min(st.jug,rate*h)
            st.drops.append([start+(lip-start)*(n+.5)/24,launch.copy(),dm,st.jug_t])
            st.jug-=dm;st.flow+=dm/dt
        wet=[]
        for pos,v,m,T in st.drops:
            pos+=v*h
            pos[2]-=4.905*h*h
            v[2]-=9.81*h
            r=np.linalg.norm(pos[:2]-b[:2])
            if pos[2]<=b[2]+surface and r<=.071+.061*(surface-.004)/.080:
                st.pool_t=(st.pool*st.pool_t+m*T)/(st.pool+m)
                st.pool+=m;st.hit+=m
                st.hydro[:3]+=m*v/dt
                st.hydro[3:6]+=m*(pos-BASE)
            elif pos[2]<.928:st.spill+=m
            else:wet.append([pos,v,m,T])
        st.drops=wet
    if st.hit:st.hydro[3:6]/=st.hit
    st.attached=st.flow>0 and st.jug>0

def draw(st):
    from pxr import Vt
    mesh=st.stream
    if not st.drops:
        mesh.MakeInvisible()
        return
    vertices=[];faces=[]
    angles=np.arange(18)*(2*np.pi/18)
    # Reconstruct packet boundaries and cross-sections with volume m/rho.
    # Split a trailing thread if the column breaks or outflow stops.
    groups=[]
    for d in reversed(st.drops):
        if not groups or np.linalg.norm(groups[-1][-1][0]-d[0])>.007:
            groups.append([])
        groups[-1].append(d)
    for i,group in enumerate(groups):
        x=np.array([d[0] for d in group])
        mass=np.array([d[2] for d in group])
        if len(x)==1:
            delta=group[0][1]*.00104
            ends=np.array([x[0]-delta,x[0]+delta])
        else:
            ends=np.vstack([1.5*x[0]-.5*x[1],.5*(x[1:]+x[:-1]),1.5*x[-1]-.5*x[-2]])
        if i==0 and st.attached:ends[0]=st.prev_lip
        ds=np.maximum(np.linalg.norm(np.diff(ends,axis=0),axis=1),1.e-7)
        r=np.sqrt(mass/(1000*np.pi*ds))
        # Flatten the thin sheet at the lip, narrowing in free fall.
        radius=np.r_[r[0],.5*(r[:-1]+r[1:]),r[-1]]
        radius=np.minimum(radius,.015)
        tangent=np.gradient(ends,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1.e-10)
        u=np.cross([0,1,0],tangent)
        u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1.e-10)
        v=np.cross(tangent,u)
        aspect=1.+.58*np.exp(-np.cumsum(np.r_[0.,ds])/.018)
        ring=ends[:,None,:]+radius[:,None,None]*(
            np.cos(angles)[None,:,None]*(u/aspect[:,None])[:,None,:]+
            np.sin(angles)[None,:,None]*(v*aspect[:,None])[:,None,:])
        first=len(vertices)
        vertices.extend(ring.reshape(-1,3))
        for j in range(len(ends)-1):
            for l in range(18):
                a=first+j*18+l;b=first+j*18+(l+1)%18
                faces.extend([(a,b,b+18),(a,b+18,a+18)])
        end=first+(len(ends)-1)*18
        for j in range(1,17):
            faces.extend([(first,first+j+1,first+j),(end,end+j,end+j+1)])
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(vertices,dtype='f')))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.asarray(faces,dtype='i').ravel()))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,dtype='i')))
    mesh.MakeVisible()
