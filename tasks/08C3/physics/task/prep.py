"""The tool dimensions below drive both contact tests and the USD solids."""
from .solver import *

# Half extents x/y, rib pitch and half rib width or
# tine length, half span, pitch and half width, half thickness.
DIE=(.034,.022,.004,.00126)
FORK=(.030,.0138,.008,.0018,.0013)

def shape(k,n,points):
    d=k.b[k.ix[n]]
    side={'anchovy_0':1,'anchovy_1':-1}.get(n,0)
    p=np.ascontiguousarray(points,dtype=np.float64)
    out=np.empty_like(p)
    lib.deform(len(p),p,k.wear.get(n,1.),side,d[LO],out)
    # As whisk shear removes the paste, keep the residual on the support.
    out[:,2]+=d[LO]
    out*=(d[M]/d[INITIAL])**(1/3)
    out[:,2]-=d[LO]
    return out

def stroke(k,t,n,op,miss=0):
    q=k.link;source='husk' if op=='bash' else n
    i=k.ix[source];j=k.ix[t];f=k.b[i];d=k.b[j]
    side={'anchovy_0':1,'anchovy_1':-1}.get(source,0)
    p=f[:3].copy()
    if side:
        p[0]=DRESS[0]-.003;p[1]=DRESS[1]+side*.029;p[2]=BLOCK+.00525
        first=[*p,0.,0.]
        end=p+[0,side*.030,0];sweep=end+[.006,0,0]
        clearance=p+[0,-side*.012,0]
    else:
        bash=op=='bash'
        if bash:p+=np.array([-.061,.014,.0])
        p[2]=f[Z]+f[HI]+.023
        first=[*p,math.pi/2 if bash else 0.,0.]
        end=p.copy();end[2]=f[Z]+f[HI]-.007 if bash else BLOCK+.0013
        sweep=end+[.001 if bash else .005,0,0];clearance=p
    # An offset is used only in the isolated same-state miss test.
    first[0]+=miss;end[0]+=miss;sweep[0]+=miss;clearance=clearance.copy();clearance[0]+=miss
    k.carry({t:first},True,.065)
    points=k.geo[source]['Skin'][0]
    q.fill(0);q[:6]=[{'bash':5,'crush':6,'mash':7}[op],j,i,side,len(points),BLOCK]
    q[6:10]=FORK[:4] if side else DIE
    q[10:15]=[*DRESS[:2],FORK[-1],f[RY] if side else f[LO]+f[HI],f[HI]]
    q[45]=k.wear.get(source,1.)
    q[60:60+points.size]=points.ravel()
    d[TOUCH]=i
    work=imp=wall=damage=peak=0.
    def measure():
        nonlocal work,imp,wall,damage,peak
        imp+=q[20];work+=q[21];wall+=q[33];damage+=q[32];peak=max(peak,q[31])
        if op!='bash':k.wear[n]=float(q[45])
        k.tool_data=dict(tool=t,cell=source,op=op,tool_m=d[:3].tolist(),roll_rad=d[R],
            point_m=q[28:31].tolist() if q[20] else None,contact_s=q[22],overlap_m=q[23],
            peak_vertices=int(q[24]),force_N=(q[25:28]*20).tolist(),reaction_N=(-q[25:28]*20).tolist(),
            peak_N=q[31],Ns=q[20],work_J=q[21],plastic_J=q[32],ratio=q[45],
            wall_Ns=q[33],wall_contact_s=q[34],support_Ns=f[J],support_id=int(f[SUPPORT]))
        k.event('press_sample',**k.tool_data)
        if q[32]>0:k.signal.append((q[28:31].tolist(),min(.13,55*q[32]),'fracture'))
    if k.sensor:
        k.sensor.begin(op+'_'+n,k.pose(source),.157 if side else .145,16)
    k.move({t:end},.35,measure);k.wait(.15,measure)
    k.move({t:sweep},.15,measure);k.wait(.05,measure)
    k.move({t:clearance},.24,measure)
    d[TOUCH]=-1;q[0]=0
    k.event('contact',tool=t,cell=source,op=op,Ns=imp,peak_N=peak,work_J=work,plastic_J=damage,
            wall_Ns=wall,ratio=q[45],tip_m=d[:3].tolist())
    if op=='bash' and work>.0003:k.break_at('husk',work,'knife flat')
    if side:k.move({t:clearance+[0,0,.079]},.28)
    return work
