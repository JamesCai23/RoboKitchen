"""One bonded lobed pericarp. Side, shoulder and blossom cuts share knife planes."""
import numpy as np
from scipy.spatial import ConvexHull
from plan import HOME

def build(k,cut_inventory):
    board='pepperboard'
    a=.022
    cuts=np.array([-a,-.0132,-.0049,.0049,.0132,a])
    # Symmetric planes on opposing faces. A wider pair flanks the calyx.
    def cap(x,y,top,b):
        # Recessed stem socket and a shallow dimple between the feet.
        d=(x*x+y*y)/(.018**2)
        z=(.073-.009*np.exp(-d)-b*.006) if top else (.0036*np.exp(-d)+b*.0054)
        return np.array([x,y,z])
    def point(side,u,z,b):
        top=z>=.031;end=.070 if top else 0.
        tilt=(z-.031)/(.039 if top else .031)
        phase=130*u+.54*side+1.2*tilt
        lobe=.0027*np.cos(phase)-.0018*np.cos(u*58+.9*side)
        bulge=(.0036+.0018*np.sin(phase))*np.sin(np.pi*abs(tilt))
        r=.035+.002*tilt+lobe+bulge-.0068*b
        p=np.array([u,-r,z])
        # Turn the outer skin continuously into each end, with a shorter
        # inside radius. The terminal edge is exactly the cap cut plane.
        f=abs(tilt)**6
        target=cap(u,-a,top,b)
        p[1]=p[1]*(1-f)+target[1]*f
        p[2]+=abs(tilt)**3*(target[2]-end)
        for _ in range(side):p[:2]=[-p[1],p[0]]
        return p
    def corner(s,z,b):
        x=point(s,a,z,b);y=point((s+1)%4,-a,z,b)
        return (x+y)*[.5,.5,.5]-.195*(x-y)*[(-1)**s,-(-1)**s,0]
    ids={};weights={}
    def add(arr,nodes,part,extra=0.):
        c=arr.mean((0,1,2))
        idx=k.add(2,"bell",board,c+[0,0,.012],0,[[*(x-c),r] for x,r in nodes],arr-c)
        k.food[idx]['part']=part
        # Integrate local thickness along the curved wall rather than
        # counting the air on the concave side of a bent piece.
        weights[idx]=extra+sum(ConvexHull(arr[:,j:j+2].reshape(-1,3)).volume for j in range(5))
        return idx
    for half,(l,h) in enumerate(((0.,.031),(.031,.070))):
        for side in range(4):
            for n in range(6):
                i=6*side+n
                def row(z,b):
                    if n<5:return [point(side,u,z,b) for u in np.linspace(cuts[n],cuts[n+1],3)]
                    return [point(side,a,z,b),corner(side,z,b),point((side+1)%4,-a,z,b)]
                arr=np.array([[row(z,b) for z in np.linspace(l,h,6)] for b in (0,1)])
                nodes=[(x,.00435) for x in arr[:,1:-1].mean((0,2))]
                if n!=5:
                    rim=arr[:,-1 if half else 0].mean((0,1))
                    nodes.append((.81*rim+.19*nodes[-1 if half else 0][0],.0032))
                idx=add(arr,nodes,'wall')
                ids[i,half]=idx
                if half:k.link(ids[i,0],idx,arr[:,0].mean((0,1)),2,6.5e-5)
        for i in range(24):
            r=k.food[ids[i,half]]
            p=r['mesh'][:,:,-1].mean((0,1))+r['start']-np.r_[HOME[board],.012]
            k.link(ids[i,half],ids[(i+1)%24,half],p,(i//6+(i%6==5))%2,(h-l)*.0068)
    if not cut_inventory:
        # Terminal sections are physically separate only after both sets
        # of through cuts. Hold the stem/pith trim in the board fixture.
        for top in range(2):
            cells={}
            for i in range(5):
                for j in range(5):
                    xs=np.linspace(cuts[i],cuts[i+1],3)
                    ys=np.linspace(cuts[j],cuts[j+1],6)
                    if not top:ys=ys[::-1]
                    arr=np.array([[[cap(x,y,top,b) for x in xs] for y in ys] for b in (0,1)])
                    c=arr.mean((0,1,2))
                    stem=top and i==j==2
                    idx=add(arr,[(c,.00335)],'stem' if stem else 'end',1.4e-6 if stem else 0.)
                    cells[i,j]=idx
                    def join(other,x,y,axis):
                        p=(cap(x,y,top,0)+cap(x,y,top,1))/2
                        k.link(other,idx,p,axis,.000048)
                    if i:join(cells[i-1,j],cuts[i],c[1],0)
                    if j:join(cells[i,j-1],c[0],cuts[j],1)
                    if not j:join(ids[i,top],c[0],-a,1)
                    if i==4:join(ids[6+j,top],a,c[1],0)
                    if j==4:join(ids[12+4-i,top],c[0],a,1)
                    if not i:join(ids[18+4-j,top],-a,c[1],0)
    vol=sum(weights.values())
    for idx,v in weights.items():k.food[idx]['kg']=.142*v/vol
    k.cuts_for(board,2,2,[.031])
    for ax in (0,1):k.cuts_for(board,2,ax,cuts,ax==1)
