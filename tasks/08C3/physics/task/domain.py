"""Metric boundaries from kitchen_08/scene.usda and function.json."""
import numpy as np
from .geometry import piece,leaf,spindle,combine
ROOT='/World/Caesar'
PAN=np.array([.235,.179,.966])
BOARD=np.array([-.707,.136,.930])
BLOCK=.914
TRAY=np.array([.195,-2.632,BLOCK+.0025])
RACK=np.array([0,.32,.4475])
SALAD=np.array([.565,-2.481,BLOCK])
DRESS=np.array([.555,-2.121,BLOCK])
PLATES=[np.array([x,y,BLOCK]) for y in [-2.64,-2.33] for x in [.884,1.165]]
CHEESE=np.array([.121,-2.072,BLOCK])
SHAVE=np.array([.153,-2.19,BLOCK])
CUPS={n:np.array([.72+.118*j,-2.045,BLOCK]) for j,n in enumerate(('olive_oil','mayonnaise','white_wine_vinegar','salt','black_pepper'))}
RAD={'olive_oil':.036,'mayonnaise':.044,'white_wine_vinegar':.032,'salt':.024,'black_pepper':.020,'dressing':.057}
DENS={'olive_oil':910,'mayonnaise':940,'white_wine_vinegar':1008,'salt':1200,'black_pepper':580,'dressing':990}
COL={'olive_oil':(.49,.36,.026),'mayonnaise':(.91,.82,.61),'white_wine_vinegar':(.75,.74,.49),
     'salt':(.86,.85,.78),'black_pepper':(.07,.046,.026),'dressing':(.86,.77,.59)}
TOOLS={'knife':.17,'tongs':.12,'fork':.04,'crusher':.15,'grater':.12,'whisk':.07,'peeler':.045,'spoon':.068}
def model():
    records={};groups={};geo={};home={}
    def add(n,m,p,g,mesh=None):
        records[n]=(ROOT+'/b_'+n,m,np.array(p,float),g)
        groups.setdefault(g,[]).append(n)
        if mesh is not None:geo[n]=mesh
    add('sheet',.48,TRAY,'tray')
    for group,kind,base,nx,ny,mass,seed in [
        ('bread','bread',np.array([.124,-2.365,.939]),8,2,.275,4),
        ('breastA','chicken',BOARD+[-.008,-.047,.0165],8,1,.185,1),
        ('breastB','chicken',BOARD+[.006,.047,.0165],8,1,.185,3)]:
        vol=[]
        for i in range(nx):
            for k in range(ny):
                cuts=np.linspace(-1,1,nx+1)
                if kind=='chicken':cuts[1:-1]+=.04*np.sin(2.2*np.arange(1,nx)+seed)
                off,g=piece(kind,([cuts[i],2*k/ny-1,-1],[cuts[i+1],2*(k+1)/ny-1,1]),seed)
                if kind=='chicken':
                    # Preserve a common flexion axis. World coordinates of both cuts are unchanged.
                    for pts,f,c in g.values():pts[:,1:]+=off[1:]
                    off[1:]=0
                from scipy.spatial import ConvexHull
                vol.append(ConvexHull(np.concatenate([v[0] for v in g.values()])).volume)
                add(group+'_%02d'%(i*ny+k),mass/(nx*ny),base+off,group,g)
        for n,v in zip(groups[group],vol):
            path,_,p,gr=records[n];records[n]=(path,mass*v/sum(vol),p,gr)
    stem=np.array([.261,-2.342,.922])
    for j in range(16):
        off,g=leaf(j)
        add('romaine_%02d'%j,.340/16,stem+off,'romaine',g)
    for j in range(2):
        add('anchovy_'+str(j),.0045,DRESS+[0,(-1)**j*.050,.012],'anchovy',
            spindle(.060,.014,.008,[.28,.125,.081],j,True))
    garlic=np.array([.341,-2.101,.927])
    add('clove',.0042,garlic,'garlic',spindle(.032,.021,.023,[.80,.69,.46],3))
    add('husk',.0003,garlic+[0,0,.012],'skin',spindle(.034,.022,.002,[.82,.63,.39],4))
    off,g=piece('cheese',([-1,-1,-1],[1,1,1]),2)
    add('parmesan',.120,CHEESE+[0,0,.018],'parmesan',g)
    for i,(n,m) in enumerate(TOOLS.items()):
        # Horizontal rack along the far edge. Tool heads at the local origin.
        home[n]=np.array([.003+.16*i,-1.972,1.023])
        add(n,m,home[n],'tools')
    return records,groups,geo,home
