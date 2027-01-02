"""Matte, die-cut ingredient stickers on the outside of the nine actual cups."""
from math import pi, floor, ceil, sin, cos
from types import SimpleNamespace
import numpy as np
from pxr import UsdGeom
from _rk_selected_01C3 import stage as mesh

# Both salt portions really are salt. No dose, location, role or sequence.
names=dict(wash_salt='SALT',marinade_salt='SALT',wash_potato_starch='STARCH',cake_flour='FLOUR',
           sake='SAKE',olive_oil='OIL',black_pepper='PEPPER',salted_butter='BUTTER',parsley='PARSLEY')
# Fixed mounting around each piece of glass, in side facets from its local -Y.
# The cups face the open edge of the preparation counter. Never billboard.
mount=dict(cake_flour=-5,wash_potato_starch=-5,wash_salt=-4,marinade_salt=-4,
           black_pepper=-3,sake=-6,olive_oil=-4,salted_butter=-6,parsley=-3)
# Original bold condensed capitals, 8 x 12 design space. Closed contours.
font={
 'A':(((0,0),(2.4,12),(5.6,12),(8,0),(5.6,0),(5.2,2.5),(2.8,2.5),(2.4,0)),
      ((3,4.5),(4,9.5),(5,4.5))),
 'B':(((0,0),(0,12),(6,12),(8,10.25),(8,7.4),(6.55,6.1),(8,4.75),(8,1.8),(6,0)),
      ((2.4,7.1),(2.4,10),(5,10),(5.65,9.4),(5.65,7.7),(5,7.1)),
      ((2.4,2),(2.4,5.1),(5,5.1),(5.65,4.45),(5.65,2.65),(5,2))),
 'C':(((8,4.3),(8,2),(6,0),(2,0),(0,2),(0,10),(2,12),(6,12),(8,10),(8,7.7),
       (5.55,7.7),(5.55,9.2),(4.8,9.9),(3.2,9.9),(2.45,9.2),(2.45,2.8),(3.2,2.1),(4.8,2.1),(5.55,2.8),(5.55,4.3)),),
 'E':(((0,0),(0,12),(8,12),(8,9.9),(2.45,9.9),(2.45,7.1),(7.15,7.1),(7.15,5),(2.45,5),(2.45,2.1),(8,2.1),(8,0)),),
 'F':(((0,0),(0,12),(8,12),(8,9.85),(2.45,9.85),(2.45,7),(7.1,7),(7.1,4.85),(2.45,4.85),(2.45,0)),),
 'H':(((0,0),(0,12),(2.45,12),(2.45,7.15),(5.55,7.15),(5.55,12),(8,12),(8,0),(5.55,0),(5.55,5),(2.45,5),(2.45,0)),),
 'I':(((.5,0),(.5,2.1),(2.75,2.1),(2.75,9.9),(.5,9.9),(.5,12),(7.5,12),(7.5,9.9),
       (5.25,9.9),(5.25,2.1),(7.5,2.1),(7.5,0)),),
 'K':(((0,0),(0,12),(2.45,12),(2.45,7.3),(5.5,12),(8,12),(4.65,6.8),(8,0),
       (5.2,0),(3,4.65),(2.45,3.85),(2.45,0)),),
 'L':(((0,0),(0,12),(2.45,12),(2.45,2.15),(8,2.15),(8,0)),),
 'O':(((0,2),(0,10),(2,12),(6,12),(8,10),(8,2),(6,0),(2,0)),
      ((2.45,2.8),(2.45,9.2),(3.2,9.9),(4.8,9.9),(5.55,9.2),(5.55,2.8),(4.8,2.1),(3.2,2.1))),
 'P':(((0,0),(0,12),(6,12),(8,10),(8,6.4),(6,4.4),(2.45,4.4),(2.45,0)),
      ((2.45,6.55),(2.45,9.9),(4.9,9.9),(5.6,9.2),(5.6,7.25),(4.9,6.55))),
 'R':(((0,0),(0,12),(6,12),(8,10),(8,6.4),(6.1,4.55),(8,0),(5.3,0),(3.5,4.4),(2.45,4.4),(2.45,0)),),
 'S':(((8,8.6),(5.55,8.6),(5.55,9.4),(4.95,10),(3.05,10),(2.45,9.4),(2.45,8.1),(3,7.55),
       (6.55,6.3),(8,4.75),(8,1.8),(6.15,0),(1.85,0),(0,1.8),(0,3.5),(2.45,3.5),(2.45,2.6),(3.05,2),
       (4.95,2),(5.55,2.6),(5.55,4.15),(5.1,4.6),(1.3,6),(0,7.35),(0,10.2),(1.85,12),(6.15,12),(8,10.2)),),
 'T':(((0,9.8),(0,12),(8,12),(8,9.8),(5.25,9.8),(5.25,0),(2.75,0),(2.75,9.8)),),
 'U':(((0,2),(0,12),(2.45,12),(2.45,2.8),(3.2,2.1),(4.8,2.1),(5.55,2.8),(5.55,12),(8,12),(8,2),(6,0),(2,0)),),
 'Y':(((0,12),(2.6,12),(4,7.15),(5.4,12),(8,12),(5.25,4.5),(5.25,0),(2.75,0),(2.75,4.5)),)
}
font['R']+=font['P'][1:]

def spans(contours):
    """Trapezoids between successive scan heights, including counters."""
    ys=sorted({y for poly in contours for _,y in poly})
    for lo,hi in zip(ys,ys[1:]):
        edges=[]
        for poly in contours:
            for (x,y),(u,v) in zip(poly,poly[1:]+poly[:1]):
                if min(y,v)<=lo and max(y,v)>=hi:
                    slope=(u-x)/(v-y)
                    edges.append((x+(lo-y)*slope,x+(hi-y)*slope))
        edges.sort(key=sum)
        assert len(edges)%2==0
        for (a,b),(c,d) in zip(edges[::2],edges[1::2]):
            yield [(a,lo),(c,lo),(d,hi),(b,hi)]

def half(poly,axis,bound,sign):
    out=[]
    for a,b in zip(poly[-1:]+poly[:-1],poly):
        s=(a[axis]-bound)*sign;t=(b[axis]-bound)*sign
        if s*t<0:
            u=s/(s-t)
            out.append(tuple(x+(y-x)*u for x,y in zip(a,b)))
        if t>=0:out.append(b)
    return out

def print_layer(s,path,polys,profile,offset,color,contours,base):
    """Split at every glass facet and taper. Distances in millimetres."""
    step=2*pi/96
    xyz=[]; normals=[]; indices=[]
    for poly in polys:
        for j in range(floor(min(x for x,y in poly)),ceil(max(x for x,y in poly))):
            band=half(half(poly,0,j,1),0,j+1,-1)
            if len(band)<3:continue
            a=step*j;b=a+step
            x,y=sin(a),-cos(a)
            dx,dy=sin(b)-x,-cos(b)-y
            for (z0,r0),(z1,r1) in zip(profile,profile[1:]):
                strip=half(half(band,1,z0,1),1,z1,-1)
                if len(strip)<3:continue
                slope=(r1-r0)/(z1-z0)
                normal=(sin(a+step/2),-cos(a+step/2),-slope*cos(step/2))
                first=len(xyz)
                for u,z in strip:
                    radius=(r0+offset+slope*(z-z0))*.001
                    xyz.append((radius*(x+dx*(u-j)),radius*(y+dy*(u-j)),.001*z))
                    normals.append(normal)
                for k in range(2,len(strip)):
                    u0,v0=strip[0];u1,v1=strip[k-1];u2,v2=strip[k]
                    if (u1-u0)*(v2-v0)-(u2-u0)*(v1-v0)>1.e-7:
                        indices.append((first,first+k-1,first+k))
    # Cut edges run all the way back to glass for the adhesive, and to
    # the paper face for the raised ink. No floating plane or collision.
    zs,rs=zip(*profile)
    def wall(u,z,layer):
        j=floor(u);a=j*step;b=a+step
        r=(float(np.interp(z,zs,rs))+layer)*.001
        return (r*(sin(a)+(sin(b)-sin(a))*(u-j)),
               -r*(cos(a)+(cos(b)-cos(a))*(u-j)),z*.001)
    for poly in contours:
        for (u,v),(x,y) in zip(poly,poly[1:]+poly[:1]):
            breaks=[0.,1.]
            if x!=u:
                breaks.extend((j-u)/(x-u) for j in range(floor(min(u,x))+1,ceil(max(u,x))))
            if y!=v:
                breaks.extend((z-v)/(y-v) for z in zs if min(v,y)<z<max(v,y))
            breaks.sort()
            for start,end in zip(breaks,breaks[1:]):
                if end-start<1.e-7:continue
                a=u+start*(x-u);b=v+start*(y-v)
                c=u+end*(x-u);d=v+end*(y-v)
                k=len(xyz)
                xyz.extend((wall(a,b,base),wall(c,d,base),wall(c,d,offset),wall(a,b,offset)))
                normal=np.cross(np.subtract(xyz[k+1],xyz[k]),np.subtract(xyz[k+3],xyz[k]))
                normals.extend([normal]*4)
                indices.extend(((k,k+1,k+2),(k,k+2,k+3)))
    n=np.asarray(normals)
    solid=SimpleNamespace(vertices=np.asarray(xyz),faces=np.asarray(indices),
                          vertex_normals=n/np.linalg.norm(n,axis=1,keepdims=True))
    mesh.mesh(s,path,solid,color,rough=.81)

def mark(s,parent,lot,r,h):
    if parent.rsplit('/',1)[1]!='cup_'+lot:raise ValueError('cup and label differ')
    # Read the selected 96-sided glass, independent of its world position.
    g=UsdGeom.Mesh.Get(s,parent+'/glass')
    v=np.asarray(g.GetPointsAttr().Get(),float)*1000
    rings=[(z,max(np.hypot(*q[:2]) for q in v[v[:,2]==z])) for z in np.unique(v[:,2])]
    profile=[(z,rad) for z,rad in rings if any(abs(z-k)<.001 for k in (1.8,8.99,27.2,29.))]
    if len(profile)!=4 or abs(r-.035)>1e-6 or abs(h-.029504)>1e-6:raise ValueError('unexpected cup profile')
    word=names[lot]
    mid=mount[lot]
    width={3:19,4:23,5:24,6:26,7:28}[len(word)]
    x=mid-width/2-1.35;y=mid+width/2+1.35
    label=[(x,5.3),(x+.85,3.6),(y-.85,3.6),(y,5.3),(y,26.6),(y-.85,28.25),(x+.85,28.25),(x,26.6)]
    print_layer(s,parent+'/enamel',[label],profile,.16,(.007,.017,.024),[label],0.)
    pitch=10.45
    scale=width/((len(word)-1)*pitch+8)
    low=10.2 if lot=='salted_butter' else 9. if lot=='sake' else 6.7
    glyphs=[];edges=[]
    for i,c in enumerate(word):
        def draw(poly):
            return [(mid-width/2+(i*pitch+u)*scale,low+v*(26.65-low)/12) for u,v in poly]
        glyphs.extend(draw(strip) for strip in spans(font[c]))
        for j,contour in enumerate(font[c]):
            poly=draw(contour)
            area=sum(u*y-x*v for (u,v),(x,y) in zip(poly,poly[1:]+poly[:1]))
            if (area<0)==(j==0):poly.reverse()
            edges.append(poly)
    print_layer(s,parent+'/content',glyphs,profile,.28,(.98,.953,.847),edges,.16)
