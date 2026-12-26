"""Printed volumetric graduations on the cylindrical exterior of measuring cups.

All markings are part of the moving vessel. Numeric levels are computed from
the interior base and radius. No indicator is generated from a target or phase.
"""
import numpy as np,math
from .shape import mesh
from . import finishes as f

# Flatbed ceramic ink paths in a 4 x 7 unit cell.
GLYPH={
'0':(((1,0),(3,0),(4,1),(4,6),(3,7),(1,7),(0,6),(0,1),(1,0)),),
'1':(((0,5),(2,7),(2,0)),((.5,0),(3.5,0))),
'2':(((0,5.6),(.9,7),(3,7),(4,6),(4,4.6),(0,0),(4,0)),),
'3':(((0,6.3),(1,7),(3,7),(4,6),(4,5),(2.7,3.7),(4,2.7),(4,1),(3,0),(.8,0),(0,1)),((1.3,3.7),(2.9,3.7))),
'4':(((3,0),(3,7),(0,2.4),(4.2,2.4)),),
'5':(((4,7),(.25,7),(0,3.8),(2.7,4),(4,3.1),(4,1),(3,0),(1,0),(0,1)),),
'6':(((4,6),(3,7),(1,7),(0,5),(0,1),(1,0),(3,0),(4,1),(4,3),(3,4),(0,3)),),
'7':(((0,7),(4,7),(1,.1)),),
'8':(((1,0),(3,0),(4,1),(4,2.6),(3,3.5),(1,3.5),(0,4.7),(0,6),(1,7),(3,7),(4,6),(4,4.6),(3,3.5),(1,3.5),(0,2.6),(0,1),(1,0)),),
'9':(((0,1),(1,0),(3,0),(4,2),(4,6),(3,7),(1,7),(0,6),(0,4),(1,3),(4,4)),),
'm':(((0,0),(0,4),(1,4.4),(2,3.8),(2,0)),((2,3.8),(3,4.4),(4,4),(4,0))),
'L':(((0,7),(0,0),(4,0)),)}
def height(ml,r):return .006+ml*1e-6/(math.pi*r*r)
def paint(stage,container,r,h):
    from .services import liquid
    from pxr import UsdShade as Sh
    glass=liquid.material(stage,'TintedBorosilicate',(.73,.843,.835),.185)
    shell=container.GetChild('shell')
    Sh.MaterialBindingAPI.Apply(shell).Bind(glass)
    # Physical glass wall and cylindrical contact shapes are unchanged.
    radius=r+.00317
    colour=(.019,.082,.12)
    points=[];faces=[]
    def stroke(x,z,xx,zz,width):
        v=np.array([xx-x,zz-z])
        v/=np.linalg.norm(v)
        u=np.array([-v[1],v[0]])*width*.5
        count=max(1,math.ceil(abs(x-xx)/.002))
        for i in range(count+1):
            mid=np.array([x,z])+(np.array([xx-x,zz-z])*i/count)
            for a,b in [mid-u,mid+u]:
                points.append((radius*math.sin(a/radius),-radius*math.cos(a/radius),b))
            j=len(points)
            if i:faces.append((j-4,j-2,j-1,j-3))
    def text(s,x,z):
        sz=.00074
        for c in s:
            for line in GLYPH[c]:
                for a,b in zip(line,line[1:]):
                    stroke(x+sz*a[0],z+sz*(a[1]-3.5),x+sz*b[0],z+sz*(b[1]-3.5),.00060)
            x+=sz*5.9
    step=50 if r>.05 else 25
    label=200 if r>.05 else 100
    for i in range(step,round(1e6*math.pi*r*r*(h-.009)),step):
        z=height(i,r)
        major=i%label==0
        stroke(-.011,z,.010 if major else .002 if i%(2*step)==0 else -.003,z,.00085 if major else .00046)
        if major:text(str(i),.012,z)
    text('mL',-.023,h-.009)
    mesh(stage,container,'VolumePrint',points,faces,[colour]*len(points))
    f.lathe(stage,container,'MouthGlass',0,0,[(r+.003,h-.002),(r+.0032,h-.0006),(r+.002,h+.0004),(r+.0009,h+.0002),(r,h-.0006)],
            (.686,.782,.785),'glaze',caps=False)
