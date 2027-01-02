"""The cut profiles are functions of axial material coordinate on each parent."""
import math
import numpy as np
from .geometry import Surface, TAU, BOARD, BOUNDS
from .contact import X, cover, coin_planes
from .tissues import tube_uv,section_uv


def cut_sheet(surface,rings,sign,fill=True):
    rings=[ring[::sign] for ring in rings]
    surface.rings(rings,False)
    if fill:
        n=len(rings[-1])
        surface.faces.append(n)
        surface.indices.extend(range(len(surface.points)-n,len(surface.points)))


def pointed_seed(s,center,axis,cross,length,breadth):
    # Seed long axis radiates along a chamber. Thin wet lens with one narrow tip.
    t=np.arange(14)*TAU/14
    a,b=np.cos(t),np.sin(t)
    border=length*a[:,None]*axis+breadth*(b*(1.+.42*a)+.14*(1-a*a))[:,None]*cross
    s.rings([center+np.cos(u)*border+X*(.000113*np.sin(u))
             for u in (-1.46,-.78,0.,.78,1.46)])


def cucumbers(k,lot_index):
    lot='cucumber'+str(lot_index+1)
    start=BOARD+[-.238,.104-.151*lot_index,.016]
    ang=np.arange(64)*TAU/64
    ca,sa=np.cos(ang),np.sin(ang)
    phase=1.37*lot_index
    def profile(x):
        d=max(0.,min(x,.156-x))
        u=min(1.,d/(.020 if x<.08 else .0158))
        tip=math.sqrt(.009+.991*u*(2-u))
        return (.01775+.00065*math.sin(31*x+phase)+.00029*math.sin(57*x+phase))*tip
    def shape(x):
        # Preserve each cross-sectional area as the longitudinal lobes change.
        lobes=(.012+.016*lot_index)*np.cos(3*ang-11*x+phase)
        r=(1+lobes+.011*np.cos(2*ang+10*x)+.014*np.cos((9+lot_index)*ang+8*x+phase)
           +.012*np.sin(5*ang-9*x)+.005*np.sin(17*ang+74*x+phase)+.003*np.sin(25*ang-125*x))
        r*=profile(x)*np.sqrt(TAU/(np.sin(TAU/64)*np.dot(r,np.roll(r,1))))
        return np.column_stack([np.zeros(len(ang)),r*ca,.98*r*sa])
    def center(x):
        bottom=-shape(x)[:,2].min()
        z=max(bottom,-shape(min(.137,max(.020,x)))[:,2].min())
        return start+[x,.0048*math.sin(x*math.pi/.156)*(1.-1.8*lot_index),z+.00023]
    def ring(x,org,scale=1.):
        # A shallow, continuous set of flutes in the original support envelope.
        # Uncut neighbours have identical rind edges and UV at the common x.
        groove=(.5+.5*np.cos((9+lot_index)*ang-np.pi-.5*phase-2.2*x))**1.65
        variation=.0024*(1+np.cos(17*ang+41*x+phase))
        indent=(.0047+.028*groove+variation)*min(1.,x/.016,(.156-x)/.015)
        return center(x)-org+scale*(1.-indent[:,None])*shape(x)
    for j,(a,b) in enumerate(zip(BOUNDS,BOUNDS[1:])):
        name=lot if not j else f'{lot}_coin{j:02d}'
        mid=(a+b)/2
        org=center(mid)
        xs=np.linspace(a,b,11)
        if j in (0,9):
            t=np.linspace(0.,1.,23)
            xs=a+(b-a)*(t*t if j==0 else 1-(1-t)**2)
        rings=[ring(x,org) for x in xs]
        radius=np.array([profile(x) for x in xs])
        mass=float(954*math.pi*.98*np.sum(np.diff(xs)*(radius[1:]**2+radius[:-1]**2)*.5))
        path=k.body(name,org,mass,[mass*.00016,mass*.00012,mass*.00012],16.3+.4*lot_index)
        skin=Surface()
        skin.rings(rings,False)
        tube_uv(skin,xs/.156,64)
        along=np.stack([ring(min(.156,x+.00003),org)-ring(max(0.,x-.00003),org) for x in xs])
        around=np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1)
        normals=np.cross(around,along).reshape(-1,3)
        skin.normals=normals/np.linalg.norm(normals,axis=1)[:,None]
        surfaces={n:Surface() for n in ('Rind','Mesocarp','Parenchyma','Chambers','Placenta','Ovules','BlossomScar')}
        for x,sign in ((a,-1),(b,1)):
            origin=center(x)-org
            out=sign*X
            if x==0. or x==BOUNDS[-1]:
                cut_sheet(surfaces['BlossomScar'],[ring(x,org),ring(x,org,.64)+.00051*out,
                                               ring(x,org,.23)+.00072*out],sign)
                continue
            # Raised perimeter, scattering tissue beneath the wet surface and
            # depressed three-part seed cavity. Both halves share the same x.
            tile=lot_index*9+int(np.searchsorted(BOUNDS,x))-1
            starts={key:len(surfaces[key].points) for key in ('Mesocarp','Parenchyma','Placenta','Chambers')}
            outer=ring(x,org)
            inner=ring(x,org,.963+.011*np.sin(7*ang+21*x)[:,None])-.00004*out
            midring=ring(x,org,.836)-(.00015+.000044*np.sin(11*ang+27*x))[:,None]*out
            disk=ring(x,org,.735+.027*np.cos(3*ang-9*x-3*phase)[:,None])-.00036*out
            cut_sheet(surfaces['Rind'],[outer,inner],sign,False)
            cut_sheet(surfaces['Mesocarp'],[inner,midring,disk],sign,False)
            cut_sheet(surfaces['Mesocarp'],[disk,ring(x,org,.035)-.00055*out],sign)
            cut_sheet(surfaces['Parenchyma'],[inner-.00046*out,disk-.00038*out,
                                           ring(x,org,.014)-.00075*out],sign)
            for l in range(3):
                drift=phase+l*2.26
                an=l*TAU/3+.30+4.1*x+phase+.13*math.sin(drift+33*x)
                v=np.array([0.,math.cos(an),math.sin(an)])
                w=np.array([0.,-math.sin(an),math.cos(an)])
                r=profile(x)
                c=origin+(.342+.021*math.sin(drift+18*x))*r*v-.000246*out
                # Scalloped, unequal chambers. Paired rows curve and narrow
                # towards the core, with different ovule sizes along the fruit.
                u=(.32+.019*math.sin(48*x+drift))*ca
                u+=.017*np.sin(5*ang+drift+23*x)+.009*np.cos(9*ang+drift-41*x)
                h=(.237+.035*math.cos(40*x+drift))*sa*(1+.41*ca+.20*np.sin(3*ang+drift+13*x)+.087*np.sin(7*ang+33*x))
                bend=.037*ca**2*math.sin(drift+22*x)+.015*np.cos(4*ang+18*x)
                rim=r*(u[:,None]*v+(h+bend)[:,None]*w)
                cut_sheet(surfaces['Chambers'],[c+rim-.00018*out,c+.92*rim-.000091*out],sign)
                # A concave wet meniscus with a raised, uneven margin. Ovules
                # sit partly under the film, at different depths in each row.
                lip=(.000071+.000034*np.sin(7*ang+drift+39*x))[:,None]*out
                cut_sheet(surfaces['Placenta'],[c+rim-.000137*out,c+.91*rim+lip,c+.59*rim+.000029*out,c+.38*rim+.000015*out],sign,False)
                cut_sheet(surfaces['Placenta'],[c+.38*rim+.000015*out,c+.035*rim-.000024*out],sign)
                for side in (-1,1):
                    count=2+int(math.sin(56*x+drift+side)>.11)
                    for m,along_seed in enumerate(np.linspace(-.139,.177,count)):
                        pat=drift+83*x+2.7*m+side
                        axial=along_seed+.026*math.cos(pat)+side*.017*math.sin(2.5*drift+35*x)
                        lateral=side*(.078+.019*math.sin(pat)+.106*axial)+.016*math.sin(95*x+drift)
                        cc=c+r*(axial*v+lateral*w)+(.000012+.000067*math.cos(pat+1.7))*out
                        tilt=side*(.41+.39*math.cos(pat))+.11*math.sin(pat)
                        dv=np.cos(tilt)*v+np.sin(tilt)*w
                        dw=np.cos(tilt)*w-np.sin(tilt)*v
                        pointed_seed(surfaces['Ovules'],cc,dv,dw,
                                     r*(.095+.018*math.sin(pat))*(.81 if count==3 else 1.),
                                     r*(.034+.012*math.cos(pat)))
            for key,start_index in starts.items():
                section_uv(surfaces[key],start_index,origin,np.array([0,1,0]),np.array([0,0,1]),profile(x),tile)
            if sign<0:cut_height=float(-shape(x)[:,2].min())
        k.mesh(path+'/Epidermis',skin,'peel'+str(lot_index))
        for (label,s),mat in zip(surfaces.items(),('rind','pulp','pith','heart','gel','seed','scar')):
            if s.points:k.mesh(path+'/'+label,s,mat)
        visible=np.vstack([s.points for s in (skin,*surfaces.values()) if s.points])
        tip=-1 if j==0 else (1 if j==9 else 0)
        directions=coin_planes(tip)
        pad=np.full(len(directions),.00016)
        pad[:2]=0. # Cohesive neighbours have co-planar end faces until cut.
        # Keep the calibrated outer envelope across the valleys in the rind.
        # cover still verifies every vertex actually sent to the renderer.
        nominal=np.vstack([center(x)-org+shape(x) for x in xs])
        cover(k,path+'/Contact',visible,directions,pad,0.,nominal)
        k.stock_envelope[name]=float(np.linalg.norm(visible,axis=1).max()+.0008)
        k.joint(name,lot if j else None)
        if j:
            k.pieces[name]=dict(lot=lot,kind='coin',seam=center(a),radius=cut_height,ordinal=j,angle=0.)
