"""Memoize unposed, unrounded material coordinates. No screen-space cache."""
import copy,os,subprocess,sys,tempfile
from pathlib import Path
from types import FunctionType
import numpy as np
from _rk04selected import surfaces as sf
from _rk04selected import model as m

def selected_fields(host):
    """Load the unmodified 105 CPU evaluator once, before attaching the scene."""
    if host is None:return None
    try:
        if os.environ.get('POCKET_LIBRARY') or '_rk04selected.fast' in sys.modules:
            from _rk04selected import fast
            return fast
        if not sys.platform.startswith('linux') or not getattr(host,'root',None):return None
        with tempfile.TemporaryDirectory(prefix='pockets618-',dir=host.root) as td:
            path=str(Path(td).resolve()/'pocket.so')
            subprocess.run(['bash',str(Path(host.payload).resolve()/'build.sh'),path],
                cwd=td,env=dict(os.environ,TMPDIR=str(Path(td).resolve())),timeout=120,check=True)
            # The selected loader calls CDLL synchronously. Restore its single
            # filename input immediately, even if the loader itself fails.
            previous=os.environ.get('POCKET_LIBRARY')
            try:
                os.environ['POCKET_LIBRARY']=path
                from _rk04selected import fast
            finally:
                if previous is None:os.environ.pop('POCKET_LIBRARY',None)
                else:os.environ['POCKET_LIBRARY']=previous
            print('04C3 selected 105 native material fields',flush=True)
            return fast
    except (OSError,ImportError,subprocess.SubprocessError) as exc:
        print('04C3 selected NumPy material fields',str(exc),flush=True)
        return None

class FreeSurfaces:
    """Evaluate 105's exact fourteen bisections with a checked warm start."""
    def __init__(self):
        self.grids={}
        self.paths={}
    def __call__(self,k,is_bowl,r,h,angle,amount):
        key=(is_bowl,r,h)
        if key not in self.grids:
            x,y=sf.grid(31,64)
            rad=(.046 if is_bowl else r-.0007)*x
            self.grids[key]=x,rad*np.cos(2*sf.pi*y),rad*np.sin(2*sf.pi*y),rad.max(),.00043*x**19
        x,xx,yy,maximum,edge=self.grids[key]
        target=amount/sf.flow.DENSITY[k]*1.e-6/(sf.pi*maximum**2)
        slope=sf.math.tan(min(1.53,angle))
        lo,hi=-r*slope,h+r*slope
        offset=xx*slope
        def below(z):
            return np.average(np.clip(z-offset,0,h),weights=x)<target
        previous=self.paths.get(k)
        if previous is not None:
            # Repeat the actual floating midpoint arithmetic, never replace it
            # with a nominal index. Positive weights make fill monotone in z.
            # It suffices to check the greatest lower and least upper decision.
            a,b=lo,hi
            for low in previous:
                z=(b+a)/2
                if low:a=z
                else:b=z
            if hi>=lo and (not any(previous) or below(a)) and (all(previous) or not below(b)):
                return sf.xyz(xx,yy,np.clip((b+a)/2-offset,.00003,h)+edge)
        path=[]
        for _ in range(14):
            z=(hi+lo)/2
            test=below(z)
            path.append(test)
            if test:lo=z
            else:hi=z
        self.paths[k]=path
        return sf.xyz(xx,yy,np.clip((hi+lo)/2-offset,.00003,h)+edge)

class Pieces:
    def __init__(self,host=None):
        from .project import Map
        self.project=Map(host)
        self.native=selected_fields(host)
        if self.native:
            # The robot publisher computes world extents after orientation and
            # uses Hydra normals, exactly as 596 does. Do not compute a second
            # set of unused local-space bounds, normals or dirty bits.
            lib=self.native.lib
            def geometry(data,previous,controls,parts):
                lib.geometry(0,None,controls,parts)
            self.pieces=FunctionType(self.native.pieces.__code__,dict(vars(self.native),geometry=geometry))
            self.native.templates()
        self.kitchen=FunctionType(sf.kitchen.__code__,dict(vars(sf),contents=FreeSurfaces()))
        self.palette={}
        self.raw={}
        self.mince={}
    def shell(self,b,i,add):
        # The selected coordinate map has dz=0 and scale=1 exactly
        # while q=0. Liquids and actual softening rerun the entire field.
        if b.soft[i] or b.coat[i] or b.oil[i] or b.film[i].any() or b.brown[i].any():
            sf.fruit(add,b,i)
            return
        stamp=(float(b.gap[i]),float(b.trim[i//2]),bool(b.dust[i]>0))
        previous=self.raw.get(i)
        if previous is None or previous[0]!=stamp:
            proto=copy.copy(b)
            proto.angle=b.angle.copy();proto.angle[i]=0.
            proto.p=b.p.copy();proto.p[i]=0.
            entries=[];centers=[]
            def beads(x,r,n=8):
                # Record the true centre before the selected addition and
                # before the float32 publication conversion.
                centers.append((x,r,n))
                return sf.beads(x,r,n)
            def keep(name,p,c,r,T,*extra):
                source=centers[-1] if name.startswith(('seeds','flour')) else None
                entries.append((name,p,c,r,extra,source))
            FunctionType(sf.fruit.__code__,dict(vars(sf),beads=beads))(keep,proto,i)
            self.raw[i]=(stamp,entries)
        else:entries=previous[1]
        rot=sf.rx(b.angle[i]);origin=b.p[i]
        for name,v,col,rough,extra,source in entries:
            if name.startswith(('stem','calyx','residue')):
                add(name,v,col,rough,21.,*extra)
                continue
            layer=2 if name.startswith('skin') else 0 if name.startswith(('face','seeds')) else 1
            if source is None:p=self.project.local(v,origin,rot)
            else:
                rest,r,n=source
                center=origin+rest@rot
                if name.startswith('seeds') and abs(sf.cos(b.angle[i]))<=.98:
                    p=sf.beads(center*0,r,n)@rot+center[:,None,None,:]
                else:p=sf.beads(center,r,n)
            add(name,p,col,rough,b.T[i,layer],*extra)
    def filling(self,b,i,add):
        # Before any material mixing, denaturation, oil transfer or seasoning
        # the selected pork field is local to each moving charge. Apply the
        # actual support/packing map to every vertex on every publication.
        if (b.tack or b.pack[i] or b.set[i] or b.T[i,3]>48 or b.coat[i] or b.oil[i] or
            b.evap[i,1] or b.brown[i,0] or b.leekcut or b.dispensed['black_pepper']):
            sf.pork(add,b,i)
            return
        if i not in self.mince:
            proto=copy.copy(b)
            proto.p=b.p.copy();proto.p[6+i]=0.
            proto.bond=b.bond.copy();proto.bond[i]=False;proto.tag=''
            def keep(name,p,color,r,temp):
                self.mince[i]=(name,p,color,r)
            sf.pork(keep,proto,i)
        name,coords,c,r=self.mince[i]
        add(name,sf.pocket(b,i,coords),c,r,b.T[i,3])
    def solve(self,b,static,pack):
        # The selected loaded-skin correction is part of both implementations
        # below. It uses this tick's real support and softening and never feeds
        # a corrected coordinate back into the physics or the thermal state.
        active=(b.tack or b.leekcut or b.dispensed['black_pepper'] or b.pack.any()
                or b.set.any() or b.soft.any() or b.coat.any() or b.oil.any()
                or b.film.any() or b.brown.any() or b.gap.any() or b.dust.any())
        if active:
            if self.native:
                solved=self.native.aux(b,static)
                solved.update(self.pieces(b,{})[0])
                return solved
            return sf.surfaces(b,static)
        result={}
        def add(name,p,c,r,T,metal=0,opacity=1):
            # Keep only invariant pigment and index data. Refresh temperature
            # and the unrounded world position whenever they are observed.
            shape=p.shape
            prev=self.palette.get(name)
            if isinstance(c,np.ndarray):
                same=prev is not None and prev[0] is c
                if same and prev[1]==shape and prev[4]==c.tobytes():
                    x=np.ascontiguousarray(p.reshape(-1,3),dtype='f')
                    result[name]=x,prev[2],prev[3],float(r),float(T),float(metal),float(opacity)
                    return
            elif prev is not None and prev[1]==shape and isinstance(prev[0],tuple) and tuple(c)==prev[0]:
                x=np.ascontiguousarray(p.reshape(-1,3),dtype='f')
                result[name]=x,prev[2],prev[3],float(r),float(T),float(metal),float(opacity)
                return
            row=result[name]=pack(name,p,c,r,T,metal,opacity)
            if isinstance(c,np.ndarray):
                self.palette[name]=(c,shape,row[1],row[2],c.tobytes())
            else:self.palette[name]=(tuple(c),shape,row[1],row[2],None)
        if static:sf.table(add)
        self.kitchen(add,b);sf.greens(add,b);sf.tools(add,b)
        for i in range(6):
            self.shell(b,i,add)
            self.filling(b,i,add)
        return result
