"""Wet surfaces. Lengths in metres, mass in grams. Shared by RTX and thermometry."""
from .batch import *

def contact(points,g,opening,leaf):
 # The guide is convex. Fit the entire blade, veins and adhering film to
 # its inside in ladle coordinates, including the seam by the handle.
 R=ry(g.a)
 u=(points-g.p)@R
 z=u[:,2]
 r=np.linalg.norm(u[:,:2],axis=1)
 raw=r.max()
 # As the shutter opens, a falling tip can relax below the steel.
 free=np.clip((.026-z)/.017,0,1)*np.clip((opening-.039)/.005,0,1)
 edge=(min(LINER,opening-.0007) if opening>.043 else LINER)+free*.025
 # The heel of the handle is a vertical rail at y=-46 mm.
 heel=np.exp(-(u[:,0]/.009)**2)*np.clip((-u[:,1]-.026)/.009,0,1)
 edge-=.0053*heel*np.clip((z-.023)/.010,0,1)
 span=.005 if leaf else .002
 bend=np.maximum(0,r-edge+span)
 folded=bend-span*np.tanh(bend/span)
 radius=r-folded
 # Curl compliant margins up the wall, with a diminishing return
 # toward the charge once the local fold exceeds a quarter turn.
 if leaf:
  z+=.83*folded
  radius-=.0023*(1-np.exp(-np.maximum(0,folded-.002)/.004))
 # Resolve support normal to the sloping iris. Keep the open hole
 # clear, and allow for its scallops, bevel and polygon chords.
 supported=(radius>=max(0,opening-.0005))&(free==0)
 pen=np.maximum(0,floor_at(radius)+.00072-z)*supported
 slope=5*.036/CUP*(radius/CUP)**4
 radius-=np.minimum(.35*radius,pen*slope/(1+slope*slope))
 z+=pen/(1+slope*slope)
 z[:]=np.where(supported,np.maximum(z,floor_at(radius)+.00072),z)
 u[:,:2]*=(radius/np.maximum(r,1e-12))[:,None]
 # The rail extends above the rim. Make the same allowance for an
 # upturned tip, irrespective of which side of the blade it belongs to.
 u[:,1]=np.maximum(u[:,1],-.046+.0057*np.exp(-(u[:,0]/.009)**2)
                   -.024*np.clip((.036-z)/.007,0,1))
 radius=np.linalg.norm(u[:,:2],axis=1)
 active=(radius>=opening)&(free==0)
 gap=float(np.min(z[active]-floor_at(radius[active]))) if np.any(active) else None
 return u@R.T+g.p,(float(raw),float(radius.max()),gap)

def depth_field(p,n,f,signal,grams,leaf):
 # Lump the areas of the actual substrate triangles to their nodes.
 # Solve the offset of the coating front for a metered volume, using
 # area projected along the deposition direction. Height is zero on
 # dry triangles. A thick ridge spreads laterally instead of growing
 # without bound at the peaks.
 a,b,c=p[f[:,0]],p[f[:,1]],p[f[:,2]]
 cross=np.cross(b-a,c-a)
 area=np.abs(np.einsum('ij,ij->i',cross,n[f].mean(1)))*.5
 wt=np.bincount(f.ravel(),np.repeat(area/3,3),minlength=len(p))
 volume=grams/RHO
 peak=max(.00145 if leaf else .00185,1.13*volume/max(wt.sum(),1e-12))
 lo,hi=signal.min()-1,signal.max()
 for _ in range(25):
  off=(lo+hi)*.5
  h=peak*np.clip((signal-off)*1.35,0,1)
  if wt@h>volume:lo=off
  else:hi=off
 h*=volume/max(wt@h,1e-18)
 return h,float(wt@h*RHO),wt
