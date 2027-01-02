"""Registered temperatures at native depth pixel centres, in centikelvin."""
import numpy as np

class Registration:
    def __init__(self):
        y,x=np.indices((162,288))
        self.xy=np.column_stack((x.ravel()*4+2.5-576,y.ravel()*4+2.5-324))

    def register(self,tick,action,dep,raw,names,arrays,fx,eye,rotation,pin_C,front_C,air,parcels):
        ids=raw[2::4,2::4].ravel();z=dep[2::4,2::4].ravel()
        temp=np.zeros(len(ids),'uint16')
        # Group valid pixels once. Back-project only tissue hits and the
        # first sample of each isothermal surface, in native scan order.
        valid=np.flatnonzero((z>0)&np.isfinite(z))
        if not len(valid):raise RuntimeError(('no depth',tick))
        order=valid[np.argsort(ids[valid],kind='stable')]
        codes=ids[order]
        edges=np.r_[0,np.flatnonzero(codes[1:]!=codes[:-1])+1,len(order)]
        counts={};samples={}
        for lo,hi in zip(edges,edges[1:]):
            path=names.get(int(codes[lo]),'')
            mask=order[lo:hi]
            if '/World/Bramley/' in path:
                label=path.split('/World/Bramley/')[1].split('/')[0].strip(" '}\"")
                if label not in arrays:continue
                key=label.partition('__')[0]
                v,_,_,field=arrays[label]
                iso=np.ptp(field)==0
                use=mask[:1] if iso else mask
                rays=np.empty((len(use),3));rays[:,:2]=self.xy[use]/fx;rays[:,2]=1.
                pos=eye+z[use,None]*(rays@rotation)
                if iso:
                    values=field[:1];distance=0.
                else:
                    dist,idx=self.locate(label,v,pos)
                    values=field[idx];distance=dist[0]
                temp[mask]=np.rint((values+273.15)*100).astype('uint16')
                n,a,b=counts.get(key,(0,np.inf,-np.inf))
                counts[key]=[n+len(mask),min(a,values.min()),max(b,values.max())]
                samples.setdefault(key,[pos[0],values[0],distance])
            elif '/World/GravityBolt' in path:
                temp[mask]=round((273.15+pin_C)*100)
            elif '/World/OvenDoor' in path or '/World/Range/console' in path:
                temp[mask]=round((273.15+front_C)*100)
            elif '/World/Range/' in path:
                if any(q in path for q in ('grate','rail','liner','track')):temp[mask]=round((273.15+air)*100)
            elif '/World/' in path and not any(s in path for s in ('OvenDoor','Dial','Range','Light','Panel')):
                temp[mask]=29415
        if not temp.any():raise RuntimeError(('empty thermal',tick))
        if 'cream_C' in parcels:
            for key in ('grist','fines','oats','oatFold','flour','sugar','butter','salt'):
                if key in counts and not (parcels['crumb_C'].min()-.001 <= counts[key][1] <= counts[key][2] <= parcels['crumb_C'].max()+.001):
                    raise ValueError(('crumb temperature outside solver',key,counts[key]))
        if action in ('reset','release') and not counts:
            raise RuntimeError(('missing registered material',tick))
        return temp.reshape(162,288),counts,samples
