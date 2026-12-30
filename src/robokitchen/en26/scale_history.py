"""Per-container scale witnesses for complete native load channels."""
import math
from .registry import check


def scalar(x):
    check(type(x) in (int,float) and math.isfinite(x),'unreadable scale measurement')
    return x


def inside(x,limit):
    lo,hi=limit
    return x is not None and (lo is None or scalar(x)>=lo) and (hi is None or scalar(x)<=hi)


class History:
    def __init__(self,task,spec,hz):
        self.tubs=task=='01P'
        self.keys=('tub_a','tub_b') if self.tubs else ('BoxA','BoxB')
        self.tare={}
        self.samples={}
        self.pending={k:[] for k in self.keys}
        self.contacts={}
        self.pending_mat={k:[] for k in self.keys}
        self.mat={}
        self.enabled=None
        self.tolerance=spec['always']['scale_error_g'][1]
        stages={s['stage']:s for s in spec['ordered']}
        stage=stages['weigh' if self.tubs else 'portion']
        self.duration=1+math.ceil(hz*stage['hold_s'])
        self.limits=stage['limits']
        self.tare_limits=self.limits if self.tubs else stages['tare']['limits']
        self.seals=None if self.tubs else stages['seal']['limits']
        self.dropped=[]

    def track(self,row,v):
        t=row['tick']
        if self.enabled is None:self.enabled='scale_tracks' in row
        check(self.enabled==('scale_tracks' in row),'partial scale history')
        if not self.enabled:return
        readings=row['scale_tracks']
        check(isinstance(readings,dict) and set(readings)==set(self.keys),'missing container track')
        self.supported=True
        seen=set()
        for s,key in zip('ab',self.keys):
            a=readings[key]
            parts=a['parts_g']
            check(isinstance(parts,dict) and all(scalar(m)>0 for m in parts.values())
                  and not seen.intersection(parts),'invalid or duplicate on-scale material')
            seen.update(parts)
            ids=sorted(parts)
            total=sum(parts.values())
            if self.tubs:
                check({i for i,x in row['items'].items() if x['zone']==key}
                      ==set(parts).intersection(row['items']),'inconsistent tub membership')
                opened=inside(v['lid_on_scale_g'],self.limits['lid_on_scale_g'])
            else:
                check(set(ids)==set(row['contents'][key]),'inconsistent sample membership')
                check(type(a['lid_bound']) is bool,'unobserved lid')
                seam='sample_seam_'+s+'_mm'
                opened=not a['lid_bound'] and scalar(v[seam])>self.seals[seam][1]
                # Observe the mat at portioning, not the load of residual meat during weighing.
                mat=a['mat_N']
                check(isinstance(mat,dict) and all(scalar(z)>=0 for z in mat.values()),'bad mat contact')
                q=self.pending_mat[key]
                if inside(sum(mat.values()),self.limits['mat_load_N']):
                    q.append((t,[i for i,z in mat.items() if z>0]))
                    del q[:-self.duration]
                    if len(q)==self.duration:
                        self.mat.setdefault(key,[q[0][0],t])
                        for when,items in q:
                            for i in items:self.contacts.setdefault(i,when)
                else:q.clear()
            gross=scalar(a['gross_g'])
            check(type(a['forced']) is bool,'invalid scale control')
            on_pad=scalar(a['pad_N'])>0
            base=scalar(a['base_N'])
            self.supported &= on_pad or base>0
            tare_key='tare_'+s+'_g'
            net_key='net_'+s+'_g'
            tare=v[tare_key]
            net=v[net_key]
            if tare is not None:scalar(tare)
            if net is not None:scalar(net)
            if key in self.tare and self.tare[key]['g']!=tare:self.tare.pop(key)
            steady=opened and on_pad and not a['forced']
            if (steady and not ids and inside(tare,self.tare_limits[tare_key])
                    and abs(gross-tare)<=self.tolerance and abs(scalar(a['empty_g'])-tare)<=self.tolerance):
                self.tare.setdefault(key,dict(tick=t,g=tare))
            prev=self.samples.get(key)
            if prev and (key not in self.tare or ids!=prev['ids'] or
                         not inside(total,self.limits[net_key]) or
                         abs(total-prev['inventory_g'])>self.tolerance or abs(total-prev['net_g'])>self.tolerance):
                self.dropped.append([key,t,prev['span']])
                del self.samples[key]
            good=(steady and key in self.tare and bool(ids)
                  and inside(net,self.limits[net_key]) and inside(total,self.limits[net_key])
                  and abs(gross-tare-net)<=self.tolerance and abs(total-net)<=self.tolerance
                  and (self.tubs or (key in self.mat and all(i in self.contacts for i in ids))))
            q=self.pending[key]
            if not good or (q and (q[-1][1]!=ids or q[-1][2]!=tare)):q.clear()
            if good:
                q.append((t,ids,tare,net,total))
                del q[:-self.duration]
                if len(q)==self.duration and key not in self.samples:
                    self.samples[key]=dict(span=[q[0][0],t],ids=ids,inventory_g=total,net_g=net)
        if not self.tubs:
            total_load=sum(sum(x['mat_N'].values()) for x in readings.values())
            check(abs(total_load-scalar(v['mat_load_N']))<=1e-6,'inconsistent portioning load')
        self.ready=len(self.samples)==len(self.keys)

    def summary(self):
        return dict(empty=self.tare,mat_spans=self.mat,mat_contact_ticks=self.contacts,
                    samples=self.samples,invalidated=self.dropped)
