"""Synchronous sensor capture in the robot mast frame. Private label data stays here."""
import os,json,math, time, wave
from pathlib import Path
import cv2,numpy as np
from PIL import Image
import omni.replicator.core as rep
from robokitchen.backends.isaacsim.live import W,H
from robokitchen.backends.isaacsim.robot_camera import RobotCamera
from .coverage import explain_empty

import warp as wp

@wp.kernel
def gather(depth:wp.array2d(dtype=wp.float32), ids:wp.array2d(dtype=wp.uint32),
           outz:wp.array2d(dtype=wp.float32), outid:wp.array2d(dtype=wp.uint32)):
    v,u=wp.tid()
    outz[v,u]=depth[v*4+2,u*4+2]
    outid[v,u]=ids[v*4+2,u*4+2]

class Sensors:
    def __init__(self,room):
        self.env=room
        self.last=-1;self.ear=0;self.frames=[];self.last_outputs=None
        self.focal=.5*W/math.tan(math.radians(room.fov/2))
        self.ann=[]; self.pinned=None
        cv2.setNumThreads(1)
        for name in ('rgb','distance_to_image_plane','instance_id_segmentation'):
            a=rep.AnnotatorRegistry.get_annotator(name,device="cuda:0",do_array_copy=False)
            a.attach(room.rp);self.ann.append(a)
        y,x=np.mgrid[2:H:4,2:W:4]
        self.rx=(x+.5-W/2)/self.focal
        self.ry=(y+.5-H/2)/self.focal
        self.params=rep.AnnotatorRegistry.get_annotator("CameraParams",device="cpu")
        self.params.attach(room.rp)
        self.ready=False
        import os
        self.path="graph"
        self.expected_renderer="PathTracing"
        self.mount()
        for i in range(6):self.render()
        if self.path:self._prepare()
        import carb
        if any(not carb.settings.get_settings().get_as_bool(x)for x in ('/app/hydraEngine/waitIdle','/app/renderer/waitIdle')):raise RuntimeError('native completion barrier missing')
        if room.ctx.get_stage_loading_status()[2]:raise RuntimeError('unresolved room dependencies')
        for name in ('/rtx/materialDb/syncLoads','/rtx/hydra/materialSyncLoads','/omni/kit/plugin/syncUsdLoads'):
            carb.settings.get_settings().set_bool(name,False)
        self.nodes=[a.get_node()for a in self.ann+[self.params]]
        self.ready=True
        # Compile shaders with physical time and scoring still stopped.
        assert room.t==0 and room.tick==0 and self.last==-1
        for _ in range(room.physics["warmup_frames"]):
            self.render()
        self._clock()
        assert room.t==0 and room.tick==0 and self.last==-1
        self.expose()
        room.sensor=self

    def _prepare(self):
        # No policy or physics step is active here. The existing six 0-dt
        # steps have attached the four nodes and initialized Replicator.
        import asyncio,carb,omni.timeline,omni.kit.app,omni.graph.core
        self.kit=omni.kit.app.get_app()
        self.tline=tl=omni.timeline.get_timeline_interface()
        self.frozen=tl.get_current_time()
        config=carb.settings.get_settings()
        if self.path=='graph':
            self.env.rp.hydra_texture.set_updates_enabled(True)
            rep.orchestrator.set_capture_on_play(False)
            tl.pause()
            tl.set_auto_update(False)
            tl.commit_silently()
            startup=asyncio.ensure_future(rep.orchestrator.run_async(start_timeline=False))
            for _ in range(120):
                if startup.done():break
                self.kit.update()
                self._clock()
            if not startup.done():
                startup.cancel()
                raise RuntimeError('Camera graph startup timed out')
            startup.result()
            for _ in range(6):
                self.kit.update()
                self._clock()
        self._clock()
        if config.get_as_bool('/app/asyncRendering') or config.get_as_bool('/rtx/hydra/supportMultiTickRate'):
            raise RuntimeError('Unexpected asynchronous or multi-tick rendering')
        self.dispatch=omni.graph.core.get_node_by_path('/Render/PostProcess/SDGPipeline/PostProcessDispatcher')
        if not self.dispatch:raise RuntimeError('Missing SDG dispatcher')
    def _clock(self):
        tl=self.tline
        if tl.is_playing() or tl.get_current_time()!=self.frozen:
            raise RuntimeError('Replicator advanced the physics clock')
    def mount(self):
        k=self.env
        RobotCamera.mount(self)
        if k.fabric is not None:
            k.fabric.force_update(float(k.t),max(0.,k.t-k.fabric_uploaded))
            k.fabric_uploaded=k.t
        else:
            k.eng.update_transformations(False, True, False)
        self.usd_ns=time.monotonic_ns()
        k.cam_pose()
        base,U=k.base_pose();r,u,f=k.basis()
        M=np.eye(4)
        M[:3,:3]=U.T@np.column_stack([r,-u,f])
        M[:3,3]=U.T@(k.eye-base)
        self.cal=dict(width=W,height=H,fx=self.focal,fy=self.focal,cx=W/2,cy=H/2,
                      optical_to_base=M.tolist())
        self.optical_axes=(f,r,u)
    def render(self):
        if self.ready:pre=[int(n.get_compute_count()) for n in self.nodes]
        instrument=self.ready and bool(self.path)
        if instrument:
            self._clock()
            before=self.kit.get_update_number()
            dispatch=int(self.dispatch.get_compute_count())
        if self.ready:
            self.cpu_start=(time.thread_time_ns(),time.process_time_ns())
        self.step_begin_ns=time.monotonic_ns()
        if instrument and self.path=='graph':
            self.kit.update()
        else:
            rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True,wait_for_render=not self.ready)
        self.step_done_ns=time.monotonic_ns()
        if self.ready:
            self.render_cpu=[time.thread_time_ns()-self.cpu_start[0],time.process_time_ns()-self.cpu_start[1]]
        if self.expected_renderer:
            import carb
            settings=carb.settings.get_settings()
            actual=settings.get('/rtx/rendermode')
            if self.ready:
                target,transmission=self.env.physics['render_bounces']
                if settings.get('/rtx/pathtracing/maxBounces')!=target or settings.get('/rtx/pathtracing/maxSpecularAndTransmissionBounces')!=transmission or not settings.get('/rtx/pathtracing/optixDenoiser/enabled'):raise RuntimeError('Unexpected Kit setting change')
            if actual!=self.expected_renderer or settings.get('/rtx/pathtracing/totalSpp')!=1:
                raise RuntimeError(('Unexpected optical mode',actual,settings.get('/rtx/pathtracing/totalSpp')))
        if instrument:
            self._clock()
            updates=self.kit.get_update_number()-before
            dispatches=int(self.dispatch.get_compute_count())-dispatch
            if updates<1 or dispatches<1 or (self.path=='graph' and updates!=1):
                raise RuntimeError(('incomplete native update',updates,dispatches))
            self.guard=(updates,dispatches)

        if self.ready:
            self.counts=[int(n.get_compute_count()) for n in self.nodes]
            if any(a<=b for a,b in zip(self.counts,pre)):raise RuntimeError(('incomplete sensor exposure',pre,self.counts))
            par=self.params.get_data()
            row=np.asarray(par['cameraViewTransform'],float).reshape(4,4)
            k=self.env
            expected=np.array(k.op.Get().GetInverse())
            self.err=float(min(np.max(np.abs(test-expected))for test in (row,row.T,np.linalg.inv(row),np.linalg.inv(row.T))))
            if self.err>.00012:raise RuntimeError(('camera extrinsic mismatch',self.err))
            if list(par['renderProductResolution'])!=[W,H]:raise RuntimeError('resolution mismatch')
            if abs(float(np.asarray(par['cameraFocalLength']).ravel()[0])*W/float(np.asarray(par['cameraAperture']).ravel()[0])-self.focal)>.12:raise RuntimeError('focal mismatch')
    def expose(self):
        k=self.env
        if self.last>=k.tick:raise RuntimeError('duplicate exposure')
        now=time.monotonic_ns()
        if hasattr(k.adapter,'sync_display'):k.adapter.sync_display()
        if k.kitchen_clock is not None:
            k.kitchen_clock.publish(k.tick)
        posed=time.monotonic_ns()
        self.mount()
        # Project spatial temperature fields from the same pose and geometry as RGB.
        if hasattr(k.adapter, 'raster_begin'):
            k.adapter.raster_begin()
            try:
                self.render()
            finally:
                k.adapter.raster_join()
        else:
            self.render()
        stamp=time.monotonic_ns()
        im,depth,seg=[a.get_data() for a in self.ann]
        aovs=time.monotonic_ns()
        instance=seg['data']
        first=self.pinned is None
        if first:
            if im.shape!=(H,W,4) or depth.shape!=(H,W) or instance.shape!=(H,W):
                raise RuntimeError(('unexpected render planes',im.shape,depth.shape,instance.shape))
            if any(q.device!=wp.get_device('cuda:0') for q in (im,depth,instance)):
                raise RuntimeError('unexpected annotation device')
            self.stream=wp.get_stream(im.device)
            self.metric=[wp.empty((H//4,W//4),dtype=q.dtype,device=q.device) for q in (depth,instance)]
            self.pinned=[wp.empty(q.shape,dtype=q.dtype,device="cpu",pinned=True) for q in (im,*self.metric)]
        wp.launch(gather,(H//4,W//4),inputs=[depth,instance,*self.metric],stream=self.stream)
        for out,src in zip(self.pinned,(im,*self.metric)):
            wp.copy(out,src,stream=self.stream)
        wp.synchronize_stream(self.stream)
        copied=time.monotonic_ns()
        rgba,z,ids=[i.numpy() for i in self.pinned]
        if first and (not np.array_equal(im.numpy(),rgba) or not np.any(rgba[:,:,:3])
                     or not np.array_equal(instance.numpy()[2::4,2::4],ids)
                     or not np.array_equal(depth.numpy()[2::4,2::4],z,equal_nan=True)):
            raise RuntimeError('staging differs from native data')
        self.rgb=cv2.cvtColor(rgba,cv2.COLOR_RGBA2RGB)
        cold=self.last<0
        source_labels=seg['info']['idToLabels']
        if cold:labels={int(i):str(p) for i,p in source_labels.items()}
        fields=k.adapter.surface()
        if k.kitchen_clock is not None:
            from . import clock
            fields={**fields,clock.ROOT:clock.surface_K(k)}
        surfaces=time.monotonic_ns()
        heat,known=self._temperature(k,z,ids,source_labels,fields,cold)
        if cold:
            counts=np.bincount(ids[heat!=0].astype(np.int32))
            observed={labels[int(i)]:int(counts[i])for i in known if i<len(counts) and counts[i]}
        self.heat=heat
        if k.fabric is not None and k.tick>0 and k.fabric_uploaded!=k.t:
            raise RuntimeError("Unpublished rigid state")
        if self.last<0:
            (k.out/'calibration.json').write_text(json.dumps(dict(calibration=self.cal,labels=labels,
                visible=observed,thermal=list(fields),position=k.eye.tolist(),time_s=k.t),indent=2))
            if not observed:raise RuntimeError('task surfaces are not measurable at initial viewpoint')
            Image.fromarray(self.rgb).save(k.out/'mast.jpg',quality=96)
            Image.fromarray(heat).save(k.out/'mast-cK.png')
        n=int(np.count_nonzero(heat))
        self.frames.append(dict(tick=k.tick,request_ns=now,rendered_ns=stamp,delivered_ns=time.monotonic_ns(),
            # Monotonic boundaries, no extra Kit or CUDA synchronization.
            detail_ns=[posed,self.usd_ns,self.step_begin_ns,self.step_done_ns,aovs,copied,surfaces],
            valid=n,native_counts=self.counts,pose_error=self.err,maximum_cK=int(heat.max()),minimum_cK=int(heat[heat>0].min()) if n else 0))
        if n==0:
            self.frames[-1]["empty_view"] = explain_empty(
                k.task,k.tick,self.rgb,heat,z,ids,source_labels,fields,known)
        if hasattr(self,'render_cpu'):self.frames[-1]['kit_cpu_ns']=self.render_cpu
        if k.fabric is not None:self.frames[-1].update(fabric_s=k.fabric_uploaded)
        if self.path:
            self.frames[-1].update(camera=self.path,kit_updates=self.guard[0],sdg_dispatches=self.guard[1])
        self.last=k.tick
        k.recording.frame(k.tick,self.rgb,self.heat,self.frames[-1])

    def _temperature(self,k,z,ids,labels,fields,cold):
        # Reproject depth from exactly this sample, without interpolation across edges.
        valid_depth=np.isfinite(z)&(z>=.012)&(z<=40)
        # Instance values are dense, with at most a few thousand IDs per scene.
        # Construct one lookup table per frame instead of repeatedly scanning 46,656 pixels.
        limit=int(ids.max())
        if limit>1048576:raise RuntimeError('unexpected label range')
        # Dense IDs, no per-ray sort. Preserve np.unique order and cap
        # the scratch footprint before using a native ID as array length.
        valid_ids=np.flatnonzero(np.bincount(ids.ravel()))
        table=np.zeros(int(valid_ids[-1])+1,dtype='uint16')
        zone=np.zeros_like(table,dtype='bool')
        per_ray=[];known=[]
        for ident in valid_ids:
            native_id=int(ident)
            path=str(labels.get(native_id,labels.get(str(native_id),'')))
            if path.startswith('/World/GasOnGlass/') and hasattr(k.adapter,'hob_temperature'):
                zone[ident]=True;known.append(ident);continue
            ref=path
            while ref and ref not in fields:ref=ref.rpartition('/')[0]
            if not ref:continue
            if hasattr(k.adapter,'surface_at') and (ref in getattr(k.adapter,'spatial_paths',()) or ref in getattr(k.adapter,'spatial_fields',())):
                per_ray.append((ident,ref))
            else:
                value=float(fields[ref])
                if 0<value<=655.35:table[ident]=round(value*100)
            known.append(ident)
        heat=table[ids]
        heat[~valid_depth]=0
        def spatial(mask,sampler):
            y,x=np.nonzero(mask&valid_depth)
            if not len(y):return
            f,r,u=self.optical_axes
            rays=f+self.rx[y,x,None]*r-self.ry[y,x,None]*u
            xyz=k.eye+rays*z[y,x,None]
            val=np.asarray(sampler(xyz))
            ok=np.isfinite(val)&(val>0)&(val<=655.35)
            heat[y[ok],x[ok]]=np.rint(100*val[ok]).astype(np.uint16)
        if zone.any():spatial(zone[ids],k.adapter.hob_temperature)
        if per_ray:
            # Resolve each pixel once, retaining both the instance visit order
            # above and the row-major order of pixels within each instance.
            tags=np.zeros(len(table),dtype=np.int32)
            for slot,(ident,_) in enumerate(per_ray,1):tags[ident]=slot
            planes=tags[ids]
            y,x=np.nonzero(valid_depth & (planes!=0))
            if len(y):
                group=planes[y,x]
                order=group.argsort(kind='stable')
                group=group[order];y=y[order];x=x[order]
                bounds=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1,len(y)]
                segments=[(per_ray[group[i]-1][1],slice(i,j)) for i,j in zip(bounds,bounds[1:])]
                f,r,u=self.optical_axes
                rays=f+self.rx[y,x,None]*r-self.ry[y,x,None]*u
                xyz=k.eye+rays*z[y,x,None]
                if getattr(k.adapter, "ray_footprint", False):
                    tol=z[y,x]/self.focal
                    val=np.concatenate([k.adapter.surface_at(path,xyz[sl],tol[sl]) for path,sl in segments])
                elif hasattr(k.adapter,'surface_many'):
                    val=k.adapter.surface_many(segments,xyz)
                else:
                    val=np.concatenate([k.adapter.surface_at(path,xyz[sl]) for path,sl in segments])
                ok=np.isfinite(val)&(val>0)&(val<=655.35)
                heat[y[ok],x[ok]]=np.rint(100*val[ok]).astype(np.uint16)
        if hasattr(k.adapter,"water_rays"):
            k.adapter.water_rays(self,z,ids,labels,heat)
        return heat,known
    def capture(self,root,index,t):
        k=self.env
        assert abs(k.t-t)<1e-6
        if self.last!=k.tick:self.expose()
        prefix='frames/%05d'%index
        ok,b=cv2.imencode('.jpg',self.rgb[:,:,::-1],[int(cv2.IMWRITE_JPEG_QUALITY),94])
        if not ok:raise RuntimeError('JPEG encoding failed')
        (root/(prefix+'.jpg')).write_bytes(b.tobytes())
        Image.fromarray(self.heat).save(root/(prefix+'-cK.png'),compress_level=1)
        start=max(self.ear,k.tick-len(k.pcm))
        n=k.tick-start
        audio=dict(available=n>0,path=None,start_s=start/20.,end_s=t,gap_s=(start-self.ear)/20.)
        if n:
            audio['path']=prefix+'.wav'
            with wave.open(str(root/audio['path']),'wb') as f:
                f.setparams((2,2,48000,n*2400,'NONE','not compressed'))
                f.writeframes(np.asarray(list(k.pcm)[-n:],dtype='<i2').tobytes())
        self.ear=k.tick
        return dict(self.cal,rgb=prefix+'.jpg',time_s=t,audio=audio,
            thermal=dict(path=prefix+'-cK.png',invalid=0,scale_K=.01,stride=4,time_s=t,valid_pixels=int(np.count_nonzero(self.heat))))
    def close(self):
        if self.path=='graph':
            rep.orchestrator.stop()
            for _ in range(30):
                if rep.orchestrator.get_is_stopped():break
                self.kit.update()
            if not rep.orchestrator.get_is_stopped():raise RuntimeError('Camera graph did not stop')
        for item in self.ann+[self.params]:item.detach(self.env.rp)
        self.ann=[]
