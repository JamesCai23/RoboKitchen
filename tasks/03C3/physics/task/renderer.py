"""Single synchronous Hydra product. Preserve 03C3 path tracing and transmission."""
import os
from pathlib import Path
import sys

RENDER_OPTIONS={
    '/app/hydraEngine/waitIdle':True, '/app/renderer/waitIdle':False,
    '/app/asyncRendering':False, '/rtx/ecoMode/enabled':False,
    '/rtx-transient/post/aa/limitedOps':False,'/rtx/rendermode':'PathTracing',
    '/rtx/post/aa/op':0,'/rtx/post/dlss/enabled':False,'/rtx/taa/enabled':False,
    '/rtx/post/motionblur/enabled':False,'/rtx-transient/dlssg/enabled':False,
    '/omni/replicator/RTSubframes':1,'/omni/replicator/captureMotionBlur':False,
}
RENDER_OPTIONS.update({'/rtx/pathtracing/'+key:value for key,value in {
    'spp':1,'totalSpp':1,'clampSpp':1,'maxBounces':2,
    'maxSpecularAndTransmissionBounces':6,'maxVolumeBounces':0,
    'temporalAccumulation':False,'optixDenoiser/enabled':True,
    'optixDenoiser/temporalMode/enabled':False,'optixDenoiser/AOV':False,
    'arearestirdof/temporalReuseEnabled':False,'lightcache/cached/enabled':False,
    'cached/enabled':False,'ris/meshLights':False,'dlss/enabled':False,
}.items()})
LOAD_OPTIONS=('/rtx/materialDb/syncLoads','/rtx/hydra/materialSyncLoads','/omni/kit/plugin/syncUsdLoads')

def pin_helper():
    # Workers created after camera warmup otherwise inherit the control mask.
    if os.environ.get('RK_HELPER_MASK'):
        os.sched_setaffinity(0,{int(cpu) for cpu in os.environ['RK_HELPER_MASK'].split(',')})
