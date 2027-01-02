"""Shared single-sample path tracer with spatial denoising."""
import carb

def spatial_profile(room):
    c=carb.settings.get_settings()
    bounces,transmission = room.physics["render_bounces"]
    c.set('/rtx-transient/post/aa/limitedOps',False)
    c.set('/rtx/rtpt/maxBounces',bounces)
    c.set('/rtx/rtpt/maxSpecularAndTransmissionBounces',transmission)
    c.set('/rtx/rendermode','PathTracing')
    for key,value in {'spp':1,'totalSpp':1,'clampSpp':1,'maxBounces':bounces,
        'maxSpecularAndTransmissionBounces':transmission,'maxVolumeBounces':0,
        'temporalAccumulation':False,'optixDenoiser/enabled':True,
        'optixDenoiser/temporalMode/enabled':False,'optixDenoiser/AOV':False,
        'arearestirdof/temporalReuseEnabled':False,'lightcache/cached/enabled':False,
        'cached/enabled':False,'ris/meshLights':False,'dlss/enabled':False}.items():
        c.set('/rtx/pathtracing/'+key,value)
    for key in ['/rtx/post/dlss/enabled','/rtx/taa/enabled','/rtx/post/motionblur/enabled','/rtx-transient/dlssg/enabled']:
        c.set(key,False)
    c.set('/rtx/post/aa/op',0)
    profile=dict(renderer=c.get('/rtx/rendermode'),total_spp=c.get('/rtx/pathtracing/totalSpp'),
        temporal=c.get('/rtx/pathtracing/temporalAccumulation'),
        denoiser=c.get('/rtx/pathtracing/optixDenoiser/enabled'),
        aa=c.get('/rtx/post/aa/op'),resolution=[1152,648])
    if profile['renderer']!='PathTracing' or profile['total_spp']!=1 or profile['temporal'] or not profile['denoiser']:
        raise RuntimeError(('wrong spatial rendering profile',profile))
    profile.update(bounces=c.get('/rtx/pathtracing/maxBounces'),
                   transmission=c.get('/rtx/pathtracing/maxSpecularAndTransmissionBounces'))
    if profile['bounces']!=bounces or profile['transmission']!=transmission:
        raise RuntimeError('Projection mismatch')
    return profile
