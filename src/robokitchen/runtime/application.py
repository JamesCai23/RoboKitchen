# Start Kit once in a dedicated worker process.
import os, sys, time
from pathlib import Path
runtime = Path(os.environ['EN26_TRIAL_ROOT'])/'kit_runtime'
runtime.mkdir()
task = os.environ['RK_TASK']
use_fabric = os.environ['RK_POSES'] == 'fabric'
launch_bounces,passes=(int(v) for v in os.environ["EN26_VIEW_BOUNCES"].split(","))
if (launch_bounces,passes) not in ((3,6),(2,4),(2,6),(2,3)):
    raise ValueError("Unknown camera settings")
from isaacsim import SimulationApp

# Start the native simulation, USD/MDL and rendering extensions used here.
# The Isaac installation supplies the extension registry and precompiled shaders.
isaac = Path(os.environ['ISAAC_PATH'])
kit = Path(os.environ['CARB_APP_PATH'])
# Optional Kit-only worker cap. Leave the physical scene, step and GPU unchanged.
threads=int(os.environ.get('RK_KIT_THREADS','6'))
if threads not in (3,4,6):raise ValueError('Expected RK_KIT_THREADS=3, 4 or 6')
print('Kit/PXR worker cap',threads,flush=True)
options = [
    '--ext-folder', str(isaac / 'extscache'),
    '--ext-folder', str(kit / 'extsPhysics'),
    f'--/log/file={runtime}/kit_{time.time_ns()}.log',
    '--/log/fileLogLevel=Warning',
    '--/app/settings/persistent=false',
    '--/app/settings/fabricDefaultStageFrameHistoryCount=3',
    '--/app/extensions/fsWatcherEnabled=false',
    '--/app/extensions/registryEnabled=false',
    '--/app/enableTelemetry=false',
    '--/app/extensions/detailedSolverExplanation=false',
    '--/app/fastShutdown=true',
    '--/rtx-transient/resourcemanager/enableTextureStreaming=false',

    f'--/plugins/carb.tasking.plugin/threadCount={threads}',
    f'--/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}',
    '--/rtx/ecoMode/enabled=false',
    f'--/rtx/shaderDb/shaderCachePath={runtime}/cache/shadercache',
    f'--/rtx/shaderDb/driverShaderCachePath={runtime}/cache/nv_shadercache',
    f'--/rtx-transient/resourcemanager/localTextureCachePath={runtime}/textures',
    '--/app/useFabricSceneDelegate=true',
    '--/app/events/qualifiedNames=true',
    '--/app/vulkan=true',
    '--/app/runLoops/main/manualModeEnabled=true',
    '--/app/runLoops/main/rateLimitEnabled=false',
    '--/app/renderer/skipWhileMinimized=false',
    '--/app/renderer/sleepMsOnFocus=0',
    '--/app/renderer/sleepMsOutOfFocus=0',
    '--/app/asyncRendering=false',
    '--/app/hydraEngine/waitIdle=true',
    '--/app/renderer/waitIdle=true',
    '--/app/updateOrder/checkForHydraRenderComplete=1000',
    '--/rtx/hydra/supportMultiTickRate=false',
    '--/renderer/multiGpu/enabled=false',
]
if os.environ.get("RK_PHYSX_DISPATCHER")=="1":
    options.extend(["--/physics/physxDispatcher=true","--/persistent/physics/numThreads=0"])
options.extend(['--enable','omni.physx.tensors'])
if use_fabric:options.extend(['--enable','omni.physx.fabric'])
for extension in ('isaacsim.simulation_app', 'omni.kit.loop-isaac', 'omni.hydra.rtx',
                  'omni.hydra.usdrt_delegate', 'omni.kit.viewport.window',
                  'omni.replicator.core', 'omni.volume', 'omni.rtx.settings.core'):
    options.extend(['--enable', extension])

# The launcher recognizes portable-root in the process arguments. Isolating
# the writable cache prevents eviction and locking against other applications.
task_args = sys.argv[1:]
sys.argv[1:] = ['--portable-root', str(runtime)]
try:
    app = SimulationApp(
        dict(headless=True, active_gpu=0, physics_gpu=0,
             multi_gpu=False, limit_cpu_threads=threads, disable_viewport_updates=True,
             create_new_stage=False, width=320, height=180,
             renderer='PathTracing', samples_per_pixel_per_frame=1, denoiser=True,
             max_bounces=launch_bounces, max_specular_transmission_bounces=passes, max_volume_bounces=0,
             anti_aliasing=0, extra_args=options),
        experience=str(kit / 'apps' / 'omni.app.empty.kit'),
    )
finally:
    sys.argv[1:] = task_args
