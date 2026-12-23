"""Read the authored camera track without advancing the kitchen physics."""

from robokitchen.data import asset_path

CAMERA = "/World/director"


def inspect():
    from pxr import Usd, UsdGeom

    directory = asset_path("scenes/kitchen_01/pi1")
    path = directory / "playback.usdc"
    stage = Usd.Stage.Open(str(path))
    camera = UsdGeom.Camera.Get(stage, CAMERA)
    if not camera or camera.GetTimeSamples() != list(range(1079)):
        raise ValueError("Incomplete director track")
    return dict(
        stage=str(path),
        camera=CAMERA,
        frames=len(camera.GetTimeSamples()),
        fps=stage.GetTimeCodesPerSecond(),
        movie=str(directory / "simulation.mp4"),
    )


def render(app, stage, out, frames):
    import carb
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    from PIL import Image

    st = carb.settings.get_settings()
    st.set("/rtx/post/aa/op", 3)
    st.set("/rtx/post/dlss/execMode", 2)
    st.set("/rtx/indirectDiffuse/enabled", True)
    st.set("/rtx/ambientOcclusion/enabled", True)
    st.set_float("/rtx/ambientOcclusion/rayLength", 22.0)
    st.set_int("/rtx/ambientOcclusion/minSamples", 2)
    st.set_int("/rtx/ambientOcclusion/maxSamples", 6)
    st.set_int("/rtx/indirectDiffuse/fetchSampleCount", 2)
    st.set_int("/rtx/indirectDiffuse/maxBounces", 3)
    st.set("/rtx/raytracing/fractionalCutoutOpacity", True)
    out.mkdir(parents=True, exist_ok=True)
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    product = rep.create.render_product(CAMERA, (1280, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    try:
        for i, frame in enumerate(frames):
            if not 0 <= frame <= stage.GetEndTimeCode():
                raise ValueError(frame)
            timeline.set_current_time(frame / stage.GetTimeCodesPerSecond())
            app.update()
            for _ in range(3 if not i else 2):
                rep.orchestrator.step(
                    rt_subframes=18, delta_time=0, pause_timeline=True
                )
            image = rgb.get_data()
            if image.ndim != 3 or not np.any(image[:, :, :3]):
                raise RuntimeError("Empty RTX frame")
            Image.fromarray(image[:, :, :3]).save(out / f"{frame:04}.png")
    finally:
        rgb.detach(product)
        product.destroy()
