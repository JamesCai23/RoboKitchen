"""Make an explicitly labelled RGB review aid outside a raw recording."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import audit_native


def render(recording, out, indices=None, *, cols=3, width=480, closeups=False):
    root, out = Path(recording), Path(out)
    if root.resolve() in out.resolve().parents:
        raise ValueError("Keep review sheets outside the recording")
    result = audit_native(root)
    if not result["integrity_ok"]:
        raise ValueError(result["errors"])
    frames = result["frames"]
    if indices is None:
        if closeups:
            indices = [i for i, frame in enumerate(frames) if "closeup" in frame]
        else:
            count = min(len(frames), 9)
            indices = [round(i*(len(frames)-1)/(count-1)) for i in range(count)]
    if not indices or len(indices)>48 or not all(0 <= i < len(frames) for i in indices):
        raise ValueError("Choose one to 48 recorded indices")
    height = round(width*9/16)
    font = ImageFont.load_default()
    top, gap, base = 55, 8, 38
    canvas = Image.new("RGB", ((width+gap)*cols+gap, top+math.ceil(len(indices)/cols)*(height+base)), "#12191f")
    pen = ImageDraw.Draw(canvas)
    pen.text((gap,8), f"{result['task_id']}    {result['cue']['title']}    |    RGB review only    |    {result['run_id']}",
             fill="white", font=font)
    pen.text((gap,27), result["inspection"]["critical_occlusion"], fill="#bcdfd5", font=font)
    for n, i in enumerate(indices):
        f = frames[i]
        name = f["closeup"] if closeups else f["rgb"]
        x, y = gap+(n%cols)*(width+gap), top+(n//cols)*(height+base)
        with Image.open(root/name) as src:
            canvas.paste(src.resize((width,height), Image.Resampling.LANCZOS), (x,y))
        pen.text((x,y+height+5), f"{i:04d}    {f['sim_s']:.2f} s    {f['phase']}    {f['tag']}    {name}",
                 fill="white", font=font)
    with out.open("xb") as stream:
        canvas.save(stream, "PNG")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording")
    p.add_argument("out")
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--closeups", action="store_true")
    a = p.parse_args()
    render(a.recording, a.out, a.indices, closeups=a.closeups)
