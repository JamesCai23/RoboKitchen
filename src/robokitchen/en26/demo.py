"""Prepare a silent clip only from a reviewer-selected source. No frame synthesis or task labels."""
from pathlib import Path
import json
import subprocess

if __package__:
    from .registry import ROOT, resolve, read, check
else:
    from registry import ROOT, resolve, read, check


def media_path(root, row):
    return Path(root) / row["source"]


def candidates(root=ROOT):
    """An optional local clip can add context, never a different physical task."""
    root = Path(root).resolve()
    clips = {}
    for key, row in resolve().items():
        revision = row["revision"]
        record = dict(task=key, revision=revision, bound=False, available=False)
        path = root / "references" / (key + ".json")
        if path.is_file():
            info = read(path)
            location = (path.parent / info["file"]).resolve()
            check(location.is_relative_to(path.parent), "reference outside media folder")
            record.update(kind="recipe" if "C" in key else "simulation", tag=revision,
                          source=str(location.relative_to(root)), coverage=info["coverage"],
                          bound=(info["task"] == key and info["revision"] == revision),
                          available=location.is_file())
        clips[key] = record
    return clips


def probe(path):
    try:
        import av
    except ImportError:
        streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams",
                            "-of","json",str(path)]))["streams"]
        videos=[x for x in streams if x["codec_type"]=="video"]
        return dict(video_tracks=len(videos),audio_tracks=sum(x["codec_type"]=="audio" for x in streams),
                    frames=int(videos[0]["nb_frames"]),seconds=round(float(videos[0]["duration"]),3))
    with av.open(str(path)) as f:
        v=f.streams.video[0]
        return dict(video_tracks=len(f.streams.video),audio_tracks=len(f.streams.audio),frames=v.frames,
                    seconds=round(float(v.duration*v.time_base if v.duration else f.duration/av.time_base),3))


def silent_copy(source, target):
    """Remux without secondary tracks. The caller owns a fresh private output directory."""
    target=Path(target)
    before=probe(source)
    check(before["frames"]>0 and before["video_tracks"]==1,"single measured video track required")
    with target.open("xb") as handle:
        try:
            try:
                import av
            except ImportError:
                import tempfile
                import shutil
                with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                    temp=Path(tmp)/"silent.mp4"
                    subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(source),"-map","0:v:0",
                                    "-map_metadata","-1","-map_chapters","-1","-an","-c:v","copy",
                                    str(temp)],check=True)
                    with temp.open("rb") as track:
                        shutil.copyfileobj(track,handle)
            else:
                with av.open(str(source)) as src,av.open(handle,"w",format="mp4") as dst:
                    v=src.streams.video[0]
                    out=dst.add_stream_from_template(v)
                    for packet in src.demux(v):
                        if packet.dts is None:
                            continue
                        packet.stream=out
                        dst.mux(packet)
            handle.flush()
            after=probe(target)
            check(after["audio_tracks"]==0 and after["video_tracks"]==1 and after["frames"]==before["frames"]
                  and abs(after["seconds"]-before["seconds"])<.1,"incomplete silent copy")
            return after
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def stage_reference(preparation, directory, approval):
    """Approval stays private. An unmatched revision cannot silently receive a different demo."""
    row=candidates(preparation.root)[preparation.task]
    check(preparation.started is None, "stage reference before starting the preparation clock")
    check(row["revision"]==preparation.row["revision"] and row["available"] and row["bound"],
          "unavailable or mismatched demonstration")
    check(approval["approved"] is True and all(approval[k]==row[k] for k in
          ("task","revision","kind","source","coverage","tag")), "unverified demonstration")
    check(preparation.reference is None, "reference already staged")
    check(row["coverage"] in ("reference","full","partial"), "missing demonstration coverage")
    report = silent_copy(media_path(preparation.root,row),Path(directory)/"reference.mp4")
    preparation.reference = dict(path="reference.mp4", seconds=report["seconds"],
                                 frames=report["frames"], audio=False, seekable=True,
                                 coverage=row["coverage"])
    return report


if __name__=="__main__":
    result=candidates()
    for rec in result.values():
        if rec["available"]:
            rec.update(probe(media_path(ROOT,rec)))
    print(json.dumps(result,ensure_ascii=False,indent=2))
