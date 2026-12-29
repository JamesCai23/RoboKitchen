"""Prepare a silent clip only from a reviewer-selected source. No frame synthesis or task labels."""
from pathlib import Path
import json
import subprocess

if __package__:
    from .registry import ROOT, FINAL, resolve, read, check
else:
    from registry import ROOT, FINAL, resolve, read, check


def media_path(root, row):
    original=Path(root)/row["source"]
    if row["kind"]=="recipe" or original.is_file():
        return original
    return Path.home()/".cache"/"robokitchen-en26"/row["source"]


def candidates(root=ROOT):
    root=Path(root).resolve()
    rows=resolve(root)
    selected=read(root/FINAL/"selected.json")
    manifest=root/FINAL/"recordings.json"
    index={r["id"]:r for r in read(manifest)["tasks"]} if manifest.is_file() else {}
    stored=read(Path(__file__).with_name("operations.json"))
    results={}
    for k,row in rows.items():
        rev=row["revision"]
        if "film" in row["paths"]:
            kind="recipe"
            source=row["paths"]["film"]
            tag=rev
            coverage="reference"
        else:
            kind="simulation"
            item=index.get(k)
            if item is None and stored[k]["revision"]==rev and selected[k]["clip"]==stored[k]["source"]:
                saved=stored[k]
                item=dict(revision=rev,recordings=[dict(url=str((root/saved["source"]).resolve()),
                          coverage=saved["coverage"],tag=saved["tag"])])
            if not item or not item.get("recordings"):
                results[k]=dict(task=k,revision=rev,kind=kind,available=False,reason="missing recording index")
                continue
            clip=item["recordings"][0]
            path=(root/FINAL/clip["url"]).resolve()
            check(path.is_relative_to(root),f"{k} media path outside workspace")
            source=str(path.relative_to(root))
            coverage=clip["coverage"]
            tag=clip["tag"]
        bound=(rev==selected[k]["revision"] and (kind=="recipe" or (
            item["revision"]==rev and path==(root/selected[k]["clip"]).resolve())))
        # The water05 selection explicitly names levels. Its PCM and timing were checked
        # against m08r05wet1. Require the exact triple and both live manifest bindings.
        alias=(k,rev,tag,source)==("08M","water05","levels","authority/previews/08M-levels.mp4")
        results[k]=dict(task=k,revision=rev,kind=kind,source=source,tag=tag,coverage=coverage,
                        tag_matches=tag==rev,bound=bound and (tag==rev or alias))
        results[k]["available"]=media_path(root,results[k]).is_file()
    check(selected==read(root/FINAL/"selected.json"),"selection changed during demonstration lookup")
    return results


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
