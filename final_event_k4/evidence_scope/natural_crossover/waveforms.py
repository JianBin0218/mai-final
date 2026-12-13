from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from select_pairs import HERE, CACHE, read, fixed, digest
from media import IndexReader, decode, imageio_ffmpeg


def main():
    panel=read(HERE/"panel.json")
    chosen=[c["video"] for p in panel["pairs"] for c in p["cases"]]
    dest=CACHE.parent/"audio"
    with ZipFile(IndexReader()) as z:
        entries={Path(x.filename).stem:x for x in z.infolist() if x.filename.lower().endswith(".mp4")}
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(max_workers=2) as pool:
        clips=list(pool.map(lambda v:decode(v,entries[v],dest,exe),chosen))
    assert len({r["video"] for r in clips})==len(chosen)
    fixed(HERE/"media.json",dict(panel_sha=digest(HERE/"panel.json"),clips=clips))
    print(len(clips),"source records,",sum(x["status"]=="decoded" for x in clips),"decoded",flush=True)


if __name__=="__main__":
    main()
