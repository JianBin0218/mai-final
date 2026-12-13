from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from memory import HERE,CACHE,read,digest,fixed
from media import IndexReader,decode,imageio_ffmpeg


def main():
    cases=read(HERE/"sample.json")["cases"]
    with ZipFile(IndexReader()) as z:
        entries={Path(x.filename).stem:x for x in z.infolist() if x.filename.lower().endswith(".mp4")}
    exe=imageio_ffmpeg.get_ffmpeg_exe();dest=CACHE.parent/"audio"
    with ThreadPoolExecutor(max_workers=2) as pool:
        clips=list(pool.map(lambda r:decode(r["video"],entries[r["video"]],dest,exe),cases))
    fixed(HERE/"media.json",dict(sample_sha=digest(HERE/"sample.json"),clips=clips))
    print(len(clips),"clips",sum(c["status"]=="decoded" for c in clips),"decoded",flush=True)


if __name__=="__main__":main()
