from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from screen import HERE,CACHE,read,digest,write_fixed
from media import IndexReader,decode,imageio_ffmpeg

def run():
    p=HERE/"eligibility.json";s=read(p)
    vids=[r["video"] for r in s["rows"].values() if r["form"].isupper()]
    assert len(vids)==len(set(vids))
    with ZipFile(IndexReader()) as z:
        entries={Path(v.filename).stem:v for v in z.infolist() if v.filename.endswith(".mp4")}
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    with ThreadPoolExecutor(max_workers=2) as pool:
        clips=list(pool.map(lambda v:decode(v,entries[v],CACHE.parent/"audio",exe),vids))
    write_fixed(HERE/"media.json",dict(eligibility=digest(p),clips=clips))
    print(len(vids),"recordings requested,",sum(v["status"]=="decoded" for v in clips),"decoded",flush=True)

if __name__=="__main__":run()
