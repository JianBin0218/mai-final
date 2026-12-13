from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from media import IndexReader,decode,imageio_ffmpeg
from intake import CACHE
from trace_cost import read,digest


def main():
    import json
    rows=read(D/"sample.json")["cases"]
    with ZipFile(IndexReader()) as z:
        entries={Path(x.filename).stem:x for x in z.infolist() if x.filename.lower().endswith(".mp4")}
    exe=imageio_ffmpeg.get_ffmpeg_exe();dest=CACHE.parent/"audio"
    with ThreadPoolExecutor(max_workers=2) as pool:
        clips=list(pool.map(lambda r:decode(r["video"],entries[r["video"]],dest,exe),rows))
    obj=dict(sample_sha=digest(D/"sample.json"),clips=clips)
    path=D/"media.json"
    if path.exists():assert read(path)==obj
    else:
        part=path.with_suffix(".part");part.write_text(json.dumps(obj,indent=2)+"\n");part.replace(path)
    print(len(clips),sum(c["status"]=="decoded" for c in clips))

if __name__=="__main__":main()
