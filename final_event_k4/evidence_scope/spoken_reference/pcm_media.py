"""Read bounded ranges of the official mixed PCM for the previous and replying speakers."""
import hashlib
import math
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from audio_windows import bounds,clip
from intake_meetings import CACHE,read,fixed,sha,transcripts


def run():
    casefile=D/"transfer_results.json"
    rs=read(casefile)["rows"];speech=transcripts();headers={}
    folder=CACHE/"clarification_transfer";folder.mkdir(exist_ok=True)
    frozen=sha(casefile);result=[]
    for k,r in rs.items():
        dest=folder/(k+".json")
        if dest.exists():
            v=read(dest);assert v["stamp"]==frozen
            assert all(sha(Path(c["path"]))==c["sha256"] for c in v["wave"].values())
            result.append(v);continue
        m=r["meeting"]
        if m not in headers:headers[m]=bounds(m)
        url,offset,total=headers[m];table={s["id"]:s for s in speech[m]}
        q=table[int(k.split("-")[1])]
        windows={}
        for name in ("previous","actual","shifted"):
            segs=[table[i] for i in r["conditions"][name]["segments"]]
            if not segs:continue
            lo=int(math.floor(16000*min(z["start"] for z in segs)))
            hi=int(math.ceil(16000*max(z["end"] for z in segs)))
            if name=="previous":hi=min(hi,math.floor(q["start"]*16000))
            if name=="shifted":
                target=windows.get("actual",windows["previous"])
                length=target[1]-target[0]
                lo=max(0,min((lo+hi-length)//2,total-length));hi=lo+length
                assert hi<16000*(q["start"]-80) or lo>16000*(q["end"]+80)
                assert all(hi<=a or lo>=b for a,b in windows.values())
            assert 0<=lo<hi<=total
            windows[name]=(lo,hi)
        assert set(windows)=={"previous","actual","shifted"}
        media={n:clip(url,offset,a,b,folder/(k+"-"+n+".wav")) for n,(a,b) in windows.items()}
        query=dict(key=k,stamp=frozen,meeting=m,url=url,question=q["text"],wave=media)
        fixed(dest,query);result.append(query)
        print(k,flush=True)
    fixed(D/"pcm_media.json",dict(stamp=frozen,annotation=sha(CACHE/"original.zip"),cases=result))

if __name__=="__main__":run()
