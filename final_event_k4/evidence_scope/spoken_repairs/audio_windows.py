"""Acquire the two 24 s PCM windows by verified HTTP byte ranges, never including the current request."""
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import struct
import time
import wave

import requests
from intake_meetings import CACHE, DOM, HERE, fixed, read, sha, transcripts


def fetch(url, a, b):
    for attempt in range(3):
        try:
            with requests.get(url,params={"range":f"{a}-{b}"},headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},stream=True,timeout=(10,30)) as response:
                response.raise_for_status()
                assert response.status_code==206 and re.fullmatch(fr"bytes {a}-{b}/\d+",response.headers.get("Content-Range",""))
                data=response.content
                assert len(data)==b-a+1
                return data,int(response.headers["Content-Range"].split("/")[-1])
        except requests.RequestException:
            if attempt==2:raise
            time.sleep(2**attempt)


def bounds(meeting):
    url=f"{DOM}{meeting}.interaction.wav"
    h,total=fetch(url,0,255)
    assert h[:4]==b"RIFF" and h[8:12]==b"WAVE"
    j=12; fmt=None
    while j+8<=len(h):
        kind,size=struct.unpack_from("<4sI",h,j)
        if kind==b"fmt ":fmt=struct.unpack_from("<HHIIHH",h,j+8)
        if kind==b"data":
            assert fmt==(1,1,16000,32000,2,16) and j+8+size<=total
            return url,j+8,size//2
        j+=8+size+(size%2)
    raise ValueError(meeting)


def clip(url,offset,begin,end,dest):
    data,_=fetch(url,offset+2*begin,offset+2*end-1)
    import numpy as np
    samples=np.frombuffer(data,dtype="<i2").astype("float32")
    rms=float(np.sqrt(np.mean((samples/32768.)**2)));assert rms>.0001
    with io.BytesIO() as memory:
        with wave.open(memory,"wb") as w:
            w.setparams((1,2,16000,end-begin,"NONE","not compressed"));w.writeframes(data)
        blob=memory.getvalue()
    if dest.exists():assert dest.read_bytes()==blob
    else:
        part=dest.with_suffix(".part");part.write_bytes(blob);part.replace(dest)
    return dict(start_sample=begin,end_sample=end,path=str(dest),sha256=sha(dest),rms=rms)


def run():
    with (HERE/"review.csv").open() as f:review=list(csv.DictReader(f))
    manifest=read(HERE/"candidates.json")
    assert sha(CACHE/"original.zip")==manifest["annotation_sha256"]
    assert [r["key"] for r in review]==[r["key"] for r in manifest["rows"]]
    raw=transcripts();result=[];headers={};dest=CACHE/"windows";dest.mkdir(exist_ok=True)
    for s,r in zip(manifest["rows"],review,strict=True):
        assert r["status"] in ("preceding","overlap","uncertain","elaboration","elsewhere","not_request")
        if r["status"]!="preceding":
            assert not r["prior"] and not r["later"];continue
        m=s["meeting"];rows=raw[m];lookup={x["id"]:x for x in rows}
        q=lookup[s["id"]];cut=int(math.floor(16000*q["start"]));length=24*16000
        prior=[lookup[int(k)] for k in r["prior"].split("+")]
        verify=[lookup[int(k)] for k in r["later"].split("+")]
        hist=[x for x in rows if x["start"]>=((cut-length)/16000) and x["end"]<=cut/16000]
        assert history_ids(prior)<=history_ids(hist) and all(x["start"]>=q["start"] for x in verify),s["key"]
        if m not in headers:headers[m]=bounds(m)
        url,offset,total=headers[m]
        assert 0<=cut-length<cut<=total
        alternatives=[x for x in rows if 24<=x["end"] and x["end"]*16000<total and
                      (x["end"]<q["start"]-90 or x["end"]-24>q["end"]+90) and len(x["text"].split())>=8]
        c=min(alternatives,key=lambda x:hashlib.sha256((s["key"]+"/foil/"+str(x["id"])).encode()).digest())
        end=int(c["end"]*16000)
        clips={kind:clip(url,offset,stop-length,stop,dest/(s["key"]+"-"+kind+".wav"))
               for kind,stop in (("matched",cut),("shifted",end))}
        speakers=sorted({x["speaker"] for x in hist})
        public=[dict(id=x["id"],speaker=chr(65+speakers.index(x["speaker"])),text=x["text"]) for x in hist]
        result.append(dict(key=s["key"],meeting=m,question=q["text"],url=url,history=public,wave=clips,
                           prior_ids=sorted(history_ids(prior)),later_ids=sorted(history_ids(verify)),
                           reference=r["target_or_reason"]))
        print(s["key"],flush=True)
    fixed(HERE/"windows.json",dict(annotation_sha=sha(CACHE/"original.zip"),audit_sha=sha(HERE/"review.csv"),
                                  recordings=len({r["meeting"] for r in result}),cases=result))


def history_ids(rows):return {x["id"] for x in rows}


if __name__=="__main__":run()
