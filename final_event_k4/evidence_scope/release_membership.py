"""Record project split and published AVSD baseline reference-file membership separately."""
from collections import Counter, defaultdict
from hashlib import sha1
from intake import CACHE, OUT, REV
from shared_gate import write_fixed
from trace_cost import digest, read

BLOBS = {"valid":"89f6093e02eeeada18eb36500b60758ee06e485b","test":"6232fdd9c1bfdc5d6f13758ab0a4a3c792a5ff6f"}


def run():
    source=read(CACHE/"CAP.json")
    published=defaultdict(dict)
    for part,blob in BLOBS.items():
        p=CACHE/("charades_"+part+"_ref.json");raw=p.read_bytes()
        assert sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob
        values=read(p)
        ids={v["id"]:v["name"] for v in values["images"]}
        assert len(ids)==len(values["images"])==len(values["annotations"])
        for a in values["annotations"]:
            name=ids[a["image_id"]]
            vid,ordinal=name.split("_");position=int(ordinal)-1
            assert position>=0 and part not in published[vid,position]
            published[vid,position][part]=a["caption"]
    samples=read(OUT/"sample.json")["samples"]
    groups=defaultdict(Counter);rows={}
    for s in samples:
        k=s["key"];vid=s["release_id"];n=s["turn"]
        parts=published.get((vid,n),{})
        original=source[vid][n]["answer"]
        r=dict(split=s["split"],stratum=s["stratum"],members=sorted(parts),
               exact_answer_match={p:a==original for p,a in parts.items()})
        assert k not in rows
        rows[k]=r;label="+".join(r["members"]) or "unlisted"
        groups[s["split"]][label]+=1
    split={split:{s["video"] for s in samples if s["split"]==split} for split in groups}
    assert set(split)=={"dev","test"} and split["dev"].isdisjoint(split["test"])
    checked=[v for r in rows.values() for v in r["exact_answer_match"].values()]
    result=dict(release_revision=REV,git_blobs=BLOBS,project_sample_sha=digest(OUT/"sample.json"),rows=rows,
              project_split_source_overlap=0,summary={k:dict(v) for k,v in groups.items()},
              matches=sum(checked),comparisons=len(checked),note="Project split by source video. Membership refers to the exact turn in these two public baseline reference files. Unlisted does not establish training membership. Base model exposure is unknown.")
    write_fixed(OUT/"release_membership.json",result)
    print(result["summary"],sum(checked),len(checked))

if __name__=="__main__":run()
