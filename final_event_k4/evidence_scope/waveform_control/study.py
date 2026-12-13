from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import OUT,CACHE
from shared_gate import write_fixed
from trace_cost import digest,read

MODELS=("qwen","dasheng","voxtral")
ARMS=("aligned","donor","text")


def hashed(s):
    return sha256(s.encode()).hexdigest()


def build():
    files=[HERE/"PROTOCOL.md", HERE/"study.py", HERE/"infer.py", HERE/"grades.py", HERE/"summary.py",
           OUT/"frozen.json",OUT/"grade.py",OUT/"grade_packets.py",OUT/"judge_weights.json",OUT/"acoustic.py",
           OUT/"sample.json", OUT/"media_all.json",OUT/"complete_audit.json",OUT/"route_agreement_all.json",
           OUT/"complete_source_audit.json",OUT/"spoken_repairs/evaluate_spoken.py"]
    old=read(OUT/"frozen.json")
    assert all(digest(Path(p))==v for p,v in old["files"].items())
    targets={r["key"] for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    samples={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test" and r["key"] in targets}
    media={r["video"]:r for r in read(OUT/"media_all.json")["clips"]}
    def clip(k):return media[samples[k]["video"]]
    ordered=sorted(targets,key=lambda k:(clip(k)["samples"],hashed("donor/"+k)))
    assert len(ordered)==186 and len({samples[k]["video"] for k in ordered})==len(ordered)
    rows={}
    for a,b in zip(ordered[::2],ordered[1::2],strict=True):
        for k,v in ((a,b),(b,a)):
            c=clip(k);assert c["status"]=="decoded" and c["wav_sha256"]!=clip(v)["wav_sha256"]
            rows[k]=dict(key=k,donor=v,pair=min(a,b),video=samples[k]["video"],release=samples[k]["release_id"],
                         turn=samples[k]["turn"],stratum=samples[k]["stratum"],samples=c["samples"],
                         wav_sha=c["wav_sha256"],path=c["path"])
    orders=list(permutations(ARMS)); sequence=sorted(rows,key=lambda k:hashed("presentation/"+k))
    for i,k in enumerate(sequence):rows[k]["order"]=list(orders[i%len(orders)])
    archives={}
    for m in MODELS:
        path=OUT/m/"sessions.jsonl";archives[m]=digest(path)
        assert archives[m]==read(OUT/m/"trace_audit.json")["sessions_sha256"]
    obj=dict(files={str(p):digest(p) for p in files},sessions=archives,source=read(OUT/"intake.json")["sha256"]["CAP.json"],
             sequence=sequence,rows=rows)
    write_fixed(HERE/"frozen.json",obj)
    return obj


if __name__=="__main__":build()
