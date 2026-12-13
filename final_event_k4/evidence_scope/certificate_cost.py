"""Observed batch throughput of certificate construction and acoustic replay time it could avoid."""
from statistics import median
import json
from certificate_reader import MODELS, OUT, CACHE, read, digest, write_fixed


def main():
    path=OUT/"certificate_reader.json"
    report=read(path)
    ratings=read(OUT/"structured_test.json")
    assert digest(OUT/"structured_test.json")==report["ratings"]
    cache=CACHE.parent/"structured_rater"/ratings["source"]
    keys=[r["key"] for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"]
    assert [r["key"] for r in ratings["rows"]]==keys
    clocks=[]
    for r in ratings["rows"]:
        case=cache/(r["key"]+".json")
        assert read(case)==r
        clocks.append(case.stat().st_mtime_ns)
    assert len(clocks)==432 and clocks==sorted(clocks)
    # Five successive files are published by a single batched forward/explanation pass.
    # Use only the gap between the last publication of each pair of consecutive batches.
    batch_ends=list(range(4,len(keys),5))
    if batch_ends[-1]!=len(keys)-1:batch_ends.append(len(keys)-1)
    batches=[]
    for i,j in zip(batch_ends,batch_ends[1:]):
        ids=keys[i+1:j+1]
        batches.append(dict(keys=ids,start_ns=clocks[i],end_ns=clocks[j],seconds=(clocks[j]-clocks[i])*1e-9))
    retained=[k for b in batches for k in b["keys"]]
    assert retained==keys[5:]
    total=sum(b["seconds"] for b in batches)
    acoustics={}
    for model in MODELS:
        archive=OUT/model/"sessions.jsonl"
        assert digest(archive)==report["sessions"][model]
        rows={c["key"]:next(r for r in c["rows"] if (r["history"],r["arm"],r["seed"])==("human","listen",17))
            for c in map(json.loads,archive.read_text().splitlines())}
        hits=[k for k in retained if report["cases"][k]["hit"]]
        avoided=sum(rows[k]["ms"] for k in hits)/1000
        acoustics[model]=dict(n=len(retained),skips=len(hits),avoided_replay_seconds=avoided,
            all_replay_seconds=sum(rows[k]["ms"] for k in retained)/1000)
    result=dict(method=digest(path),inputs=report["sessions"],batches=batches,recordings=len(retained),
        recorded_batch_seconds=total,seconds_per_recording=total/len(retained),median_seconds_per_batch=median(b["seconds"] for b in batches),
        replay=acoustics,
        note="Archive reconstruction in original test publication order; first batch excluded. Batch scoring includes all original annotation tasks, explanation, selected-turn verification, and checkpoint I/O. This measures the executed implementation in a shared environment. Avoided acoustic time sums previously timed cold replay calls on exactly the matched hits; these stages were measured separately. No isolated online response latency or minimum cost for an optimized verifier is inferred.")
    write_fixed(OUT/"certificate_cost.json",result)
    print(total,total/len(retained),acoustics)


if __name__=="__main__":main()
