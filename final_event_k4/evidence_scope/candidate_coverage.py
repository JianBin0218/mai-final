"""Can a recency cue put the already annotated answer evidence into a fixed two-turn shortlist?

Uses the frozen QNLI ranks and positive sufficiency labels. The metric requires a
complete proof in the candidate set, allowing alternatives listed in the source
audit. It assesses retrieval before verification, decoding, or a decision to skip.
"""
import csv
from collections import Counter

from intake import CACHE, OUT, SOUND
from shared_gate import write_fixed
from trace_cost import digest, read


def compare(sample, scores, proofs, source):
    n=sample["turn"]
    ranking=sorted(range(1,n+1),key=lambda i:-scores[i-1])
    assert len(scores)==n
    hist=source[sample.get("release_id") or sample["release"]][:n]
    latest=next((i for i in reversed(range(1,n+1)) if
                 SOUND.search(hist[i-1]["question"]) or SOUND.search(hist[i-1]["answer"])),None)
    shortlist=ranking[:2]
    mixed=list(dict.fromkeys(i for i in [ranking[0],latest,*shortlist] if i is not None))[:2]
    assert len(set(mixed))==len(shortlist) and all(v and all(1<=i<=n for i in v) for v in proofs)
    methods=dict(first=shortlist[:1],recent=[latest] if latest is not None else [],learned=shortlist,mixed=mixed)
    coverage={m:any(set(p)<=set(indices) for p in proofs) for m,indices in methods.items()}
    return dict(key=sample["key"],proofs=proofs,candidates=methods,covered=coverage)


def main():
    d=OUT/"answer_support"
    base={s["key"]:s for s in read(OUT/"sample.json")["samples"]}
    held={s["key"]:s for s in read(d/"sample.json")["cases"]}
    assert not {s["video"] for s in base.values()} & {s["video"] for s in held.values()}
    files=[OUT/"sample.json",OUT/"complete_audit.json",OUT/"components_test.json",OUT/"fact_dev.json",
           d/"development.csv",d/"sample.json",d/"prefix_audit.json",d/"policy_test.json",CACHE/"CAP.json"]
    assert digest(files[-1])==read(OUT/"intake.json")["sha256"]["CAP.json"]
    source=read(files[-1])
    dev={r["key"]:r for r in read(OUT/"fact_dev.json")}
    with (d/"development.csv").open() as stream:
        development=[compare(base[r["key"]],dev[r["key"]]["ranking"],[list(map(int,r["citations"].split("+")))],source)
                     for r in csv.DictReader(stream)]
    ranks={r["key"]:r["observed"]["ranking"] for r in read(OUT/"components_test.json")["rows"]}
    primary=[compare(base[r["key"]],ranks[r["key"]],[[v["row"] for v in r["evidence"]]],source)
             for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO" and r["action"]=="REUSE"]
    gates={r["key"]:r["conditions"]["intact"]["proof"] for r in read(d/"policy_test.json")["rows"]}
    extra=[compare(held[r["key"]],gates[r["key"]]["ranking"],r["proofs"],source)
           for r in read(d/"prefix_audit.json")["records"] if r["domain"]=="audio" and r["need"]=="reuse"]
    rows=dict(binary_dev=development,primary_acoustic=primary,additional_acoustic=extra)
    summary={}
    for name,rs in rows.items():
        counts=Counter()
        for r in rs:
            c=r["covered"]
            for m in c:counts[m]+=int(c[m])
            counts["gained"]+=int(c["mixed"] and not c["learned"])
            counts["lost"]+=int(c["learned"] and not c["mixed"])
            counts["swapped_candidate"]+=int(set(r["candidates"]["mixed"])!=set(r["candidates"]["learned"]))
        summary[name]=dict(n=len(rs),**counts)
    assert tuple(len(v) for v in rows.values())==(8,25,8)
    assert summary["primary_acoustic"]["learned"]==read(OUT/"oracle_readout_summary.json")["stages"]["rank2_covered"]
    write_fixed(OUT/"candidate_coverage.json",dict(inputs={str(p):digest(p) for p in files},summary=summary,rows=rows))
    for name,s in summary.items():print(name,s)


if __name__=="__main__":
    main()
