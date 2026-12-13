"""Compare exact-turn retrieval under different reference annotations on the same recordings.

Phi and Gemma's prompts request the earliest introduction. Retain their independently
assigned domain and route and require both raters to identify an acoustic turn with
a referent before comparing exact-row choices. This intersection is not an incidence
estimate. The published dialogues were written by humans; all reference indices to
which predictions are compared here were assigned by models.
"""
from collections import Counter,defaultdict
import csv
import sys

from component_contrasts import ci
from intake import CACHE, OUT, SOUND
from shared_gate import write_fixed
from trace_cost import read,digest


def run(split):
    items={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]==split}
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    if split=="dev":
        manual={}
        files=[OUT/"second_dev.csv",OUT/"calibration_review.csv",OUT/"fact_dev.json"]
        for p in files[:2]:
            with p.open() as f:
                for r in csv.DictReader(f):
                    assert r["key"] not in manual
                    manual[r["key"]]=dict(domain=r["domain"],ref=int(r["ref"]))
        rank={r["key"]:r["ref"] for r in read(files[2])}
        ratings={"phi":"structured_dev.json","gemma":"gemma_labels_dev.json"}
    else:
        assert split=="test"
        files=[OUT/"complete_audit.json",OUT/"components_test.json"]
        manual={r["key"]:r for r in read(files[0])["rows"]}
        rank={r["key"]:r["observed"]["ref"] for r in read(files[1])["rows"]}
        ratings={"phi":"structured_test.json"}
    out={}
    for name,filename in ratings.items():
        p=OUT/filename
        files.append(p)
        other={r["key"]:r["labels"] for r in read(p)["rows"]}
        assert other.keys()==items.keys()==rank.keys()
        counts=Counter()
        results=defaultdict(Counter)
        pairs=defaultdict(lambda:defaultdict(list))
        cases=[]
        for k,primary in manual.items():
            second=other[k]
            counts["manual_reviewed"]+=1
            if primary["domain"]=="AUDIO" and primary["ref"]>0:counts["codex_anchored"]+=1
            if not second:continue
            counts["other_valid"]+=1
            if second["domain"]=="AUDIO" and second["ref"]>0:counts["other_anchored"]+=1
            if not all(r["domain"]=="AUDIO" and r["ref"]>0 for r in (primary,second)):continue
            item=items[k];n=item["turn"]
            hist=source[item["release_id"]][:n]
            cues=[j for j,r in enumerate(hist,1) if SOUND.search(r["question"]) or SOUND.search(r["answer"])]
            candidate=dict(first_exchange=1,previous_turn=n,first_sound_cue=min(cues,default=0),
                           last_sound_cue=max(cues,default=0),qnli_top=rank[k])
            counts["jointly_anchored"]+=1
            counts["same_reference_turn"]+=int(primary["ref"]==second["ref"])
            cases.append(dict(key=k,codex=primary["ref"],other=second["ref"],candidates=candidate))
            for who,r in (("codex",primary),(name,second)):
                gold=r["ref"]
                score={m:int(v==gold) for m,v in candidate.items()}
                results[who].update(score)
                for base in ("qnli_top","first_sound_cue","previous_turn"):
                    pairs[who,base][item["stratum"]].append(score["last_sound_cue"]-score[base])
        comparisons=[]
        for (who,base),groups in sorted(pairs.items()):
            deltas=[v for g in groups.values() for v in g]
            lo,hi=ci(groups)
            comparisons.append(dict(rater=who,comparison="last_sound_cue_minus_"+base,n=len(deltas),
                                    delta=sum(deltas)/len(deltas),lo=float(lo),hi=float(hi)))
        out[name]=dict(coverage=dict(counts),correct={m:dict(r) for m,r in results.items()},cases=cases,paired=comparisons)
        print(name,dict(counts),out[name]["correct"])
    write_fixed(OUT/("reference_rater_"+split+".json"),dict(files={str(p):digest(p) for p in files+[OUT/"sample.json",CACHE/"CAP.json"]},raters=out))


if __name__=="__main__":
    run(sys.argv[1])
