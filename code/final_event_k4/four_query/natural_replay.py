"""CPU-only replay of all evidence for the prospectively locked natural recordings."""
import argparse
import numpy as np

from cohorts import get_scores, read, sha
from natural_lock import LOCK, OUT, MODELS, SEEDS, inputs, protocol, WIDTH, TIMING
from natural_metrics import WRITERS, BOOT, analyse, decision
from sources import freeze

REPORT = OUT/"results.json"


def stored(m):
    rows,pairs,identity = inputs(m)
    n = len(rows)
    base = OUT/f"{m}-test-ingest.npz"
    source = OUT/f"{m}-test-read.npz"
    ref,meta = get_scores(base)
    test,proof = get_scores(source)
    assert proof["ingestion"]==meta and meta["identity"]==identity
    assert proof["calls_per_request"]==1 and proof["batch"]==12
    assert len(proof["devices"])==1 and meta["devices"]==[proof["devices"][0][0]]
    assert meta["torch"]==[proof["devices"][0][1]]
    assert len(meta["frames"])==len(meta["features"])==n
    assert min(meta["frames"])>TIMING[m] and len(set(meta["features"]))==n
    assert identity["settings"]["bytes"]==8*WIDTH[m]
    assert all(len(x)==64 for x in meta["features"])
    tags = ["quarter"]+[f"{a}-{s}" for a in WRITERS for s in SEEDS]
    assert set(meta["files"])==set(tags) and all(len(s)==64 for s in meta["files"].values())
    assert set(test)=={p+k for p in ("","swap_") for k in tags}
    assert set(ref)=={"native","text","swap_native","matched"}
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in [*ref.values(),*test.values()])
    data = {a:v if a=="matched" else v[:,None] for a,v in ref.items()}
    for p in ("","swap_"):
        for a in WRITERS:
            data[p+a] = np.stack([test[f"{p}{a}-{s}"] for s in SEEDS],axis=1)
        data[p+"quarter"] = test[p+"quarter"][:,None]
    info = dict(ingest=sha(base),read=sha(source),records=len(tags)*n,bytes_per_record=8*WIDTH[m],
                frames=[min(meta["frames"]),max(meta["frames"])],devices=proof["devices"])
    return rows,pairs,data,identity,info


def model(m):
    rows,pairs,data,inv,info = stored(m)
    result = analyse(rows,pairs,data,inv["settings"]["calibration"],inv["choice"])
    assert result["bootstrap"]==read(LOCK)["bootstrap"]==BOOT
    for subset,counts in (("full",(100,50)),("restricted",(49,25)),("intact",(48,24))):
        d = result["evaluation"][subset]
        assert (d["recordings"],d["clusters"])==counts
    result["provenance"] = info
    return result


def replay():
    lock = read(LOCK)
    assert lock==protocol()
    models = {m:model(m) for m in MODELS}
    return dict(lock=sha(LOCK),models=models,decision=decision(models,lock["choice"]))


def display(result):
    print(result["decision"])
    chosen = result["decision"]["selected"]
    def interval(x):
        return f'{x["mean"]:.2f} [{x["crossed"][0]:.2f}, {x["crossed"][1]:.2f}]'
    for m,r in result["models"].items():
        for part in ("full","restricted","intact"):
            row = r["evaluation"][part]
            print(m,part,chosen,interval(row["summary"][chosen]["redirect_pair"]),
                  "vs Wide",interval(row["contrasts"][chosen+"-wide"]["redirect_pair"]))
        full = r["evaluation"]["full"]
        for k in ("matched","text","quarter","wide","simple","cal_wide","cal_quarter",
                  "native","cal_native","direct","difference","labels","labels_delta","swap_"+chosen):
            print(m,k,interval(full["summary"][k]["redirect_pair"]))
        print(m,"Matched original",interval(full["summary"]["matched"]["match_pair"]))
        print(m,"selected original difference",interval(full["contrasts"][chosen+"-matched"]["match_pair"]))
        print(m,"weighting accuracy difference",interval(full["contrasts"]["difference-direct"]["redirect_pair"]))
        print(m,"weighting error difference",interval(r["margin_error"]["difference-direct"]["difference"]))
        print(m,"labelled accuracy difference",interval(full["contrasts"]["labels_delta-labels"]["redirect_pair"]))
        print(m,"labelled error difference",interval(r["margin_error"]["labels_delta-labels"]["difference"]))


if __name__=="__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true")
    args = p.parse_args()
    result = replay()
    if args.save:
        freeze(REPORT,result)
    assert read(REPORT)==result
    display(result)
    print("Verified all results",sha(REPORT))
