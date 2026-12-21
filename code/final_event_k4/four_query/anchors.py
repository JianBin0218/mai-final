"""Recover earlier predictions and join each method to the same four mixtures per quartet."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from cohorts import BUILD, K, read, sha, quartets, digest, get_scores
from measures import W
from pairing import SEEDS

A = K/"reuse"
D = K/"coupling"


def item(root,key):
    path = root/(key+".json.gz")
    assert sha(path)==read(root/"complete.json")["files"][path.name]
    return json.loads(gzip.decompress(path.read_bytes()))


def dev_diagonal(m):
    # A separate historical rerun underlies the original position selector.
    rows = []
    for i in range(32):
        v = item(A/m/"development",f"{i:02}")
        assert tuple(v["seeds"])==SEEDS and v["group"]==i
        rows.append(np.array([c["full"] for c in v["clips"]],np.float32).swapaxes(0,1)[:,:,W,W])
    return np.stack(rows)


def historical(m,split,raw):
    assert split in ("dev","familiar","unseen")
    rows = []
    groups = quartets(split)
    assert len(raw)==4*len(groups)
    winner = read(A/"position_lock.json")[m]["winner"]
    for i,group in enumerate(groups):
        if split=="dev":
            key = f"{i:02}"
            data = item(D/m/"test","FSD-"+key)["clips"][::2]
            assert [r["path"] for r in data]==[c["path"] for c in group["clips"]]
            for c in data:
                for arm in ("matched","blind"):
                    assert tuple(r["seed"] for r in c["policy"][arm])==SEEDS
            matched = np.array([[r["core"] for r in c["policy"]["matched"]] for c in data])
            blind = np.array([[r["core"] for r in c["policy"]["blind"]] for c in data])
            assert np.array_equal(blind,blind[:,:,[0,0,0,0]])
            row = dict(matched=matched.swapaxes(0,1),blind_original=blind[:,:,0].swapaxes(0,1),
                       original=np.array([c["full"][0] for c in data])[None])
        else:
            key = f"{split}-{i:02}"
            encode,decode = [item(A/m/x,key) for x in ("encode","decode")]
            assert encode["packets"]==decode["packets"]==read(A/m/"encode/complete.json")["records"][key+".npz"]
            enc,dec = encode["clips"][::2],decode["clips"][::2]
            assert [c["wave"] for c in enc]==[c["wave"] for c in group["clips"]]
            row = dict(matched=np.array([v["matched"] for v in enc]).swapaxes(0,1),
                       original=np.array([v["full"] for v in enc])[None],
                       blind_original=np.array([v["blind"] for v in enc]).swapaxes(0,1)[:,:,0])
            if m=="qwen":
                row["full"] = np.array([v["cross"] for v in dec]).swapaxes(0,1)[:,:,W,W]
            else:
                row["full"] = np.array([v["q4_direct"] for v in dec])[None]
        if split!="unseen":
            loc = "positions_dev" if split=="dev" else "positions_test"
            rec = item(A/m/loc,key)["items"]
            for j,v in enumerate(rec):
                assert v["source"]==group["clips"][j]["wave"]
                assert v["packet"]==digest(raw[4*i+j])
            for k,name in [("old4","optimal_time_4"),("short",winner)]:
                row[k] = np.array([v["arms"][name]["logits"] for v in rec]).swapaxes(0,1)
        rows.append(row)
    return {key:np.stack([row[key] for row in rows]).astype(np.float32) for key in rows[0]}


def load(m,split,raw):
    if split=="fresh":
        root = BUILD/"fresh"/m
        values,info = get_scores(root/"anchors.npz")
        assert info==read(root/"encoding.json") and info["frames_sha"]==digest(raw)
        assert info["job"]["source"]==sha(BUILD/"fresh/waves.json")
    else:
        values = historical(m,split,raw)
    count = len(raw)//4
    for k,value in values.items():
        n = 6 if k in ("matched","blind_original") or (m=="qwen" and k!="original") else 1
        tail = (4,4,4,2,2) if k=="matched" else (4,4,2,2)
        assert value.shape==(count,n,*tail) and np.isfinite(value).all(),(k,value.shape)
    return values


if __name__=="__main__":
    from write_fixed import records
    from measures import behavioral
    from paired import summary
    for m in ("qwen","dasheng"):
        for s in sys.argv[1:]:
            raw = records(m,s)
            data = load(m,s,raw)
            scores = behavioral(data.pop("matched").reshape(-1,4,4,4,2,2))
            print(m,s,"M",round(100*scores["match_pair"].mean(),2),"P",round(100*scores["redirect_pair"].mean(),2),
                  {k:float(round(100*summary(v)["redirect_pair"].mean(),2)) for k,v in data.items()},flush=True)
