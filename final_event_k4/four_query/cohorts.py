"""Shared recording order. At read time supply only the current stem in each trial."""
import hashlib
import numpy as np
from paired import BUILD, HERE, K, read, sha
from measures import BITS

SPLITS = ("dev","fresh","familiar","unseen")


def quartets(split):
    if split=="fresh":
        meta = read(BUILD/"fresh/waves.json")
        assert meta["requested"]==80 and len(meta["groups"])+len(meta["excluded"])==80
        return meta["groups"]
    if split=="dev":
        groups = read(K/"coupling/mixtures.json")["FSD"][:32]
    else:
        groups = read(K/"reuse/rendered.json")[split]
        assert len(groups)==dict(familiar=80,unseen=64)[split]
    return [dict(index=i,clips=row["clips"][::2]) for i,row in enumerate(groups)]


def questions(split):
    rows = []
    for g in quartets(split):
        data = g["clips"]
        assert np.array_equal([c["bits"] for c in data],BITS)
        assert all(len(set(c["stems"]))==4 and c["stems"]==data[0]["stems"] for c in data)
        rows.extend([c["stems"] for c in data])
    return rows


def digest(raw):
    return hashlib.sha256(memoryview(raw)).hexdigest()


def score_path(m,split,arm,seed):
    return BUILD/m/"scores"/split/f"{arm}-{seed}.npz"


def write_scores(path, data, proof):
    from sources import save
    path.parent.mkdir(exist_ok=True,parents=True)
    assert all(np.isfinite(v).all() for v in data.values())
    temp = path.with_suffix(".npz.part")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    temp.replace(path)
    proof = dict(**proof,scores=sha(path))
    save(path.with_suffix(".json"),proof)
    return proof


def get_scores(path):
    proof = read(path.with_suffix(".json"))
    assert sha(path)==proof["scores"]
    with np.load(path,allow_pickle=False) as items:
        values = dict(items)
    return values,proof
