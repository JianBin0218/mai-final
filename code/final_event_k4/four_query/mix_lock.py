"""Bind all training outputs, evaluation scripts and cohorts before inference."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from mix_design import (ROOT, WORK, HERE, OUT, K, GRID, SEEDS, PILOT, MODELS, PARENTS,
                        PROTOCOL, arm, initial, weights, snapshot, archived, read, sha, freeze,
                        get_scores, digest, choose, validate, verify, design)
from measures import BITS
from mix_frontier import locked_penalty
from review_human import sample, exchange_groups

LOCK = ROOT/"lock.json"
NAT = HERE/"evidence/natural"
SPLITS = ("new", "original", "stress")
WIDTH = {"qwen":4096, "dasheng":3584}
WAVES = "ab180892442aed19455e91d47f378e6a47a8a2117c8b9b9946fd01fd6508e5ae"


def roles(m, split):
    assert split in SPLITS
    if split == "new":
        return [arm(k) for k in GRID]+["fixed","cued"]
    row = read(ROOT/f"{m}-choice.json")
    return [arm(k) for k in sorted({0,row["selected"],row["compromise"]})]


def manifest(split):
    assert split in SPLITS
    if split != "new":
        return sample(split)[0]
    return [c for g in read(ROOT/"waves.json")["groups"] for c in g["clips"]]


def params(m, role, s):
    if role == "fixed":
        return HERE/f"evidence/writers/{m}-{s}.npz"
    if role == "cued":
        return OUT/m/f"cued-{s}.npz"
    k, = [n for n in GRID if role == arm(n)]
    return weights(m,k,s)


def check_sources():
    assert sha(ROOT/"parents.json") == PARENTS and sha(ROOT/"waves.json") == WAVES
    meta = read(ROOT/"parents.json")
    rendered = read(ROOT/"waves.json")
    groups = meta["groups"]
    assert meta["protocol"] == PROTOCOL and rendered["proposal"] == PARENTS
    assert len(groups) == rendered["requested"] == len(rendered["groups"]) == 48
    assert not rendered["excluded"] and rendered["distinct_pcm"] == 192
    q = HERE/"evidence"
    past = [read(x)["groups"] for x in [q/"parents.json", q/"transfer/parents.json", OUT/"parents.json"]]
    earlier = read(K/"coupling/sources.json")["FSD"]
    historic = [r for series in past+[earlier] for group in series for r in group]
    previous = {r["uploader_hash"] for g in past[-1] for r in g}
    people = read(NAT/"sources.json")
    human = (people["recordings"]+people["support"]+read(K/"reuse/field.json")["recordings"]
             +read(OUT/"stress.json")["recordings"])
    prior = {r["author"] for r in human}
    prior.update(r["uploader_hash"] for g in earlier[:32] for r in g)
    sources = [r for g in groups for r in g]
    users = {t["uploader_hash"] for t in sources}
    assert len(users) == len({r["id"] for r in sources}) == 192
    assert not users & prior
    assert {r["id"] for r in historic}.isdisjoint(r["id"] for r in sources)
    assert not {r["uploader_hash"] for r in sources[:128]} & previous
    assert len(users & previous) == meta["last_overlap"] == 43
    assert all((r["uploader_hash"] in previous)==r["last"] for r in sources)
    assert Counter(x["target"] for x in sources) == meta["labels"]
    assert len(meta["labels"]) == 24 and len({x["stem"] for x in sources})==24
    bad = set(map(tuple, read(K/"reuse/exclusions.json")["training_pairs"]))
    pcm = set()
    for i,(g,info) in enumerate(zip(groups,rendered["groups"],strict=True)):
        assert info["index"] == i and len({r["target"] for r in g})==4
        assert not any(tuple(sorted((a["target"],b["target"]))) in bad for a in g[:2] for b in g[2:])
        for parent,r in zip(g,info["sources"],strict=True):
            assert parent["sha256"]==r["sha256"]
            assert r["pcm"] not in pcm
            pcm.add(r["pcm"])
        assert np.array_equal(BITS, [c["bits"] for c in info["clips"]])
        assert all(c["stems"]==[r["stem"] for r in g] for c in info["clips"])
    assert len(pcm)==192 and len({r["wave"] for r in manifest("new")})==192
    for f in (q/"mixtures.json", q/"transfer/mixtures.json", OUT/"waves.json"):
        assert pcm.isdisjoint(r["pcm"] for g in read(f)["groups"] for r in g["sources"])
    assert pcm.isdisjoint(read(HERE/"training_pcm.json").values())
    assert pcm.isdisjoint(r["pcm"] for r in read(NAT/"audio.json")["files"].values())
    assert pcm.isdisjoint(r["pcm"] for r in read(OUT/"stress_audio.json")["recordings"])
    for split,n in (("original",50),("stress",10)):
        assert exchange_groups(*sample(split)).shape==(n,2)
    return dict(parents=192, names=len(meta["labels"]), first_block=32, earlier_40_overlap=len(users&previous),
                outside_history=sum(r["strict"] for r in sources), groups=len(groups))


def check_fit(m, s, lock):
    a, meta = get_scores(initial(m,s))
    reference = archived(m,s)
    assert meta["input"] == dict(initial=reference["initial"],model=m,seed=s,design=lock)
    assert {k:digest(v) for k,v in a.items()} == reference["initial"]
    files = [initial(m,s),weights(m,0,s),params(m,"fixed",s),params(m,"cued",s)]
    for k in GRID:
        if k or s == PILOT:
            validate(m,s,k,lock)
            files.append(snapshot(m,k,s))
    return files


def build():
    d = verify()
    assert read(ROOT/"design.json")==design()
    cohort = check_sources()
    assert sha(HERE/"mix_frontier.md")=="c93aaba60aacc59e886dc83572bd406738167c51d9e2a0c2e2bb00b787b24851"
    assert sha(HERE/"mix_extension.md")=="2a37bbe4b43b7345368a7bc624a911dc3276133ff10207b79725f39fa9f5a169"
    scripts = ["mix_infer","mix_lock","mix_stats","mix_metrics","mix_natural","mix_theory","mix_frontier","mix_law","review_exact",
               "review_cues","review_human","review_scope","review_infer","rates","read_fixed",
               "four","fixed","codec","budget_audio","cohorts"]
    files = [HERE/(script+".py") for script in scripts]
    files += [K/"reuse"/(script+".py") for script in ("worker","reader","acoustic","positions","memory")]
    files += [ROOT/"waves.json", ROOT/"design.json", HERE/"mix_extension.md", HERE/"mix_frontier.md",
              ROOT/"theory.json", NAT/"sources.json", NAT/"audio.json",OUT/"stress_audio.json"]
    choices = {}
    for m in MODELS:
        row = choose(m,d)
        choice = ROOT/f"{m}-choice.json"
        assert read(choice)==row
        choices[m] = row
        files += [choice,K/f"reuse/{m}/frame_pca.npz",NAT/f"{m}-test-ingest.json"]
        for s in SEEDS:
            for f in check_fit(m,s,d):
                files.append(f)
                if f.with_suffix(".json").exists():
                    files.append(f.with_suffix(".json"))
    return dict(design=d,cohort=cohort,choices=choices,
                penalties={m:locked_penalty(m,row)["development"] for m,row in choices.items()},
                files={str(f):sha(f) for f in files})


def locked():
    info = read(LOCK)
    assert info["design"] == verify()
    for name, val in info["files"].items():
        assert sha(Path(name))==val,name
    return sha(LOCK)


def packet_size(m, split, role):
    return len(manifest(split))*8*WIDTH[m]*(1 if role=="fixed" else 4)


def archive(m, split):
    return ROOT/f"{m}-{split}.npz"


def packet_info(m, split):
    return ROOT/f"{m}-{split}-files.json"


def results(m, split, lock):
    n = len(manifest(split))
    a,meta = get_scores(archive(m,split))
    b = read(packet_info(m,split))
    assert sha(packet_info(m,split))==meta["ingestion"]
    assert meta["lock"]==b["lock"]==lock
    assert meta["model"]==b["model"]==m and meta["split"]==b["split"]==split
    assert len(b["acoustic"])==len(b["parts"])==n
    assert set(a)==set(roles(m,split))
    tags = {f"{role}-{s}" for role in a for s in SEEDS}
    assert set(b["files"])==set(meta["parts"])==tags
    for role,x in a.items():
        shape=(n//4,6,4) if split=="new" else (n,6)
        tail={"cued":(4,3,2,2), "fixed":(4,2,2)}.get(role,(4,4,2,2))
        assert x.shape==shape+tail and np.isfinite(x).all()
        for s in SEEDS:
            assert b["files"][f"{role}-{s}"]["size"]==packet_size(m,split,role)
    return a


if __name__ == "__main__":
    stage, = sys.argv[1:]
    if stage=="sources":
        print(check_sources())
    else:
        assert stage in ("lock","check","complete")
        report=build()
        if stage=="lock":
            freeze(LOCK,report)
        assert read(LOCK)==report
        key=locked()
        print("checked mixed writer test lock",key)
        if stage=="complete":
            for m in MODELS:
                for split in SPLITS:
                    print(m,split,sorted(results(m,split,key)))
