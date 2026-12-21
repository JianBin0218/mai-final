"""Reproducible cross-slot assignments, development choice and fit identities."""
from pathlib import Path

import numpy as np

from budget_design import (K, HERE, BUILD, OUT, COUNT, STEPS, BATCH, SEEDS, MODELS, PILOT,
                           path, inputs, check_snapshot, get_scores, sha, read, freeze, schedule_check)
from cohorts import digest
from measures import behavioral, BITS

ROOT = HERE / "evidence/mix"
WORK = BUILD / "mix"
PLAN = HERE / "mix_protocol.md"
PROTOCOL = "f7088036daff3b783103223cb119858b40e421fda4ce52b772157664decce714"
PARENTS = "1127ce88565b3c8eec540764beb7faadcd383ed051f2b3574ae980702c1d60de"
# Numerators for the seven fractions with denominator 16.
GRID = (0, 1, 2, 4, 8, 12, 16)
N = 2 * STEPS
assert COUNT == BATCH * STEPS == 5376 and N == 448


def arm(k):
    assert k in GRID
    return f"early{k:02d}"


def snapshot(m, k, s):
    assert m in MODELS and s in SEEDS
    return ROOT / m / f"{arm(k)}-{s}.npz"


def initial(m, s):
    return ROOT / m / f"init-{s}.npz"


def weights(m, k, s):
    return snapshot(m, k, s) if k else path(m, "varied", s, 2)


def archived(m, s):
    return check_snapshot(m, "varied", s, 2, inputs(m))


def order(m, seed):
    z, meta = get_scores(OUT / m / f"order-{seed}.npz")
    assert meta["seed"] == seed and meta["steps"] == STEPS
    assert meta["scores"] == archived(m, seed)["order"]
    schedule_check(z["sequence"], 6)
    return z["sequence"][:2]


def assignment(seed, k):
    """At fixed read index j, return the writer index on the same recording."""
    assert seed in SEEDS and k in GRID
    rng = np.random.default_rng(2026122100 + seed)
    order = np.stack([rng.permutation(48) for _ in range(7)])
    use = np.argsort(order, axis=1) < 3 * k
    flip = rng.integers(0, 2, (7, 48))
    # Each version contains 48 groups of four clips with four questions each.
    read_id = np.arange(COUNT).reshape(7, 48, 4, 4)
    output = []
    for epoch in (0, 1):
        offset = np.where(use, 2 + (flip ^ epoch), 0)
        output.append((read_id ^ offset[:, :, None, None]).reshape(-1))
    return np.asarray(output, dtype="<i2")


def audit(seed, k):
    """Check both layouts per read and exact earlier/read truth balance."""
    raw = read(K / "coupling/training.json")
    assert len(raw) == 192
    for i in range(48):
        group = raw[4*i:4*i+4]
        assert len({r["group"] for r in group}) == 1
        assert len({tuple(q["stem"] for q in r["questions"]) for r in group}) == 1
        assert np.array_equal([[q["yes"] for q in r["questions"]] for r in group], BITS)
    truth = np.tile(BITS.ravel().astype(int), 7*48)
    a = assignment(seed, k)
    ids = np.arange(COUNT)
    cross = a[0] != ids
    assert np.array_equal(cross, a[1] != ids)
    assert np.array_equal(a[0, cross] ^ 1, a[1, cross])
    assert np.all(cross.reshape(7, 48, 16).sum(2) % 16 == 0)
    assert np.all(cross.reshape(7, -1).sum(1) == 48*k)
    for idx in a:
        assert np.array_equal(np.sort(idx), ids)
        assert np.array_equal(ids // 4, idx // 4)
        assert np.array_equal(ids // 2 != idx // 2, cross)
        assert np.all(np.bincount(2*truth[idx[cross]] + truth[cross], minlength=4) == cross.sum()//4)
    return dict(assignment=digest(a), cross=int(cross.sum()*2), original=int(2*(~cross).sum()))


def design():
    assert sha(PLAN) == PROTOCOL and sha(ROOT/"parents.json") == PARENTS
    files = [HERE/(f + ".py") for f in ("mix_design", "mix_fit", "mix_sources", "budget_train",
             "budget_audio", "budget_design", "launch", "four", "review_infer", "cohorts")]
    files.extend([K/"coupling/training.json", K/"coupling/train.py", K/"coupling/measures.py",
                  K/"reuse/worker.py", K/"reuse/reader.py", K/"run.py"])
    rules = {}
    for s in SEEDS:
        rows = {}
        prev = np.zeros(COUNT, dtype=bool)
        for k in GRID:
            rows[str(k)] = audit(s, k)
            mask = assignment(s, k)[0] != np.arange(COUNT)
            assert (mask | ~prev).all()
            prev = mask
        rules[str(s)] = rows
        a, b = (order(m, s) for m in MODELS)
        assert np.array_equal(a, b)
    files.extend(OUT/f"{m}-encoder.json" for m in MODELS)
    for m in MODELS:
        for s in SEEDS:
            files.extend([weights(m, 0, s).with_suffix(".json"), OUT/m/f"order-{s}.json"])
    return dict(protocol=PROTOCOL, parents=PARENTS, assignments=rules,
                files={str(f):sha(f) for f in files})


def verify():
    p = ROOT/"design.json"
    locked = read(p)
    assert sha(PLAN) == locked["protocol"] == PROTOCOL
    assert sha(ROOT/"parents.json") == locked["parents"] == PARENTS
    for name, stamp in locked["files"].items():
        assert sha(Path(name)) == stamp, name
    return sha(p)


def identity(m, s, k, lock):
    a = audit(s, k)
    assert a == read(ROOT/"design.json")["assignments"][str(s)][str(k)]
    ref = archived(m, s)
    return dict(model=m, seed=s, numerator=k, initial=ref["initial"], order=ref["order"],
                reference=ref["scores"], design=lock, **a)


def dev_summary(scores):
    assert scores.shape == (128, 4, 4, 2, 2) and np.isfinite(scores).all()
    stats = behavioral(scores.reshape(32, 4, 4, 4, 2, 2))
    return {k:100*float(stats[field].mean()) for k,field in
            (("M","match_pair"), ("P","redirect_pair"), ("single","redirect"), ("S","S"))}


def validate(m, s, k, lock):
    data, info = get_scores(snapshot(m, k, s))
    assert info["input"] == identity(m, s, k, lock)
    assert info["steps"] == (N if k else 0)
    expected = {"dev"} if s == PILOT else set()
    if k:
        expected.update(["tokens","scale","bias"])
        width = {"qwen":4096, "dasheng":3584}[m]
        for key in ("tokens", "scale", "bias"):
            x = data[key]
            assert x.shape == ((4, width) if key == "tokens" else (width,))
            assert x.dtype == np.float32 and np.isfinite(x).all()
        z = np.array(info["trace"])
        assert z.shape == (N, 3) and np.isfinite(z).all()
        assert np.all((z[:,1]>=0) & (z[:,1]<=BATCH)) and info["questions"] == 2*COUNT
    assert set(data) == expected
    if s == PILOT:
        assert dev_summary(data["dev"]) == info["dev"]
    return info


def choose(m, lock):
    rows = [dict(k=k, **validate(m, PILOT, k, lock)["dev"]) for k in GRID]
    feasible = [r for r in rows if r["M"] >= rows[0]["M"]-5]
    selected = max(feasible, key=lambda x:(x["P"], x["M"], -x["k"]))
    compromise = max(rows, key=lambda x:(min(x["M"], x["P"]), x["M"], -x["k"]))
    return dict(model=m, seed=PILOT, design=lock, grid=rows,
                selected=selected["k"], compromise=compromise["k"])


if __name__ == "__main__":
    freeze(ROOT/"design.json", design())
    print("verified mixed exposure and previously fitted controls", verify())
