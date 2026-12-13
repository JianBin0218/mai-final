"""Verify the format gates and evaluate paired external predictions."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path("final_event_k4")
OUT = BASE / "external_route"
STORE = BASE / "split_store"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import ci, digest, SEEDS

FORMS = json.loads((OUT / "forms.json").read_text())
FORMATS = {
    "exact": "canonical",
    "repeat": "para",
    "absent": "absence",
    "changed": "canonical",
    "follow": "para",
}
ARMS = ("semantic", "exact", "acoustic", "oracle", "swap")


def items(split):
    return json.loads((OUT / "manifest.json").read_text())[split]


def queries(c, w):
    first, other = c["names"][w], c["names"][1 - w]
    return {
        "exact": c["stems"][w],
        "repeat": FORMS[first][0],
        "absent": FORMS[first][1],
        "changed": c["stems"][1 - w],
        "follow": FORMS[other][0],
    }


def relation(kind):
    return {
        "exact": "same",
        "repeat": "same",
        "absent": "opposite",
        "changed": "audio",
        "follow": "audio",
    }[kind]


def fingerprints(name, seed):
    model = (
        (BASE / "third_model" / str(seed))
        if name == "dasheng"
        else (BASE if seed == 17 else BASE / f"seed-{seed}")
    )
    return dict(
        writer=digest(model / "question.pt"),
        axis=digest(BASE / "decision_axis" / name / str(seed) / "axis.pt"),
        basis=digest(STORE / name / "basis.pt"),
        manifest=digest(OUT / "manifest.json"),
        protocol=digest(OUT / "protocol.txt"),
        forms=digest(OUT / "forms.json"),
        router=digest(STORE / "router.py"),
        seed=seed,
    )


def gate(name):
    raw = pd.read_csv(OUT / name / "gate.csv")
    expected = {
        (c["id"], w, f, a, o)
        for c in items("dev")
        for w in (0, 1)
        for f in ["canonical", "para", "absence"]
        for a in ("full", "text")
        for o in (0, 1)
    }
    ix = ["id", "w", "fmt", "arm", "layout"]
    assert set(raw[ix].itertuples(index=False, name=None)) == expected and len(
        raw
    ) == len(expected)
    lookup = {c["id"]: c for c in items("dev")}
    for r in raw.itertuples():
        c = lookup[r.id]
        actual = c["bits"][r.w] ^ (r.fmt == "absence")
        assert (r.group, r.truth, r.other) == (c["group"], actual, c["bits"][1 - r.w])
    assert np.isfinite(raw[["A", "B"]]).all().all()
    raw["correct"] = ((raw.B > raw.A) == raw.layout.astype(bool)) == raw.truth
    raw["pair"] = raw.groupby(
        ["group", "w", "other", "layout", "arm", "fmt"]
    ).correct.transform("all")
    ret = {}
    for fmt, d in raw.groupby("fmt"):
        g = {
            a: s.groupby("group")[["correct", "pair"]].mean()
            for a, s in d.groupby("arm")
        }
        delta = ci(g["full"] - g["text"])
        ret[fmt] = dict(
            full=ci(g["full"]),
            text=ci(g["text"]),
            delta=delta,
            passed=bool(delta["pair"][0] >= 0.15 and delta["correct"][1] > 0),
        )
    return ret


def eligible(name):
    decision = gate(name)
    assert decision == json.loads((OUT / name / "gate.json").read_text())
    return [k for k, f in FORMATS.items() if decision[f]["passed"]]


def hash_tensor(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def verify_router(name):
    path = OUT / name / "routes.json"
    routes = json.loads(path.read_text())
    sources = {
        s: k
        for c in items("dev") + items("test")
        for k, s in zip(c["names"], c["stems"])
    }
    targets = {s: (k, False) for s, k in sources.items()}
    for k, (pos, neg) in FORMS.items():
        targets[pos] = (k, False)
        targets[neg] = (k, True)
    expected = {(s, q) for s in sources for q in targets}
    table = {}
    audit = []
    for r in routes:
        s, q = r["source"], r["query"]
        expected.remove((s, q))
        label, neg = targets[q]
        gold = "audio" if sources[s] != label else "opposite" if neg else "same"
        v = r["logits"]
        if s == q:
            assert v == []
            pred = "same"
        else:
            assert np.shape(v) == (4, 2) and np.isfinite(v).all()
            pos, inv = [a[0] - a[1] + b[1] - b[0] > 0 for a, b in (v[:2], v[2:])]
            pred = (
                "same"
                if pos and not inv
                else "opposite"
                if inv and not pos
                else "audio"
            )
        assert pred == r["branch"]
        table[s, q] = pred
        audit.append(dict(gold=gold, predicted=pred, alternate=q not in sources))
    assert not expected
    return table, pd.DataFrame(audit)


def verify(name, seed, table):
    folder = OUT / name / str(seed)
    forms = eligible(name)
    checks = fingerprints(name, seed)
    assert json.loads((folder / "write.json").read_text()) == dict(
        **checks,
        archive=digest(folder / "records.pt"),
        scores=digest(folder / "baseline.csv"),
    )
    assert json.loads((folder / "read.json").read_text()) == dict(
        write=digest(folder / "write.json"),
        scores=digest(folder / "reads.csv"),
        routes=digest(OUT / name / "routes.json"),
    )
    data = pd.concat(
        [pd.read_csv(folder / k) for k in ("baseline.csv", "reads.csv")],
        ignore_index=True,
    )
    rec = torch.load(folder / "records.pt", weights_only=True)
    clips = items("test")
    expected = {f"{c['id']}:{w}" for c in clips for w in (0, 1)}
    assert set(rec) == expected and np.isfinite(data[["A", "B"]]).all().all()
    idx = ["id", "w", "kind", "arm", "layout"]
    assert not data.duplicated(idx).any()
    data = data.set_index(idx).sort_index()
    arms = ["writer", *ARMS] + (["full"] if seed == 17 else [])
    assert len(data) == len(expected) * len(arms) * len(forms) * 2
    lookup = {(c["group"], *c["bits"]): c["id"] for c in clips}
    width = torch.load(STORE / name / "basis.pt", weights_only=True)["center"].numel()
    for c in clips:
        for w in (0, 1):
            bit = c["bits"].copy()
            bit[1 - w] = 1 - bit[1 - w]
            other = lookup[(c["group"], *bit)]
            z = rec[f"{c['id']}:{w}"]
            assert (
                z.dtype == torch.bfloat16
                and z.shape == (4, width)
                and torch.isfinite(z).all()
            )
            swap = rec[f"{other}:{w}"].clone()
            swap[0, 0] = z[0, 0]
            h, sh = map(hash_tensor, (z, swap))
            src = c["stems"][w]
            for k in forms:
                q = queries(c, w)[k]
                truth = (
                    c["bits"][w]
                    if k in ("exact", "repeat", "absent")
                    else c["bits"][1 - w]
                )
                if k == "absent":
                    truth = 1 - truth
                for a in arms:
                    rr = data.loc[(c["id"], w, k, a)]
                    assert (
                        len(rr) == 2
                        and rr.group.eq(c["group"]).all()
                        and rr.truth.eq(truth).all()
                        and rr.seed.eq(seed).all()
                    )
                    if a not in ARMS:
                        continue
                    branch = {
                        "exact": "same" if src == q else "audio",
                        "acoustic": "audio",
                        "oracle": relation(k),
                    }.get(a, table[src, q])
                    assert (
                        rr.branch.eq(branch).all()
                        and rr.hash.eq(sh if a == "swap" else h).all()
                    )
                    if branch != "audio":
                        yn = bool(z[0, 0] > 0) ^ (branch == "opposite")
                        assert (((rr.B > rr.A) == rr.index.astype(bool)) == yn).all()
                    else:
                        ref = data.loc[
                            (other if a == "swap" else c["id"], w, k, "acoustic")
                        ]
                        assert rr[["A", "B"]].equals(ref[["A", "B"]])
    return data.reset_index()


def main():
    summary = {}
    seedrows = []
    confusion = []
    for name in ("qwen", "dasheng"):
        table, rd = verify_router(name)
        for (g, p), d in rd[rd.alternate].groupby(["gold", "predicted"]):
            confusion.append(dict(model=name, gold=g, predicted=p, count=len(d)))
        decision = gate(name)
        out = {"gate": decision}
        summary[name] = out
        if not eligible(name):
            continue
        raw = pd.concat([verify(name, s, table) for s in SEEDS])
        raw["correct"] = ((raw.B > raw.A) == raw.layout.astype(bool)) == raw.truth
        values = {}
        for (a, k), d in raw.groupby(["arm", "kind"]):
            v = d.groupby(["seed", "group"]).correct.mean()
            for s, row in v.groupby("seed").mean().items():
                seedrows.append(dict(model=name, seed=s, arm=a, query=k, correct=row))
            values[a, k] = v.groupby("group").mean()
        est = {}
        for k in eligible(name):
            frames = {a: v for (a, kind), v in values.items() if kind == k}
            for control in ("writer", "swap", "exact", "oracle", "acoustic"):
                frames["semantic_minus_" + control] = (
                    frames["semantic"] - frames[control]
                )
            est[k] = ci(pd.DataFrame(frames))
        out["estimates"] = est
        if "repeat" in est:
            r, f = est["repeat"], est["follow"]
            out.update(
                practical=bool(
                    r["semantic_minus_writer"][1] > -0.05 + 1e-12
                    and f["semantic_minus_writer"][1] > 1e-12
                    and f["semantic"][1] > 0.5 + 1e-12
                ),
                semantic_over_exact=bool(
                    r["semantic_minus_exact"][1] > 1e-12
                    and f["semantic_minus_exact"][1] > -0.05 + 1e-12
                ),
                payload_control=bool(f["semantic_minus_swap"][1] > 1e-12),
            )
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(confusion).to_csv(OUT / "route_confusion.csv", index=False)
    pd.DataFrame(seedrows).to_csv(OUT / "by_seed.csv", index=False)


if __name__ == "__main__":
    main()
