"""Transfer frozen stores to the recorded DESED corpus and compare read policies."""

import json
import sys

import torch
from metrics import (
    BASE,
    FORMS,
    OUT,
    STORE,
    eligible,
    fingerprints,
    gate,
    items,
    queries,
    relation,
    verify_router,
)

sys.path.insert(0, str(STORE.resolve()))
from codec import decode, pack, temporal_means
from router import classify

sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save
from pathlib import Path


def native(x, seq, qs):
    prompts = [q + run.SUFFIX[o] for q in qs for o in (0, 1)]
    v = x.read([seq] * len(prompts), prompts)
    assert torch.isfinite(v).all()
    return v.tolist()


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def development(x, folder):
    targets = {
        k: s
        for c in items("dev") + items("test")
        for k, s in zip(c["names"], c["stems"])
    }
    all_queries = sorted(
        set(targets.values()) | {s for pair in FORMS.values() for s in pair}
    )
    routes = []
    for s in sorted(targets.values()):
        for q in all_queries:
            branch, vals = classify(x, s, q, run.SUFFIX)
            routes.append(dict(source=s, query=q, branch=branch, logits=vals))
    write_json(folder / "routes.json", routes)
    rows = []
    for c in items("dev"):
        assert run.sha(Path(c["path"])) == c["sha256"]
        full = x.audio(c["path"])
        for w in (0, 1):
            prompts = [c["stems"][w], *FORMS[c["names"][w]]]
            for a, seq in [("full", full), ("text", None)]:
                logits = native(x, seq, prompts)
                for i, (p, b) in enumerate(logits):
                    fmt = ["canonical", "para", "absence"][i // 2]
                    rows.append(
                        dict(
                            id=c["id"],
                            group=c["group"],
                            w=w,
                            fmt=fmt,
                            layout=i % 2,
                            truth=c["bits"][w] ^ (fmt == "absence"),
                            other=c["bits"][1 - w],
                            arm=a,
                            A=p,
                            B=b,
                        )
                    )
    save(rows, folder / "gate.csv")
    write_json(folder / "gate.json", gate(folder.name))


def rows(c, w, kind, arm, scores, h, branch):
    truth = (
        c["bits"][1 - w]
        if kind in ("changed", "follow")
        else c["bits"][w] ^ (kind == "absent")
    )
    return [
        dict(
            id=c["id"],
            group=c["group"],
            w=w,
            kind=kind,
            arm=arm,
            layout=o,
            truth=truth,
            seed=run.SEED,
            A=a,
            B=b,
            hash=h,
            branch=branch,
        )
        for o, (a, b) in enumerate(scores)
    ]


def write(x, name, folder, forms, params):
    archive = {}
    out = []
    axis = torch.load(
        BASE / "decision_axis" / name / str(run.SEED) / "axis.pt",
        map_location=x.device,
        weights_only=True,
    )
    for c in items("test"):
        assert run.sha(Path(c["path"])) == c["sha256"]
        full = x.audio(c["path"])
        means = temporal_means(full, 64)
        for w in (0, 1):
            z = x.write(c["path"], [c["stems"][w]])[0]
            signed = z.flatten().dot(axis["axis"]) - axis["threshold"]
            archive[f"{c['id']}:{w}"] = pack(means, signed, params).cpu()
            qs = queries(c, w)
            for a, m in [("writer", z)] + ([("full", full)] if run.SEED == 17 else []):
                v = native(x, m, [qs[k] for k in forms])
                for i, k in enumerate(forms):
                    out.extend(
                        rows(
                            c, w, k, a, v[2 * i : 2 * i + 2], run.tensor_id(m), "native"
                        )
                    )
    run.save(archive, folder / "records.pt")
    save(out, folder / "baseline.csv")
    write_json(
        folder / "write.json",
        dict(
            **fingerprints(name, run.SEED),
            archive=run.sha(folder / "records.pt"),
            scores=run.sha(folder / "baseline.csv"),
        ),
    )


def read(x, name, folder, forms, params):
    meta = json.loads((folder / "write.json").read_text())
    assert meta == dict(
        **fingerprints(name, run.SEED),
        archive=run.sha(folder / "records.pt"),
        scores=run.sha(folder / "baseline.csv"),
    )
    records = torch.load(folder / "records.pt", weights_only=True)
    routes, _ = verify_router(name)
    cases = items("test")
    lookup = {(c["group"], *c["bits"]): c["id"] for c in cases}
    out = []
    cache = {}
    for c in cases:
        for w in (0, 1):
            src = c["stems"][w]
            qs = queries(c, w)
            z = records[f"{c['id']}:{w}"]
            bits = c["bits"].copy()
            bits[1 - w] = 1 - bits[1 - w]
            donor = lookup[(c["group"], *bits)]
            swapped = records[f"{donor}:{w}"].clone()
            swapped[0, 0] = z[0, 0]
            for rec, is_swap in [(z, False), (swapped, True)]:
                h = run.tensor_id(rec)
                for k in forms:
                    q = qs[k]
                    for a in (
                        ["swap"]
                        if is_swap
                        else ["semantic", "exact", "acoustic", "oracle"]
                    ):
                        route = {
                            "exact": "same" if src == q else "audio",
                            "oracle": relation(k),
                            "acoustic": "audio",
                        }.get(a, routes[src, q])
                        if route == "audio":
                            key = (run.tensor_id(rec.flatten()[1:]), q)
                            if key not in cache:
                                cache[key] = native(
                                    x, decode(rec.to(x.device), params), [q]
                                )
                            v = cache[key]
                        else:
                            yes = bool(rec[0, 0] > 0) ^ (route == "opposite")
                            p = 1 if yes else -1
                            v = [(p, -p), (-p, p)]
                        out.extend(rows(c, w, k, a, v, h, route))
    save(out, folder / "reads.csv")
    write_json(
        folder / "read.json",
        dict(
            write=run.sha(folder / "write.json"),
            scores=run.sha(folder / "reads.csv"),
            routes=run.sha(OUT / name / "routes.json"),
        ),
    )


@torch.no_grad()
def main(name, stage):
    configure()
    x, _, source = load_model(name)
    assert source == fingerprints(name, run.SEED)["writer"]
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if stage == "gate":
        development(x, folder)
    else:
        forms = eligible(name)
        assert forms
        params = torch.load(
            STORE / name / "basis.pt", map_location=x.device, weights_only=True
        )
        dest = folder / str(run.SEED)
        dest.mkdir(exist_ok=True)
        {"write": write, "read": read}[stage](x, name, dest, forms, params)
    print(name, stage, run.SEED, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
