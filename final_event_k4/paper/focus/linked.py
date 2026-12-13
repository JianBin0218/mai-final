"""Pair two readouts under the SAME old-answer intervention. Run from the repo root."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

K = Path("final_event_k4")
D = K / "paper/focus"
Q = K / "query_transfer"
M = K / "third_model"
AX = K / "decision_axis"
SEEDS = (17, 23, 41)
MODELS = {"qwen": "Qwen2-Audio", "dasheng": "MiDashengLM"}
DOMAINS = ("ESC", "DESED")
sys.path.insert(0, str(AX.resolve()))
from analyze_axis import verify
from stats import digest


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    temp = p.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    temp.replace(p)


def fingerprint(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def seal(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def get_axes(m, seed):
    frame, _ = verify(m, seed)
    folder = AX / m / str(seed)
    bundle = torch.load(folder / "axis.pt", map_location="cpu", weights_only=True)
    axis = bundle["axis"].numpy()
    assert abs(np.linalg.norm(axis) - 1) < 1e-5
    assert abs(axis @ bundle["sham"].numpy()) < 1e-5
    assert frame.groupby(["path", "writer"])[["shift", "coordinate", "donor"]].nunique().eq(1).all().all()
    # A tie is resolved to option A, as in the original frozen native experiment.
    f = frame.loc[frame.question.eq("followup") & frame.domain.isin(DOMAINS)].copy()
    f["yes"] = ((f.B > f.A) == f.layout.astype(bool)).astype(int)
    by = {(p, w, a, o): r for (p, w, a, o), r in zip(
        f[["path", "writer", "arm", "layout"]].itertuples(index=False, name=None), f.itertuples()
    )}
    assert len(by) == 2 * 256 * 4 * 2
    return by, axis, float(bundle["threshold"]), read(folder / "audit.json")["source"]


def ridge_bank(m, seed, checkpoint):
    root = (Q / "single_clip" if m == "qwen" else M / "readout") / str(seed)
    pred = root / ("single_predictions.csv" if m == "qwen" else "predictions.csv")
    bank = load_arrays(root / "decoder.npz")
    assert str(bank["checkpoint"]) == checkpoint and int(bank["seed"]) == seed
    labels = sorted({q["stem"] for c in read(K / "clips.json")["train"] for q in c["questions"]})
    assert bank["labels"].tolist() == labels and len(labels) == 49
    assert bank["ridge"].shape == (49, 4 * (4096 if m == "qwen" else 3584))
    if m == "dasheng":
        meta = read(root / "audit.json")
        assert meta["verified_test_tensors"] == 1376 and meta["seed"] == seed
        assert meta["writer_sha256"] == checkpoint and meta["predictions_sha256"] == digest(pred)
        assert meta["decoder_sha256"] == digest(root / "decoder.npz")
        assert meta["raw_native_sha256"] == digest(M / str(seed) / "writer.csv")
        assert meta["protocol_sha256"] == digest(root.parent / "protocol.txt")
    data = pd.read_csv(pred, float_precision="round_trip")
    data = data[data.domain.isin(DOMAINS)]
    assert len(data) == 308 and data.seed.eq(seed).all()
    records = {(r.clip, r.target): r for r in data.itertuples()}
    assert len(records) == len(data)
    return bank, records, dict(checkpoint=checkpoint, decoder=digest(root / "decoder.npz"),
                               predictions=digest(pred), axis=digest(AX / m / str(seed) / "axis.pt"),
                               logits=digest(AX / m / str(seed) / "scores.csv"))


def qwen_check(cache, seed, domain, clips, logits, axis, midpoint, bank, predictions):
    """Deep verification against original cached tensors, separate from portable replay."""
    src = cache / str(seed) / (domain + ".npz")
    raw = load_arrays(src)
    assert raw["paths"].tolist() == [c["path"] for c in clips]
    assert raw["stems"].tolist() == [c["stems"] for c in clips]
    assert raw["checkpoint"] == bank["checkpoint"]
    n = scores = 0
    errors = []
    for i, c in enumerate(clips):
        for w in (0, 1):
            p = c["path"]
            a = logits[p, w, "original", 0]
            z = raw["latent"][i, w].reshape(-1)
            assert fingerprint(z) == a.hash and z.dtype == np.float32
            assert abs(float(z @ axis) - midpoint - a.coordinate) < .0002
            edit = z + np.float32(a.shift) * axis
            assert fingerprint(edit) == logits[p, w, "transplant", 0].hash
            n += 1
            stem = c["stems"][1-w]
            if stem not in bank["labels"]:
                continue
            j = bank["labels"].tolist().index(stem)
            r = predictions[p, c["names"][1-w]]
            weight, bias = bank["ridge"][j], bank["ridge_bias"][j]
            assert abs(weight @ z + bias - r.ridge) < 1e-4
            beta = weight.astype(float) @ axis.astype(float)
            for delta, changed in [(a.shift, edit), (-a.coordinate, z - np.float32(a.coordinate)*axis)]:
                expected = r.ridge + beta * delta
                observed = float(weight @ changed + bias)
                errors.append(abs(expected - observed))
                assert abs(expected - observed) < 1e-4 and (expected > 0) == (observed > 0)
                scores += 1
    return dict(cache_sha256=digest(src), original_and_edit_hash_pairs=n, checked_scores=scores,
                worst_absolute_score_difference=float(max(errors)))


def collect(cache=None):
    manifest = read(Q / "manifest.json")
    proof, binding, records = {}, {}, []
    for seed in SEEDS:
        for m in MODELS:
            logits, axis, midpoint, checkpoint = get_axes(m, seed)
            bank, predictions, stamps = ridge_bank(m, seed, checkpoint)
            key = f"{m}/{seed}"
            binding[key] = stamps
            units = []
            assert set(manifest) == set(DOMAINS)
            for domain, clips in manifest.items():
                assert len(clips) == 128
                assert len({c["path"] for c in clips}) == 128
                assert len({(c["group"], tuple(c["stems"])) for c in clips}) == 32
                if m == "qwen" and cache:
                    proof[f"{seed}/{domain}"] = qwen_check(
                        cache, seed, domain, clips, logits, axis, midpoint, bank, predictions)
                for c in clips:
                    p = c["path"]
                    for w in (0, 1):
                        stem = c["stems"][1-w]
                        if stem not in bank["labels"]:
                            continue
                        term = c["names"][1-w]
                        j = bank["labels"].tolist().index(stem)
                        a = logits[p, w, "original", 0]
                        b = logits[p, w, "transplant", 0]
                        r = predictions[p, term]
                        assert (a.old, a.new) == (c["bits"][w], c["bits"][1-w])
                        assert a.group == c["group"] and a.donor != p
                        assert (r.domain, r.group, r.writer_truth, r.truth) == (domain, a.group, a.old, a.new)
                        if m == "dasheng":
                            assert r.writer == w and r.reader_stem == stem and r.latent_hash == a.hash
                        units.append((p, w, a.hash, b.hash, a.old, a.new))
                        # Linear readout after editing z by s*d is exactly f(z)+s*(w^T d).
                        beta = bank["ridge"][j].astype(float) @ axis.astype(float)
                        row = dict(model=m, seed=seed, domain=domain, group=c["group"], path=p,
                                   writer=w, writer_event=c["names"][w], target=term,
                                   writer_stem=c["stems"][w], target_stem=stem,
                                   old=a.old, new=a.new, donor=a.donor,
                                   original_sha256=a.hash, edited_sha256=b.hash,
                                   coordinate=a.coordinate, shift=a.shift, weight_dot_axis=beta,
                                   ridge=r.ridge, transplanted=r.ridge + a.shift*beta,
                                   centered=r.ridge - a.coordinate*beta, pooled=r.pool)
                        for arm in ("original", "transplant", "sham"):
                            for layout in (0, 1):
                                obs = logits[p, w, arm, layout]
                                row[f"{arm}_{layout}"] = obs.yes
                                row[f"tie_{arm}_{layout}"] = int(obs.A == obs.B)
                        records.append(row)
            assert len(units) == len(predictions)
            binding[key]["linked_ids"] = seal(units)
    out = pd.DataFrame(records)
    assert len(out) == 1848 and not out.isna().any().any()
    if cache:
        proof["binding"] = binding
        if (D / "tensor_audit.json").exists():
            orig = read(D / "tensor_audit.json")
            assert orig["binding"] == binding
            assert all(orig[k]["cache_sha256"] == v["cache_sha256"]
                       for k, v in proof.items() if k != "binding")
        else:
            write(D / "tensor_audit.json", proof)
    assert read(D / "tensor_audit.json")["binding"] == binding
    return out


def outcomes(d):
    """Per memory and fixed seed. Two layouts count as one observation."""
    out = pd.DataFrame(index=d.index)
    native = d[["original_0", "original_1"]].to_numpy()
    patch = d[["transplant_0", "transplant_1"]].to_numpy()
    sham = d[["sham_0", "sham_1"]].to_numpy()
    new = d.new.to_numpy()[:, None]
    donor = 1 - d.old.to_numpy()[:, None]
    out["native_flip"] = (native != patch).mean(1)
    out["sham_flip"] = (native != sham).mean(1)
    out["ridge_flip"] = ((d.ridge > 0) != (d.transplanted > 0)).astype(float)
    out["flip_gap"] = out.native_flip - out.ridge_flip
    out["native_flip_over_sham"] = out.native_flip - out.sham_flip
    out["native_toward"] = (patch == donor).mean(1) - (native == donor).mean(1)
    out["native_toward_over_sham"] = (patch == donor).mean(1) - (sham == donor).mean(1)
    out["ridge_toward"] = ((d.transplanted > 0) != d.old).astype(float) - ((d.ridge > 0) != d.old)
    out["native_acc"] = (native == new).mean(1)
    out["native_after"] = (patch == new).mean(1)
    for field in ("ridge", "transplanted", "centered", "pooled"):
        out[field + "_acc"] = ((d[field] > 0) == d.new).astype(float)
    out["ridge_edit_cost"] = out.ridge_acc - out.transplanted_acc
    out["ridge_center_cost"] = out.ridge_acc - out.centered_acc
    out["ridge_vs_pool"] = out.ridge_acc - out.pooled_acc
    out["ridge_vs_native"] = out.ridge_acc - out.native_acc
    out["centered_vs_chance"] = out.centered_acc - .5
    out["native_tie"] = d[["tie_original_0", "tie_original_1"]].mean(axis=1)
    out["patch_tie"] = d[["tie_transplant_0", "tie_transplant_1"]].mean(axis=1)
    return out


def interval(values, group):
    # A quartet may contribute one eligible target or two. Preserve that weight.
    sums = values.groupby(group).sum()
    sizes = values.groupby(group).size().to_numpy()
    rng = np.random.default_rng(20261212)
    weights = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=10000)
    samples = (weights @ sums.to_numpy()) / (weights @ sizes)[:, None]
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return {metric: [float(a), float(l), float(h)]
            for metric, a, l, h in zip(values.columns, values.mean(), lo, hi)}


def summarize(data):
    archived = read(M / "readout/summary.json")
    result, by_seed = {}, []
    for domain in DOMAINS:
        block = data[data.domain == domain]
        names = block.groupby(["path", "writer", "seed"]).model.agg(tuple)
        assert all(sorted(models) == sorted(MODELS) for models in names)
        for m, label in MODELS.items():
            sub = block[block.model == m]
            prior = archived[domain][label]
            assert sub.groupby("seed").size().to_dict() == {s: prior["trials_per_seed"] for s in SEEDS}
            assert sub.groupby(["group", "writer", "seed"]).size().eq(4).all()
            assert sub.groupby(["group", "writer", "seed"]).new.mean().eq(.5).all()
            assert sub.groupby(["seed", "path", "writer"]).size().eq(1).all()
            vals = outcomes(sub)
            est = interval(vals, sub.group)
            for key in ("ridge", "pool"):
                observed = est["ridge_acc" if key == "ridge" else "pooled_acc"][0]
                assert np.isclose(observed, prior["estimates"][key][0])
            for seed, b in vals.groupby(sub.seed):
                by_seed.append(dict(domain=domain, model=m, seed=int(seed), n=len(b), **b.mean()))
            result[domain + "/" + m] = dict(
                states_per_seed=len(sub)//3, groups=sub.group.nunique(), clips=sub.path.nunique(),
                classes=sub.target.nunique(), estimates=est,
                smallest_abs_score=float(sub[["ridge", "transplanted", "centered"]].abs().min().min()))
    return result, pd.DataFrame(by_seed)


def run(cache):
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    assert digest(D / "PLAN.md") == "c5d96f9c40b534e710d2171d360405b6a6a3146d881b20559a16d6c65d094bfb"
    data = collect(cache)
    summary, by_seed = summarize(data)
    data.to_csv(D / "linked.csv", index=False)
    by_seed.to_csv(D / "seeds.csv", index=False)
    write(D / "linked.json", dict(
        inputs={str(p): digest(p) for p in (Path("final_event_k4/paper/focus/linked.py"),
                D / "PLAN.md", D / "tensor_audit.json", K / "clips.json", Q / "manifest.json",
                M / "readout/summary.json", AX / "protocol.txt", AX / "analyze_axis.py")},
        tables={p.name: digest(p) for p in (D / "linked.csv", D / "seeds.csv")}, results=summary))
    for k, v in summary.items():
        print(k, v["groups"], v["classes"], v["smallest_abs_score"])
        for label, values in v["estimates"].items():
            print(label, *(round(100*x, 2) for x in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-cache", type=Path, help="Optional original single_clip/ cache for direct verification")
    run(parser.parse_args().qwen_cache)
