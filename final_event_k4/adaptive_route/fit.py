"""Learn relation and comparative accuracy only from the two completed development studies."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from routing import confidence_features, text_features

ROOT = Path("final_event_k4")
OUT = ROOT / "adaptive_route"
sys.path.insert(0, str((ROOT / "polarity_transfer").resolve()))
from forms import NOUN, script

SEEDS = (17, 23, 41)


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model_data(name):
    pieces = []
    hashes = {}
    for corpus in ("route_replication", "polarity_transfer"):
        base = ROOT / corpus
        f = base / name
        audit = read(f / "audit.json")
        for p in (f / "acoustic.csv", f / "headers.csv", base / "manifest.json"):
            assert audit["hashes"][str(p)] == digest(p)
            hashes[str(p)] = digest(p)
        clips = read(base / "manifest.json")
        h = pd.read_csv(f / "headers.csv", dtype={"id": str, "header": str})
        h = h[h.arm == "axis"].copy()
        h["margin"] = [
            struct.unpack("<f", b"\0\0" + bytes.fromhex(v))[0] for v in h.header
        ]
        a = pd.read_csv(f / "acoustic.csv", dtype={"id": str})
        if corpus == "polarity_transfer":
            stems = read(base / "stems.json")
            labels = []
            for c in clips:
                unique = {}
                for target in NOUN:
                    if c["wlabel"] == target:
                        continue
                    for _, lab, (q, gold, inv) in script(c, target, stems):
                        unique[q] = (gold, int(lab in c["labels"]) ^ inv)
                labels.extend(
                    (c["id"], q, c["writer"], g, t) for q, (g, t) in unique.items()
                )
            a = a.merge(
                pd.DataFrame(
                    labels, columns=["id", "query", "source", "gold", "truth"]
                ),
                on=["id", "query"],
                validate="one_to_one",
            )
        a["audio_correct"] = (
            (a.split0 == a.truth).astype(float) + (a.split1 == a.truth).astype(float)
        ) / 2
        a = a.merge(h[["id", "seed", "margin"]], on="id", validate="many_to_many")
        a["corpus"] = corpus
        a["independent"] = a.gold == "audio"
        n = a.groupby(["id", "independent"]).truth.transform("size")
        a["weight"] = 1 / (n * len(clips) * 2)
        pieces.append(
            a[
                [
                    "corpus",
                    "id",
                    "source",
                    "query",
                    "gold",
                    "truth",
                    "audio_correct",
                    "seed",
                    "margin",
                    "weight",
                ]
            ]
        )
    return pd.concat(pieces, ignore_index=True), hashes


def relation_fit(x, y):
    return LogisticRegression(
        C=2.0, class_weight="balanced", max_iter=500, random_state=23
    ).fit(x, y)


def main():
    bundle = {"models": {}, "development_hashes": {}}
    for name in ("qwen", "dasheng", "voxtral"):
        d, hs = load_model_data(name)
        bundle["development_hashes"].update(hs)
        pairs = (
            d[["source", "query", "gold"]]
            .drop_duplicates()
            .sort_values(["source", "query"])
            .reset_index(drop=True)
        )
        assert not pairs.duplicated(["source", "query"]).any()
        if "relation" not in bundle:
            features = np.array(
                [text_features(r.source, r.query) for r in pairs.itertuples()]
            )
            y = pairs.gold.to_numpy()
            clf = relation_fit(features, y)
            assert clf.classes_.tolist() == ["audio", "opposite", "same"]
            bundle["relation"] = dict(
                coef=clf.coef_.tolist(), bias=clf.intercept_.tolist()
            )
            oof = np.empty((len(y), 3))
            # Out-of-fold decisions for the advantage regression, grouped by original question.
            ordered = sorted(
                set(pairs.source), key=lambda q: hashlib.sha256(q.encode()).hexdigest()
            )
            folds = pairs.source.map(
                {q: i % 4 for i, q in enumerate(ordered)}
            ).to_numpy()
            for i in range(4):
                active = folds == i
                oof[active] = relation_fit(features[~active], y[~active]).predict_proba(
                    features[active]
                )
            pmap = {(r.source, r.query): p for r, p in zip(pairs.itertuples(), oof)}
        else:
            assert set(pmap) == set(zip(pairs.source, pairs["query"]))
        scale = {
            int(s): max(
                float(g.drop_duplicates(["corpus", "id"]).margin.abs().median()), 1e-8
            )
            for s, g in d.groupby("seed")
        }
        feats = []
        target = []
        for r in d.itertuples():
            prob = pmap[r.source, r.query]
            rev = prob[1] > prob[2]
            feats.append(confidence_features(prob, r.margin, scale[r.seed], rev))
            target.append(int(((r.margin > 0) ^ rev) == r.truth) - r.audio_correct)
        w = d.weight.to_numpy()
        reg = Ridge(alpha=8.0).fit(feats, target, sample_weight=w * 1000 / w.sum())
        bundle["models"][name] = dict(
            coef=reg.coef_.tolist(),
            bias=float(reg.intercept_),
            scale=scale,
            development_rows=len(d),
        )
    bundle["protocol"] = digest(OUT / "protocol.txt")
    bundle["implementation"] = digest(OUT / "routing.py")
    bundle["fit"] = digest(OUT / "fit.py")
    p = OUT / "weights.json"
    body = json.dumps(bundle, indent=2, allow_nan=False) + "\n"
    if p.exists():
        assert p.read_text() == body
    else:
        p.write_text(body)
    print(
        "frozen",
        list(bundle["models"]),
        len(pmap),
        "development text relations",
        flush=True,
    )


if __name__ == "__main__":
    main()
