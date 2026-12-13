"""Verify archived decisions independently, probe isolation and freeze a prospective fit."""
from collections import defaultdict
import csv
import json
from math import isclose

import numpy as np

from archive import D, MODELS, digest, load, read
from predict import Fields, METHODS, estimate, interactions, ridge


def rows(name):
    with (D / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify_tables():
    summary = read(D / "results.json")
    assert digest(D / "fit.json") == summary["fit"]
    assert digest(D / "evaluate.py") == summary["script"]
    assert all(digest(D / p) == h for p, h in summary["tables"].items())
    decisions, paired = rows("decisions"), rows("paired")
    assert len(decisions) == 558 and len(paired) == 252
    source_folds = defaultdict(set)
    for r in rows("predictions"):
        source_folds[r["repeat"], r["video"]].add((r["model"], r["fold"]))
    assert len(source_folds) == 20*186
    for entries in source_folds.values():
        assert len({f for m, f in entries}) == 1 and {m for m, f in entries} == set(MODELS)
    for p in paired:
        records = [r for r in decisions if r["reader"] == p["model"]]
        assert len({r["video"] for r in records}) == 186
        prefix = p["constraint"] + "_" + p["budget"] + "_"
        full, reads, ms = 0, 0, 0
        cells = defaultdict(list)
        for r in records:
            block = (r["fold"],)
            if p["constraint"] == "matched":
                block += (r["stratum"], r["binary"])
            cells[block].append(r)
            w = float(r[prefix + p["policy"]])
            reads += w
            full += w * int(r["aligned"]) + (1-w) * int(r["text"])
            ms += w * float(r["ms_aligned"]) + (1-w) * float(r["ms_text"])
        assert isclose(reads, int(p["reads"])) and p["reads"] == p["budget"]
        assert isclose(full, float(p["correct"])) and isclose(ms / 186, float(p["reader_ms"]))
        for block in cells.values():
            k = sum(int(r[prefix + "current"]) for r in block)
            assert isclose(sum(float(r[prefix + p["policy"]]) for r in block), k)
            assert all(isclose(float(r[prefix+"random"]), k/len(block)) for r in block)
            for policy in (*METHODS, "oracle"):
                field = "delta" if policy == "oracle" else policy + "_score"
                chosen = [float(r[field]) for r in block if int(r[prefix + policy])]
                assert sorted(chosen, reverse=True) == sorted([float(r[field]) for r in block], reverse=True)[:k]
    for s in rows("streaming"):
        subset = [r for r in decisions if r["reader"] == s["model"]]
        take = [int(float(r["reader_score"]) >= float(r["cutoff"])) for r in subset]
        assert sum(take) == int(s["reads"])
        assert sum(int(r["aligned" if w else "text"]) for r, w in zip(subset, take)) == int(s["correct"])
    return decisions


def check_isolation(ps, y, folds):
    for f in range(5):
        train, test = np.where(folds != f)[0], np.where(folds == f)[0]
        ref = estimate(ps, y, train, test)
        changed = y.copy()
        changed[test] = 3  # impossible held-out target must not affect any prediction
        again = estimate(ps, changed, train, test)
        for method in METHODS:
            np.testing.assert_array_equal(ref[method], again[method])
        for j in range(3):
            changed = y.copy()
            changed[:, j] = 3
            held = estimate(ps, changed, train, test)["transfer"][:, j]
            np.testing.assert_array_equal(ref["transfer"][:, j], held)


def freeze(ps, y, records):
    # This refit uses all development targets. Its outputs never enter cross-validation.
    fields = Fields(ps)
    _, hist = fields.transform(ps)
    fitted = ridge(interactions(hist), y.T.ravel())
    width = hist.shape[1]
    artifact = dict(fit=digest(D / "fit.json"), models={})
    for name, field in (("q", fields.q), ("h", fields.h)):
        artifact[name] = dict(terms=field.get_feature_names_out().tolist(), idf=field.idf_.tolist())
    for j, m in enumerate(MODELS):
        start = width + j * (width + 1)
        w = fitted.coef_[:width] + fitted.coef_[start+1:start+1+width]
        scores = sorted((float(r["reader_score"]) for r in records if r["reader"] == m), reverse=True)
        artifact["models"][m] = dict(weights=w.tolist(), intercept=fitted.intercept_ + fitted.coef_[start],
                                     cutoff80=scores[148])
    path = D / "prospective.json"
    data = json.dumps(artifact, sort_keys=True) + "\n"
    if path.exists():
        assert path.read_text() == data, "Prospective fit has changed"
    else:
        path.write_text(data)
    from prospective import Gate
    gate = Gate()
    np.testing.assert_allclose(gate.score(ps), fitted.predict(interactions(hist)).reshape(3, -1).T, atol=1e-10)
    return digest(path)


if __name__ == "__main__":
    ps, ids, outcomes, _, _ = load()
    records = verify_tables()
    folds = np.array([int(r["fold"]) for r in records[:186]])
    y = np.array([[r["delta"] for r in rows] for rows in outcomes]).T
    for i, r in enumerate(records):
        assert (r["key"], r["reader"], int(r["delta"])) == (ids[i%186]["key"], MODELS[i//186], y[i%186, i//186])
    check_isolation(ps, y, folds)
    frozen = freeze(ps, y, records)
    print("Verified 252 paired summaries, 20 grouped splits, streaming decisions, held-out targets, "
          "reader exclusions and prospective weights.", frozen)
