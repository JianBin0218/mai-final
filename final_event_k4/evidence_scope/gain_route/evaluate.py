"""Fixed-quota allocation, paired uncertainty and prospective sensitivity."""
import csv
import json
from math import ceil, sqrt
from statistics import NormalDist

import numpy as np

from archive import D, MODELS, load, read, digest, hashed, analyze
from predict import METHODS, split, groups

QUOTAS = (153, 149, 47, 93, 186, 0)
N = 186


def table(name, rows):
    with (D / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predictions(ids):
    seal = read(D / "fit.json")
    assert all(digest(D.parent / name) == h for name, h in seal["inputs"].items())
    assert digest(D / "predictions.csv") == seal["output"] == read(D / "timing.json")["output"]
    with (D / "predictions.csv").open() as f:
        stream = csv.DictReader(f)
        for repeat in range(20):
            folds = split(ids, repeat)
            for m in MODELS:
                rows = [next(stream) for _ in ids]
                for r, info, fold in zip(rows, ids, folds):
                    assert (int(r["repeat"]), r["model"], r["key"], r["video"], int(r["fold"])) == (
                        repeat, m, info["key"], info["video"], fold)
                scores = {a: np.array([float(r[a]) for r in rows]) for a in METHODS}
                assert all(np.isfinite(s).all() for s in scores.values())
                if repeat == 0:
                    threshold = np.array([float(r["threshold80"]) for r in rows])
                    assert np.isfinite(threshold).all()
                else:
                    threshold = None
                yield repeat, folds, m, scores, threshold
        assert next(stream, None) is None


def top(scores, tie, k):
    order = np.lexsort((tie, -scores))
    take = np.zeros(len(order), dtype=int)
    take[order[:k]] = 1
    return take


def allocate(blocks, current, scores, delta, tie):
    choice = dict(current=current, random=np.zeros(N))
    ranks = dict(**scores, oracle=delta)
    choice.update({a: np.zeros(N, dtype=int) for a in ranks})
    for ix in blocks:
        k = current[ix].sum()
        choice["random"][ix] = k / len(ix)
        for a, s in ranks.items():
            choice[a][ix] = top(s[ix], tie[ix], k)
        assert all(abs(t[ix].sum() - k) < 1e-9 for t in choice.values())
    return choice


def bootstrap(ids):
    rng = np.random.default_rng(20261212)
    weights = np.zeros((10000, N))
    for ix in groups([i["stratum"] for i in ids]):
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), len(weights))
    assert np.all(weights.sum(axis=1) == N)
    return weights


def interval(weights, x):
    return np.quantile(weights @ x, [.025, .975])


def stats(label, choices, rows, weights):
    def col(name):
        return np.array([r[name] for r in rows])
    text, delta, ta, tt = map(col, ("text", "delta", "ms_aligned", "ms_text"))
    totals = {a: text + select * delta for a, select in choices.items()}
    for a, values in totals.items():
        take = choices[a]
        times = tt + take * (ta - tt)
        lo, hi = interval(weights, values)
        row = dict(**label, policy=a, reads=round(take.sum()), correct=values.sum(),
                   correct_lo=lo, correct_hi=hi, read_helped=take @ (delta == 1),
                   read_hurt=take @ (delta == -1), reader_ms=times.mean())
        for b in ("current", "random", "oracle", "history", "transfer"):
            d = values - totals[b]
            lo, hi = interval(weights, d)
            row.update({f"vs_{b}": d.sum(), f"vs_{b}_lo": lo, f"vs_{b}_hi": hi})
        row["won_vs_current"] = np.maximum(values - totals["current"], 0).sum()
        row["lost_vs_current"] = np.maximum(totals["current"] - values, 0).sum()
        row["ms_vs_current"] = (times - (tt + choices["current"] * (ta - tt))).mean()
        if a == "reader":
            extra_ms = read(D / "timing.json")["cpu_gate_ms"][label["model"]]["mean"]
            row["gate_ms"] = extra_ms
        else:
            row["gate_ms"] = ""
        yield row


def plan(nchanged, nbranch, win, loss):
    # Approximate paired risk difference test under discordance p and effect d.
    z = NormalDist().inv_cdf(1 - .05 / 6)
    power = NormalDist().inv_cdf(.8)

    def needed(p, d):
        if d <= 0 or p < d:
            return None
        return ceil(((z * sqrt(p) + power * sqrt(p - d*d)) / d) ** 2)

    obs, branch, policy = (win - loss) / N, nbranch / N, nchanged / N
    return dict(wins=win, losses=loss, branch_discordance=branch, policy_discordance=policy,
                net=obs, n_observed=needed(policy, obs), n_half_observed=needed(policy, obs/2),
                n_2pp_policy=needed(policy, .02), n_2pp_branch=needed(branch, .02),
                n_1pp_branch=needed(branch, .01))


def concordance(folds, scores, delta):
    # Compare only pairs of different true benefit in the same validation fold.
    pairs = (folds[:, None] == folds[None, :]) & (delta[:, None] > delta[None, :])
    diff = (scores[:, None] - scores[None, :])[pairs]
    return np.mean((diff > 0) + .5*(diff == 0))


def run():
    _, ids, sets, history, _ = load()
    by_model = dict(zip(MODELS, sets))
    tie = np.array([hashed("tie/" + r["video"]) for r in ids])
    deployed = np.array([r["read"] for r in sets[0]])
    assert deployed.sum() == 153
    weights = bootstrap(ids)
    results, cases, events, streams, robustness, diagnostic, reference = [], [], [], [], [], [], []
    power, primary_diffs = {}, {}
    for rep, folds, m, scores, threshold in predictions(ids):
        rows = by_model[m]
        delta = np.array([r["delta"] for r in rows])
        text = np.array([r["text"] for r in rows])
        if rep == 0:
            online = (scores["reader"] >= threshold).astype(int)
            stream_score = text + online * delta
            lo, hi = interval(weights, stream_score)
            streams.append(dict(model=m, reads=online.sum(), correct=stream_score.sum(), lo=lo, hi=hi,
                                helped=online @ (delta == 1), hurt=online @ (delta == -1),
                                reader_ms=np.mean([r["ms_aligned" if t else "ms_text"] for t, r in zip(online, rows)])))
            details = [dict(**r, fold=folds[i], **{k + "_score": s[i] for k, s in scores.items()},
                            cutoff=threshold[i], online80=online[i]) for i, r in enumerate(rows)]
        for name, pred in scores.items():
            diagnostic.append(dict(repeat=rep, model=m, policy=name, concordance=concordance(folds, pred, delta),
                                   mse=np.mean((pred - delta)**2)))
        cells = groups([(f, i["stratum"], i["binary"]) for i, f in zip(ids, folds)])
        for k in ((149, 153) if rep else QUOTAS):
            current = top(deployed, tie, k)
            if rep == 0:
                eight = analyze([dict(r, read=bool(v)) for r, v in zip(rows, current)], True)
                if k == 153:
                    assert np.array_equal(current, deployed)
                    for key in ("selected", "expected_random", "oracle"):
                        assert eight[key] == history[m][key]
                reference.append(dict(model=m, reads=k, current=eight["selected"], random=eight["expected_random"],
                                      oracle=eight["oracle"], random_p025=eight["random_range"][0],
                                      random_p975=eight["random_range"][1],
                                      current_expected_thinning=text.sum() + min(k / 153, 1) * (deployed @ delta)
                                      + max(k-153, 0) / 33 * ((1-deployed) @ delta)))
            for mode, blocks in (("matched", cells), ("fold", groups(folds))):
                choices = allocate(blocks, current, scores, delta, tie)
                totals = {a: (text + t*delta).sum() for a, t in choices.items()}
                assert max(totals.values()) <= totals["oracle"] + 1e-8
                label = dict(model=m, budget=k, constraint=mode)
                if k in (149, 153):
                    robustness.append(dict(repeat=rep, **label, **totals))
                if rep:
                    continue
                results.extend(stats(label, choices, rows, weights))
                for i, row in enumerate(details):
                    for a, action in choices.items():
                        row[f"{mode}_{k}_{a}"] = action[i]
                    diff = int((choices["reader"][i] - current[i]) * delta[i])
                    if diff or (choices["reader"][i] and delta[i] < 0):
                        events.append(dict(**label, key=row["key"], video=row["video"], fold=folds[i],
                                           aligned=row["aligned"], text=row["text"], current=current[i],
                                           reader_read=choices["reader"][i], vs_current=diff))
                if k == 149:
                    diff = (choices["reader"] - current)*delta
                    power[f"{mode}/{m}"] = plan(int(np.count_nonzero(diff)), int(np.count_nonzero(delta)),
                                               int(sum(diff > 0)), int(sum(diff < 0)))
                    if mode == "matched":
                        primary_diffs[m] = {b: (choices["reader"] - choices[b])*delta
                                            for b in ("current", "random", "history", "transfer")}
        if rep == 0:
            cases.extend(details)
    macro = {}
    for b in primary_diffs[MODELS[0]]:
        shared = np.mean([d[b] for d in primary_diffs.values()], axis=0)
        macro[b] = dict(mean_pp=100*shared.mean(), ci_pp=list(interval(weights, shared)*100/N))
    for name, rows in (("paired", results), ("decisions", cases), ("changes", events),
                       ("streaming", streams), ("splits", robustness), ("ranking", diagnostic),
                       ("eight_blocks", reference)):
        table(name, rows)
    summary = dict(fit=digest(D / "fit.json"), script=digest(D / "evaluate.py"),
                   tables={p.name: digest(p) for p in sorted(D.glob("*.csv"))},
                   primary_macro_vs=macro, power=power)
    (D / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
