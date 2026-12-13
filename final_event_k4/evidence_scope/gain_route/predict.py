"""Grouped cross-fitting. Arrays of gains/scores have shape (recordings, readers)."""
from collections import defaultdict
from time import perf_counter_ns

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from archive import MODELS, binary, hashed

METHODS = ("question", "history", "reader", "transfer")
NFOLDS = 5


def groups(labels):
    result = defaultdict(list)
    for i, label in enumerate(labels):
        result[label].append(i)
    return [np.array(ix) for _, ix in sorted(result.items())]


def split(ids, repeat):
    fold = np.full(len(ids), -1)
    offset = 0
    for block in groups([(r["stratum"], r["binary"]) for r in ids]):
        order = sorted(block, key=lambda i: hashed(f'fold/{repeat}/' + ids[i]["video"]))
        fold[order] = (np.arange(len(order)) + offset) % NFOLDS
        offset += len(order)
    assert min(fold) == 0 and np.ptp(np.bincount(fold)) <= 1
    return fold


def documents(p):
    return " ".join(f"qturn {q} aturn {a}" for q, a in p.history)


class Fields:
    def __init__(self, train):
        def fit(docs):
            return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(docs)
        self.q = fit([p.question for p in train])
        self.h = fit([documents(p) for p in train])

    def transform(self, prompts):
        questions = [p.question for p in prompts]
        shape = [[int(binary(q)), min(len(q.split()), 25) / 25] for q in questions]
        q = sparse.hstack([self.q.transform(questions), sparse.csr_matrix(shape)], format="csr")
        history = [documents(p) for p in prompts]
        overlaps = []
        for p, h in zip(prompts, history):
            terms = set(p.question.casefold().split())
            overlaps.append([len(p.history) / 10, len(terms & set(h.casefold().split())) / max(1, len(terms))])
        h = sparse.hstack([q, self.h.transform(history), sparse.csr_matrix(overlaps)], format="csr")
        return q, h


def ridge(x, y):
    return Ridge(alpha=4., solver="lsqr", tol=1e-9, max_iter=500).fit(x, y)


def interactions(x):
    n = len(MODELS)
    shared = sparse.vstack([x] * n)
    private = sparse.hstack([np.ones((x.shape[0], 1)), x])
    return sparse.hstack([shared, sparse.block_diag([private] * n)], format="csr")


def estimate(prompts, gains, train, test, timing=None, only_reader=False):
    assert not np.intersect1d(train, test).size
    tr, te = ([prompts[i] for i in ix] for ix in (train, test))
    fields = Fields(tr)
    q, h = fields.transform(tr)
    y = gains[train]
    fitted = ridge(interactions(h), y.T.ravel())
    q2, h2 = fields.transform(te)
    scores = fitted.predict(interactions(h2)).reshape(len(MODELS), -1).T
    result = {"reader": scores}
    if only_reader:
        return result
    for name, a, b in (("question", q, q2), ("history", h, h2)):
        value = ridge(a, y.mean(1)).predict(b)
        result[name] = np.repeat(value[:, None], len(MODELS), axis=1)
    result["transfer"] = np.column_stack([
        ridge(h, np.delete(y, j, axis=1).mean(1)).predict(h2) for j in range(len(MODELS))])
    if timing is not None:
        # A single reader's effective linear predictor is shared + its private weights.
        width = h.shape[1]
        for j, model in enumerate(MODELS):
            start = width + j * (1 + width)
            w = fitted.coef_[:width] + fitted.coef_[start + 1:start + 1 + width]
            bias = fitted.intercept_ + fitted.coef_[start]
            for i, p in enumerate(te):
                t = perf_counter_ns()
                x = fields.transform([p])[1]
                value = (x @ w)[0] + bias
                elapsed = (perf_counter_ns() - t) / 1e6
                assert abs(value - scores[i, j]) < 1e-9
                timing[model].append(elapsed)
    return result


def cross_fit(prompts, gains, folds, timing=None, calibrate=False):
    pred = {name: np.full(gains.shape, np.nan) for name in METHODS}
    cuts = np.full((NFOLDS, len(MODELS)), np.nan)
    for f in range(NFOLDS):
        train, test = np.where(folds != f)[0], np.where(folds == f)[0]
        for name, values in estimate(prompts, gains, train, test, timing).items():
            pred[name][test] = values
        if calibrate:
            inner = np.full(gains.shape, np.nan)
            for g in range(NFOLDS):
                if g == f:
                    continue
                tr, va = train[folds[train] != g], train[folds[train] == g]
                inner[va] = estimate(prompts, gains, tr, va, only_reader=True)["reader"]
            assert np.isfinite(inner[train]).all() and np.isnan(inner[test]).all()
            n = int(len(train) * .8 + .5)
            cuts[f] = np.sort(inner[train], axis=0)[-n]
    assert all(np.isfinite(a).all() for a in pred.values())
    return pred, cuts
