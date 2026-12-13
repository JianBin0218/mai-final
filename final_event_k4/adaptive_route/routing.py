"""A deployable CPU router. Inputs are question text, the archive coordinate, and frozen coefficients."""

import math
import re
import struct

import numpy as np

STOP = set(
    "a an the and or is are was were be been being of by in on as at it that this any can could do does did you i we they someone something person people human someone sound sounds noise hear heard audible recording clip audio throughout there to have has if during with to from for about".split()
)
NEG = re.compile(
    r"\b(?:not|no|never|without|missing|lacking|absent|absence|lack|free of|cannot|silent)\b|n't\b",
    re.I,
)


def tokens(text):
    return {w for w in re.findall("[a-z]+", text.lower()) if w not in STOP}


def similarity(a, b):
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 3:
        return 0.0
    aa = {a[i : i + 2] for i in range(len(a) - 1)}
    bb = {b[i : i + 2] for i in range(len(b) - 1)}
    return 2 * len(aa & bb) / (len(aa) + len(bb))


def text_features(source, query):
    # A trailing or leading incidental clause need not negate the question.
    main = query.lower().split(", even if")[0]
    if "," in main:
        main = main.rsplit(",", 1)[1]
    first = tokens(source)
    second = tokens(query)
    scores = [
        max((similarity(a, b) for b in second), default=0.0) for a in sorted(first)
    ]
    overlap = len(first & second) / max(1, len(first))
    avg = sum(scores) / max(1, len(scores))
    best = max(scores, default=0.0)
    neg = float(bool(NEG.search(main)))
    return [
        float(source == query),
        overlap,
        avg,
        best,
        neg,
        float(bool(NEG.search(query))),
        neg * overlap,
        neg * avg,
        neg * best,
    ]


def confidence_features(prob, margin, scale, reverse):
    raw = math.log1p(min(abs(margin) / scale, 20.0))
    cached = float((margin > 0) ^ reverse)
    strength = max(prob[1:])
    return [
        strength,
        prob[0],
        float(reverse),
        cached,
        raw,
        raw * strength,
        raw * cached,
        raw * float(reverse),
        cached * float(reverse),
        strength * float(reverse),
    ]


def unpack(packet):
    end = packet.index(b"\0", 2)
    return (
        struct.unpack("<f", b"\0\0" + packet[:2])[0],
        packet[2:end].decode(),
        memoryview(packet)[end + 1 :],
    )


class Router:
    def __init__(self, weights, name):
        relation = weights["relation"]
        self.matrix = np.array(relation["coef"])
        self.bias = np.array(relation["bias"])
        self.fit = weights["models"][name]
        self.coef = np.array(self.fit["coef"])

    def decide(self, source, query, margin, seed):
        logits = self.matrix @ text_features(source, query) + self.bias
        exp = np.exp(logits - logits.max())
        prob = exp / exp.sum()  # audio, opposite, same
        j = int(prob.argmax())
        candidate = ("audio", "opposite", "same")[j] if prob[j] >= 0.55 else "audio"
        reverse = j == 1
        v = confidence_features(prob, margin, self.fit["scale"][str(seed)], reverse)
        gain = float(self.coef @ v + self.fit["bias"])
        branch = candidate if gain >= 0 else "audio"
        return branch, candidate, gain
