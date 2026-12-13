"""Guard the existing text classifier using both choice orders and question polarity."""
import re

NEGATIVE = re.compile(r"\b(?:no|not|never|without|absent|free of|cannot)\b|n't\b", re.I)


def guarded(source, query, logits):
    if source == query:
        return "same"
    first, reverse, other, other_reverse = logits
    same = [first[0] - first[1], reverse[1] - reverse[0]]
    opposite = [other[0] - other[1], other_reverse[1] - other_reverse[0]]
    negative = NEGATIVE.search(query)
    if min(same) > 0 and max(opposite) < 0 and not negative:
        return "same"
    if min(opposite) > 0 and max(same) < 0 and negative:
        return "opposite"
    return "audio"


def additional(c, nouns):
    rows = []
    for field, label in (("old", "wlabel"), ("new", "tlabel")):
        noun = nouns[c[label]]
        if (c["group"] % 2 == 0) == (field == "old"):
            positive = f"Listening to the clip, would you say {noun} can be heard?"
            negative = f"Does the whole clip pass without {noun}?"
        else:
            positive = f"Does the clip contain even a moment of {noun}?"
            negative = f"Is {noun} absent from start to finish?"
        rows.append((field + "_audible", positive, "same" if field == "old" else "audio", field, 0))
        rows.append((field + "_missing", negative, "opposite" if field == "old" else "audio", field, 1))
    return rows
