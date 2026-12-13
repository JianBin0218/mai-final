"""Compare first-onset labels with two readings of ordinary 'before' questions."""
import csv
import hashlib
import json
from pathlib import Path
import re

D = Path(__file__).resolve().parent


def classify():
    cases = json.loads((D / "language.json").read_text())["cases"]
    pairs = {r["parent"]: r for r in json.loads((D / "pairs.json").read_text())}
    records = {}
    for case in cases:
        order = case["questions"].get("order")
        if not order:
            continue
        pair = pairs[case["parent"]]
        path = D.parents[1] / "cache/context_transfer/labels" / (case["parent"] + ".csv")
        raw = path.read_bytes()
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == pair["label_git"]
        frames = {}
        for row in csv.reader(raw.decode().splitlines()):
            frame, event = map(int, row[:2])
            frames.setdefault(event, set()).add(frame)
        left, right = pair["classes"][:2]
        if not order["a_before_b_if_yes"]:
            left, right = right, left
        tape = []
        for clip in pair["clips"]:
            start = 10 * clip["start"]
            events = [sorted(i for i in frames[event] if start <= i < start + 120) for event in (left, right)]
            first, second = events
            onset = first[0] < second[0]
            assert onset == (clip["a_before_b"] == order["a_before_b_if_yes"])
            # A class may recur. Consecutive active frames form one within-class occurrence.
            later_onsets = [t for i, t in enumerate(second) if i == 0 or t != second[i-1] + 1]
            tape.append(dict(first_onset=onset, any_onset=first[0] < later_onsets[-1],
                             any_frame=first[0] < second[-1]))
        records[case["id"]] = dict(
            onset_word=bool(re.search(r"\b(first|start(?:s|ed)?|began|begin(?:s)?)\b", order["text"], re.I)),
            onset_robust=all(t["first_onset"] == t["any_onset"] for t in tape),
            frame_robust=all(t["first_onset"] == t["any_frame"] for t in tape), clips=tape)
    return records


if __name__ == "__main__":
    rows = classify()
    result = dict(rows=rows, totals={k: sum(v[k] for v in rows.values()) for k in
                                    ("onset_word", "onset_robust", "frame_robust")})
    (D / "wording_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(len(rows), result["totals"])
