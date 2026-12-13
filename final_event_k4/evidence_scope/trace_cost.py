"""Validate per-turn acoustic cost accounting against the frozen human dialogue release."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from intake import CACHE, OUT
from review import selected

ARMS = ("listen", "frozen", "topic", "fact")
SEEDS = (17, 23, 41)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(record, sample, source, media, rollout, stamp):
    turn = sample["turn"]
    assert record["key"] == sample["key"] and record["stamp"] == stamp
    assert record["chunks"] == math.ceil(media["samples"] / (24 * 16000))
    assert set(record["header"]) == set(map(str, SEEDS))
    assert all(math.isfinite(v) for v in record["header"].values())
    questions = [t["question"] for t in source[:turn + 1]]
    assert len(questions) == turn + 1
    assert [p[0] for p in record["native_prefix"]] == questions[:-1]
    assert all(len(p) == 2 and isinstance(p[1], str) for p in record["native_prefix"])
    expected = {(h, a, s, turn) for h in ("human", "native") for a in ARMS
                for s in (SEEDS if a == "frozen" else (17,))}
    if rollout:
        expected.update(("rollout", a, 17, j) for a in ARMS for j in range(turn + 1))
    seen, warm = set(), set()
    counts = Counter()
    for row in record["rows"]:
        h, a, s, j = key = tuple(row[k] for k in ("history", "arm", "seed", "turn"))
        assert key in expected - seen, key
        seen.add(key)
        action = row["action"]
        assert action in ("read", "reuse", "clarify") and type(row["encoded"]) is bool
        assert isinstance(row["reply"], str) and math.isfinite(row["ms"]) and row["ms"] >= 0
        assert all(isinstance(v, int) and 0 <= v <= j for v in (row["ref"], row["fact"]))
        assert all(1 <= v <= j for v in row["facts"])
        assert bool(row["facts"]) == bool(row["fact"]) == (action == "reuse")
        if j == 0 or a == "listen":
            assert action == "read" and row["acoustic_query"] == questions[j]
        assert (row["acoustic_query"] is not None) == (action == "read")
        if h == "rollout" and j:
            assert (h, a, s, j - 1) in seen
        encode = action == "read" and (h != "rollout" or a not in warm)
        assert row["encoded"] == encode
        if h == "rollout" and encode:
            warm.add(a)
        counts["turn_records"] += 1
        counts["acoustic_reads"] += action == "read"
        counts["encoder_passes"] += encode
        counts["full_clip_chunks_encoded"] += encode * record["chunks"]
    assert expected == seen
    return counts


def run(model, final):
    stamp = digest(OUT / "frozen.json")
    seal = read(OUT / "frozen.json")
    assert all(digest(Path(p)) == h for p, h in seal["files"].items())
    sample = {r["key"]: r for r in read(OUT / "sample.json")["samples"]
              if r["split"] == "test" and r["key"] not in seal["acoustic_ineligible"]}
    assert digest(CACHE / "CAP.json") == read(OUT / "intake.json")["sha256"]["CAP.json"]
    source = read(CACHE / "CAP.json")
    media = {r["video"]: r for r in read(OUT / "media_all.json")["clips"]}
    rollout = {r["key"] for r in selected("test")}
    cache = CACHE.parent / "scores" / stamp / model
    paths = sorted(cache.glob("*.json"))
    assert paths
    counts = Counter()
    for path in paths:
        r = sample[path.stem]
        counts.update(verify(read(path), r, source[r["release_id"]], media[r["video"]],
                             path.stem in rollout, stamp))
    result = dict(model=model, recordings=len(paths), eligible=len(sample), stamp=stamp, **counts)
    if final:
        sessions = OUT / model / "sessions.jsonl"
        assert len(paths) == len(sample) and digest(sessions) == read(OUT / model / "audit.json")["prediction_sha256"]
        with sessions.open() as stream:
            for row, line in zip(sample, stream, strict=True):
                assert line == (cache / (row + ".json")).read_text()
        result["sessions_sha256"] = digest(sessions)
        (OUT / model / "trace_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("voxtral", "dasheng", "qwen"))
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    run(args.model, args.final)
