"""Matched human-history decisions and answer changes by the requested acoustic evidence."""
from collections import Counter, defaultdict
import json
from statistics import mean

from grade_packets import literal_bit
from intake import OUT
from shared_gate import write_fixed
from trace_cost import digest, read, SEEDS


def summarize(model, labels, observers):
    folder = OUT / model
    archive = folder / "sessions.jsonl"
    changed_path = folder / "changed_reply_semantics.json"
    changes = read(changed_path)
    stamp = digest(archive)
    assert stamp == changes["input_sha"] == read(folder / "trace_audit.json")["sessions_sha256"]
    changes = {r["key"]: r for r in changes["cases"]}
    assert set(labels) == set(observers) == set(changes)
    totals = defaultdict(Counter)
    recorded = set()
    with archive.open() as stream:
        for case in map(json.loads, stream):
            key = case["key"]
            if key not in labels:
                continue
            assert key not in recorded
            recorded.add(key)
            lab, obs, change = labels[key], observers[key], changes[key]
            route = lab["action"]
            assert route == change["route"] == obs["route"]
            turns = [r for r in case["rows"] if r["history"] == "human"]
            assert len({r["turn"] for r in turns}) == 1
            for arm in ("frozen", "topic", "fact", "listen"):
                rows = [r for r in turns if r["arm"] == arm]
                seeds = SEEDS if arm == "frozen" else (17,)
                assert sorted(r["seed"] for r in rows) == sorted(seeds)
                blocks = [(str(r["seed"]), [r]) for r in rows]
                if arm == "frozen":
                    blocks.append(("mean", rows))
                for seed, selected in blocks:
                    c = totals[route, arm, seed]
                    c["n"] += 1
                    for action in ("read", "reuse", "clarify"):
                        c[action] += mean(r["action"] == action for r in selected)
                    c["mean_ms_sum"] += mean(r["ms"] for r in selected)
                    if arm != "listen" and lab["ref"] > 0:
                        c["anchored"] += 1
                        c["exact_anchor"] += mean(r["ref"] == lab["ref"] for r in selected)
                    if obs["uncomplicated"]:
                        c["binary_n"] += 1
                        gold = int(obs["meaning"] == "yes")
                        c["binary_correct"] += mean(literal_bit(r["reply"]) == gold for r in selected)
                    if arm == "fact":
                        assert len(selected) == 1 and selected[0]["action"] == change["action"]
                        c["full_gains_vs_replay"] += change["full_credit_change"] == 1
                        c["full_losses_vs_replay"] += change["full_credit_change"] == -1
                        c["cited_all_required"] += change["cited_required"] is True
    assert recorded == set(labels)
    result = []
    for (route, arm, seed), c in sorted(totals.items()):
        c["mean_ms"] = c.pop("mean_ms_sum") / c["n"]
        assert abs(c["read"] + c["reuse"] + c["clarify"] - c["n"]) < 1e-6
        result.append(dict(route=route, arm=arm, seed=seed, **c))
    return dict(archive=stamp, changed_replies=digest(changed_path), rows=result)


if __name__ == "__main__":
    labels_path = OUT / "complete_audit.json"
    observer_path = OUT / "complete_source_audit.json"
    labels = {r["key"]: r for r in read(labels_path)["rows"] if r["domain"] == "AUDIO"}
    observers = {r["key"]: r for r in read(observer_path)["rows"]}
    by_model = {m: summarize(m, labels, observers) for m in ("qwen", "dasheng", "voxtral")}
    write_fixed(OUT / "route_breakdown.json", dict(labels=digest(labels_path), observers=digest(observer_path),
                scope="Fixed human histories, enriched sample, one target per recording. Frozen mean averages seeds within each recording. Full gains and losses use Codex review of changed replies against the original observer.", models=by_model))
