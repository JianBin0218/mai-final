"""Describe the gate's full history and the text decoders' actual inputs on archive hits."""
from statistics import mean

from study import D, MODELS, S, cases, digest, read, write_fixed


def run():
    source = cases()
    cpu = read(D / "flan.json")
    tables = {}
    for model in MODELS:
        native = read(D / (model + ".json"))
        assert cpu["stamp"] == native["stamp"] == digest(D / "frozen.json")
        baseline = {r["key"]: r for r in read(S / (model + ".json"))["results"]}
        table = {}
        for condition in ("intact", "witness", "control"):
            group = [(key, row["conditions"][condition]) for key, row in source.items() if condition in row["conditions"]]
            hits = [(key, row) for key, row in group if row["gate"]["action"] == "reuse"]
            costs = {}
            for name in ("cited", "full"):
                measurements = []
                for key, row in hits:
                    a = cpu["rows"][key][condition]
                    b = native["rows"][key][condition]["answers"][name]
                    c = a["answers"][name]
                    turns = row["history"] if name == "full" else [row["history"][j - 1] for j in row["gate"]["facts"]]
                    assert b["turns"] == c["turns"] == len(turns)
                    assert b["content_bytes"] == c["content_bytes"] == sum(len(s.encode()) for pair in turns for s in pair)
                    measurements.append(dict(gate_turns=len(row["history"]), gate_cpu_ms=a["gate_ms"],
                                             decoder_turns=b["turns"], decoder_history_bytes=b["content_bytes"],
                                             native_input_tokens=b["input_tokens"], native_gpu_ms=b["ms"],
                                             flan_cpu_ms=c["ms"]))
                costs[name] = {k: mean(v[k] for v in measurements) for k in measurements[0]} if measurements else {}
            arms = [baseline[k]["conditions"][condition]["arms"]["fact"] for k, _ in group]
            assert all((v["read"] == 0 and v["chunks"] == 0 and v["bytes"] == 0) if r["gate"]["action"] == "reuse"
                       else v["action"] == r["gate"]["action"] for v, (_, r) in zip(arms, group))
            table[condition] = dict(recordings=len(group), hits=len(hits), encodes=sum(a["read"] for a in arms),
                                    chunks=sum(a["chunks"] for a in arms), pcm_bytes=sum(a["bytes"] for a in arms),
                                    on_hits=costs)
        tables[model] = table
    sources = [D / "frozen.json", D / "flan.json", *(D / (m + ".json") for m in MODELS)]
    write_fixed(D / "cost.json", dict(inputs={p.name: digest(p) for p in sources}, models=tables,
                                      note="Gate context is all supplied previous turns. Decoder bytes count prior exchanges only. "
                                           "Native input tokens include the prompt and question. Times are separate component measurements."))


if __name__ == "__main__":
    run()
