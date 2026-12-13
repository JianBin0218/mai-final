"""Build anonymized answer and context judgments without sharing policy names or acoustic traces."""
import hashlib
import json
import re
from pathlib import Path
from intake import CACHE, OUT

ARMS = ("listen", "frozen", "topic", "fact")


def digest_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def literal_bit(s):
    s = re.sub(r"^\W*(?:(?:assistant|answer)\s*:\s*)?", "", s, flags=re.I)
    initial = re.match(r"(yes|no)\b", s.lstrip(), re.I)
    return int(initial[1].lower()=="yes") if initial else None


def grade_key(kind, **fields):
    obj = dict(task=kind, **fields)
    key = digest_text(json.dumps(obj, ensure_ascii=False, sort_keys=True))
    return key, obj


def build(model):
    sessions = OUT / model / "sessions.jsonl"
    audit = json.loads((OUT / model / "audit.json").read_text())
    assert hashlib.sha256(sessions.read_bytes()).hexdigest() == audit["prediction_sha256"]
    prefs = json.loads((OUT / "sample.json").read_text())["samples"]
    samples = {r["key"]:r for r in prefs if r["split"]=="test"}
    source = json.loads((CACHE/"CAP.json").read_text())
    bank = {}
    joins = []
    def record(kind, **kw):
        k, item = grade_key(kind, **kw)
        bank[k] = item
        return k

    for line in sessions.open():
        case = json.loads(line)
        assert case["stamp"] == audit["stamp"]
        key = case["key"]
        item = samples[key]
        n = item["turn"]
        turns = source[item["release_id"]]
        human = [[r["question"],r["answer"]] for r in turns[:n]]
        question = turns[n]["question"]
        reference = turns[n]["answer"]
        source_key = record("reference", history=human, question=question, reference=reference)
        rollouts = {a:[] for a in ARMS}
        for r in case["rows"]:
            if r["history"] == "rollout" and r["turn"] < n:
                j = r["turn"]
                prev = rollouts[r["arm"]]
                assert len(prev) == j
                prev.append([turns[j]["question"],r["reply"]])
        for i, r in enumerate(case["rows"]):
            if r["turn"] != n:
                continue
            kind = r["history"]
            ans = r["reply"]
            match = record("answer", history=human, question=question, reference=reference, response=ans)
            prefix = (human if kind=="human" else case["native_prefix"] if kind=="native" else rollouts[r["arm"]])
            assert len(prefix)==len(human)==n
            compatible = None if prefix==human else record("context", original=human, actual=prefix, question=question)
            joins.append(dict(key=key,row=i,reference=source_key,answer=match,context=compatible,
                              model_bit=literal_bit(ans),human_bit=literal_bit(reference)))
    dest = OUT / model
    ordered = sorted(bank.items(), key=lambda item:digest_text("blind-order/"+item[0]))
    (dest/"grade_input.jsonl").write_text("".join(json.dumps(dict(id=k,**v),ensure_ascii=False)+"\n" for k,v in ordered))
    (dest/"grade_index.json").write_text(json.dumps(dict(stamp=audit["stamp"],rows=joins),separators=(",",":"))+"\n")
    print(model, len(joins), "target predictions;",len(bank),"unique blinded requests.",flush=True)


if __name__=="__main__":
    import sys
    build(sys.argv[1])
