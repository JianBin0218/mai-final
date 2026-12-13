"""Verify independent blind ratings against the sampled identities and earlier source replies."""
import csv
import hashlib
import json
from collections import Counter
from intake import CACHE, OUT
from review import selected

PROPOSITIONS = {
    "44T8B-7": "Some sound is audible.",
    "C69Y1-8": "There is no sound.",
    "03D66-7": "The observer reports hearing nothing.",
    "330ZE-3": "There are no background sounds.",
    "Y8M9P-7": "He is also laughing.",
    "DKV1Z-9": "The TV cannot be heard.",
    "XJFMW-4": "There is audible speech.",
    "LGPWK-4": "The TV is audible.",
}


def main():
    source = json.loads((CACHE / "CAP.json").read_text())
    path = OUT / "second_test.csv"
    with path.open() as f:
        labels = list(csv.DictReader(f))
    cases = selected("test")
    assert [r["key"] for r in cases] == [r["key"] for r in labels]
    assert set(PROPOSITIONS) == {r["key"] for r in labels if r["route"] == "REUSE"}
    result = []
    for r, case in zip(labels, cases, strict=True):
        history = source[case["release_id"]][:case["turn"]]
        ref = int(r["ref"])
        fact = int(r["fact"])
        assert 0 <= ref <= len(history) and 0 <= fact <= len(history)
        assert (ref > 0) == (r["route"] in ("REUSE", "DETAIL"))
        assert (fact > 0) == (r["route"] == "REUSE")
        assert r["domain"] in ("AUDIO","VISUAL","OTHER") and r["form"] in ("OPEN","BINARY")
        assert r["comment"] and None not in r
        evidence = [dict(row=fact,quote=history[fact-1]["answer"])] if fact else []
        result.append(dict(key=r["key"], domain=r["domain"], action=r["route"], ref=ref, fact=fact,
                           form=r["form"], evidence=evidence, proposition=PROPOSITIONS.get(r["key"]),
                           rationale=r["comment"], stratum=case["stratum"]))
    counts = {s:dict(Counter(r["domain"]+"/"+r["action"] for r in result if r["stratum"] == s))
              for s in sorted({r["stratum"] for r in result})}
    audit = dict(reviewer="Codex, blinded to source target and model outputs", n=len(result),
                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), counts=counts, rows=result)
    (OUT / "review_audit_test.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__ == "__main__":
    main()
