"""Measure explicit-polarity coverage against a separate meaning review of human target answers."""
from collections import Counter
import csv
import hashlib
import json
from intake import CACHE, OUT
from grade_packets import literal_bit


def main():
    doc = json.loads((OUT/"review_audit_test.json").read_text())
    manual = {r["key"]:r for r in doc["rows"] if r["domain"]=="AUDIO"}
    sample = {r["key"]:r for r in json.loads((OUT/"sample.json").read_text())["samples"]}
    original = json.loads((CACHE/"CAP.json").read_text())
    source = OUT/"source_audio_test.csv"
    reviewed = list(csv.DictReader(source.open()))
    assert {r["key"] for r in reviewed}==set(manual) and len(reviewed)==len(manual)
    rows = []
    for r in reviewed:
        key = r["key"]
        pre = manual[key]
        s = sample[key]
        t = original[s["release_id"]][s["turn"]]
        initial = literal_bit(t["answer"])
        binary = pre["form"]=="BINARY"
        uncomplicated = binary and r["meaning"] in ("yes","no") and r["temporal_or_polarity_issue"]=="none"
        assert (r["history_agreement"]!="na")==(pre["action"]=="REUSE")
        assert r["meaning"] in {"unknown","mixed","open","yes","no"}
        if uncomplicated and initial is not None:
            assert initial == int(r["meaning"]=="yes"),key
        rows.append(dict(**r,form=pre["form"],route=pre["action"],stratum=pre["stratum"],
                         initial_bit=initial,uncomplicated=uncomplicated))
    natural_binary=[r for r in rows if r["form"]=="BINARY"]
    simple=[r for r in natural_binary if r["uncomplicated"]]
    literal=[r for r in natural_binary if r["initial_bit"] is not None]
    counts=dict(audited=len(rows),binary=len(natural_binary),initial_bit=len(literal),
                uncomplicated=len(simple),uncomplicated_with_initial=sum(r["initial_bit"] is not None for r in simple),
                history_consistency=dict(Counter(r["history_agreement"] for r in rows if r["route"]=="REUSE")),
                initial_with_scope_issue=[r["key"] for r in literal if not r["uncomplicated"]])
    out=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),counts=counts,rows=rows)
    (OUT/"source_audit_test.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
