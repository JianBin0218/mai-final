"""Compare human target replies with the already sealed, target-blind review."""
import argparse
from collections import Counter
import csv
import hashlib
import json

from grade_packets import literal_bit
from intake import CACHE, OUT


def load_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def run(command, first, last):
    review = json.loads((OUT / "complete_audit.json").read_text())
    acoustic = {r["key"]: r for r in review["rows"] if r["domain"] == "AUDIO"}
    manifest = {r["key"]: r for r in json.loads((OUT / "sample.json").read_text())["samples"]}
    source = json.loads((CACHE / "CAP.json").read_text())
    files = ["source_audio_test.csv", "random_source_extra.csv", "complete_source_extra.csv"]
    previous = load_csv(files[0]) + load_csv(files[1])
    todo = sorted(set(acoustic) - {r["key"] for r in previous})
    def target(k):
        r = manifest[k]
        return source[r["release_id"]][r["turn"]]
    if command == "show":
        for k in todo[first:last]:
            a = acoustic[k]
            t = target(k)
            print(k, a["form"], t["question"], "|", t["answer"])
            if a["action"] == "REUSE":
                history = source[manifest[k]["release_id"]]
                for e in a["evidence"]:
                    print("  Evidence:", history[e["row"]-1]["question"], "|", e["quote"])
        return
    supplemental = load_csv(files[2])
    assert [r["key"] for r in supplemental] == todo
    rows = previous + supplemental
    assert set(acoustic) == {r["key"] for r in rows} and len(rows) == len(acoustic)
    for r in rows:
        k = r["key"]
        a = acoustic[k]
        r["form"], r["route"], r["stratum"] = a["form"], a["action"], a["stratum"]
        r["literal"] = literal_bit(target(k)["answer"])
        assert r["meaning"] in ("unknown","open","mixed","yes","no") and r["note"]
        assert r["history_agreement"] in ("consistent","conflict","indeterminate","na")
        assert (r["history_agreement"] == "na") == (a["action"] != "REUSE")
        r["uncomplicated"] = (a["form"] == "BINARY" and r["meaning"] in ("yes","no")
                              and r["temporal_or_polarity_issue"] == "none")
        if r["uncomplicated"] and r["literal"] is not None:
            assert r["literal"] == int(r["meaning"] == "yes"), k
    binary = [r for r in rows if r["form"] == "BINARY"]
    simple = [r for r in binary if r["uncomplicated"]]
    counts = dict(acoustic=len(rows), binary=len(binary), uncomplicated=len(simple),
                  uncomplicated_no_literal=sum(r["literal"] is None for r in simple),
                  literal_outside_uncomplicated=sum(r["literal"] is not None and not r["uncomplicated"] for r in binary),
                  history_agreement=dict(Counter(r["history_agreement"] for r in rows if r["route"]=="REUSE")))
    obj = dict(reviewer="Codex, human target meaning and prior cited evidence, blinded to policy predictions",
               sha256={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in files+["complete_audit.json"]},
               counts=counts, rows=rows)
    (OUT/"complete_source_audit.json").write_text(json.dumps(obj,indent=2)+"\n")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=("show","seal"))
    p.add_argument("first",type=int,nargs="?",default=0)
    p.add_argument("last",type=int,nargs="?",default=200)
    a = p.parse_args()
    run(a.command,a.first,a.last)
