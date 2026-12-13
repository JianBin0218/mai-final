"""Construct a second, answer-blind rating sheet without the first judge's outputs."""
import argparse
import json
from intake import OUT, CACHE
from sample import rank


def selected(split):
    rows = json.loads((OUT / "sample.json").read_text())["samples"]
    take = {"dev": 8, "test": 20}[split]
    selections = []
    for group in ("probability", "qualified_sound", "other_sound", "implicit_next"):
        pool = [r for r in rows if r["split"] == split and r["stratum"] == group]
        selections.extend(sorted(pool, key=lambda r: rank("audit/" + r["key"]))[:take])
    return sorted(selections, key=lambda r: rank("blind-order/" + r["key"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    a = p.parse_args()
    dialogs = json.loads((CACHE / "CAP.json").read_text())
    for r in selected(a.split)[a.first:a.last]:
        turns = dialogs[r["release_id"]]
        print("\n" + r["key"])
        for i, t in enumerate(turns[:r["turn"]], 1):
            print(f"{i}. {t['question']} / {t['answer']}")
        print("Q>", turns[r["turn"]]["question"])


if __name__ == "__main__":
    main()

