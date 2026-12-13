"""Evaluate the predeclared new dog/engine mixtures with the original scoring code."""

from urban_score import ROOT, main
from replication.inputs import R, fingerprints, verify
import json

if __name__ == "__main__":
    if not (R / "inputs.json").exists():
        with (R / "inputs.json").open("x") as out:
            json.dump(fingerprints(), out, indent=2)
    verify()
    main(ROOT / "query_transfer" / "replication")
