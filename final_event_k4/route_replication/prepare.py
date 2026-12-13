import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("final_event_k4")
OUT = ROOT / "route_replication"
sys.path.insert(0, str((ROOT / "opus_confirm").resolve()))
sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from prepare_study import download, select
from questions import NOUN
from encode import encode


def main():
    prior = json.loads((ROOT / "opus_confirm/manifest.json").read_text())
    clips = select(
        output=OUT,
        extra_prior=prior,
        vocabulary=NOUN.keys(),
        seed=20261221,
        allow_exhaustion=True,
    )
    print("frozen", len(clips), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, clips))
        entries = dict(pool.map(encode, clips))
    (OUT / "streams.json").write_text(json.dumps(entries, indent=2) + "\n")
    print("sources and streams verified", len(clips), flush=True)


if __name__ == "__main__":
    main()
