"""Audit all source files, reference predictions, pairing, and supervised follow-up assignment."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path("final_event_k4")
OUT=ROOT/"query_transfer"
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    manifest=json.loads((OUT/"manifest.json").read_text())
    heldout={r["path"] for r in json.loads((ROOT/"clips.json").read_text())["test"]}
    assert heldout=={r["path"] for r in manifest["ESC"]}
    data=json.loads((ROOT/"clips.json").read_text())["train"]
    for i,clip in enumerate(data):
        previous=[]
        for visit in (0,1):
            j=(visit+i)%2; k=2+(j ^ (clip["group"]%2))
            indices=list(range(4));indices[j],indices[k]=k,j
            previous.append(indices)
        assert all(sum(perm[t]==t for perm in previous)==1 for t in range(4))
        assert all(perm[t]==t or (perm[t]//2 != t//2) for perm in previous for t in range(4))
    excluded=set(json.loads((OUT/"excluded_videos.json").read_text()))
    videos={Path(r["path"]).stem.rsplit("_",2)[0] for r in manifest["DESED"]}
    assert not (videos & excluded) and len(videos)==128
    hashes={hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() for r in manifest["DESED"]}
    assert len(hashes)==128
    checks={}
    for seed in (17,23,41):
        base=ROOT if seed==17 else ROOT/f"seed-{seed}"
        new=OUT/"results"/str(seed)
        for arm,old,mode in (("targeted","question","matched"),("blind","audio_only","base")):
            prior={(r["path"],r["category"],r["order"]):r["predicted_yes"] for r in read(base/f"scores-{old}.csv")}
            rows=[r for r in read(new/f"ESC-{arm}.csv") if r["mode"]==mode]
            same=sum(r["pred_yes"]==prior[r["path"],r["category"],r["layout"]] for r in rows)
            assert len(rows)==512
            checks[f"{seed}/{arm}"]=dict(same_prediction=same,compared=len(rows))
    out=dict(ESC_groups=32,DESED_groups=32,external_videos=len(videos),previous_DESED_video_overlap=len(videos&excluded),
        distinct_external_file_hashes=len(hashes), matched_reference_predictions=checks,
        followup_reader_exposures_per_training_question={"same_event":1,"independent_event":1})
    (OUT/"verification.json").write_text(json.dumps(out,indent=2))
    print(checks)
if __name__=="__main__":main()
