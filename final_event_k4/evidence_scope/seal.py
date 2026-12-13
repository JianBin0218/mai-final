"""Seal decisions before any natural test comparison and audit original recordings and native probes."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from intake import CACHE, OUT


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    sample=json.loads((OUT/"sample.json").read_text())["samples"]
    settings=json.loads((OUT/"settings.json").read_text())
    assert settings["development_only"] and all(k in settings for k in (
        "mask_weight","rank_weight","joint_penalty","reuse_threshold","clarify_threshold","rank_gap","topic_threshold"))
    media={x["video"]:x for x in json.loads((OUT/"media_all.json").read_text())["clips"]}
    assert set(media)=={r["video"] for r in sample} and len(media)==len(sample)
    by_digest=defaultdict(list);bad=[]
    for r in sample:
        x=media[r["video"]]
        if x["status"]!="decoded":
            if r["split"]=="test":bad.append(r["key"])
            continue
        path=Path(x["path"])
        assert x["samples"]>0 and digest(path)==x["wav_sha256"]
        by_digest[x["wav_sha256"]].append(r)
    # Quarantine exact held-out duplicates without consulting any model or label.
    for same in by_digest.values():
        if len(same)>1:
            seen=any(r["split"]=="dev" for r in same)
            for r in sorted(same,key=lambda x:x["video"]):
                if r["split"]=="test":
                    if seen:bad.append(r["key"])
                    seen=True
    sets=[]
    arm_sets=[]
    for model in ("qwen","dasheng","voxtral"):
        probe=json.loads((OUT/f"native_dev_{model}.json").read_text())["rows"]
        assert all(r["ms"]>0 and r["chunks"]>=1 for r in probe)
        sets.append({r["key"] for r in probe})
        arms=json.loads((OUT/f"arm_dev_{model}.json").read_text())["rows"]
        assert all(r["ms"]>0 and r["reply"].strip() and r["action"] in {"reuse","read","clarify"} for r in arms)
        arm_sets.append({(r["key"], r["arm"]) for r in arms})
        assert len(arms)==len(arm_sets[-1])==12
        assert all({r["arm"] for r in arms if r["key"]==k}=={"listen","topic","fact","frozen"} for k,_ in arm_sets[-1])
    assert arm_sets[0]==arm_sets[1]==arm_sets[2]
    assert sets[0]==sets[1]==sets[2] and len(sets[0])==7
    root=OUT.parent
    files=[OUT/name for name in ("PROTOCOL.md","settings.json","sample.json","media_all.json","intake.json",
            "sample.py","actions.py","policy.py","fact_reader.py","score.py","seal.py","acoustic.py","review.py",
            "text_weights.json","SCORING.md","calibrate.py","calibration_review.csv","second_dev.csv",
            "calibration_oof.json","pilot_arms.py","fact_dev.json")]
    files += [root/"resolved_reader/run_reader.py",root/"context_transfer/frozen.json",root/"adaptive_route/weights.json",
              root/"topic_tracker/tracker.py",root/"adaptive_route/routing.py",root/"opus_confirm/experiment.py"]
    locked=dict(files={str(p):digest(p) for p in files}, acoustic_ineligible=sorted(set(bad)),
                test_recordings=sum(r["split"]=="test" for r in sample))
    target=OUT/"frozen.json"
    if target.exists():assert json.loads(target.read_text())==locked
    else:target.write_text(json.dumps(locked,indent=2)+"\n")
    print("Sealed",locked["test_recordings"],"held-out human conversations;",len(bad),"acoustic exclusions.")


if __name__=="__main__":
    main()

