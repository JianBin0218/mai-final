"""Check the earlier development target using repeated fits and actual on-disk records."""
import sys
import numpy as np
from cohorts import BUILD, read, sha, get_scores, score_path
from selection import MODELS, SEEDS, identify, choice, validate
from sources import freeze
from rates import analyze
from anchors import historical


def development(m):
    path = BUILD/m/"dev.npy"
    assert sha(path)==read(BUILD/m/"packets.json")["dev"]["sha256"]
    values = historical(m,"dev",np.load(path,allow_pickle=False))
    files = []
    scores = []
    flips = []
    for seed in SEEDS:
        key,ep,tag = identify(m,seed,"fixed")
        _,row = validate(m,seed,"fixed")
        data,proof = get_scores(score_path(m,"dev","fixed",seed))
        assert proof["files"]["checkpoint"]==row["checkpoint"]
        assert proof["job"]["seed"]==seed and proof["job"]["epoch"]==ep
        old = BUILD/m/key/tag/f"ep{ep:02}.npz"
        assert sha(old)==row["pred"]
        with np.load(old,allow_pickle=False) as archive:
            earlier = archive["logits"]
        actual = data["fixed"]
        flips.append(int(((earlier[...,1]>earlier[...,0])!=(actual[...,1]>actual[...,0])).sum()))
        files.append(proof["files"]["outputs"]["fixed"]["sha"])
        scores.append(actual.reshape(32,4,4,2,2))
    values["fixed"] = np.stack(scores,axis=1)
    out = analyze(values)["all"]
    t = out["source"]
    passed = t["delta_M"][0]>=-5.
    print(m,"P",t["P"],"change from M",t["delta_M"],"per fit",out["by_seed"]["P"],
          "serialization flips",flips,"within target",passed)
    return dict(recipe=choice(m)["training"],epoch=choice(m)["epoch"],within_margin=passed,
                selection=sha(BUILD/m/"choice.json"),files=files,flips=flips,estimates=out)


if __name__=="__main__":
    models = sys.argv[1:] or MODELS
    rows = {m:development(m) for m in models}
    if set(models)==set(MODELS):
        advance = any(r["within_margin"] for r in rows.values())
        freeze(BUILD/"screen.json",dict(models=rows,advance=advance))
        print("Proceed to all preselected quartets",advance)
