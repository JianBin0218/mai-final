"""Run acoustic and cache controls with identical histories on both members of each audited reversal."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch

D=Path("final_event_k4/evidence_scope/order_control")
sys.path.insert(0,str(D.parent.resolve()))
spec=importlib.util.spec_from_file_location("evidence_eval",D.parent/"score.py")
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def main(model):
    seal=json.loads((D.parent/"frozen.json").read_text())
    assert all(study.sha(Path(k))==v for k,v in seal["files"].items())
    lang=json.loads((D/"language.json").read_text())
    assert set(lang["files"]) and all(study.sha(Path(k))==v for k,v in lang["files"].items())
    stamp=sha256(b"".join(p.read_bytes() for p in [Path(__file__),D/"language.json",D/"clips.json",D.parent/"frozen.json"])).hexdigest()
    retained=[r for r in lang["cases"] if r["questions"]]
    assert retained
    model_out=D/model;model_out.mkdir(exist_ok=True)
    cache=study.CACHE.parent/"order/scores"/stamp/model;cache.mkdir(parents=True,exist_ok=True)
    pairs={r["parent"]:r for r in json.loads((D/"clips.json").read_text())["pairs"]}
    cfg=json.loads((D.parent/"settings.json").read_text())
    study.old.configure()
    x=study.old.get_model(model)
    states=study.old.frozen(model,x)
    router=study.Router(json.loads((D.parent.parent/"adaptive_route/weights.json").read_text()),model)
    policy=study.FactReader("cuda")
    practice=json.loads((D.parent/("native_dev_"+model+".json")).read_text())["rows"][0]["key"].split("-")[0]
    blob=(study.CACHE.parent/"audio"/(practice+".wav")).read_bytes()
    feat,_=study.features(x,model,blob)
    study.answer(x,model,feat,[],"Can you hear a phone?")
    policy.assess([("Did you hear anything?","I heard a phone.")],"Was a phone audible?")
    policy.answer([("Did you hear a phone?","Yes, I heard a phone.")],"Was a phone audible?")
    del feat
    for i,record in enumerate(retained):
        path=cache/(record["id"]+".json")
        if path.exists():
            continue
        history=record["history"]
        pair=pairs[record["parent"]]
        assert len(history)>=2
        rows=[]
        # One opening archive per clip and seed, no acoustic features shared between timed branches.
        for j,clip in enumerate(pair["clips"][::(-1 if i%2 else 1)]):
            blob=Path(clip["path"]).read_bytes()
            assert sha256(blob).hexdigest()==clip["wav_sha256"]
            feat,_=study.features(x,model,blob)
            heads=study.headers(x,states,feat,clip["id"],history[0][0])
            del feat
            for k,(kind,branch) in enumerate(record["questions"].items()):
                truth=(bool(clip["a_before_b"])==branch["a_before_b_if_yes"] if kind=="order"
                       else branch["yes"] if kind=="equivalent" else None)
                rot=(i+j+k)%len(study.ARMS)
                arms=study.ARMS[rot:]+study.ARMS[:rot]
                if (i+j)%2:arms=arms[::-1]
                for arm in arms:
                    for seed in (study.SEEDS if arm=="frozen" else (17,)):
                        sess=study.Session(x,model,blob,router,policy,cfg,heads[seed],seed)
                        response=sess.turn(arm,history,branch["text"])
                        rows.append(dict(clip=clip["id"],kind=kind,truth=truth,arm=arm,seed=seed,**response))
        study.store(path,dict(id=record["id"],parent=pair["parent"],room=pair["room"],stamp=stamp,
                              device=os.environ["CUDA_VISIBLE_DEVICES"],rows=rows))
    sessions=[json.loads((cache/(r["id"]+".json")).read_text()) for r in retained]
    for record,session in zip(retained,sessions,strict=True):
        assert all(sum(r["kind"]==kind for r in session["rows"])==2*(3+3) for kind in record["questions"])
        assert session["stamp"]==stamp
    study.store(model_out/"results.json",dict(stamp=stamp,model=model,records=sessions))
    print(model,len(sessions),"completed matched-recording pairs",flush=True)


if __name__=="__main__":
    with torch.inference_mode():
        main(sys.argv[1])
