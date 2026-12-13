"""Exercise the real citation, archive and end-to-end paths on held-in conversations."""
import importlib.util
import json
from pathlib import Path
import sys
import os
import torch
from intake import OUT, CACHE

spec=importlib.util.spec_from_file_location("natural_evidence_eval",OUT/"score.py")
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


@torch.inference_mode()
def main(m):
    cfg=json.loads((OUT/"settings.json").read_text())
    study.old.configure();x=study.old.get_model(m);states=study.old.frozen(m,x)
    router=study.Router(json.loads((OUT.parent/"adaptive_route/weights.json").read_text()),m)
    policy=study.FactReader("cuda")
    sels=json.loads((OUT/"sample.json").read_text())["samples"]
    dialogs=json.loads((CACHE/"CAP.json").read_text());rows=[]
    for r in sels:
        if r["key"] not in ("SHMU7-2","0W39H-7","FQAAB-6"):continue
        assert r["split"]=="dev"
        audio=CACHE.parent/"audio"/(r["video"]+".wav");blob=audio.read_bytes()
        turns=dialogs[r["release_id"]];q=turns[r["turn"]]["question"]
        hist=[(z["question"],z["answer"]) for z in turns[:r["turn"]]]
        feat,n=study.features(x,m,blob);heads=study.headers(x,states,feat,r["video"],hist[0][0])
        for arm in study.ARMS:
            lane=study.Session(x,m,blob,router,policy,cfg,heads[17],17)
            result=lane.turn(arm,hist,q)
            assert result["ms"]>0 and result["action"] in ("reuse","read","clarify") and result["reply"].strip()
            rows.append(dict(key=r["key"],arm=arm,header=heads,chunks=n,**result))
    assert len(rows)==12
    (OUT/("arm_dev_"+m+".json")).write_text(json.dumps(dict(rows=rows,device=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2)+"\n")
    print(m, len(rows), "end-to-end development cases",flush=True)


if __name__=="__main__":
    main(sys.argv[1])

