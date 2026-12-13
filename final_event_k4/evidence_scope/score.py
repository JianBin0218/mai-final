"""Frozen natural-dialogue evaluation with independent timed reads and actual model prefixes."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from intake import CACHE, OUT
from actions import decide
from acoustic import answer, features, old
from fact_reader import FactReader
from run_reader import Router
from review import selected

ARMS = ("listen","frozen","topic","fact")
SEEDS = (17,23,41)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, value):
    part=path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")
    part.replace(path)


@torch.inference_mode()
def headers(reader, states, feat, clip_id, opening):
    result={}
    # Use the exact archived writer forward while supplying full, ordered chunk features.
    if hasattr(reader,"prefix"):
        reader.prefix.cache_clear()
    with patch.object(reader,"audio",lambda _: feat):
        for seed,(weights,axis,_) in states.items():
            reader.w.load_state_dict(weights)
            z=reader.write(clip_id,[opening])[0]
            m=(z.flatten().dot(axis["axis"])-axis["threshold"]).to(torch.bfloat16)
            assert z.shape[0]==4 and torch.isfinite(m)
            result[seed]=float(m)
    if hasattr(reader,"prefix"):
        reader.prefix.cache_clear()
    return result


class Session:
    def __init__(self, reader, model, blob, router, policy, settings, header, seed):
        self.reader,self.model,self.blob=reader,model,blob
        self.router,self.policy,self.settings=router,policy,settings
        self.header,self.seed=header,seed
        self.feat=None
        if hasattr(reader.template,"cache_clear"):
            reader.template.cache_clear()

    def turn(self, arm, hist, q):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        d=decide(arm,hist,q,self.router,self.header,self.seed,self.policy,self.settings)
        encoded=False
        if d["action"]=="read":
            if self.feat is None:
                self.feat,_=features(self.reader,self.model,self.blob)
                encoded=True
            text=answer(self.reader,self.model,self.feat,hist,d["query"])
        else:
            text=d["reply"]
        torch.cuda.synchronize()
        return dict(action=d["action"],ref=d["ref"],fact=d["fact"],facts=d.get("facts",[d["fact"]] if d["fact"] else []),acoustic_query=d.get("query"),
                    reply=text,encoded=encoded,ms=(time.perf_counter_ns()-start)/1e6)


@torch.inference_mode()
def main(model):
    stamp_path=OUT/"frozen.json"
    seal=json.loads(stamp_path.read_text())
    assert all(sha(Path(p))==h for p,h in seal["files"].items())
    stamp=sha(stamp_path)
    settings=json.loads((OUT/"settings.json").read_text())
    cases=json.loads((OUT/"sample.json").read_text())["samples"]
    cases=[r for r in cases if r["split"]=="test" and r["key"] not in set(seal["acoustic_ineligible"])]
    media={r["video"]:r for r in json.loads((OUT/"media_all.json").read_text())["clips"]}
    dialogs=json.loads((CACHE/"CAP.json").read_text())
    identity=json.loads((OUT/"intake.json").read_text())["sha256"]["CAP.json"]
    assert sha(CACHE/"CAP.json")==identity
    rollout_keys={r["key"] for r in selected("test")}
    cache=CACHE.parent/"scores"/stamp/model
    cache.mkdir(parents=True,exist_ok=True)
    old.configure()
    reader=old.get_model(model)
    states=old.frozen(model,reader)
    router=Router(json.loads((OUT.parent/"adaptive_route/weights.json").read_text()),model)
    policy=FactReader("cuda")
    practice=json.loads((OUT/("native_dev_"+model+".json")).read_text())["rows"][0]["key"].split("-")[0]
    warm_blob=Path(media[practice]["path"]).read_bytes()
    warm,_=features(reader,model,warm_blob)
    answer(reader,model,warm,[],"Can you hear any music?")
    policy.assess([("Any music","I heard piano")],"Was music audible?")
    policy.answer([("Can you hear a piano","Yes, a piano was audible")],"Was music audible?")
    for ix,r in enumerate(cases):
        file=cache/(r["key"]+".json")
        if file.exists():
            continue
        original=dialogs[r["release_id"]]
        qs=[v["question"] for v in original[:r["turn"]+1]]
        human=[(v["question"],v["answer"]) for v in original[:r["turn"]]]
        info=media[r["video"]];blob=Path(info["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==info["wav_sha256"]
        # Archive construction is outside the later end-to-end read timer.
        feat,n=features(reader,model,blob)
        margins=headers(reader,states,feat,r["video"],qs[0])
        del feat
        def session(seed=17):
            return Session(reader,model,blob,router,policy,settings,margins[seed],seed)
        prefix_session=session()
        native=[]
        for query in qs[:-1]:
            z=prefix_session.turn("listen",native,query)
            native.append((query,z["reply"]))
        del prefix_session
        rows=[]
        arms=list(ARMS[ix%len(ARMS):]+ARMS[:ix%len(ARMS)])
        if (ix//len(ARMS))%2:arms.reverse()
        prefixes=[("human",human),("native",native)]
        if ix%2:prefixes.reverse()
        for kind,history in prefixes:
            for arm in arms:
                for seed in (SEEDS if arm=="frozen" else (17,)):
                    lane=session(seed)
                    z=lane.turn(arm,history,qs[-1])
                    rows.append(dict(history=kind,arm=arm,seed=seed,turn=r["turn"],**z))
        if r["key"] in rollout_keys:
            for arm in arms:
                lane=session()
                own=[]
                for j,query in enumerate(qs):
                    z=lane.turn(arm,own,query)
                    rows.append(dict(history="rollout",arm=arm,seed=17,turn=j,**z))
                    own.append((query,z["reply"]))
        store(file,dict(key=r["key"],device=os.environ["CUDA_VISIBLE_DEVICES"],stamp=stamp,
                        chunks=n,header=margins,native_prefix=native,rows=rows))
    out=OUT/model;out.mkdir(exist_ok=True)
    path=out/"sessions.jsonl"
    stage=path.with_suffix(".part")
    with stage.open("w") as f:
        for r in cases:
            text=(cache/(r["key"]+".json")).read_text()
            record=json.loads(text)
            assert record["key"]==r["key"] and record["stamp"]==stamp
            f.write(text)
    stage.replace(path)
    store(out/"audit.json",dict(stamp=stamp,cases=len(cases),prediction_sha256=sha(path),
          writer_axes={s:[v[2]["source"],v[2]["axis_sha256"]] for s,v in states.items()}))
    print(model,len(cases),"natural test conversations complete",flush=True)


if __name__=="__main__":
    main(sys.argv[1])

