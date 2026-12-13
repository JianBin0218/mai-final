"""Vary the memory-writing instruction for earlier answers only."""
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location("prefix_detail_backend",BASE/"score.py")
backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
import acoustic
from intake import CACHE
from trace_cost import digest,read

BRIEF="Answer the last question briefly using the soundtrack and the conversation."
DETAIL="Answer the last question using the soundtrack and the conversation. Help the listener understand the scene by including one concrete audible detail when you can hear one."
ENDING=" For a yes/no question, start with Yes or No. If the available evidence cannot answer it, say so."
original_transcript=acoustic.transcript


def detail(history,q):
    original=original_transcript(history,q)
    assert original.endswith(BRIEF+ENDING)
    return original[:-len(BRIEF+ENDING)]+DETAIL+ENDING


@backend.torch.inference_mode()
def run(model):
    seal=read(HERE/"frozen.json")
    assert all(digest(Path(p))==v for p,v in seal["files"].items())
    stamp=digest(HERE/"frozen.json");main_stamp=digest(BASE/"frozen.json")
    out=HERE/(model+".json")
    if out.exists():
        data=read(out)
        assert data["stamp"]==stamp and data["model"]==model and [r["key"] for r in data["rows"]]==seal["keys"]
        return
    bank=CACHE.parent/"detail_scores"/stamp/model;bank.mkdir(parents=True,exist_ok=True)
    meta={r["key"]:r for r in read(BASE/"sample.json")["samples"] if r["split"]=="test"}
    clips={r["video"]:r for r in read(BASE/"media_all.json")["clips"]}
    src=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(BASE/"intake.json")["sha256"]["CAP.json"]
    backend.old.configure();x=backend.old.get_model(model)
    router=backend.Router(read(BASE.parent/"adaptive_route/weights.json"),model)
    policy=backend.FactReader("cuda");settings=read(BASE/"settings.json")
    tok=x.m.proc.tokenizer if model=="qwen" else x.proc.tokenizer
    practice=read(BASE/("native_dev_"+model+".json"))["rows"][0]["key"].split("-")[0]
    warm=Path(clips[practice]["path"]).read_bytes()
    feat,_=backend.features(x,model,warm)
    backend.answer(x,model,feat,[],"Can you hear any music?");del feat
    policy.assess([("Any music","I heard piano")],"Was music audible?")
    policy.answer([("Can you hear music?","Yes, piano.")],"Is there sound?")
    rows=[]
    for k in seal["keys"]:
        file=bank/(k+".json")
        if not file.exists():
            m=meta[k];n=m["turn"];clip=clips[m["video"]]
            blob=Path(clip["path"]).read_bytes();assert hashlib.sha256(blob).hexdigest()==clip["wav_sha256"]
            old=read(CACHE.parent/"scores"/main_stamp/model/(k+".json"))
            assert old["stamp"]==main_stamp and old["key"]==k
            headers=old["header"];qs=[r["question"] for r in src[m["release_id"]][:n+1]]
            prior=old["native_prefix"];assert qs[:-1]==[q for q,a in prior]
            def session(seed=17):
                return backend.Session(x,model,blob,router,policy,settings,headers[str(seed)],seed)
            conditions={}
            for condition in sorted(("brief","detail"),key=lambda s:hashlib.sha256((k+s).encode()).digest()):
                lane=session();history=[];writes=[]
                change=patch.object(acoustic,"transcript",detail) if condition=="detail" else nullcontext()
                with change:
                    for q in qs[:-1]:
                        v=lane.turn("listen",history,q);a=v["reply"];history.append([q,a])
                        writes.append(dict(ms=v["ms"],encoded=v["encoded"],bytes=len(a.encode("utf-8")),
                                           tokens=len(tok.encode(a,add_special_tokens=False))))
                del lane
                assert sum(w["encoded"] for w in writes)==1 and acoustic.transcript is original_transcript
                finals=[]
                tasks=[(arm,s) for arm in backend.ARMS for s in (backend.SEEDS if arm=="frozen" else (17,))]
                for arm,seed in sorted(tasks,key=lambda v:hashlib.sha256((k+str(v)).encode()).digest()):
                    lane=session(seed);v=lane.turn(arm,history,qs[-1]);del lane
                    assert v["encoded"]==(v["action"]=="read")
                    finals.append(dict(arm=arm,seed=seed,**v))
                conditions[condition]=dict(history=history,writes=writes,finals=finals)
            original={(r["arm"],r["seed"]):r for r in old["rows"] if r["history"]=="native" and r["turn"]==n}
            brief=conditions["brief"]
            comparison=dict(same_prefix=brief["history"]==prior,same_replies=sum(a==b for a,b in zip(brief["history"],prior)),
                  prior_count=n,same_final=sum(r["reply"]==original[r["arm"],r["seed"]]["reply"] for r in brief["finals"]))
            backend.store(file,dict(stamp=stamp,key=k,device=os.environ["CUDA_VISIBLE_DEVICES"],baseline=comparison,conditions=conditions))
        r=read(file);assert r["key"]==k and r["stamp"]==stamp;rows.append(r)
    backend.store(out,dict(stamp=stamp,model=model,rows=rows));print(model,len(rows),flush=True)


if __name__=="__main__":run(sys.argv[1])
