from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import sys

from memory import HERE, CROSS, OUT, CACHE, query, read, digest, fixed
from cross_reader import study
import torch


def header_turn(lane, payload, history, question, thresholds, miss_arm):
    torch.cuda.synchronize()
    start=perf_counter_ns()
    result=query(payload,question,thresholds)
    if result is None:
        row=lane.turn(miss_arm,history,question)
    else:
        row=dict(action="archive",ref=0,fact=0,facts=[],reply=result,encoded=False,acoustic_query=None)
    row["ms"]=(perf_counter_ns()-start)/1e6
    return row


@torch.inference_mode()
def main(model):
    config=read(HERE/"frozen.json")
    assert all(digest(Path(k))==v for k,v in config["files"].items())
    main_seal=read(OUT/"frozen.json")
    assert all(digest(Path(k))==v for k,v in main_seal["files"].items())
    paths=[Path(__file__),HERE/"archives.json",HERE/"sample.json",HERE/"frozen.json",HERE/"COMPOSITION.md",OUT/"frozen.json"]
    token=sha256("".join(digest(p) for p in paths).encode()).hexdigest()
    src=read(CACHE/"CAP.json");sample=read(HERE/"sample.json")
    assert digest(CACHE/"CAP.json")==sample["source_sha"]
    meta=read(HERE/"archives.json")
    assert meta["media_sha"]==digest(HERE/"media.json") and meta["freeze_sha"]==digest(HERE/"frozen.json")
    media={r["video"]:r for r in read(HERE/"media.json")["clips"] if r["status"]=="decoded"}
    payloads={}
    for x in meta["clips"]:
        p=Path(x["path"]);buf=p.read_bytes()
        assert len(buf)==3 and digest(p)==x["sha"] and media[x["video"]]["wav_sha256"]==x["wav_sha"]
        payloads[x["video"]]=buf
    folder=CACHE.parent/"byte_answers"/token/model
    folder.mkdir(exist_ok=True,parents=True)
    study.old.configure();reader=study.old.get_model(model);states=study.old.frozen(model,reader)
    router=study.Router(read(OUT.parent/"adaptive_route/weights.json"),model)
    policy=study.FactReader("cuda");settings=read(OUT/"settings.json")
    warm=Path(read(OUT/"media_all.json")["clips"][0]["path"]).read_bytes()
    feat,_=study.features(reader,model,warm)
    study.answer(reader,model,feat,[],"Can you hear anything?")
    policy.assess([("Was there a sound?","A bell rang.")],"Was that bell audible?")
    del feat
    results=[];excluded=[]
    for case in sample["cases"]:
        k,v=case["key"],case["video"];donor=case["donor"];assert donor!=v
        if v not in payloads or donor not in payloads:
            excluded.append(k);continue
        path=folder/(k+".json")
        if path.exists():
            r=read(path);assert r["stamp"]==token and r["key"]==k
            results.append(r);continue
        wav=Path(media[v]["path"]);blob=wav.read_bytes()
        assert sha256(blob).hexdigest()==media[v]["wav_sha256"]
        turns=src[case["release"]]; n=case["turn"];q=turns[n]["question"]
        hist=[(r["question"],r["answer"]) for r in turns[:n]]
        feat,_=study.features(reader,model,blob)
        heads=study.headers(reader,states,feat,v,hist[0][0]);del feat
        arms=[(a,s) for a in (*study.ARMS,"aligned","permuted","hybrid") for s in (study.SEEDS if a=="frozen" else (17,))]
        rows=[]
        for a,s in sorted(arms,key=lambda z:sha256(f"{k}-{z}".encode()).digest()):
            lane=study.Session(reader,model,blob,router,policy,settings,heads[s],s)
            if a in ("aligned","permuted","hybrid"):
                row=header_turn(lane,payloads[donor if a=="permuted" else v],hist,q,config["thresholds"],
                                "fact" if a=="hybrid" else "listen")
            else:
                row=lane.turn(a,hist,q)
            assert row["encoded"] == (row["action"]=="read")
            rows.append(dict(arm=a,seed=s,**row));del lane
        direct=next(r for r in rows if r["arm"]=="listen")
        for r in rows:
            if r["arm"] in ("aligned","permuted") and r["action"]=="read":
                assert r["acoustic_query"]==direct["acoustic_query"]==q
        r=dict(stamp=token,key=k,video=v,donor=donor,rows=rows)
        study.store(path,r);results.append(r)
    fixed(HERE/(model+".json"),dict(stamp=token,excluded=excluded,cases=results))
    print(model,len(results),"held-out queries",flush=True)


if __name__=="__main__":main(sys.argv[1])
