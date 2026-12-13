from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

from select_pairs import HERE, OUT, CACHE, fixed, read, digest, order
import torch

spec=importlib.util.spec_from_file_location("natural_evidence_reader", HERE.parent/"score.py")
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def protocol():
    return order("".join(digest(p) for p in (Path(__file__), HERE/"media.json", HERE/"panel.json",OUT/"frozen.json")))


@torch.inference_mode()
def run(model):
    tok=protocol()
    panel=read(HERE/"panel.json")
    assert all(digest(HERE/k)==v for k,v in panel["files"].items())
    assert all(digest(Path(k))==v for k,v in read(OUT/"frozen.json")["files"].items())
    media=read(HERE/"media.json")
    assert media["panel_sha"]==digest(HERE/"panel.json")
    clips={r["video"]:r for r in media["clips"]}
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(HERE/"candidates.json")["source_sha"]
    store=CACHE.parent/"natural_crossover"/tok/model
    store.mkdir(parents=True,exist_ok=True)
    study.old.configure()
    reader=study.old.get_model(model)
    states=study.old.frozen(model,reader)
    router=study.Router(read(OUT.parent/"adaptive_route/weights.json"),model)
    policy=study.FactReader("cuda")
    settings=read(OUT/"settings.json")
    warm=Path(read(OUT/"media_all.json")["clips"][0]["path"]).read_bytes()
    feat,_=study.features(reader,model,warm)
    study.answer(reader,model,feat,[],"Can you hear anything?")
    policy.assess([("Was there a sound?","A bell rang.")],"Was the bell audible?")
    del feat
    results=[]
    for pair in panel["pairs"]:
        p=store/(pair["id"]+".json")
        if p.exists():
            case=read(p)
            assert case["stamp"]==tok and case["id"]==pair["id"]
            results.append(case)
            continue
        if any(clips[c["video"]]["status"]!="decoded" for c in pair["cases"]):
            continue
        histories={}
        for side,c in enumerate(pair["cases"]):
            dialogue=source[c["release"]]
            assert dialogue[c["turn"]]["question"]==pair["question"] and c["reply"]==dialogue[c["turn"]]["answer"]
            histories[side]=[(r["question"],r["answer"]) for r in dialogue[:c["turn"]]]
        rows=[]
        for side in sorted((0,1),key=lambda z:order(pair["id"]+str(z))):
            c=pair["cases"][side]; clip=clips[c["video"]]
            blob=Path(clip["path"]).read_bytes()
            assert sha256(blob).hexdigest()==clip["wav_sha256"]
            feat,_=study.features(reader,model,blob)
            heads={z:study.headers(reader,states,feat,c["video"],history[0][0]) for z,history in histories.items()}
            del feat
            tasks=[(h,a,s) for h in (0,1) for a in study.ARMS for s in (study.SEEDS if a=="frozen" else (17,))]
            tasks.append((-1,"listen",17))
            for h,a,s in sorted(tasks,key=lambda x:order(f"{pair['id']}/{side}/{x}")):
                lane=study.Session(reader,model,blob,router,policy,settings,heads[h][s] if h>=0 else 0.,s)
                result=lane.turn(a,histories[h] if h>=0 else [],pair["question"])
                assert result["encoded"] == (result["action"]=="read")
                rows.append(dict(audio=side,history=h,arm=a,seed=s,**result))
                del lane
        assert len(rows)==26
        case=dict(stamp=tok,id=pair["id"],kind=pair["kind"],rows=rows)
        study.store(p,case)
        results.append(case)
    fixed(HERE/(model+".json"),dict(stamp=tok,model=model,records=results))
    print(model,len(results),"complete recording pairs",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
