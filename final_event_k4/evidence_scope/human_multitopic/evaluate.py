import importlib.util,os,sys
from pathlib import Path
from time import perf_counter
from screen import HERE,OUT,CACHE,h,read,digest,write_fixed
from grade_packets import grade_key,literal_bit

MODELS=("qwen","dasheng","voxtral")
SEEDS=(17,23,41)


def freeze():
    main=read(OUT/"frozen.json")
    assert all(digest(Path(p))==v for p,v in main["files"].items())
    eligibility=read(HERE/"eligibility.json")
    assert eligibility["review"]==digest(HERE/"reviews.jsonl") and eligibility["screen"]==digest(HERE/"screen.json")
    files=[Path(__file__),HERE/"results.py",HERE/"PROTOCOL.md",HERE/"eligibility.json",HERE/"packets.json",
           OUT/"frozen.json",OUT/"grade.py",OUT/"grade_packets.py",OUT/"judge_weights.json",OUT/"structured_rater.py",
           OUT/"witness.py",OUT/"acoustic.py",OUT/"score.py",OUT/"settings.json",OUT/"actions.py",OUT/"fact_reader.py"]
    rows={}
    bank=read(HERE/"packets.json")["packets"]
    for k,r in eligibility["rows"].items():
        if not r["form"].isupper():continue
        pkt=bank[r["id"]]
        assert len(pkt)==r["turn"]+1 and len(pkt[-1])==1 and r["turn"]<10
        rows[k]=dict(video=r["video"],release=r["release"],turn=r["turn"],history=pkt[:-1],question=pkt[-1][0])
    write_fixed(HERE/"frozen.json",dict(files={str(p):digest(p) for p in files},cases=rows))
    return rows


def inputs():
    rows=freeze();media=read(HERE/"media.json")
    assert media["eligibility"]==digest(HERE/"eligibility.json") and {r["video"] for r in media["clips"]}=={r["video"] for r in rows.values()}
    clips={r["video"]:r for r in media["clips"] if r["status"]=="decoded"}
    return {k:(row,clips[row["video"]]) for k,row in rows.items() if row["video"] in clips}


def run_reader(model):
    import torch
    spec=importlib.util.spec_from_file_location("multitopic_acoustic_evaluation",OUT/"score.py")
    s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    with torch.inference_mode():
        cases=inputs();seal=digest(HERE/"frozen.json");store=CACHE.parent/"human_multitopic"/seal/model
        store.mkdir(parents=True,exist_ok=True);s.old.configure();reader=s.old.get_model(model)
        states=s.old.frozen(model,reader);router=s.Router(read(OUT.parent/"adaptive_route/weights.json"),model)
        policy=s.FactReader("cuda");settings=read(OUT/"settings.json")
        warm_case=read(OUT/("native_dev_"+model+".json"))["rows"][0]["key"].split("-")[0]
        assert warm_case not in {r["video"] for r,c in cases.values()}
        warm=(CACHE.parent/"audio"/(warm_case+".wav")).read_bytes()
        feat,_=s.features(reader,model,warm);s.answer(reader,model,feat,[],"Can you hear anything?");del feat
        policy.assess([("Was there a sound?","A bell rang.")],"Was the bell audible?")
        done={}
        for k in sorted(cases,key=h):
            r,c=cases[k];p=store/(k+".json")
            if not p.exists():
                wav=Path(c["path"]);assert digest(wav)==c["wav_sha256"];blob=wav.read_bytes()
                feat,n=s.features(reader,model,blob)
                heads=s.headers(reader,states,feat,r["video"],r["history"][0][0]);del feat
                lanes=[(a,seed) for a in s.ARMS for seed in (SEEDS if a=="frozen" else (17,))]
                out=[]
                for a,seed in sorted(lanes,key=lambda x:h(k+str(x))):
                    lane=s.Session(reader,model,blob,router,policy,settings,heads[seed],seed)
                    v=lane.turn(a,r["history"],r["question"]);assert v["encoded"]==(v["action"]=="read")
                    out.append(dict(arm=a,seed=seed,**v))
                    del lane
                write_fixed(p,dict(seal=seal,key=k,model=model,wav_sha=c["wav_sha256"],chunks=n,header=heads,
                                   gpu=os.environ["CUDA_VISIBLE_DEVICES"],answers=out))
            row=read(p);assert row["seal"]==seal and row["wav_sha"]==c["wav_sha256"] and (row["key"],row["model"])==(k,model)
            assert {(a["arm"],a["seed"]) for a in row["answers"]}=={("listen",17),("topic",17),("fact",17),*(("frozen",n) for n in SEEDS)}
            done[k]=row
        write_fixed(HERE/(model+".json"),dict(seal=seal,media=digest(HERE/"media.json"),cases=done))


def grade():
    import torch
    from structured_rater import Reviewer
    from witness import format_case
    cases=inputs();seal=digest(HERE/"frozen.json")
    bank={};links={};certs={}
    src=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    folder=CACHE.parent/"human_multitopic"/seal/"judge";folder.mkdir(parents=True,exist_ok=True)
    net=Reviewer()
    warm_history=[dict(question="Was music audible?",answer="Yes, there was music.")]
    net.assess([format_case(warm_history,"Was there music?")],[warm_history])
    raw={m:read(HERE/(m+".json")) for m in MODELS}
    assert all(x["seal"]==seal and x["cases"].keys()==cases.keys() for x in raw.values())
    def packet(kind,**kwargs):
        i,p=grade_key(kind,**kwargs);assert bank.setdefault(i,p)==p
        return i
    for k in sorted(cases,key=h):
        r,_=cases[k];hist=[dict(question=q,answer=a) for q,a in r["history"]];question=r["question"]
        f=folder/(k+".json")
        if not f.exists():
            torch.cuda.synchronize();start=perf_counter()
            v,=net.assess([format_case(hist,question)],[hist])
            torch.cuda.synchronize();ms=(perf_counter()-start)*1000
            write_fixed(f,dict(seal=seal,key=k,result=v,ms=ms))
        x=read(f);assert (x["seal"],x["key"])==(seal,k);certs[k]=x
        cert=x["result"]["labels"];hit=bool(cert and cert["route"]=="REUSE")
        if hit:
            assert cert["quote_check"]["label"]=="yes" and cert["evidence"] and cert["answer"].strip()
            for v in cert["evidence"]:assert 1<=v["row"]<=len(hist) and v["quote"]==hist[v["row"]-1]["answer"]
        data=src[r["release"]];n=r["turn"];assert question==data[n]["question"]
        ref=dict(history=r["history"],question=question,reference=data[n]["answer"])
        links[k]=dict(reference=packet("reference",**ref),models={})
        for m in MODELS:
            ratings={a["arm"]+"/"+str(a["seed"]):packet("answer",**ref,response=a["reply"]) for a in raw[m]["cases"][k]["answers"]}
            ratings["certificate/17"]=packet("answer",**ref,response=cert["answer"]) if hit else ratings["listen/17"]
            links[k]["models"][m]=ratings
    scores={}
    for task in ("reference","answer"):
        ids=sorted((k for k,p in bank.items() if p["task"]==task),key=h)
        for j in range(0,len(ids),6):
            block=ids[j:j+6]
            need=[k for k in block if not (folder/(k+".json")).exists()]
            if need:
                for i,v in zip(need,net.score([bank[k] for k in need]),strict=True):write_fixed(folder/(i+".json"),dict(id=i,**v))
            for i in block:
                v=read(folder/(i+".json"));assert v["id"]==i;scores[i]=v
    write_fixed(HERE/"graded.json",dict(seal=seal,archives={m:digest(HERE/(m+".json")) for m in MODELS},links=links,scores=scores,certificates=certs))


if __name__=="__main__":
    name=sys.argv[1]
    if name=="freeze":freeze()
    elif name=="phi4_text":grade()
    else:
        assert name in MODELS
        run_reader(name)
