"""Score frozen text policies before joining any reader's acoustic answers."""
import hashlib
from pathlib import Path
import sys
import time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from development import FactReader,read,fixed,CACHE,OUT,sha,score,decision,torch
from explicit_witness import check
from actions import fact_action
from audit import MASK


def edits(history,record):
    data={"intact":history}
    for name,ids in record["edits"].items():
        data[name]=[(q,MASK if i in ids else a) for i,(q,a) in enumerate(history,1)]
    return data


def outcome(action,ms):
    return dict(ms=ms,**action)


def hit(choice,ms):
    facts=choice["facts"]
    return outcome(dict(action="reuse",facts=facts,ref=facts[0],reply=choice["answer"].title()),ms)


def elapsed(start):
    return (time.perf_counter_ns()-start)/1e6


@torch.inference_mode()
def run():
    learned=read(D/"frozen.json");grammar=read(D/"witness_frozen.json")
    for name in (learned["inputs"],grammar["files"]):
        assert all(sha(Path(p))==v for p,v in name.items())
    gold=read(D/"prefix_audit.json")["records"];labels={r["key"]:r for r in gold}
    src=read(CACHE/"CAP.json");cases=read(D/"sample.json")["cases"]
    stamp=hashlib.sha256(" ".join(sha(p) for p in (D/"frozen.json",D/"witness_frozen.json",D/"prefix_audit.json",
                       D/"audit.py",OUT/"settings.json",Path(__file__))).encode()).hexdigest()
    folder=CACHE.parent/"answer_support"/stamp/"confirmation";folder.mkdir(parents=True,exist_ok=True)
    cfg=read(OUT/"settings.json");torch.set_num_threads(2);reader=FactReader("cpu")
    reader.assess([("Was there speech","There was music.")],"Can you hear a sound?")
    rows=[]
    for case in cases:
        k=case["key"];p=folder/(k+".json")
        if p.exists():rows.append(read(p));continue
        t=src[case["release"]];n=case["turn"];q=t[n]["question"];hist=[(a["question"],a["answer"]) for a in t[:n]]
        settings={}
        for name,h in edits(hist,labels[k]).items():
            begin=time.perf_counter_ns();w=check(h,q);w_ms=elapsed(begin)
            start=time.perf_counter_ns();obs=reader.assess(h,q);base=fact_action(obs,cfg,q);assess_ms=elapsed(start)
            if base["action"]=="reuse":
                base["reply"]=reader.answer([h[i-1] for i in base["facts"]],q)
            elif base["action"]=="clarify":base["reply"]="Which sound or person are you referring to?"
            else:base["query"]=q
            f=outcome(base,elapsed(start))
            proof=score(reader,h,q);methods={"fact":f}
            direct=dict(action="read",facts=[],ref=0,query=q)
            methods["witness"]=hit(w,w_ms) if w else outcome(direct,w_ms)
            methods["hybrid"]=methods["witness"] if w else dict(f,ms=w_ms+f["ms"])
            for variant,definition in learned["variants"].items():
                choice=decision(proof,variant,definition["threshold"])
                if not proof["eligible"]:methods[variant]=dict(f,ms=f["ms"]+proof["ms"])
                elif choice:methods[variant]=hit(choice,proof["ms"])
                else:methods[variant]=outcome(base if base["action"]=="clarify" else direct,assess_ms+proof["ms"])
            settings[name]=dict(methods=methods,witness=w,proof=proof)
        obj=dict(key=k,stamp=stamp,conditions=settings);fixed(p,obj);rows.append(obj)
    fixed(D/"policy_test.json",dict(stamp=stamp,rows=rows))
    print(len(rows),"recordings",sum(len(x["conditions"]) for x in rows),"histories",flush=True)

if __name__=="__main__":run()
