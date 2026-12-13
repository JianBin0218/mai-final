"""Evaluate the frozen audibility witness on measured primary sessions and actual model histories."""
from collections import Counter,defaultdict
from pathlib import Path
import statistics
import sys
import time

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from explicit_witness import check
from grade_packets import literal_bit
from trace_cost import read,digest
from intake import CACHE,OUT
from audit import fixed
from component_contrasts import ci


def main(model):
    rule=read(D/"witness_frozen.json")
    assert all(digest(Path(p))==v for p,v in rule["files"].items())
    p=OUT/model/"sessions.jsonl"
    checksum=digest(p)
    assert checksum==read(OUT/model/"audit.json")["prediction_sha256"]
    samples={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    labs={r["key"]:r for r in read(OUT/"complete_audit.json")["rows"]}
    refs={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    import json
    sessions=[json.loads(s) for s in p.read_text().splitlines()]
    assert len(sessions)==432 and set(samples)=={s["key"] for s in sessions}
    result={};trace=[]
    for x in sessions:
        k=x["key"];s=samples[k];i=s["turn"];turns=source[s["release_id"]]
        human=[[r["question"],r["answer"]] for r in turns[:i]];q=turns[i]["question"]
        for prefix,history in (("human",human),("native",x["native_prefix"])):
            rows={r["arm"]:r for r in x["rows"] if r["history"]==prefix and r["seed"]==17}
            assert rows["listen"]["acoustic_query"]==q
            tic=time.perf_counter_ns();w=check(history,q);cost=(time.perf_counter_ns()-tic)/1e6
            if w:trace.append(dict(key=k,prefix=prefix,**w))
            for base in ("listen","fact"):
                obs=rows[base]
                read_old=obs["action"]=="read";read_new=not w and read_old
                reply=w["answer"].title() if w else obs["reply"]
                metrics=dict(saved_read=int(read_old)-int(read_new),read=read_new,base_read=read_old,hit=bool(w),
                             estimated_ms=(0 if w else obs["ms"])+cost)
                if k in refs and refs[k]["uncomplicated"]:
                    y=int(refs[k]["meaning"]=="yes")
                    before=literal_bit(obs["reply"])==y;after=literal_bit(reply)==y
                    metrics.update(correct=after,baseline_correct=before,delta=int(after)-int(before))
                    if w:metrics["hit_correct"]=after;metrics["hit_base_correct"]=before
                if prefix=="human" and w and k in refs:
                    metrics["supported"]=labs[k]["action"]=="REUSE" and {e["row"] for e in labs[k]["evidence"]}<=set(w["facts"])
                for scope in (["all"]+(["acoustic"] if k in refs else [])+(["random"] if s["stratum"]=="probability" else [])):
                    cell=result.setdefault("/".join((prefix,scope,base)),defaultdict(lambda:defaultdict(list)))
                    for key,value in metrics.items():cell[key][s["stratum"]].append(value)
    report={}
    for scope,cell in result.items():
        tab={}
        for name,groups in cell.items():
            flat=[i for group in groups.values() for i in group]
            lo,hi=ci(groups)
            tab[name]=dict(n=len(flat),total=sum(flat),mean=statistics.mean(flat),lo=float(lo),hi=float(hi))
        report[scope]=tab
    obj=dict(sessions=checksum,witness=digest(D/"witness_frozen.json"),script=digest(Path(__file__)),
             note="Secondary transfer after exposure to initial Voxtral aggregate. Component timing estimate.",hits=trace,summary=report)
    dst=D/("primary_"+model+".json")
    if dst.exists():
        old=read(dst);assert obj["hits"]==old["hits"] and obj["script"]==old["script"] and obj["sessions"]==old["sessions"]
        assert all({k:v for k,v in obs.items() if k!="estimated_ms"}=={k:v for k,v in old["summary"][g].items() if k!="estimated_ms"}
                   for g,obs in report.items())
    else:fixed(dst,obj)
    for sc in ("human/acoustic/listen","native/acoustic/listen"):
        print(model,sc,{n:(r["total"],r["n"]) for n,r in report[sc].items() if n in ("read","hit_correct","delta","supported","baseline_correct")})

if __name__=="__main__":main(sys.argv[1])
