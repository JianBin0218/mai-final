from hashlib import sha256
from study import HERE,OUT,CACHE,ARMS,MODELS,build,digest,read,write_fixed,hashed
from grade_packets import grade_key


def assemble():
    seal=build(); stamp=digest(HERE/"frozen.json")
    src=read(CACHE/"CAP.json");bank={};links={}
    for m in MODELS:
        arch=read(HERE/(m+".json")); assert arch["seal"]==stamp and set(arch["rows"])==set(seal["rows"])
        links[m]={}
        for k,r in arch["rows"].items():
            c=seal["rows"][k];d=src[c["release"]];n=c["turn"]
            fields=dict(history=[[v["question"],v["answer"]] for v in d[:n]],question=d[n]["question"],reference=d[n]["answer"])
            keys={}
            for a in ARMS:
                i,p=grade_key("answer",**fields,response=r["arms"][a]["answer"])
                assert bank.setdefault(i,p)==p;keys[a]=i
            links[m][k]=keys
    return bank,links


def run():
    from grade import Grader
    bank,links=assemble()
    stamp=sha256(b"".join((OUT/s).read_bytes() for s in ("grade.py","judge_weights.json","grade_packets.py"))).hexdigest()
    known={}
    for m in MODELS:
        g=read(OUT/m/"grades.json")
        assert g["grader"]==stamp and g["input_sha256"]==digest(OUT/m/"grade_input.jsonl")
        for row in g["scores"]:
            i=row["id"]
            if i in bank:assert known.setdefault(i,row)==row
    dest=CACHE.parent/"waveform_grades"/stamp
    dest.mkdir(parents=True,exist_ok=True)
    need=sorted((k for k in bank if k not in known and not (dest/(k+".json")).exists()),key=lambda k:hashed("blind-order/"+k))
    if need:
        net=Grader()
        for ix in range(0,len(need),6):
            ids=need[ix:ix+6]
            for i,v in zip(ids,net.score([bank[i] for i in ids]),strict=True):
                write_fixed(dest/(i+".json"),dict(id=i,task="answer",**v))
    scores={}
    for i in bank:
        r=known[i] if i in known else read(dest/(i+".json"))
        assert (r["id"],r["task"])==(i,"answer");scores[i]=r
    write_fixed(HERE/"grades.json",dict(seal=digest(HERE/"frozen.json"),grader=stamp,reused=len(known),links=links,scores=scores,
                archives={m:digest(HERE/(m+".json")) for m in MODELS}))


if __name__=="__main__":run()
