from pathlib import Path
from hashlib import sha256
import json,sys
D=Path(__file__).resolve().parent;E=D.parent;S=E/"answer_support"
sys.path.insert(0,str(E))
from intake import CACHE
from trace_cost import read,digest
from shared_gate import write_fixed
MODELS=("qwen","dasheng","voxtral")
def seal():
    files=[D/n for n in ("PROTOCOL.md","study.py","compare.py","report.py")]+[S/n for n in ("sample.json","policy_test.json","prefix_audit.json","reader_summary.json","audit.py","policy_test.py","references.json","qwen.json","dasheng.json","voxtral.json")]+[E/"settings.json",E/"fact_reader.py",E/"acoustic.py",E/"waveform_control/infer.py",E/"waveform_control/budget_full.json",E/"grade.py",E/"spoken_repairs/evaluate_spoken.py",CACHE/"CAP.json"]
    write_fixed(D/"frozen.json",{str(f):digest(f) for f in files})
    return digest(D/"frozen.json")
def cases():
    gate={r["key"]:r for r in read(S/"policy_test.json")["rows"]};sample=read(S/"sample.json")["cases"];audit={r["key"]:r for r in read(S/"prefix_audit.json")["records"]}
    primary=read(E/"waveform_control/frozen.json")["rows"];assert {r["video"] for r in sample}.isdisjoint(r["video"] for r in primary.values())
    src=read(CACHE/"CAP.json");rows={}
    from actions import fact_action
    for s in sample:
        k=s["key"];n=s["turn"];t=src[s["release"]];h0=[[item["question"],item["answer"]] for item in t[:n]];acts={}
        for cond,rec in gate[k]["conditions"].items():
            g=rec["methods"]["fact"];removed=audit[k]["edits"].get(cond,[])
            h=[[q,"No reply was recorded." if j in removed else a] for j,(q,a) in enumerate(h0,1)]
            assert all(1<=j<=n for j in removed)
            acts[cond]=dict(history=h,gate=g)
        rows[k]=dict(question=t[n]["question"],reference=t[n]["answer"],conditions=acts)
    assert len(rows)==80 and sum(v["conditions"]["intact"]["gate"]["action"]=="reuse" for v in rows.values())==15
    return rows
def pid(p):return sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
